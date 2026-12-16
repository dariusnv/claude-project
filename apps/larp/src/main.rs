//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod agility;
mod copyback;
mod drivercache;
mod heap_events;
mod hooks;
mod join_wake;
mod mips;
mod mods;
mod nvprofile;
mod startcheck;
mod phase_split;
mod phases;
mod pieces;
mod record_pools;
mod run;
mod subrender;
mod title_patches;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// The process's allocator: mimalloc v3 (3.3.2, as the `mimalloc` crate
/// bundles it with its default features), whose per-thread heaps keep the
/// translation workers and the recording threads from queueing on the
/// system heap's locks. It replaces no `malloc`: only what goes through
/// Rust's global allocator comes from mimalloc (ours, and the blocks
/// `XMemAllocDefault` takes with `std::alloc::alloc`), while the title's
/// CRT `malloc`, `XMemVirtualAlloc`, the graphics runtime and the driver
/// keep the system's heaps and `VirtualAlloc`, and no block is freed by an
/// allocator other than its own. Its memory comes from `VirtualAlloc` with
/// no fixed address, only a hint from 2 TiB up that falls back to an
/// address the OS picks when that range is taken, so its blocks normally
/// lie above 2^40 as the system heap's do: the same exposure, not a
/// guarantee. Freed pages are scheduled for decommit once the purge delay
/// has passed ([`tune_heap`]: 200 ms, not mimalloc's 1000), and that expiry
/// is checked while the allocator runs or collects, so idle time alone
/// does not promise the memory back.
#[global_allocator]
static HEAP: larp_hle::oom::AskAgain<mimalloc::MiMalloc> = larp_hle::oom::AskAgain(mimalloc::MiMalloc);

// mimalloc's own functions, from the library the `mimalloc` crate links
// (libmimalloc-sys 0.1.49, mimalloc 3.3.2).
unsafe extern "C" {
    fn mi_option_set(option: i32, value: std::ffi::c_long);
    fn mi_collect(force: bool);
}

/// `mi_option_purge_delay` and `mi_option_page_commit_on_demand` in
/// mimalloc 3.3.2's `mi_option_t`.
const MI_OPTION_PURGE_DELAY: i32 = 15;
const MI_OPTION_PAGE_COMMIT_ON_DEMAND: i32 = 40;

/// Has mimalloc hold less commit: freed pages are given back 200 ms after
/// they were freed, not 1000, and a page's memory is committed as it is
/// used, not whole when the page is taken. The translation's and the
/// streaming's bursts free a lot at once, and what the allocator keeps
/// committed counts against the room a session needs
/// (`crate::startcheck`). From fablinoo/kelvaroq@0.3.1-test.46,
/// `crates/kelvaroq-gpu/src/heap.rs` (`tune_mimalloc`, on by default,
/// GPL-3.0-or-later, the Kelvaroq contributors). It uses
/// `mi_option_set_default`, which only takes while the option has not been
/// read; here the allocator has run before `main` and read every option at
/// its start, so the options are set outright. Both are read at each use.
fn tune_heap() {
    // SAFETY: two integer options of the allocator, by their numbers in
    // the version built in.
    unsafe {
        mi_option_set(MI_OPTION_PURGE_DELAY, 200);
        mi_option_set(MI_OPTION_PAGE_COMMIT_ON_DEMAND, 1);
    }
}

/// Has mimalloc give back every freed page it holds, now: what the layer
/// asks for when Windows has no commit left for the title's memory
/// (`larp_hle::modules::xmem::on_commit_limit`).
fn trim_heap() {
    // SAFETY: a collection of the allocator's own free memory.
    unsafe { mi_collect(true) };
}

#[derive(Parser)]
#[command(
    name = "larp",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory): Series X
        /// unless `series-s` is named (the profile of the outside
        /// benchmark's fair test).
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// Bench mode: run without the shortcuts the "4-Gate Benchmark
        /// Integrity" check names (draws skipped while pipelines compile,
        /// ray-tracing dispatches dropped, waits passed at a present, loops
        /// and mesh dispatches cut short) and log each gate's counters.
        /// Slower, and it may stutter; for benchmark runs, not for play.
        #[arg(long)]
        bench: bool,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(long, conflicts_with_all = ["mb", "exes"])]
        remove: bool,
        /// Extra executable names to include alongside `larp.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    tune_heap();
    larp_hle::modules::xmem::on_commit_limit(trim_heap);
    let cli = Cli::parse();
    // A game's process needs the host's address randomization on; where
    // the system has it off, the game runs in a process started again with
    // it on, and this one only waits for it (`larp_hle::aslr`). Before the
    // log starts: the process that runs the game writes it.
    if matches!(cli.command, Command::Run { execute: true, .. })
        && let Some(code) = larp_hle::aslr::relaunch_if_off()
    {
        std::process::exit(code);
    }
    larp_core::logging::init();
    // The log's queued lines are written before `main` returns.
    struct LogGuard;
    impl Drop for LogGuard {
        fn drop(&mut self) {
            larp_core::logging::shutdown();
        }
    }
    let _log = LogGuard;
    match cli.command {
        Command::Run {
            exe,
            execute,
            console,
            bench,
            title_args,
        } => {
            // Before anything is translated, recorded or made.
            larp_hle::modules::d3d12x::set_bench(bench);
            // Bench mode runs the title as shipped: no mods.
            if execute && !bench {
                mods::load_mods();
            }
            run::run(&exe, execute, console, &title_args)
        }
        Command::NvProfile { mb, remove, exes } => {
            let names = nvprofile::exe_names(Some(&nvprofile::own_name()), &exes);
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = mb {
                nvprofile::install(mb, &names)
            } else {
                nvprofile::status(&names)
            }
        }
    }
}

