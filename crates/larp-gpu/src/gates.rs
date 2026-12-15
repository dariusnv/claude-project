//! Bench mode (`larp run --bench`): the run takes none of the layer's
//! shortcuts that the "4-Gate Benchmark Integrity" check names, and logs
//! the counters of each gate. Off, which is the default, the layer runs as
//! it does without this module: every gate's code is behind [`on`], one
//! byte read once at the start and tested where a path differs.
//!
//! The counters: one log line a gate, written every [`EVERY_MS`] (looked at
//! once a present) and at the process's end, in bench mode only. Each is
//! counted where its event happens ([`count`], [`add`], which count in
//! bench mode only); none is set anywhere else.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Whether the run is in bench mode ([`set_bench`]).
static BENCH: AtomicBool = AtomicBool::new(false);

/// Sets bench mode for the run: called once, from the command line, before
/// the title is loaded (so before anything is translated or recorded).
pub fn set_bench(on: bool) {
    BENCH.store(on, Ordering::Relaxed);
    // Gate 4's loops: the translator's own switch, which is in the shader
    // cache's key (`crate::shader_cache`), set before anything is translated.
    larp_shader::emit::set_loops_uncapped(on);
    if on {
        tracing::info!("bench mode: on (the gates' shortcuts are off, their counters are logged as `gates:` lines)");
    }
}

/// Whether the run is in bench mode.
#[inline]
pub fn on() -> bool {
    BENCH.load(Ordering::Relaxed)
}

/// One more of `counter`'s events, in bench mode.
#[inline]
pub(crate) fn count(counter: &AtomicU64) {
    add(counter, 1);
}

/// `n` more of `counter`'s events, in bench mode.
#[inline]
pub(crate) fn add(counter: &AtomicU64, n: u64) {
    if on() {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

/// Gate 1, "skip geometry while compiling": asks for a host pipeline that
/// came back with the pipeline not made (`crate::pipeline::make::ready`,
/// which in bench mode waits until it is made: an ask that ends without
/// one made).
pub(crate) static G1_NOT_READY_SKIPS: AtomicU64 = AtomicU64::new(0);
/// Gate 1: draws and dispatches of the title's (direct, mesh, indirect)
/// that had a host pipeline and were not recorded on the host list
/// (`crate::draw`, `crate::list`: the bind, the draw's buffers or the
/// records' host copy failed, or the pipeline is of another kind than the
/// call).
pub(crate) static G1_DRAWS_NOT_RUN: AtomicU64 = AtomicU64::new(0);
/// Gate 1: draws and dispatches of the title's dropped with no host
/// pipeline to run them with (`crate::draw`).
pub(crate) static G1_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Gate 2, "miss RT geometry": dispatches that trace a host structure and
/// were dropped at their bind for want of the host side or of what they
/// read of it (`crate::rt::structure`, `heap_structures`, the positions in
/// `crate::draw`). Each is a draw or dispatch not run of gate 1 as well.
pub(crate) static G2_DISPATCHES_DROPPED: AtomicU64 = AtomicU64::new(0);
/// Gate 2: binds of a program that walks the console's own structures in
/// title memory, which nothing builds on the host (`crate::draw`): it runs,
/// and its rays find nothing.
pub(crate) static G2_UNBUILT_WALK_BINDS: AtomicU64 = AtomicU64::new(0);
/// Gate 2: binds of a structure view at whose address no host top level
/// stands, bound our empty one (`crate::rt::structure`): the title built
/// none there, or its build was refused ([`G2_REFUSED_BUILDS`]).
pub(crate) static G2_EMPTY_TLAS_BINDS: AtomicU64 = AtomicU64::new(0);
/// Gate 2: instances of top levels built that name a bottom level with no
/// host structure (`crate::rt::count_misses`).
pub(crate) static G2_INSTANCE_MISSES: AtomicU64 = AtomicU64::new(0);
/// Gate 2: structures of the title's builds, rehydrates and copies that
/// got no host structure, and prebuilds answered "no structure"
/// (`crate::rt::refusal`).
pub(crate) static G2_REFUSED_BUILDS: AtomicU64 = AtomicU64::new(0);

/// Gate 3, "bypass GPU waits at present": waits for a fence or a memory
/// value that the presenting queue still stood behind, unmet, when a
/// present stopped waiting for them and went on (`crate::queue`
/// `wait_held_at_present`; the work behind them stays held, it is not run
/// past them).
pub(crate) static G3_UNMET_WAITS: AtomicU64 = AtomicU64::new(0);
/// Gate 3: presents that found their queue still holding work behind a wait
/// and waited for it.
pub(crate) static G3_PRESENTS_WAITED: AtomicU64 = AtomicU64::new(0);

/// Gate 4, "cut shader/mesh work short": direct mesh dispatches whose
/// counts, passed whole in bench mode, are more than the host runs (65,535
/// in a dimension, 2^22 groups in all): undefined on the host
/// (`crate::draw` `dispatch_mesh`). The gate's other two numbers are the
/// translator's: its loop limit and the ways out of a loop cut short that
/// it has emitted (`larp_shader::emit::loop_limit`, `abort_tails`).
pub(crate) static G4_MESH_OVER_HOST_LIMIT: AtomicU64 = AtomicU64::new(0);

/// How often the lines are written, in milliseconds.
const EVERY_MS: u64 = 10_000;

/// At a present: in bench mode the lines, if [`EVERY_MS`] passed since they
/// were written.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= EVERY_MS
        && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        log();
    }
}

/// Where the process ends (every exit path of `larp_hle`'s goes through
/// `gameinput::shutdown`, which calls this): in bench mode the lines once
/// more, at the first call.
pub fn at_exit() {
    if !on() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(log);
}

/// Writes the gates' lines.
fn log() {
    let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
    tracing::info!(
        "gates: G1 not_ready_skips={} draws_not_run={} dropped={}",
        n(&G1_NOT_READY_SKIPS),
        n(&G1_DRAWS_NOT_RUN),
        n(&G1_DROPPED)
    );
    // (skipped: the dispatches dropped and the binds of programs whose
    // structures nothing builds, each also given by itself)
    let (dropped, walks) = (n(&G2_DISPATCHES_DROPPED), n(&G2_UNBUILT_WALK_BINDS));
    tracing::info!(
        "gates: G2 skipped={} instance_misses={} refused_builds={} dispatches_dropped={} unbuilt_walk_binds={} \
         empty_tlas_binds={}",
        dropped + walks,
        n(&G2_INSTANCE_MISSES),
        n(&G2_REFUSED_BUILDS),
        dropped,
        walks,
        n(&G2_EMPTY_TLAS_BINDS)
    );
    tracing::info!(
        "gates: G3 unmet_waits={} presents_waited={}",
        n(&G3_UNMET_WAITS),
        n(&G3_PRESENTS_WAITED)
    );
    tracing::info!(
        "gates: G4 loop_limit={} abort_tail={} mesh_over_host_limit={}",
        larp_shader::emit::loop_limit(),
        larp_shader::emit::abort_tails(),
        n(&G4_MESH_OVER_HOST_LIMIT)
    );
}
