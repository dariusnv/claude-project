//! The graphics driver's shader cache files, mapped into the process, kept
//! out of its working set.
//!
//! NVIDIA's driver maps its disk cache of compiled shaders
//! (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`) whole into the process, and the
//! pages it has read stay in the process's working set: gigabytes of them,
//! enough on a PC short of memory to page the layer's own memory out. They
//! are pages of a file, shared, so a task manager's private column never
//! shows them.
//!
//! The driver reads its whole cache file in at the start (most of it in
//! the first minutes, stale entries of earlier shader builds included)
//! and afterwards only the entries of the pipelines it makes. So each view
//! is taken out of the working set once, at the first look that finds it,
//! and never again: what the start-up read and nothing used since leaves,
//! and every page the driver reads after that stays where it is. A thread of
//! its own looks [`LOOKS`] times, `every` seconds apart (the driver maps
//! one of its files only once loading is under way), then ends.
//! `VirtualUnlock` on memory that is not locked takes the pages out. They are
//! clean pages of a file, never in the page file: they go to the standby
//! list, still in memory and counted as available, and one read again is a
//! soft fault (or a read of the cache file, if the system has reused it).
//! Pieces of [`PIECE`] bytes with a pause between keep page faults of other
//! threads from waiting on the working set's lock for long.
//!
//! The views are asked about with `QueryVirtualMemoryInformation`
//! ([`allocation`]), never with `VirtualQuery`: that one walks the pages
//! from the address asked to the end of the view to see where their state
//! changes, a quarter of a second of processor time on a cache file of
//! 16 GiB the driver has read, and asking it before each of the 256 pieces
//! made the pass over that one view about a minute of processor time.
//!
//! Ported from bandaid (`crates/larp-gpu/src/drivercache.rs`, from
//! larp-dilih 1.1, its own work, GPL-3.0-or-later).
//!
//! Why here: a tester's Series X log carried
//! `pipelines: Windows commit headroom below 4 GiB; trimming cold graphics
//! PSOs via LRU` at 57 minutes, and another ran the card to 12.5 GB of a
//! 13 GB budget with 6.9 GB of driver cache views in the working set on the
//! reference's own measurement. Those pages are the layer's and the title's
//! memory the system can use.
use std::time::Duration;

/// Seconds between looks.
const EVERY: u64 = 60;
/// Looks for views not yet taken out, then the thread ends.
const LOOKS: u32 = 5;
const PIECE: usize = 64 << 20;

/// Whether a mapped file is the driver's shader cache, by its path as the
/// system gives it (`\Device\HarddiskVolume3\Users\...\NVIDIA\DXCache\x.nvph`).
fn is_driver_cache(path: &str) -> bool {
    path.to_ascii_lowercase().contains("\\nvidia\\dxcache\\")
}

/// Starts the thread once (each presenter's creation calls this).
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("larp driver cache trim".into())
            .spawn(move || run(EVERY));
    });
}

fn run(every: u64) {
    let mut done = Vec::new();
    for _ in 0..LOOKS {
        std::thread::sleep(Duration::from_secs(every));
        let views = fresh(find(), &done);
        if views.is_empty() {
            continue;
        }
        for &(base, len) in &views {
            take_out(base, len, Duration::from_millis(2));
        }
        done.extend(views.iter().map(|v| v.0));
    }
}

/// The views of `found` whose base is not among those taken out already.
fn fresh(found: Vec<(usize, usize)>, done: &[usize]) -> Vec<(usize, usize)> {
    found.into_iter().filter(|v| !done.contains(&v.0)).collect()
}

/// The allocation `at` lies in: its base, its length, and whether it is a
/// view of a file mapped as data. `None` for free memory. The system answers
/// from its record of the allocation, in the same time whatever its length.
fn allocation(at: usize) -> Option<(usize, usize, bool)> {
    use windows_sys::Win32::System::Memory::{MemoryRegionInfo, QueryVirtualMemoryInformation, WIN32_MEMORY_REGION_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `MappedDataFile` of the answer's flags.
    const MAPPED_DATA_FILE: u32 = 1 << 1;
    // SAFETY: plain data filled in by the query.
    let mut info: WIN32_MEMORY_REGION_INFORMATION = unsafe { std::mem::zeroed() };
    let mut written = 0usize;
    // SAFETY: our own process; valid out pointers, the first of the size given.
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            GetCurrentProcess(),
            at as *const _,
            MemoryRegionInfo,
            (&raw mut info).cast(),
            size_of_val(&info),
            &mut written,
        )
    };
    // SAFETY: the flags are a plain `u32` under either name of the union.
    (ok != 0).then(|| (info.AllocationBase as usize, info.RegionSize, unsafe { info.Anonymous.Flags } & MAPPED_DATA_FILE != 0))
}

/// The views of the driver's shader cache in the process: base and length.
/// The address space is gone through an allocation at a time, and free
/// memory a region at a time.
fn find() -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut views = Vec::new();
    let mut at = 0usize;
    let mut name = [0u16; 1024];
    loop {
        let next = if let Some((base, len, mapped_file)) = allocation(at) {
            if mapped_file {
                // SAFETY: our own process; `name` holds that many characters.
                let n = unsafe {
                    K32GetMappedFileNameW(
                        GetCurrentProcess(),
                        base as *const _,
                        name.as_mut_ptr(),
                        name.len() as u32,
                    )
                };
                if n > 0 && is_driver_cache(&String::from_utf16_lossy(&name[..n as usize])) {
                    views.push((base, len));
                }
            }
            base.checked_add(len)
        } else {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            (m.BaseAddress as usize).checked_add(m.RegionSize)
        };
        match next {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    views
}

/// Takes `[base, base + len)` out of the working set, [`PIECE`] bytes at a
/// time with `pause` between. Each piece is asked first whether it is still
/// of the view at `base`: one the driver unmapped meanwhile, and memory
/// mapped or allocated in its place, is left alone, and so is what lies past
/// the end of a shorter view mapped there since.
fn take_out(base: usize, len: usize, pause: Duration) {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let mut at = base;
    while at < base + len {
        let Some((still, now, true)) = allocation(at) else { return };
        if still != base {
            return;
        }
        let n = PIECE.min(base + len.min(now) - at);
        // SAFETY: a view of the process's own; on memory that is not locked the call
        // fails with ERROR_NOT_LOCKED and has taken the pages out of the working set.
        unsafe { VirtualUnlock(at as *const _, n) };
        at += n;
        std::thread::sleep(pause);
    }
}
