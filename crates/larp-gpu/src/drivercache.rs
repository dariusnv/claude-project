//! Has the NVIDIA driver map its own shader cache (DXCache) at the start.
//!
//! The driver maps that cache at the first pipeline it has to compile, not
//! at the first one it is given: at a start after the first every pipeline
//! comes from its blob (`crate::pipeline`), so the mapping was left for the
//! first pipeline new to the cache in the world, and took 4 to 12 seconds
//! there (skuza-oss/vodka@a40d8cf8). A pipeline of ours that the driver
//! cannot have cached is compiled here instead, on a thread of its own,
//! while the title is at its menu.
//!
//! Once the menu's hold ends, the views of that cache are taken out of the
//! working set once ([`trim_after_menu`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, Once};
use std::time::Duration;

/// The probe's pipeline was compiled: the driver has its cache mapped.
static MAPPED: AtomicBool = AtomicBool::new(false);

/// Whether the probe's thread has ended, and the signal of that.
static ENDED: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// Whether the driver has its cache mapped ([`start`]): from then a
/// compile on a title thread in play cannot be held by that mapping.
pub(crate) fn mapped() -> bool {
    MAPPED.load(Ordering::Relaxed)
}

/// Starts the probe, once, on a thread of its own: a driver call cannot be
/// given up, and the thread holds nothing another waits for.
pub(crate) fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-driver-cache".into()).spawn(|| {
            if probe().is_ok() {
                MAPPED.store(true, Ordering::Relaxed);
            }
            ended();
        });
        if spawned.is_err() {
            ended();
        }
    });
}

fn ended() {
    let (lock, signal) = &ENDED;
    *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    signal.notify_all();
}

/// Waits for the probe to end, `most` at the longest.
pub(crate) fn wait(most: Duration) {
    start();
    let (lock, signal) = &ENDED;
    let ended = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(signal.wait_timeout_while(ended, most, |ended| !*ended));
}

/// Compiles a compute pipeline that is never run. Its literal differs at
/// every start and is stored, so the compiler keeps it and the driver finds
/// the pipeline in no cache.
fn probe() -> windows::core::Result<()> {
    use crate::host;
    use windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER_TYPE_UAV;
    let device = &host::host().ok_or_else(windows::core::Error::empty)?.device;
    let literal = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_millis() as u32;
    let source = format!(
        "RWByteAddressBuffer u : register(u0); [numthreads(1,1,1)] void main() {{ u.Store(0, {literal}u); }}"
    );
    let root = host::root_signature_from_params(
        device,
        &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
    )?;
    host::compute_pipeline(device, &source, &root).map(drop)
}

/// The pieces the driver cache's views are taken out of the working set in.
const PIECE: usize = 64 << 20;
/// The longest the trim waits for the pipelines' workers to be idle, from
/// the end of the menu's hold.
const TRIM_WITHIN: Duration = Duration::from_secs(95);

/// Once the menu's hold ends (`crate::pipeline::make`): the views of its
/// shader cache the driver has mapped (`\DXCache\`, `\NV_Cache\`; gigabytes
/// where the cache is unlimited) are taken out of the working set, once, on
/// a thread of its own at the lowest priority, while `busy` (pipelines
/// queued) says no. Their clean file pages go to the standby list, with no
/// write; a page the driver reads again comes back from there. After
/// GimzzyLarp V5 (`drivercache.rs`, its default one-shot mode).
pub(crate) fn trim_after_menu(busy: fn() -> bool) {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-driver-cache-trim".into()).spawn(move || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
            // SAFETY: a priority of our own thread.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
            let from = std::time::Instant::now();
            let over = || from.elapsed() >= TRIM_WITHIN;
            loop {
                std::thread::sleep(Duration::from_secs(5));
                if over() {
                    return;
                }
                if busy() {
                    continue;
                }
                let Some(views) = cache_views(&over) else { return };
                if views.is_empty() {
                    continue;
                }
                // (A pipeline queued midway: all of them again once the workers are idle.)
                let mut cut = false;
                'views: for (base, len) in views {
                    let mut at = base;
                    while at < base + len {
                        if busy() || over() {
                            cut = true;
                            break 'views;
                        }
                        let n = PIECE.min(base + len - at);
                        // SAFETY: a view mapped in our process, not locked: unlocking it takes
                        // its pages out of the working set (and fails with ERROR_NOT_LOCKED).
                        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, n) };
                        at += n;
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                if !cut {
                    return;
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "driver shader cache: no thread for its trim");
        }
    });
}

/// The views of the driver's shader cache mapped in this process, `(base,
/// len)`; none if `stop` says so midway.
fn cache_views(stop: &dyn Fn() -> bool) -> Option<Vec<(usize, usize)>> {
    use windows_sys::Win32::System::Memory::{MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let query = |at: usize| {
        // SAFETY: plain data, filled by VirtualQuery.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: an out pointer of the size given.
        (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
    };
    let mut views = Vec::new();
    let mut name = [0u16; 1024];
    let mut at = 0usize;
    while let Some(m) = query(at) {
        if stop() {
            return None;
        }
        let base = m.BaseAddress as usize;
        if m.Type == MEM_MAPPED && m.AllocationBase as usize == base {
            // SAFETY: our own process, into a buffer of the length given.
            let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), base as *const _, name.as_mut_ptr(), name.len() as u32) };
            let path = String::from_utf16_lossy(&name[..n as usize]).to_ascii_lowercase();
            if n > 0 && (path.contains("\\dxcache\\") || path.contains("\\nv_cache\\")) {
                // The view's regions, to the first of another allocation.
                let mut end = base;
                while let Some(r) = query(end).filter(|r| r.AllocationBase as usize == base) {
                    end = r.BaseAddress as usize + r.RegionSize;
                }
                views.push((base, end - base));
            }
        }
        match base.checked_add(m.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    Some(views)
}
