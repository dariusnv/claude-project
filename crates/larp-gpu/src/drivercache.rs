//! Has the NVIDIA driver map its own shader cache (DXCache) at the start.
//!
//! The driver maps that cache at the first pipeline it has to compile, not
//! at the first one it is given: at a start after the first every pipeline
//! comes from its blob (`crate::pipeline`), so the mapping was left for the
//! first pipeline new to the cache in the world, and took 4 to 12 seconds
//! there (skuza-oss/vodka@a40d8cf8). A pipeline of ours that the driver
//! cannot have cached is compiled here instead, on a thread of its own,
//! while the title is at its menu.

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
