//! Room left on the cache's drive for saves and logs: below 4 GiB free, the translated
//! shaders and the pipeline blobs are no longer written (they are made and used all the same),
//! until 512 MiB more than that is free again. (After vodka PR #1745.)
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const FLOOR: u64 = 4 << 30;
const HYSTERESIS: u64 = 512 << 20;

struct State {
    /// When the free bytes were last asked for, and the answer.
    at: Option<Instant>,
    free: Option<u64>,
    /// The bytes admitted since, rounded up to clusters of 4 KiB.
    charged: u64,
    paused: bool,
}

/// The bytes free for this user on the drive of `dir`.
fn free(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let dir: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: a zero-terminated path that lives through the call, and one output.
    let ok = unsafe { GetDiskFreeSpaceExW(dir.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(free)
}

/// Whether `len` more bytes may be written under `dir`, a folder of the cache (the shaders'
/// and the pipelines' are on one drive). The drive is asked every 500 ms, or after 64 MiB
/// admitted; a drive that does not answer admits.
pub(crate) fn admit(dir: &Path, len: usize) -> bool {
    static STATE: Mutex<State> = Mutex::new(State { at: None, free: None, charged: 0, paused: false });
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if s.at.is_none_or(|t| t.elapsed() >= Duration::from_millis(500)) || s.charged >= 64 << 20 {
        s.at = Some(Instant::now());
        s.free = free(dir);
        s.charged = 0;
    }
    let wanted = s.charged.saturating_add((len as u64).saturating_add(4095) & !4095);
    let floor = FLOOR + if s.paused { HYSTERESIS } else { 0 };
    let pause = s.free.is_some_and(|f| f.saturating_sub(wanted) < floor);
    if s.paused != pause {
        s.paused = pause;
        if pause {
            tracing::warn!(free = ?s.free, "cache: the drive has less than 4 GiB free, nothing more is written to the cache");
        } else {
            tracing::warn!(free = ?s.free, "cache: the drive has room again, the cache is written again");
        }
    }
    if !pause {
        s.charged = wanted;
    }
    !pause
}
