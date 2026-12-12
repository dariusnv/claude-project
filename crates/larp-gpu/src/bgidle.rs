//! The D3D runtime's background threads at idle priority.
//!
//! After a pipeline is made, the runtime and the driver compile its
//! shaders again in the background, on threads the runtime names
//! "D3D Background Thread": eight of them, 1.6 to 2.3 cores in the
//! benchmark, beside the title's threads and the layer's recording
//! threads on the 16 processors. The layer never switches that work off
//! (`ID3D12Device6::SetBackgroundProcessingMode` needs Windows Developer
//! Mode), so those threads are set to idle priority: they run on
//! processors nothing else wants. Their affinity is kept. Windows still
//! runs a thread starved for some seconds (its balance set manager boosts
//! it), so their work is late, not lost; a pipeline is usable meanwhile, in
//! the form it was first compiled in.
//!
//! The threads are found by their description (`GetThreadDescription`):
//! one holding both "d3d" and "background" ([`is_background_name`]), never
//! one of the layer's own ("larp..."). The driver compiler's unnamed
//! threads keep their priority: such a thread may also serve the title's
//! own pipeline creation, which must not wait at idle priority.
//!
//! When: once the host device is made, then again at 2, 5, 10, 20, 30, 45,
//! 60, 90 s and 2, 3, 4, 5, 7, 10 minutes ([`PASSES_S`]): the threads start
//! when the runtime first needs them, and it may make more later.
//!
//! The idea is larp-dilih's (`crates/larp-gpu/src/bgidle.rs`).

use std::time::{Duration, Instant};

/// Seconds after the host device was made at which the threads are looked
/// for.
const PASSES_S: [u64; 15] = [0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600];

/// Starts the passes, on a thread of their own; called once the host
/// device is made.
pub(crate) fn start() {
    let _ = std::thread::Builder::new().name("larp-d3d-bg-idle".into()).spawn(run);
}

fn run() {
    let began = Instant::now();
    for at in PASSES_S {
        std::thread::sleep(Duration::from_secs(at).saturating_sub(began.elapsed()));
        pass();
    }
}

/// Whether a thread's description names one of the runtime's background
/// threads ("D3D Background Thread", "D3D12 Background ..."), and not one
/// of the layer's own.
fn is_background_name(name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    !name.starts_with("larp") && name.contains("d3d") && name.contains("background")
}

/// Every thread of the process named as a background thread of the
/// runtime, at idle priority.
fn pass() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadPriority, OpenThread, SetThreadPriority, THREAD_PRIORITY_IDLE,
        THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    // SAFETY: a plain query of the calling process.
    let process = unsafe { GetCurrentProcessId() };
    // SAFETY: a snapshot of every thread, walked with a sized entry and
    // closed; each thread of this process opened is closed.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..std::mem::zeroed()
        };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == process {
                let thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, entry.th32ThreadID);
                if !thread.is_null() {
                    if description(thread).is_some_and(|name| is_background_name(&name))
                        && GetThreadPriority(thread) != THREAD_PRIORITY_IDLE
                    {
                        SetThreadPriority(thread, THREAD_PRIORITY_IDLE);
                    }
                    CloseHandle(thread);
                }
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
}

/// A thread's description, `None` if it has none or it could not be read.
fn description(thread: windows_sys::Win32::Foundation::HANDLE) -> Option<String> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::GetThreadDescription;
    let mut text: windows_sys::core::PWSTR = std::ptr::null_mut();
    // SAFETY: a thread opened with the query right; the text the system
    // allocates is read up to its terminating zero and freed.
    unsafe {
        if GetThreadDescription(thread, &mut text) < 0 || text.is_null() {
            return None;
        }
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
        LocalFree(text.cast());
        Some(name)
    }
}
