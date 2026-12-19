//! Whose processor time a frame took, for the frame log's once-a-second
//! record (`crate::persecond`): every thread of the process, by whose it
//! is ([`Class`]). Read on the frame log's thread, below every other, once
//! a second (`QueryThreadCycleTime`, some hundred calls); the threads are
//! looked for every [`SCAN`] (a snapshot of the system's threads).
//!
//! A thread is the title's when it is the title's main thread (the
//! loader's `title-main`) or starts in the title's image (which the loader
//! maps itself, so no module of the system's holds it) or in the C
//! runtime (`_beginthreadex`, which the title's imports reach); the
//! layer's when its name begins with `larp` or it starts in `larp.exe`; the
//! driver's when it starts in NVIDIA's or Direct3D's modules; else other
//! (the system's thread pool, audio).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};

/// How often the process's threads are looked for.
const SCAN: Duration = Duration::from_secs(5);

/// Whose a thread is.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Class {
    Title,
    Layer,
    Driver,
    Other,
}
pub(crate) const CLASSES: usize = 4;
pub(crate) const CLASS_NAMES: [&str; CLASSES] = ["title", "layer", "driver", "other"];

struct Known {
    handle: HANDLE,
    class: Class,
    name: String,
    /// Its cycles at the last reading.
    cycles: u64,
    alive: bool,
}

impl Drop for Known {
    fn drop(&mut self) {
        // SAFETY: our handle, closed once.
        unsafe { CloseHandle(self.handle) };
    }
}

/// The process's threads as the frame log's thread knows them.
pub(crate) struct Threads {
    known: HashMap<u32, Known>,
    scanned: Option<Instant>,
}

/// What the threads ran since the last reading, in cycles: per [`Class`],
/// and per thread (its number).
pub(crate) struct Ran {
    pub(crate) classes: [u64; CLASSES],
    pub(crate) threads: Vec<(u32, u64)>,
}

fn cycles_of(handle: HANDLE) -> u64 {
    let mut cycles = 0;
    // SAFETY: a thread's handle with the query right and a count to fill.
    unsafe { windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(handle, &mut cycles) };
    cycles
}

/// Whose the thread that starts at `start`, named `name`, is.
fn class_of(start: usize, name: &str) -> Class {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
        GetModuleHandleW,
    };
    if name == "title-main" {
        return Class::Title;
    }
    if name.starts_with("larp") {
        return Class::Layer;
    }
    let mut module = std::ptr::null_mut();
    let mut path = [0u16; 260];
    // SAFETY: plain queries; the address is only compared.
    let (found, ours, n) = unsafe {
        let found = GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            start as *const u16,
            &mut module,
        ) != 0;
        let n = if found { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize } else { 0 };
        (found, module == GetModuleHandleW(std::ptr::null()), n)
    };
    if !found {
        return Class::Title;
    }
    if ours {
        return Class::Layer;
    }
    let path = String::from_utf16_lossy(&path[..n]).to_ascii_lowercase();
    let file = path.rsplit(['\\', '/']).next().unwrap_or("");
    if file.starts_with("nv") || file.starts_with("d3d12") || file.starts_with("dxgi") {
        Class::Driver
    } else if file == "ucrtbase.dll" {
        Class::Title
    } else {
        Class::Other
    }
}

impl Threads {
    pub(crate) fn new() -> Self {
        Threads { known: HashMap::new(), scanned: None }
    }

    /// The name of thread `id`, as far as it is known.
    pub(crate) fn name(&self, id: u32) -> Option<(&str, Class)> {
        self.known.get(&id).map(|k| (k.name.as_str(), k.class))
    }

    /// What every thread ran since the last reading.
    pub(crate) fn read(&mut self) -> Ran {
        if self.scanned.is_none_or(|then| then.elapsed() >= SCAN) {
            self.scanned = Some(Instant::now());
            self.scan();
        }
        let mut ran = Ran { classes: [0; CLASSES], threads: Vec::with_capacity(self.known.len()) };
        for (&id, known) in &mut self.known {
            let now = cycles_of(known.handle);
            let cycles = now.saturating_sub(known.cycles);
            known.cycles = now;
            ran.classes[known.class as usize] += cycles;
            if cycles != 0 {
                ran.threads.push((id, cycles));
            }
        }
        // (Those that ended were read a last time above.)
        self.known.retain(|_, known| known.alive);
        ran
    }

    /// Looks for the process's threads: the new ones are opened, named and
    /// given their class; those that ended are marked to go after their
    /// last reading. A thread without a name yet is named again (the title
    /// names its threads after it starts them).
    fn scan(&mut self) {
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetExitCodeThread, OpenThread, THREAD_QUERY_INFORMATION};
        /// `STILL_ACTIVE`.
        const RUNNING: u32 = 259;
        for known in self.known.values_mut() {
            known.alive = false;
        }
        // SAFETY: a snapshot of the system's threads, read entry by entry
        // into a structure of the size it is told, and closed; a thread of
        // this process is opened to be asked about, and one opened before
        // asked whether it still runs.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return;
            }
            let me = GetCurrentProcessId();
            let mut entry: THREADENTRY32 = std::mem::zeroed();
            entry.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut more = Thread32First(snapshot, &mut entry);
            while more != 0 {
                if entry.th32OwnerProcessID == me {
                    let id = entry.th32ThreadID;
                    // (A thread that ended gives its number to a new one.)
                    let runs = |known: &Known| {
                        let mut code = 0;
                        GetExitCodeThread(known.handle, &mut code) != 0 && code == RUNNING
                    };
                    match self.known.get_mut(&id) {
                        Some(known) if runs(known) => known.alive = true,
                        _ => {
                            let handle = OpenThread(THREAD_QUERY_INFORMATION, 0, id);
                            if !handle.is_null() {
                                let new = Known { handle, class: Class::Other, name: String::new(), cycles: cycles_of(handle), alive: true };
                                // A thread that ended and gave its number:
                                // its last cycles are lost.
                                self.known.insert(id, new);
                            }
                        }
                    }
                }
                more = Thread32Next(snapshot, &mut entry);
            }
            CloseHandle(snapshot);
        }
        for known in self.known.values_mut().filter(|known| known.alive && known.name.is_empty()) {
            known.name = crate::prof::description(known.handle);
            let mut start = 0usize;
            // SAFETY: a thread's handle with the query right; an address
            // to fill.
            unsafe {
                crate::cpuprof::NtQueryInformationThread(
                    known.handle,
                    crate::cpuprof::START_ADDRESS,
                    (&raw mut start).cast(),
                    size_of::<usize>() as u32,
                    std::ptr::null_mut(),
                )
            };
            known.class = class_of(start, &known.name);
        }
    }
}
