//! The D3D runtime's background threads: at idle priority, and held while
//! frames are drawn.
//!
//! After a pipeline is made, the runtime and the driver compile its
//! shaders again in the background, on threads the runtime names
//! "D3D Background Thread": eight of them, 1.6 to 2.3 cores in the
//! benchmark, beside the title's threads and the layer's recording
//! threads on the 16 processors. The layer never switches that work off
//! (`ID3D12Device6::SetBackgroundProcessingMode` needs Windows Developer
//! Mode). At idle priority alone they still took 2.2 processors of a
//! drive through the city with every processor busy, the other thread of
//! half the cores the title's jobs ran on. So they are suspended while
//! frames are presented. The work is optional: the driver uses a pipeline
//! in the form it was first compiled in until a recompiled one is ready
//! (the runtime's specification: "Background processing work must only
//! ever be used for optimization purposes").
//!
//! A suspended thread keeps every lock it holds, and a thread that waits
//! for one of them waits until it runs again. What keeps that from
//! stopping the game:
//!
//! - A thread is held only where it was found running the driver's shader
//!   compiler ([`COMPILER`], four fifths of these threads' running time):
//!   never inside the system's own code, so never with the lock of a heap
//!   or of the loader, and never in the driver's or the runtime's code
//!   around the compiler, where their queues and caches are locked. One
//!   found elsewhere runs on and is looked at again at the next tick.
//! - A frame late by [`STILL`] lets all of them run at once, for [`REST`]
//!   at the least: whatever the title's threads, the recording threads or
//!   the submit thread wait for, no frame is presented meanwhile. The same
//!   lets the work run while the title shows nothing (loading without
//!   frames, a minimized window, the device's end).
//! - None is held while the layer has a host pipeline made, its own or
//!   DLSS's ([`creating`]): the making thread lets them run before it
//!   calls the driver, whose compiler the call shares with them.
//! - A hold lasts [`HOLD`] at the most, then all run for [`OPEN`], and one
//!   let run (here, for a late frame or for a pipeline) is held again only
//!   once it has run ([`RAN`]): a thread no frame waits for, waiting for
//!   what a held one has locked, gets it within a quarter of a second if
//!   the lock is a short one, and the held thread goes on in any case.
//! - The holding thread itself, while any thread is held, calls nothing
//!   but the system (suspend, resume, context, cycle count, its own wait)
//!   and takes no lock but [`THREADS`], which no held thread can hold: it
//!   allocates and looks for threads only after letting all of them run.
//!
//! The threads are found by their description (`GetThreadDescription`):
//! one holding both "d3d" and "background" ([`is_background_name`]), never
//! one of the layer's own ("larp..."). The driver compiler's unnamed
//! threads keep their priority and are never held: such a thread may also
//! serve the title's own pipeline creation. They are looked for once the
//! host device is made, then again at 2, 5, 10, 20, 30, 45, 60, 90 s and
//! 2, 3, 4, 5, 7, 10 minutes ([`PASSES_S`]): the threads start when the
//! runtime first needs them, and it may make more later. Idle priority
//! stays for when they run: Windows still runs a thread starved for some
//! seconds (its balance set manager boosts it).
//!
//! The idea of acting on these threads is larp-dilih's
//! (`crates/larp-gpu/src/bgidle.rs`, idle priority); holding them is ours.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
use windows_sys::Win32::System::Threading::{ResumeThread, SuspendThread};

/// Seconds after the host device was made at which the threads are looked
/// for.
const PASSES_S: [u64; 15] = [0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600];
/// The driver's shader compiler, the only code a thread is held in.
const COMPILER: &str = "nvgpucomp64.dll";
/// How often frames and threads are looked at.
const TICK: Duration = Duration::from_millis(5);
/// How late a frame may be before the threads run again: three frames at
/// 60 a second.
const STILL: Duration = Duration::from_millis(50);
/// How long they run after a late frame at the least.
const REST: Duration = Duration::from_millis(200);
/// How long a hold lasts at the most.
const HOLD: Duration = Duration::from_millis(250);
/// How long they run between two holds.
const OPEN: Duration = Duration::from_millis(10);
/// Processor cycles a thread has to have run since it was last looked at
/// or held before it is looked at again: a quarter of a millisecond. One
/// that waits for work is not suspended to be asked where it is, and one
/// let run is past what it had locked before it is held again.
const RAN: u64 = 1_000_000;

/// A background thread found, opened to be suspended and resumed.
struct Found {
    id: u32,
    handle: HANDLE,
    /// Suspended by [`hold`].
    held: bool,
    /// Its cycle count when it was last looked at or held.
    cycles: u64,
}

// SAFETY: a thread's handle is used from any thread.
unsafe impl Send for Found {}

/// The background threads found. Locked by the holding thread and by the
/// threads that make pipelines, never by a background thread.
static THREADS: Mutex<Vec<Found>> = Mutex::new(Vec::new());
/// Host pipelines being made now ([`creating`]).
static CREATING: AtomicU32 = AtomicU32::new(0);
/// The holding thread, woken when the last pipeline is made.
static HOLDER: OnceLock<std::thread::Thread> = OnceLock::new();

fn threads() -> MutexGuard<'static, Vec<Found>> {
    THREADS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the holding, on a thread of its own; called once the host
/// device is made.
pub(crate) fn start() {
    let _ = std::thread::Builder::new().name("larp-d3d-bg-hold".into()).spawn(run);
}

/// While one lives, no background thread is held ([`creating`]).
pub(crate) struct Creating(());

/// Lets the background threads run for as long as the value lives: around
/// every call that has the driver make a pipeline, which may wait for what
/// one of them has locked.
pub(crate) fn creating() -> Creating {
    // Counted before the lock: the holding thread reads the count under
    // it, so either it holds none after this, or what it held is let run
    // here.
    CREATING.fetch_add(1, Ordering::SeqCst);
    release(&mut threads());
    Creating(())
}

impl Drop for Creating {
    fn drop(&mut self) {
        if CREATING.fetch_sub(1, Ordering::SeqCst) == 1
            && let Some(holder) = HOLDER.get()
        {
            holder.unpark();
        }
    }
}

/// Lets every held thread run. Each is held again only once it has run
/// [`RAN`] cycles past the count noted when it was held ([`hold`]).
fn release(found: &mut [Found]) {
    for f in found.iter_mut().filter(|f| f.held) {
        // SAFETY: a thread of this process opened with the suspend right;
        // the one resume for the one suspend that set `held`.
        unsafe { ResumeThread(f.handle) };
        f.held = false;
    }
}

/// A thread's context, aligned as the system asks.
#[repr(align(16))]
struct Context(CONTEXT);

/// Holds each thread not held that has run since it was last looked at and
/// is now in the compiler (`compiler`: where that is loaded). Nothing here
/// allocates or locks: system calls only.
fn hold(found: &mut [Found], compiler: &Range<u64>, context: &mut Context) {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT_CONTROL_AMD64, GetThreadContext};
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    // Not loaded yet: no thread compiles.
    if compiler.is_empty() {
        return;
    }
    for f in found.iter_mut().filter(|f| !f.held) {
        let mut cycles = 0u64;
        // SAFETY: a thread of this process opened with the query, suspend
        // and context rights; valid out pointers. A thread that has ended
        // fails each call harmlessly. The context is read only once the
        // thread stands, so it is where the thread stays.
        unsafe {
            if QueryThreadCycleTime(f.handle, &mut cycles) == 0 || cycles.wrapping_sub(f.cycles) < RAN {
                continue;
            }
            if SuspendThread(f.handle) == u32::MAX {
                continue;
            }
            context.0.ContextFlags = CONTEXT_CONTROL_AMD64;
            if GetThreadContext(f.handle, &mut context.0) != 0 && compiler.contains(&context.0.Rip) {
                f.held = true;
                // What it ran until it stood is not running since.
                QueryThreadCycleTime(f.handle, &mut cycles);
            } else {
                ResumeThread(f.handle);
            }
        }
        f.cycles = cycles;
    }
}

fn run() {
    let _ = HOLDER.set(std::thread::current());
    let began = Instant::now();
    let mut passes = PASSES_S.iter().peekable();
    let mut compiler = 0..0;
    // SAFETY: plain data the system fills in.
    let mut context = Context(unsafe { std::mem::zeroed() });
    let mut frame = crate::queue::presented();
    let mut frame_at = Instant::now();
    // No thread is held before this.
    let mut open_until = frame_at;
    // Since when threads are held, `None` while all run.
    let mut holding: Option<Instant> = None;
    loop {
        std::thread::park_timeout(TICK);
        let now = Instant::now();
        let presented = crate::queue::presented();
        if presented != frame {
            frame = presented;
            frame_at = now;
        }
        let flowing = now.duration_since(frame_at) < STILL;
        let mut found = threads();
        if let Some(since) = holding {
            if !flowing {
                open_until = now + REST;
            } else if now.duration_since(since) >= HOLD {
                open_until = now + OPEN;
            }
        }
        if !flowing || now < open_until || CREATING.load(Ordering::SeqCst) != 0 {
            release(&mut found);
            holding = None;
            // Looking for threads allocates and asks the loader: only here,
            // where every thread runs, and none is held before the next
            // turn of this loop.
            if passes.next_if(|&&at| began.elapsed() >= Duration::from_secs(at)).is_some() {
                for f in found.iter() {
                    idle(f.handle);
                }
                let known: Vec<u32> = found.iter().map(|f| f.id).collect();
                drop(found);
                let more = look(&known);
                if compiler.is_empty() {
                    compiler = module(COMPILER);
                }
                threads().extend(more);
            }
            continue;
        }
        if holding.is_none() {
            holding = Some(now);
        }
        hold(&mut found, &compiler, &mut context);
    }
}

/// Where a module of the process is loaded, empty if it is not.
fn module(name: &str) -> Range<u64> {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // SAFETY: a zero-terminated name; plain data filled in for a module of
    // our own process.
    unsafe {
        let handle = GetModuleHandleW(wide.as_ptr());
        let mut info: MODULEINFO = std::mem::zeroed();
        if handle.is_null() || K32GetModuleInformation(GetCurrentProcess(), handle, &mut info, size_of::<MODULEINFO>() as u32) == 0 {
            return 0..0;
        }
        let base = info.lpBaseOfDll as u64;
        base..base + u64::from(info.SizeOfImage)
    }
}

/// Whether a thread's description names one of the runtime's background
/// threads ("D3D Background Thread", "D3D12 Background ..."), and not one
/// of the layer's own.
fn is_background_name(name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    !name.starts_with("larp") && name.contains("d3d") && name.contains("background")
}

/// Sets a background thread to idle priority if it is not.
fn idle(thread: HANDLE) {
    use windows_sys::Win32::System::Threading::{GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_IDLE};
    // SAFETY: a thread opened with the query and set rights.
    unsafe {
        if GetThreadPriority(thread) != THREAD_PRIORITY_IDLE {
            SetThreadPriority(thread, THREAD_PRIORITY_IDLE);
        }
    }
}

/// The process's background threads of the runtime not in `known`, opened
/// and set to idle priority.
fn look(known: &[u32]) -> Vec<Found> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_LIMITED_INFORMATION,
        THREAD_SET_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
    };
    let mut out = Vec::new();
    // SAFETY: a plain query of the calling process.
    let process = unsafe { GetCurrentProcessId() };
    // SAFETY: a snapshot of every thread, walked with a sized entry and
    // closed; a thread opened and not kept is closed.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return out;
        }
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..std::mem::zeroed()
        };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            let id = entry.th32ThreadID;
            if entry.th32OwnerProcessID == process && !known.contains(&id) {
                let handle = OpenThread(
                    THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION | THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT,
                    0,
                    id,
                );
                if !handle.is_null() {
                    if description(handle).is_some_and(|name| is_background_name(&name)) {
                        idle(handle);
                        out.push(Found { id, handle, held: false, cycles: 0 });
                    } else {
                        CloseHandle(handle);
                    }
                }
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    out
}

/// A thread's description, `None` if it has none or it could not be read.
fn description(thread: HANDLE) -> Option<String> {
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
