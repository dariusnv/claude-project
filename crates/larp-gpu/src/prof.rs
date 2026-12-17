//! The spike profiler: what the layer's threads were doing in each frame
//! that came late, written beside the frame log (`crate::perf`) as
//! `perf-<date>-<time>.spikes.txt`, so a hitch can be looked into from any
//! play session. Always on while the frame log runs; the owner asked for
//! it, so it is, with the frame log, an exception to the rule against
//! statistics in AGENTS.md.
//!
//! Three things are kept, all on the threads that do the work and without
//! a lock on their way:
//!
//! - Per thread and frame, for each kind of work ([`Site`]: the frame
//!   log's [`crate::perf::Work`] kinds and some background work), its time
//!   (each timer's whole time, the timers inside it included), how many
//!   and the longest; and the thread's processor time. A thread hands its
//!   sums over (under its own lock, once a frame) at its first timer of the
//!   next frame. Work is counted in the frame in which it ends.
//! - Per thread, each piece of work that took [`EVENT_TICKS`] or more: when
//!   it began and how long it took.
//! - A sampler thread ([`sample`]) that every [`TICK`] looks at the next
//!   thread found inside the layer's work (any timer but the title's frame
//!   clock) and takes its call stack: it suspends the thread, copies its
//!   context and the used part of its stack, lets it run, and unwinds the
//!   copy. While a thread is suspended the sampler calls nothing but the
//!   system and copies into memory of its own: it takes no lock a suspended
//!   thread may hold (the unwinding, which looks up the system's function
//!   tables, runs only after the thread runs again).
//!
//! A frame is late ([`Spikes::row`]) by the rule the frame logs were read
//! with: longer than 1.4 times the median of the 30 before it, and by more
//! than 4 ms. [`DELAY`] frames after it, so every thread has handed its sums
//! over, its block is written: per thread, its work by kind against the
//! mean of the 8 frames before; the long pieces of work in it; and the
//! stacks sampled in it, named by the debug information (`larp.pdb` beside
//! `larp.exe`, or where the build left it), else as module and offset. Every
//! minute a summary follows: where the samples of the late frames were,
//! against where all of them were.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

use crate::perf::{WORKS, Work};

/// Background work timed for the profiler alone (not in the frame log),
/// numbered after the frame log's kinds of work.
#[derive(Clone, Copy)]
pub(crate) enum Site {
    /// `larp-reaper`: host objects released off the submission path.
    Reaper = WORKS as isize,
    /// `larp-textures-*`: texture events read.
    Textures,
    /// `larp-detile`: textures detiled.
    Detile,
    /// `larp-wide-*`: the shadow copies' jobs.
    Wide,
    /// `larp-relay`: submissions sent ahead, landed.
    Relay,
    /// `larp-land`: landed lists reset.
    Land,
    /// `larp-slot-return`: descriptor slots given back.
    SlotReturn,
    /// `larp-late-wait`: what queues hold, looked at again.
    LateWait,
    /// Work done ahead on a thread of its own (`crate::mips`).
    Ahead,
    /// A thread of the layer's waiting for the card at one of the host's
    /// fences. Timed while the profiler runs alone (`crate::gpuprof`), as
    /// the next is; neither is work the sampler looks for ([`idle`]).
    CardWait,
    /// A title thread waiting in one of its fences for a value.
    FenceWait,
}
pub(crate) const SITES: usize = WORKS + 11;
pub(crate) const NAMES: [&str; SITES] = [
    "draw", "state", "copy", "list", "submit", "present", "stall", "translate", "wait", "pace", "reaper", "textures",
    "detile", "wide", "relay", "land", "slot-return", "late-wait", "ahead", "card-wait", "fence-wait",
];

/// Whether a timer of `site` is a thread standing still: the title's frame
/// clock, and the waits timed for the profiler.
const fn idle(site: usize) -> bool {
    site == Work::Pace as usize || site >= Site::CardWait as usize
}

/// Ticks of the time-stamp counter in a microsecond: it runs at 4.2 GHz on
/// the supported processor. For the thresholds below only; what is written
/// is turned into time at the rate the counter ran over the frame.
const TICKS_US: u64 = 4200;
/// A piece of work this long is noted on its own.
const EVENT_TICKS: u64 = 100 * TICKS_US;
/// While the profiler runs (`crate::gpuprof`), a piece of work this long
/// goes to its file (`crate::cpuprof`), and of the kinds of [`ALWAYS`] every
/// piece: what the card can be left waiting by (a submission, a present, a
/// wait, the frame clock).
const SPAN_TICKS: u64 = 25 * TICKS_US;
const ALWAYS: u32 = 1 << Work::Submit as u32
    | 1 << Work::Present as u32
    | 1 << Work::Stall as u32
    | 1 << Work::Wait as u32
    | 1 << Work::Pace as u32
    | 1 << Site::CardWait as u32
    | 1 << Site::FenceWait as u32;
/// A thread is sampled once it has been in the layer's work this long.
const SAMPLE_AFTER: u64 = 20 * TICKS_US;
/// How often the sampler takes a stack.
const TICK: Duration = Duration::from_millis(2);
/// Frames of sums kept per thread, and long pieces of work.
const FRAMES: usize = 24;
const EVENTS: usize = 512;
/// Stacks kept (about 30 seconds of them), and frames taken of each.
const SAMPLES: usize = 16384;
const DEPTH: usize = 24;
/// The most of a stack copied, and the zeroes after it (what an unwinding
/// step may read past the copy's end).
const COPY: usize = 256 << 10;
const SLACK: usize = 64 << 10;
/// Frames after a late one at which its block is written.
const DELAY: u64 = 4;
/// The longest pieces of work written per late frame.
const LONGEST: usize = 30;

/// The frame being drawn: the count of frames ended.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// A thread that has timed work, as the sampler and the writer see it.
struct Thread {
    id: u32,
    /// Opened to suspend it, read its context and name.
    handle: HANDLE,
    /// Its stack: lowest reserved address and base.
    stack: (u64, u64),
    /// When the outermost timer running on it began; 0 outside them.
    open: AtomicU64,
    log: Mutex<Log>,
}

// SAFETY: a thread's handle is used from any thread.
unsafe impl Send for Thread {}
unsafe impl Sync for Thread {}

impl Drop for Thread {
    fn drop(&mut self) {
        // SAFETY: our handle, closed once, when nothing can use it any more.
        unsafe { CloseHandle(self.handle) };
    }
}

impl Thread {
    fn log(&self) -> MutexGuard<'_, Log> {
        self.log.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Default)]
pub(crate) struct Log {
    frames: VecDeque<Sums>,
    events: VecDeque<Event>,
    /// While the profiler runs, for its file (`crate::cpuprof`, which takes
    /// them): every frame's sums, and the pieces of work [`Noted`].
    pub(crate) handed: Vec<Sums>,
    pub(crate) spans: Vec<Noted>,
}

/// A thread's work in one frame.
#[derive(Clone, Copy)]
pub(crate) struct Sums {
    pub(crate) frame: u64,
    /// The thread's processor time since its sums before, in ticks.
    pub(crate) cycles: u64,
    pub(crate) ticks: [u64; SITES],
    pub(crate) count: [u32; SITES],
    pub(crate) most: [u64; SITES],
}

/// A piece of work for the profiler's file: when it began and how long it
/// took, its kind, the processor its thread was on at its end, and what it
/// was about where its recorder said so ([`note`]).
#[derive(Clone, Copy)]
pub(crate) struct Noted {
    pub(crate) start: u64,
    pub(crate) ticks: u64,
    pub(crate) site: u8,
    pub(crate) core: u8,
    pub(crate) what: u64,
    pub(crate) value: u64,
}

#[derive(Clone, Copy)]
struct Event {
    start: u64,
    ticks: u64,
    site: usize,
}

static THREADS: Mutex<Vec<Arc<Thread>>> = Mutex::new(Vec::new());

fn threads() -> MutexGuard<'static, Vec<Arc<Thread>>> {
    THREADS.lock().unwrap_or_else(|e| e.into_inner())
}

/// This thread's sums for the frame it is in.
struct Mine {
    thread: Arc<Thread>,
    frame: Cell<u64>,
    /// Timers running.
    depth: Cell<u32>,
    /// Its processor time when it last handed its sums over.
    cycles: Cell<u64>,
    /// What the piece of work that ends next is about ([`note`]).
    note: Cell<(u64, u64)>,
    ticks: [Cell<u64>; SITES],
    count: [Cell<u32>; SITES],
    most: [Cell<u64>; SITES],
}

thread_local! {
    static MINE: Mine = Mine::new();
}

fn thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut cycles = 0;
    // SAFETY: this thread's pseudo-handle and a count to fill.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    cycles
}

impl Mine {
    fn new() -> Self {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThreadId, GetCurrentThreadStackLimits, OpenThread, THREAD_GET_CONTEXT,
            THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
        };
        let (mut low, mut high) = (0usize, 0usize);
        // SAFETY: plain queries of this thread.
        let (id, handle) = unsafe {
            GetCurrentThreadStackLimits(&mut low, &mut high);
            let id = GetCurrentThreadId();
            (id, OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, 0, id))
        };
        let thread = Arc::new(Thread {
            id,
            handle,
            stack: (low as u64, high as u64),
            open: AtomicU64::new(0),
            log: Mutex::new(Log::default()),
        });
        threads().push(thread.clone());
        Mine {
            thread,
            frame: Cell::new(FRAME.load(Relaxed)),
            depth: Cell::new(0),
            cycles: Cell::new(thread_cycles()),
            note: Cell::new((0, 0)),
            ticks: [const { Cell::new(0) }; SITES],
            count: [const { Cell::new(0) }; SITES],
            most: [const { Cell::new(0) }; SITES],
        }
    }

    /// Hands the sums of the frame this thread was in over, now that
    /// `frame` is drawn.
    fn hand_over(&self, frame: u64) {
        let cycles = thread_cycles();
        let sums = Sums {
            frame: self.frame.replace(frame),
            cycles: cycles.saturating_sub(self.cycles.replace(cycles)),
            ticks: self.ticks.each_ref().map(Cell::take),
            count: self.count.each_ref().map(Cell::take),
            most: self.most.each_ref().map(Cell::take),
        };
        let mut log = self.thread.log();
        if crate::gpuprof::runs() {
            log.handed.push(sums);
        }
        if log.frames.len() == FRAMES {
            log.frames.pop_front();
        }
        log.frames.push_back(sums);
    }

    /// While the profiler runs: a piece of work for its file.
    #[inline(never)]
    fn noted(&self, site: usize, start: u64, ticks: u64) {
        // SAFETY: a plain query.
        let core = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() };
        let (what, value) = self.note.take();
        self.thread.log().spans.push(Noted { start, ticks, site: site as u8, core: core as u8, what, value });
    }
}

impl Drop for Mine {
    fn drop(&mut self) {
        threads().retain(|t| !Arc::ptr_eq(t, &self.thread));
    }
}

/// A timer of `site` begins at `start` on this thread.
#[inline]
pub(crate) fn open(site: usize, start: u64) {
    let _ = MINE.try_with(|m| {
        let depth = m.depth.get();
        // The title's frame clock is its own sleep, not the layer's work;
        // nor is a wait timed for the profiler.
        if depth == 0 && !idle(site) {
            m.thread.open.store(start, Relaxed);
        }
        m.depth.set(depth + 1);
    });
}

/// A timer of `site` that began at `start` ends at `now` on this thread.
#[inline]
pub(crate) fn close(site: usize, start: u64, now: u64) {
    let _ = MINE.try_with(|m| {
        let depth = m.depth.get().saturating_sub(1);
        m.depth.set(depth);
        if depth == 0 {
            m.thread.open.store(0, Relaxed);
        }
        let frame = FRAME.load(Relaxed);
        if frame != m.frame.get() {
            m.hand_over(frame);
        }
        let ticks = now.saturating_sub(start);
        m.ticks[site].set(m.ticks[site].get() + ticks);
        m.count[site].set(m.count[site].get() + 1);
        if ticks > m.most[site].get() {
            m.most[site].set(ticks);
        }
        if ticks >= EVENT_TICKS {
            let mut log = m.thread.log();
            if log.events.len() == EVENTS {
                log.events.pop_front();
            }
            log.events.push_back(Event { start, ticks, site });
        }
        if (ticks >= SPAN_TICKS || ALWAYS >> site & 1 != 0) && crate::gpuprof::runs() {
            m.noted(site, start, ticks);
        }
    });
}

/// The piece of work that ends next on this thread is about `what`, with
/// `value` (`crate::cpuprof`'s kinds): for the profiler's file, where a wait
/// says what it waited for. While the profiler does not run, one load.
pub(crate) fn note(what: u64, value: u64) {
    if crate::gpuprof::runs() {
        let _ = MINE.try_with(|m| m.note.set((what, value)));
    }
}

/// Every thread that has timed work, with what it keeps: for the profiler's
/// file (`crate::cpuprof`), which takes what was handed over for it.
pub(crate) fn each_thread(mut f: impl FnMut(u32, &mut Log)) {
    let known = threads().clone();
    for thread in &known {
        f(thread.id, &mut thread.log());
    }
}

/// Times a piece of `site`'s work, for the profiler alone, until dropped.
pub(crate) struct Span {
    site: usize,
    start: u64,
}

pub(crate) fn span(site: Site) -> Span {
    let start = crate::perf::ticks();
    open(site as usize, start);
    Span { site: site as usize, start }
}

impl Drop for Span {
    fn drop(&mut self) {
        close(self.site, self.start, crate::perf::ticks());
    }
}

/// The frame being drawn.
#[inline]
pub(crate) fn frame_now() -> u64 {
    FRAME.load(Relaxed)
}

/// Ends a frame; returns its number.
pub(crate) fn frame_end() -> u64 {
    FRAME.fetch_add(1, Relaxed)
}

/// A stack taken by the sampler.
struct Sample {
    tsc: u64,
    thread: u32,
    len: usize,
    frames: [u64; DEPTH],
}

static TAKEN: Mutex<VecDeque<Sample>> = Mutex::new(VecDeque::new());

fn taken() -> MutexGuard<'static, VecDeque<Sample>> {
    TAKEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the sampler; with the frame log.
pub(crate) fn start() {
    let _ = std::thread::Builder::new().name("larp-prof-sampler".into()).spawn(sample);
}

/// A thread's context, aligned as the system asks.
#[repr(align(16))]
struct Context(CONTEXT);

fn sample() {
    let mut copy = vec![0u8; COPY + SLACK];
    // SAFETY: plain data the system fills in.
    let mut context = Context(unsafe { std::mem::zeroed() });
    let mut known: Vec<Arc<Thread>> = Vec::new();
    let mut next = 0usize;
    let mut turn = 0u32;
    loop {
        std::thread::sleep(TICK);
        // Looked for again every quarter second; allocation stays out of
        // the suspension below.
        if turn % 128 == 0 {
            known = threads().clone();
        }
        turn = turn.wrapping_add(1);
        let now = crate::perf::ticks();
        let n = known.len();
        let Some(k) = (0..n).find(|k| {
            let open = known[(next + k) % n].open.load(Relaxed);
            open != 0 && now.saturating_sub(open) >= SAMPLE_AFTER
        }) else {
            continue;
        };
        let thread = &known[(next + k) % n];
        next = (next + k + 1) % n;
        if let Some(sample) = take(thread, &mut context, &mut copy) {
            let mut taken = taken();
            if taken.len() == SAMPLES {
                taken.pop_front();
            }
            taken.push_back(sample);
        }
    }
}

/// `thread`'s stack, taken as the module comment says.
fn take(thread: &Thread, context: &mut Context, copy: &mut [u8]) -> Option<Sample> {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT_FULL_AMD64, GetThreadContext};
    use windows_sys::Win32::System::Threading::{ResumeThread, SuspendThread};
    let (low, base) = thread.stack;
    let tsc;
    let mut len = 0usize;
    // SAFETY: a thread of this process opened with the suspend and context
    // rights (one that has ended fails each call harmlessly), resumed once
    // for the one suspension. Between the two only system calls and a copy
    // of its stack: from its stack pointer up to the stack's base all is
    // committed, and the thread, standing, writes none of it.
    unsafe {
        if SuspendThread(thread.handle) == u32::MAX {
            return None;
        }
        context.0.ContextFlags = CONTEXT_FULL_AMD64;
        let got = GetThreadContext(thread.handle, &mut context.0) != 0;
        tsc = crate::perf::ticks();
        let rsp = context.0.Rsp;
        if got && rsp >= low && rsp < base {
            len = ((base - rsp) as usize).min(COPY);
            std::ptr::copy_nonoverlapping(rsp as *const u8, copy.as_mut_ptr(), len);
        }
        ResumeThread(thread.handle);
        if !got {
            return None;
        }
    }
    let mut sample = Sample { tsc, thread: thread.id, len: 0, frames: [0; DEPTH] };
    unwind(&mut context.0, &mut copy[..len + SLACK], len, &mut sample);
    Some(sample)
}

/// Unwinds the copy of a stack (`copy[..len]`, then zeroes) from `context`:
/// whatever pointed into the copied part of the stack is moved to point
/// into the copy, so the unwinding reads nothing else of the stack, and it
/// stops where a step would leave the copy.
fn unwind(context: &mut CONTEXT, copy: &mut [u8], len: usize, sample: &mut Sample) {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    sample.frames[0] = context.Rip;
    sample.len = 1;
    copy[len..].fill(0);
    let (from, to) = (context.Rsp, context.Rsp + len as u64);
    let lo = copy.as_ptr() as u64;
    let hi = lo + len as u64;
    let moved = |v: u64| if v >= from && v < to { v - from + lo } else { v };
    for word in copy[..len & !7].chunks_exact_mut(8) {
        let v = u64::from_le_bytes(word.try_into().expect("8 bytes"));
        word.copy_from_slice(&moved(v).to_le_bytes());
    }
    let registers = [
        &mut context.Rax, &mut context.Rcx, &mut context.Rdx, &mut context.Rbx, &mut context.Rsp, &mut context.Rbp,
        &mut context.Rsi, &mut context.Rdi, &mut context.R8, &mut context.R9, &mut context.R10, &mut context.R11,
        &mut context.R12, &mut context.R13, &mut context.R14, &mut context.R15,
    ];
    for r in registers {
        *r = moved(*r);
    }
    let inside = |v: u64| v >= lo && v < hi;
    while sample.len < DEPTH && inside(context.Rsp) {
        let mut image = 0u64;
        // SAFETY: a lookup in the process's function tables; the context
        // and every address the step reads are in the copy (checked below
        // for a function that keeps a frame pointer).
        unsafe {
            let entry = RtlLookupFunctionEntry(context.Rip, &mut image, std::ptr::null_mut());
            if entry.is_null() {
                // Only the first frame may be a leaf function, with its
                // return address on top of the stack.
                if sample.len > 1 || context.Rsp + 8 > hi {
                    break;
                }
                context.Rip = (context.Rsp as *const u64).read_unaligned();
                context.Rsp += 8;
            } else {
                let info = (image + u64::from((*entry).Anonymous.UnwindData)) as *const u8;
                let frame_register = *info.add(3) & 15;
                if frame_register != 0 {
                    let value = match frame_register {
                        3 => context.Rbx,
                        5 => context.Rbp,
                        6 => context.Rsi,
                        7 => context.Rdi,
                        12 => context.R12,
                        13 => context.R13,
                        14 => context.R14,
                        15 => context.R15,
                        _ => 0,
                    };
                    if !inside(value) {
                        break;
                    }
                }
                let mut handler = std::ptr::null_mut();
                let mut frame = 0u64;
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut handler,
                    &mut frame,
                    std::ptr::null_mut(),
                );
            }
        }
        if context.Rip == 0 {
            break;
        }
        sample.frames[sample.len] = context.Rip;
        sample.len += 1;
    }
}

/// Names of code addresses, by the debug information where there is one.
struct Names {
    ready: bool,
    known: HashMap<u64, String>,
}

impl Names {
    fn name(&mut self, address: u64) -> String {
        if let Some(name) = self.known.get(&address) {
            return name.clone();
        }
        if !self.ready {
            self.ready = true;
            init_symbols();
        }
        let name = symbol(address).unwrap_or_else(|| module_offset(address));
        self.known.insert(address, name.clone());
        name
    }

    /// A stack as one line, innermost first.
    fn stack(&mut self, frames: &[u64]) -> String {
        frames.iter().map(|&a| self.name(a)).collect::<Vec<_>>().join(" < ")
    }
}

fn init_symbols() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        SYMOPT_DEFERRED_LOADS, SYMOPT_UNDNAME, SymInitializeW, SymSetOptions,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // The folder of larp.exe, where install.ps1 puts larp.pdb.
    let dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_default();
    let wide: Vec<u16> = dir.as_os_str().encode_wide_z();
    // SAFETY: the process's own symbol handler, used by this thread only;
    // a zero-terminated path.
    unsafe {
        SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_UNDNAME);
        SymInitializeW(GetCurrentProcess(), wide.as_ptr(), 1);
    }
}

trait Wide {
    fn encode_wide_z(&self) -> Vec<u16>;
}

impl Wide for std::ffi::OsStr {
    fn encode_wide_z(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain([0]).collect()
    }
}

fn symbol(address: u64) -> Option<String> {
    use windows_sys::Win32::System::Diagnostics::Debug::{SYMBOL_INFOW, SymFromAddrW};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const MAX: usize = 400;
    #[repr(C)]
    struct Info {
        info: SYMBOL_INFOW,
        rest: [u16; MAX],
    }
    // SAFETY: plain data, sized and filled by the call.
    unsafe {
        let mut info: Info = std::mem::zeroed();
        info.info.SizeOfStruct = size_of::<SYMBOL_INFOW>() as u32;
        info.info.MaxNameLen = MAX as u32;
        let mut displacement = 0u64;
        if SymFromAddrW(GetCurrentProcess(), address, &mut displacement, &mut info.info) == 0 {
            return None;
        }
        let len = (info.info.NameLen as usize).min(MAX);
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(info.info.Name.as_ptr(), len));
        // Generic arguments make Rust's names long; the path says enough.
        let name = match name.find('<') {
            Some(at) if at > 0 => format!("{}<..>", &name[..at]),
            _ => name,
        };
        Some(name)
    }
}

/// `module+0xoffset`, for code without debug information.
pub(crate) fn module_offset(address: u64) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let mut path = [0u16; 260];
    // SAFETY: plain queries; the address is only compared.
    let n = unsafe {
        if GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        ) == 0
        {
            return format!("{address:#x}");
        }
        GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize
    };
    let path = String::from_utf16_lossy(&path[..n]);
    let name = path.rsplit(['\\', '/']).next().unwrap_or("?");
    format!("{name}+{:#x}", address - module as u64)
}

/// The description of the thread behind `handle` (opened with the query
/// right); empty for one that has none.
pub(crate) fn description(handle: HANDLE) -> String {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::GetThreadDescription;
    let mut text = std::ptr::null_mut();
    // SAFETY: the text the call allocates is read up to its zero and freed.
    unsafe {
        if GetThreadDescription(handle, &mut text) < 0 || text.is_null() {
            String::new()
        } else {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
            name
        }
    }
}

/// A thread's description, else its number.
fn thread_name(thread: &Thread) -> String {
    let name = description(thread.handle);
    if name.is_empty() { format!("thread {}", thread.id) } else { format!("{name} ({})", thread.id) }
}

/// A late frame waiting for its block.
struct Late {
    index: u64,
    at: f64,
    frame: f64,
    median: f64,
    busy: f64,
    per_ms: f64,
}

/// Where samples were: all of them, and those of late frames ([`place`]).
type Places = HashMap<[u64; 5], u32>;

/// Where a sample was: its innermost frame and the four innermost in
/// larp.exe itself (`exe`), where the layer's code is (zero-padded).
fn place(s: &Sample, exe: &std::ops::Range<u64>) -> [u64; 5] {
    let frames = &s.frames[..s.len];
    let mut place = [0u64; 5];
    if let Some(&first) = frames.first() {
        place[0] = first;
    }
    for (slot, &a) in place[1..].iter_mut().zip(frames[1..].iter().filter(|a| exe.contains(a))) {
        *slot = a;
    }
    place
}

/// Where larp.exe is loaded.
fn exe_range() -> std::ops::Range<u64> {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data filled in for the process's own executable.
    unsafe {
        let module = GetModuleHandleW(std::ptr::null());
        let mut info: MODULEINFO = std::mem::zeroed();
        if K32GetModuleInformation(GetCurrentProcess(), module, &mut info, size_of::<MODULEINFO>() as u32) == 0 {
            return 0..0;
        }
        let base = info.lpBaseOfDll as u64;
        base..base + u64::from(info.SizeOfImage)
    }
}

/// The writer of the late frames' blocks; on the frame log's thread.
pub(crate) struct Spikes {
    path: PathBuf,
    out: Option<std::io::BufWriter<std::fs::File>>,
    /// Frame numbers and the time-stamp counter at their ends.
    ends: VecDeque<(u64, u64)>,
    times: VecDeque<f64>,
    late: VecDeque<Late>,
    names: Names,
    thread_names: HashMap<u32, String>,
    exe: std::ops::Range<u64>,
    all: Places,
    in_late: Places,
    lates: u32,
    summed_at: f64,
}

impl Spikes {
    pub(crate) fn new(path: PathBuf) -> Self {
        Spikes {
            path,
            out: None,
            ends: VecDeque::new(),
            times: VecDeque::new(),
            late: VecDeque::new(),
            names: Names { ready: false, known: HashMap::new() },
            thread_names: HashMap::new(),
            exe: exe_range(),
            all: HashMap::new(),
            in_late: HashMap::new(),
            lates: 0,
            summed_at: 0.0,
        }
    }

    /// A frame of the log: frame `index`, ended at `end_tsc`, `frame` and
    /// `busy` ms long, ended `at` seconds into the session, with the
    /// counter's ticks per ms over it. Whether it is late.
    pub(crate) fn row(&mut self, index: u64, end_tsc: u64, frame: f64, busy: f64, at: f64, per_ms: f64) -> bool {
        let mut is_late = false;
        if self.ends.len() == 64 {
            self.ends.pop_front();
        }
        self.ends.push_back((index, end_tsc));
        if self.times.len() == 30 {
            let mut sorted: Vec<f64> = self.times.iter().copied().collect();
            sorted.sort_by(f64::total_cmp);
            let median = sorted[15];
            if frame > median * 1.4 && frame - median > 4.0 {
                is_late = true;
                self.late.push_back(Late { index, at, frame, median, busy, per_ms });
            }
            self.times.pop_front();
        }
        self.times.push_back(frame);
        while self.late.front().is_some_and(|l| l.index + DELAY <= index) {
            let late = self.late.pop_front().expect("looked at");
            self.write_late(&late);
        }
        // Samples of frames whose blocks are written are counted and let go.
        if let Some(&(_, done)) = self.ends.iter().rev().nth(DELAY as usize) {
            let mut taken = taken();
            while taken.front().is_some_and(|s| s.tsc <= done) {
                let s = taken.pop_front().expect("looked at");
                *self.all.entry(place(&s, &self.exe)).or_default() += 1;
            }
        }
        if at - self.summed_at >= 60.0 && self.lates > 0 {
            self.summed_at = at;
            self.write_summary(at);
        }
        is_late
    }

    fn file(&mut self) -> Option<&mut std::io::BufWriter<std::fs::File>> {
        if self.out.is_none() {
            match std::fs::File::create(&self.path) {
                Ok(f) => self.out = Some(std::io::BufWriter::new(f)),
                Err(e) => {
                    tracing::warn!(file = %self.path.display(), error = %e, "spike profiler: not written");
                    self.path = PathBuf::new();
                }
            }
        }
        self.out.as_mut()
    }

    pub(crate) fn flush(&mut self) {
        if let Some(out) = self.out.as_mut() {
            let _ = out.flush();
        }
    }

    fn write_late(&mut self, late: &Late) {
        let end = |i: u64| self.ends.iter().find(|e| e.0 == i).map(|e| e.1);
        let (Some(from), Some(to)) = (end(late.index.wrapping_sub(1)), end(late.index)) else { return };
        self.lates += 1;
        let ms = |ticks: u64| ticks as f64 / late.per_ms;
        let mut text = format!(
            "\n== frame {} at {:.2} s: {:.1} ms (median {:.1}), busy {:.1} ms\n",
            late.index, late.at, late.frame, late.median, late.busy
        );
        let known = threads().clone();
        let mut events = Vec::new();
        for thread in &known {
            // Copy this thread's matching events and frame sums and drop its lock
            // immediately before formatting or querying thread descriptions.
            let (now, before) = {
                let log = thread.log();
                for e in log.events.iter().filter(|e| e.start < to && e.start + e.ticks > from) {
                    events.push((thread.id, *e));
                }
                let Some(now) = log.frames.iter().find(|s| s.frame == late.index).copied() else { continue };
                let mut before = [None::<Sums>; 8];
                let mut n_before = 0usize;
                for s in log.frames.iter().filter(|s| s.frame < late.index && s.frame + 8 >= late.index) {
                    if n_before < before.len() {
                        before[n_before] = Some(*s);
                        n_before += 1;
                    }
                }
                (now, (before, n_before))
            };
            let (before, n_before) = before;
            let before = &before[..n_before];
            let mean = |f: &dyn Fn(&Sums) -> f64| {
                if before.is_empty() {
                    0.0
                } else {
                    before.iter().flatten().map(f).sum::<f64>() / before.len() as f64
                }
            };
            let mut rows: Vec<(f64, String)> = (0..SITES)
                .filter_map(|i| {
                    let (t, b) = (ms(now.ticks[i]), mean(&|s| ms(s.ticks[i])));
                    (t >= 0.1 || b >= 0.1).then(|| {
                        let line = format!(
                            "    {:<11} {:7.2} ms (before {:6.2})  {:6} (before {:7.1})  longest {:.2} ms\n",
                            NAMES[i],
                            t,
                            b,
                            now.count[i],
                            mean(&|s| f64::from(s.count[i])),
                            ms(now.most[i])
                        );
                        (t - b, line)
                    })
                })
                .collect();
            if rows.is_empty() {
                continue;
            }
            rows.sort_by(|a, b| b.0.total_cmp(&a.0));
            let name = self.thread_names.entry(thread.id).or_insert_with(|| thread_name(thread));
            text += &format!(
                "  {name}: processor {:.2} ms (before {:.2})\n",
                ms(now.cycles),
                mean(&|s| ms(s.cycles))
            );
            for (_, line) in rows {
                text += &line;
            }
        }
        if !events.is_empty() {
            let all = events.len();
            events.sort_by_key(|e| std::cmp::Reverse(e.1.ticks));
            events.truncate(LONGEST);
            events.sort_by_key(|e| e.1.start);
            text += &format!("  long pieces of work ({all}; the {} longest):\n", events.len());
            for (id, e) in events {
                text += &format!(
                    "    thread {id} {} at {:+.2} ms for {:.2} ms\n",
                    NAMES[e.site],
                    (e.start as f64 - from as f64) / late.per_ms,
                    ms(e.ticks)
                );
            }
        }
        let mut stacks: HashMap<(u32, [u64; DEPTH], usize), u32> = HashMap::new();
        {
            let taken = taken();
            for s in taken.iter().filter(|s| s.tsc > from && s.tsc <= to) {
                *stacks.entry((s.thread, s.frames, s.len)).or_default() += 1;
                *self.in_late.entry(place(s, &self.exe)).or_default() += 1;
            }
        }
        if !stacks.is_empty() {
            let mut stacks: Vec<_> = stacks.into_iter().collect();
            stacks.sort_by(|a, b| b.1.cmp(&a.1));
            text += "  stacks sampled (innermost first):\n";
            for ((id, frames, len), n) in stacks {
                text += &format!("    x{n} thread {id}: {}\n", self.names.stack(&frames[..len]));
            }
        }
        if let Some(out) = self.file() {
            let _ = out.write_all(text.as_bytes());
        }
    }

    fn write_summary(&mut self, at: f64) {
        let total = |p: &Places| p.values().map(|&n| u64::from(n)).sum::<u64>().max(1) as f64;
        let (all, late) = (total(&self.all), total(&self.in_late));
        let mut places: Vec<(&[u64; 5], u32)> = self.in_late.iter().map(|(k, &n)| (k, n)).collect();
        places.sort_by(|a, b| b.1.cmp(&a.1));
        let places: Vec<([u64; 5], u32, u32)> =
            places.into_iter().take(15).map(|(k, n)| (*k, n, self.all.get(k).copied().unwrap_or(0))).collect();
        let mut text = format!(
            "\n## {:.1} min, {} late frames: where the samples in them were ({} samples; the innermost frame, then the innermost four of larp.exe), against all samples ({})\n",
            at / 60.0,
            self.lates,
            late,
            all
        );
        for (k, n, a) in places {
            let len = k.iter().position(|&addr| addr == 0).unwrap_or(k.len());
            text += &format!(
                "  {:5.1}% late, {:5.1}% all: {}\n",
                f64::from(n) * 100.0 / late,
                f64::from(a) * 100.0 / all,
                self.names.stack(&k[..len])
            );
        }
        if let Some(out) = self.file() {
            let _ = out.write_all(text.as_bytes());
            let _ = out.flush();
        }
    }
}
