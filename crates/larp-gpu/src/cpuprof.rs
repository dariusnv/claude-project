//! The processor's side of the profiler: what every thread of the process
//! did in each frame, written beside the frame log (`crate::perf`) as
//! `perf-<date>-<time>.cpu.bin` while the owner's `gpu_profiler` setting is
//! on (`crate::gpuprof`, whose file has the card's side). The owner asked
//! for it, so it is, with the frame log and the spike profiler, an exception
//! to the rule against statistics in AGENTS.md. `tools/gpuprof.py` reads the
//! file and joins it to the others by frame and by the time-stamp counter.
//!
//! While the setting is off nothing here runs but one load where a call to
//! a queue is made, where the heap gives or takes back a block, at the
//! waits timed for the file and at a frame's end.
//!
//! What the file has:
//!
//! - At every frame's end, of every thread of the process (the title's, the
//!   layer's, the driver's): the cycles it ran, its context switches and
//!   what it was doing then (running, ready for a processor, waiting and
//!   for what kind of thing). A thread of its own reads them ([`sample`]),
//!   woken by the frame's end and above the title's threads: the frame
//!   log's thread, below them all, comes to a frame's row up to a second
//!   and a half late in a busy scene. Windows counts a thread's cycles when
//!   it leaves its processor, so one that runs through a frame's end has
//!   its run so far in the next reading; its state and switches tell the
//!   reader which those are. The threads are looked for twice a second,
//!   with their names and where they start; once a second their kernel and
//!   user times and priorities.
//! - Per frame and thread that times work, the sums `crate::prof` keeps: per
//!   kind of work its time, count and longest piece.
//! - The pieces of work `crate::prof` notes while the profiler runs: every
//!   submission, present, wait and sleep on the frame clock, and any other
//!   piece of 25 microseconds or more, with the processor the thread was on
//!   and, of a wait, what it waited for ([`FLIGHTS`], [`CARD`],
//!   [`TITLE_FENCE`]).
//! - Every call to a queue (`crate::calls`) and every present of the swap
//!   chain: when it was made, how long it took, its queue, and of a signal
//!   or a wait the fence and the value. With the card's file that tells a
//!   queue waiting for another queue's fence from a queue with nothing sent
//!   to it.
//! - At every frame's end, the process's working set, private bytes and
//!   page faults and, per thread, the blocks the heap gave and took back
//!   ([`allocated`], [`freed`]); per frame the card's memory.
//!
//! The file: `LARPCPU2`, then records, each a byte of kind and four of
//! length, little endian:
//!
//! - 1, a kind of work: its number, its name.
//! - 2, a thread: its number, where it starts, then its name, a tab and
//!   where it starts as module and offset. Again when its name is set.
//! - 3, a frame: its number, the seconds into the session at its end, the
//!   time-stamp counter there, its time, and the card's memory (budget and
//!   use, then the shared memory's).
//! - 4, a thread's sums of a frame: the frame, the thread, its cycles as it
//!   read them itself, then per kind of work that ran: its number, count,
//!   ticks and longest.
//! - 5, pieces of work, each: the thread, the kind, the processor, the
//!   time-stamp counter at its start, its ticks, and what it was about (two
//!   words).
//! - 6, calls, each: its kind ([`LISTS`], [`SIGNAL`], [`WAIT`],
//!   [`PRESENT`]), its queue plus one (0: not known), the count of lists,
//!   the thread, the time-stamp counter at its start, its ticks, the fence
//!   and the value.
//! - 7, the threads' times at so many seconds into the session, each: its
//!   number, its priority, its kernel and user time (100 ns) and its cycles
//!   so far.
//! - 8, a reading of the threads: the frame whose end woke it, the
//!   time-stamp counter at its start and at its end, the process's page
//!   faults so far, its working set and private bytes, the count of the
//!   threads' lines and of the heap's, then the lines. A thread's, written
//!   when anything of it changed since the reading before: its number,
//!   flags (1: first read, the cycles and switches are all it ever had; 4:
//!   it left, and a thread's record that came since is the next one's with
//!   its number), the cycles it ran and its context switches since, its
//!   state (Windows' `KTHREAD_STATE`: 1 ready, 2 running, 5 waiting) and
//!   what it waits for (`KWAIT_REASON`). The heap's: a thread's number
//!   (0: threads past the places kept), the blocks given to it and taken
//!   back from it since the reading before, and the bytes given.

use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicPtr, AtomicU32, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::sync::{Mutex, mpsc};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Fence};
use windows::core::Interface;
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

/// A call's kind: `ExecuteCommandLists`, `Signal`, `Wait`, and the swap
/// chain's `Present`.
pub(crate) const LISTS: u8 = 1;
pub(crate) const SIGNAL: u8 = 2;
pub(crate) const WAIT: u8 = 3;
pub(crate) const PRESENT: u8 = 4;

/// What a wait waited for (`crate::prof::note`), in the low byte of its
/// first word: submissions sent ahead to land;
pub(crate) const FLIGHTS: u64 = 1;
/// one of the host's fences to reach the value in the second word: the
/// queue in the next byte (0xff: a fence of the waiter's own, signalled on
/// the graphics queue);
pub(crate) const CARD: u64 = 2;
/// one of the title's fences, its address above the low byte, to reach the
/// value in the second word.
pub(crate) const TITLE_FENCE: u64 = 3;

const SITE: u8 = 1;
const THREAD: u8 = 2;
const FRAME: u8 = 3;
const SUMS: u8 = 4;
const SPANS: u8 = 5;
const CALLS: u8 = 6;
const TIMES: u8 = 7;
const SAMPLE: u8 = 8;

/// Seconds between two looks for the process's threads.
const SCAN: f64 = 0.5;

#[derive(Clone, Copy)]
struct Called {
    kind: u8,
    queue: u8,
    lists: u16,
    thread: u32,
    start: u64,
    ticks: u64,
    fence: u64,
    value: u64,
}

/// The calls made since the file's writer last took them.
static MADE: Mutex<Vec<Called>> = Mutex::new(Vec::new());

/// The time-stamp counter where a call to a queue begins; 0 while the
/// profiler does not run, for [`called`] to do nothing then.
#[inline]
pub(crate) fn now() -> u64 {
    if crate::gpuprof::runs() { crate::perf::ticks() } else { 0 }
}

fn made(kind: u8, queue: u8, lists: usize, fence: u64, value: u64, start: u64) {
    let ticks = crate::perf::ticks().saturating_sub(start);
    // SAFETY: a plain query.
    let thread = unsafe { GetCurrentThreadId() };
    let call = Called { kind, queue, lists: lists.min(0xffff) as u16, thread, start, ticks, fence, value };
    MADE.lock().unwrap_or_else(|e| e.into_inner()).push(call);
}

/// A call of `kind` to queue `on` that began at `start` ([`now`]) is made:
/// its lists' count, or its fence and value.
#[inline]
pub(crate) fn called(kind: u8, on: &ID3D12CommandQueue, lists: usize, fence: Option<&ID3D12Fence>, value: u64, start: u64) {
    if start != 0 {
        made(kind, crate::gpuprof::queue_of(on), lists, fence.map_or(0, |fence| fence.as_raw() as u64), value, start);
    }
}

/// The swap chain's present that began at `start` ([`now`]) is made.
#[inline]
pub(crate) fn presented(start: u64) {
    if start != 0 {
        made(PRESENT, 1, 0, 0, 0, start);
    }
}

/// A thread's blocks of the heap: those given to it, those taken back from
/// it and the bytes given, since the process began. Written by its thread
/// alone, a line of the cache each.
#[repr(align(64))]
struct Heap {
    thread: AtomicU32,
    given: AtomicU64,
    taken: AtomicU64,
    bytes: AtomicU64,
}

/// The threads counted apart at a time, at most; the rest share the last
/// place (as thread 0).
const PLACES: usize = 512;

static HEAPS: [Heap; PLACES] =
    [const { Heap { thread: AtomicU32::new(0), given: AtomicU64::new(0), taken: AtomicU64::new(0), bytes: AtomicU64::new(0) } }; PLACES];

thread_local! {
    /// This thread's place in [`HEAPS`].
    static PLACE: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn heap() -> &'static Heap {
    let at = PLACE.try_with(Cell::get).unwrap_or(PLACES - 1);
    if at == usize::MAX { place() } else { &HEAPS[at] }
}

/// This thread's place, taken: one that is free, or the one a thread of its
/// number left.
#[cold]
fn place() -> &'static Heap {
    // SAFETY: a plain query.
    let id = unsafe { GetCurrentThreadId() };
    let mut at = (id as usize).wrapping_mul(0x9e37_79b1) >> 8;
    let mut found = PLACES - 1;
    for _ in 0..PLACES - 1 {
        at %= PLACES - 1;
        let held = HEAPS[at].thread.load(Relaxed);
        if held == id || (held == 0 && HEAPS[at].thread.compare_exchange(0, id, Relaxed, Relaxed).is_ok()) {
            found = at;
            break;
        }
        at += 1;
    }
    let _ = PLACE.try_with(|place| place.set(found));
    &HEAPS[found]
}

/// The process's allocator gives a block of `bytes`: counted for this
/// thread while the profiler runs, one load while it does not.
#[inline]
pub fn allocated(bytes: usize) {
    if crate::gpuprof::runs() {
        let heap = heap();
        heap.given.store(heap.given.load(Relaxed) + 1, Relaxed);
        heap.bytes.store(heap.bytes.load(Relaxed) + bytes as u64, Relaxed);
    }
}

/// The process's allocator takes a block back; as [`allocated`].
#[inline]
pub fn freed() {
    if crate::gpuprof::runs() {
        let heap = heap();
        heap.taken.store(heap.taken.load(Relaxed) + 1, Relaxed);
    }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    pub(crate) fn NtQueryInformationThread(thread: HANDLE, class: u32, information: *mut std::ffi::c_void, length: u32, returned: *mut u32) -> i32;
}

/// `ThreadQuerySetWin32StartAddress`.
pub(crate) const START_ADDRESS: u32 = 9;
/// `ThreadSystemThreadInformation`: a [`SystemThread`].
const SYSTEM_THREAD: u32 = 40;

/// What the system keeps of a thread (`SYSTEM_THREAD_INFORMATION`): after
/// its times, where it starts, its numbers and its priorities, its context
/// switches, its state and what it waits for.
#[repr(C)]
struct SystemThread {
    _before: [u64; 8],
    switches: u32,
    state: u32,
    wait_reason: u32,
}

/// The threads the sampler reads, each its number above the 32 bits of its
/// handle that count; 0: none. The frame log's thread puts them there
/// ([`Threads::scan`]).
static WATCHED: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];

/// The sampler's readings begun so far: a handle taken out of [`WATCHED`]
/// is closed once two more have begun, since the one that finds it gone
/// reads it a last time.
static READINGS: AtomicU64 = AtomicU64::new(0);

/// The frame that ended last, and the event its end wakes the sampler with
/// (null until the sampler runs).
static ENDED: AtomicU64 = AtomicU64::new(0);
static WAKE: AtomicPtr<std::ffi::c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Frame `index` ended: the sampler reads the threads. One load while the
/// profiler does not run.
#[inline]
pub(crate) fn frame_ended(index: u64) {
    if crate::gpuprof::runs() {
        let wake = WAKE.load(Relaxed);
        if !wake.is_null() {
            ENDED.store(index, Relaxed);
            // SAFETY: the sampler's event, which is never closed.
            unsafe { windows_sys::Win32::System::Threading::SetEvent(wake) };
        }
    }
}

fn cycles_of(handle: HANDLE) -> u64 {
    let mut cycles = 0;
    // SAFETY: a thread's handle with the query right and a count to fill.
    unsafe { windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(handle, &mut cycles) };
    cycles
}

/// A thread as the sampler saw it.
#[derive(Clone, Copy, Default)]
struct Seen {
    /// Its word of [`WATCHED`].
    watched: u64,
    cycles: u64,
    switches: u32,
    state: u8,
    wait: u8,
}

/// Its state before its cycles: a thread said to be running that left its
/// processor since has cycles that show it.
fn seen(watched: u64) -> Seen {
    let handle = watched as u32 as usize as HANDLE;
    // SAFETY: plain data the call fills in, of a thread's handle with the
    // query right.
    let of = unsafe {
        let mut of: SystemThread = std::mem::zeroed();
        NtQueryInformationThread(handle, SYSTEM_THREAD, (&raw mut of).cast(), size_of::<SystemThread>() as u32, std::ptr::null_mut());
        of
    };
    Seen { watched, cycles: cycles_of(handle), switches: of.switches, state: of.state as u8, wait: of.wait_reason as u8 }
}

/// A thread's line of a reading: what it ran since `last`.
fn line(record: &mut Vec<u8>, last: &Seen, now: &Seen, flags: u8) {
    record.extend(((now.watched >> 32) as u32).to_le_bytes());
    record.push(flags);
    record.extend(now.cycles.saturating_sub(last.cycles).to_le_bytes());
    record.extend(now.switches.wrapping_sub(last.switches).to_le_bytes());
    record.extend([now.state, now.wait]);
}

/// The bytes of a reading before its lines.
const HEAD: usize = 44;

/// The sampler: at every frame's end ([`frame_ended`]) a reading of the
/// threads in [`WATCHED`], of the heap's places and of the process's
/// memory, sent as a record of the file.
fn sample(wake: HANDLE, readings: mpsc::Sender<Vec<u8>>) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, INFINITE, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL, WaitForSingleObject,
    };
    // Above the title's threads: a reading is some hundred calls to the
    // system, and one that waits for a processor is of a later moment than
    // the frame's end.
    // SAFETY: the current thread's own handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    let mut threads = vec![Seen::default(); PLACES];
    let mut heaps = vec![[0u64; 3]; PLACES];
    let mut size = HEAD;
    loop {
        // SAFETY: our event, never closed.
        unsafe { WaitForSingleObject(wake, INFINITE) };
        READINGS.fetch_add(1, SeqCst);
        let frame = ENDED.load(Relaxed);
        let began = crate::perf::ticks();
        let mut record = Vec::with_capacity(size);
        record.resize(HEAD, 0);
        let (mut ran, mut gave) = (0u16, 0u16);
        for (place, last) in WATCHED.iter().zip(&mut threads) {
            let watched = place.load(SeqCst);
            let mut flags = 0;
            if watched != last.watched {
                if last.watched != 0 {
                    // The thread that left the place, a last time: its
                    // handle is open for this reading yet.
                    line(&mut record, last, &seen(last.watched), 4);
                    ran += 1;
                }
                *last = Seen { watched, ..Seen::default() };
                flags = 1;
            }
            if watched != 0 {
                let now = seen(watched);
                if flags != 0 || now.cycles != last.cycles || now.switches != last.switches || now.state != last.state {
                    line(&mut record, last, &now, flags);
                    ran += 1;
                }
                *last = now;
            }
        }
        for (heap, last) in HEAPS.iter().zip(&mut heaps) {
            let now = [heap.given.load(Relaxed), heap.taken.load(Relaxed), heap.bytes.load(Relaxed)];
            if now != *last {
                record.extend(heap.thread.load(Relaxed).to_le_bytes());
                for count in [0, 1] {
                    record.extend((now[count].wrapping_sub(last[count]).min(u64::from(u32::MAX)) as u32).to_le_bytes());
                }
                record.extend(now[2].wrapping_sub(last[2]).to_le_bytes());
                gave += 1;
                *last = now;
            }
        }
        // SAFETY: plain data the call fills in, of our own process.
        let memory = unsafe {
            let mut memory: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
            K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut memory).cast(), size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32);
            memory
        };
        let head: [&[u8]; 8] = [
            &(frame as u32).to_le_bytes(),
            &began.to_le_bytes(),
            &crate::perf::ticks().to_le_bytes(),
            &memory.PageFaultCount.to_le_bytes(),
            &(memory.WorkingSetSize as u64).to_le_bytes(),
            &(memory.PrivateUsage as u64).to_le_bytes(),
            &ran.to_le_bytes(),
            &gave.to_le_bytes(),
        ];
        let mut at = 0;
        for bytes in head {
            record[at..at + bytes.len()].copy_from_slice(bytes);
            at += bytes.len();
        }
        size = record.len();
        if readings.send(record).is_err() {
            return;
        }
    }
}

/// A thread of the process as the writer knows it.
struct Known {
    handle: HANDLE,
    /// Its place in [`WATCHED`]; none while those are all taken.
    place: Option<usize>,
    /// Its record was written (1), with its name (2).
    named: u8,
    /// In the last look at the process's threads.
    alive: bool,
}

impl Drop for Known {
    fn drop(&mut self) {
        // SAFETY: our handle, closed once.
        unsafe { CloseHandle(self.handle) };
    }
}

/// The writer of the file; on the frame log's thread.
pub(crate) struct Threads {
    path: PathBuf,
    /// The file, made at the first frame the profiler runs in.
    out: Option<std::io::BufWriter<std::fs::File>>,
    /// The sampler's readings, from when the file is made.
    readings: Option<mpsc::Receiver<Vec<u8>>>,
    known: HashMap<u32, Known>,
    /// The places of [`WATCHED`] not taken.
    free: Vec<usize>,
    /// The threads that left [`WATCHED`], each with the sampler's readings
    /// begun by then.
    left: Vec<(u64, Known)>,
    /// Per place of [`HEAPS`], the thread missing at the last look.
    missing: Vec<u32>,
    /// Seconds into the session at the last look for threads, and at the
    /// last record of their times.
    scanned: Option<f64>,
    timed: f64,
    record: Vec<u8>,
}

impl Threads {
    /// The file beside the frame log at `csv`.
    pub(crate) fn new(csv: &Path) -> Self {
        Threads {
            path: csv.with_extension("cpu.bin"),
            out: None,
            readings: None,
            known: HashMap::new(),
            free: (0..PLACES).rev().collect(),
            left: Vec::new(),
            missing: vec![0; PLACES],
            scanned: None,
            timed: 0.0,
            record: Vec::new(),
        }
    }

    pub(crate) fn flush(&mut self) {
        self.sampled();
        if let Some(out) = self.out.as_mut() {
            let _ = out.flush();
        }
    }

    fn put(&mut self, kind: u8) {
        if let Some(out) = self.out.as_mut() {
            let _ = out.write_all(&[kind]);
            let _ = out.write_all(&(self.record.len() as u32).to_le_bytes());
            let _ = out.write_all(&self.record);
        }
        self.record.clear();
    }

    /// A frame of the log: frame `index`, ended `at` seconds into the
    /// session with the time-stamp counter at `end`, `frame` ms long.
    pub(crate) fn row(&mut self, index: u64, end: u64, at: f64, frame: f64) {
        if !crate::gpuprof::runs() {
            return;
        }
        if self.out.is_none() {
            let Ok(file) = std::fs::File::create(&self.path) else { return };
            let mut out = std::io::BufWriter::new(file);
            let _ = out.write_all(b"LARPCPU2");
            self.out = Some(out);
            for (number, name) in crate::prof::NAMES.iter().enumerate() {
                self.record.push(number as u8);
                self.record.extend(name.as_bytes());
                self.put(SITE);
            }
            // The sampler, woken by an event that resets itself.
            // SAFETY: an event of our own, with no name.
            let wake = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
            let (send, readings) = mpsc::channel();
            let event = wake as usize;
            let _ = std::thread::Builder::new().name("larp-threads".into()).spawn(move || sample(event as HANDLE, send));
            self.readings = Some(readings);
            WAKE.store(wake, Relaxed);
        }
        if self.scanned.is_none_or(|then| at - then >= SCAN) {
            self.scanned = Some(at);
            self.scan(at);
        }
        let card = crate::host::host().and_then(|host| host.video_memory()).unwrap_or([0; 4]);
        self.record.extend((index as u32).to_le_bytes());
        self.record.extend(at.to_le_bytes());
        self.record.extend(end.to_le_bytes());
        self.record.extend((frame as f32).to_le_bytes());
        for bytes in card {
            self.record.extend(bytes.to_le_bytes());
        }
        self.put(FRAME);
        self.sampled();
        self.handed();
        self.calls();
    }

    /// The sampler's readings since the last frame, a record each.
    fn sampled(&mut self) {
        let (Some(out), Some(readings)) = (self.out.as_mut(), self.readings.as_ref()) else { return };
        for reading in readings.try_iter() {
            let _ = out.write_all(&[SAMPLE]);
            let _ = out.write_all(&(reading.len() as u32).to_le_bytes());
            let _ = out.write_all(&reading);
        }
    }

    /// Looks for the process's threads: the new ones are opened, named and
    /// given to the sampler, those that ended let go, with their places in
    /// [`HEAPS`].
    fn scan(&mut self, at: f64) {
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
        };
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetExitCodeThread, OpenThread, THREAD_QUERY_INFORMATION};
        /// `STILL_ACTIVE`.
        const RUNNING: u32 = 259;
        for known in self.known.values_mut() {
            known.alive = false;
        }
        let mut ended = Vec::new();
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
                    let runs = |known: &&mut Known| {
                        let mut code = 0;
                        GetExitCodeThread(known.handle, &mut code) != 0 && code == RUNNING
                    };
                    if let Some(known) = self.known.get_mut(&id).filter(runs) {
                        known.alive = true;
                    } else {
                        let handle = OpenThread(THREAD_QUERY_INFORMATION, 0, id);
                        if !handle.is_null() {
                            let place = self.free.pop();
                            if let Some(place) = place {
                                WATCHED[place].store(u64::from(id) << 32 | u64::from(handle as usize as u32), SeqCst);
                            }
                            let new = Known { handle, place, named: 0, alive: true };
                            ended.extend(self.known.insert(id, new));
                        }
                    }
                }
                more = Thread32Next(snapshot, &mut entry);
            }
            CloseHandle(snapshot);
        }
        // Those that ended leave [`WATCHED`]. The sampler reads each a last
        // time when it finds it gone, which is in the reading that runs now
        // or in the next: its handle is closed once two more have begun.
        ended.extend(self.known.extract_if(|_, known| !known.alive).map(|(_, known)| known));
        for known in ended {
            if let Some(place) = known.place {
                WATCHED[place].store(0, SeqCst);
                self.free.push(place);
            }
            self.left.push((READINGS.load(SeqCst), known));
        }
        let readings = READINGS.load(SeqCst);
        self.left.retain(|&(then, _)| readings < then + 2);
        // A place whose thread ended is another's to take, once the thread
        // was missing at two looks: one that began during the first look is
        // in the second.
        for (heap, missing) in HEAPS[..PLACES - 1].iter().zip(&mut self.missing) {
            let id = heap.thread.load(Relaxed);
            if id == 0 || self.known.contains_key(&id) {
                *missing = 0;
            } else if std::mem::replace(missing, id) == id {
                heap.thread.store(0, Relaxed);
                *missing = 0;
            }
        }
        // Names: a thread's record when it is first seen, and again once it
        // has a name (the title names its threads after it starts them).
        let unnamed: Vec<u32> = self.known.iter().filter(|(_, known)| known.named < 2).map(|(&id, _)| id).collect();
        for id in unnamed {
            let known = self.known.get_mut(&id).expect("just listed");
            let name = crate::prof::description(known.handle);
            let state = if name.is_empty() { 1 } else { 2 };
            if state == known.named {
                continue;
            }
            known.named = state;
            let mut start = 0usize;
            // SAFETY: a thread's handle with the query right; an address
            // to fill.
            unsafe { NtQueryInformationThread(known.handle, START_ADDRESS, (&raw mut start).cast(), size_of::<usize>() as u32, std::ptr::null_mut()) };
            self.record.extend(id.to_le_bytes());
            self.record.extend((start as u64).to_le_bytes());
            self.record.extend(name.as_bytes());
            self.record.push(b'\t');
            self.record.extend(crate::prof::module_offset(start as u64).as_bytes());
            self.put(THREAD);
        }
        if at - self.timed >= 1.0 {
            self.timed = at;
            self.times(at);
        }
    }

    /// The threads' kernel and user times, priorities and cycles so far.
    fn times(&mut self, at: f64) {
        use windows_sys::Win32::System::Threading::{GetThreadPriority, GetThreadTimes};
        self.record.extend(at.to_le_bytes());
        for (&id, known) in &self.known {
            let whole = |time: FILETIME| u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime);
            let none = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut created, mut ended, mut kernel, mut user) = (none, none, none, none);
            // SAFETY: a thread's handle with the query right; times to fill.
            let priority = unsafe {
                GetThreadTimes(known.handle, &mut created, &mut ended, &mut kernel, &mut user);
                GetThreadPriority(known.handle)
            };
            self.record.extend(id.to_le_bytes());
            self.record.extend(priority.to_le_bytes());
            self.record.extend(whole(kernel).to_le_bytes());
            self.record.extend(whole(user).to_le_bytes());
            self.record.extend(cycles_of(known.handle).to_le_bytes());
        }
        self.put(TIMES);
    }

    /// What the threads that time work handed over since the last frame.
    fn handed(&mut self) {
        let (mut sums, mut spans) = (Vec::new(), Vec::new());
        // (Under each thread's own lock no more than the exchange.)
        crate::prof::each_thread(|id, log| {
            if !log.handed.is_empty() {
                sums.push((id, std::mem::replace(&mut log.handed, Vec::with_capacity(4))));
            }
            if !log.spans.is_empty() {
                spans.push((id, std::mem::replace(&mut log.spans, Vec::with_capacity(64))));
            }
        });
        for (id, sums) in sums {
            for sum in sums {
                self.record.extend((sum.frame as u32).to_le_bytes());
                self.record.extend(id.to_le_bytes());
                self.record.extend(sum.cycles.to_le_bytes());
                for site in (0..crate::prof::SITES).filter(|&site| sum.count[site] != 0) {
                    self.record.push(site as u8);
                    self.record.extend(sum.count[site].to_le_bytes());
                    self.record.extend(sum.ticks[site].to_le_bytes());
                    self.record.extend(sum.most[site].to_le_bytes());
                }
                self.put(SUMS);
            }
        }
        if spans.is_empty() {
            return;
        }
        for (id, spans) in spans {
            for span in spans {
                self.record.extend(id.to_le_bytes());
                self.record.extend([span.site, span.core, 0, 0]);
                for word in [span.start, span.ticks, span.what, span.value] {
                    self.record.extend(word.to_le_bytes());
                }
            }
        }
        self.put(SPANS);
    }

    /// The calls to the queues made since the last frame.
    fn calls(&mut self) {
        let calls = {
            let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
            if made.is_empty() {
                return;
            }
            std::mem::replace(&mut *made, Vec::with_capacity(256))
        };
        for call in calls {
            self.record.extend([call.kind, call.queue]);
            self.record.extend(call.lists.to_le_bytes());
            self.record.extend(call.thread.to_le_bytes());
            for word in [call.start, call.ticks, call.fence, call.value] {
                self.record.extend(word.to_le_bytes());
            }
        }
        self.put(CALLS);
    }
}
