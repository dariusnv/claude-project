//! The processor's side of the profiler: what every thread of the process
//! did in each frame, written beside the frame log (`crate::perf`) as
//! `perf-<date>-<time>.cpu.bin` while the owner's `gpu_profiler` setting is
//! on (`crate::gpuprof`, whose file has the card's side). The owner asked
//! for it, so it is, with the frame log and the spike profiler, an exception
//! to the rule against statistics in AGENTS.md. `tools/gpuprof.py` reads the
//! file and joins it to the others by frame and by the time-stamp counter.
//!
//! While the setting is off nothing here runs but one load where a call to
//! a queue is made, where the heap gives or takes back a block, and at the
//! waits timed for the file.
//!
//! What the file has:
//!
//! - Per frame, of every thread of the process (the title's, the layer's,
//!   the driver's): the cycles it ran, read on the frame log's thread when
//!   the frame's row comes, with the time-stamp counter at the reading. The
//!   threads are looked for twice a second, with their names and where they
//!   start; once a second their kernel and user times and priorities.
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
//! - Per frame, the process's working set, private bytes and page faults,
//!   the card's memory, and per thread the blocks the heap gave and took
//!   back ([`allocated`], [`freed`]).
//!
//! The file: `LARPCPU1`, then records, each a byte of kind and four of
//! length, little endian:
//!
//! - 1, a kind of work: its number, its name.
//! - 2, a thread: its number, where it starts, then its name, a tab and
//!   where it starts as module and offset. Again when its name is set.
//! - 3, a frame: its number, the seconds into the session at its end, the
//!   time-stamp counter there and at the reading of the threads, its time,
//!   the page faults since the frame before, the working set, the private
//!   bytes, the card's memory (budget and use, then the shared memory's),
//!   the count of threads that follow, each: its number, flags (1: first
//!   seen, the cycles are all it ever ran; 2: not looked up yet, no
//!   cycles; 4: it ended, and a thread's record that came since is the
//!   next one's with its number), its cycles, the blocks the heap gave it
//!   and took back from it, and the bytes given.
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

use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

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
    fn NtQueryInformationThread(thread: HANDLE, class: u32, information: *mut std::ffi::c_void, length: u32, returned: *mut u32) -> i32;
}

/// `ThreadQuerySetWin32StartAddress`.
const START_ADDRESS: u32 = 9;

/// A thread of the process as the writer knows it.
struct Known {
    handle: HANDLE,
    /// Its cycles at the last frame.
    cycles: u64,
    /// Not in a frame's record yet.
    first: bool,
    /// Its record was written (1), with its name (2).
    named: u8,
    /// In the last look at the process's threads.
    alive: bool,
    /// The heap's blocks since the last frame: given, taken back, bytes.
    heap: [u64; 3],
}

impl Drop for Known {
    fn drop(&mut self) {
        // SAFETY: our handle, closed once.
        unsafe { CloseHandle(self.handle) };
    }
}

fn cycles_of(handle: HANDLE) -> u64 {
    let mut cycles = 0;
    // SAFETY: a thread's handle with the query right and a count to fill.
    unsafe { windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(handle, &mut cycles) };
    cycles
}

/// The writer of the file; on the frame log's thread.
pub(crate) struct Threads {
    path: PathBuf,
    /// The file, made at the first frame the profiler runs in.
    out: Option<std::io::BufWriter<std::fs::File>>,
    known: HashMap<u32, Known>,
    /// Those that ended since the last frame's record.
    ended: Vec<(u32, Known)>,
    /// Per place of [`HEAPS`], the thread missing at the last look.
    missing: Vec<u32>,
    /// Seconds into the session at the last look for threads, and at the
    /// last record of their times.
    scanned: Option<f64>,
    timed: f64,
    /// The process's page faults at the last frame.
    faults: Option<u32>,
    /// What each place of [`HEAPS`] held at the last frame.
    heaps: Vec<[u64; 3]>,
    record: Vec<u8>,
}

impl Threads {
    /// The file beside the frame log at `csv`.
    pub(crate) fn new(csv: &Path) -> Self {
        Threads {
            path: csv.with_extension("cpu.bin"),
            out: None,
            known: HashMap::new(),
            ended: Vec::new(),
            missing: vec![0; PLACES],
            scanned: None,
            timed: 0.0,
            faults: None,
            heaps: vec![[0; 3]; PLACES],
            record: Vec::new(),
        }
    }

    pub(crate) fn flush(&mut self) {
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
            let _ = out.write_all(b"LARPCPU1");
            self.out = Some(out);
            for (number, name) in crate::prof::NAMES.iter().enumerate() {
                self.record.push(number as u8);
                self.record.extend(name.as_bytes());
                self.put(SITE);
            }
        }
        if self.scanned.is_none_or(|then| at - then >= SCAN) {
            self.scanned = Some(at);
            self.scan(at);
        }
        self.frame(index, end, at, frame);
        self.handed();
        self.calls();
    }

    /// Looks for the process's threads: the new ones are opened and named,
    /// those that ended let go, with their places in [`HEAPS`].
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
                            let new = Known { handle, cycles: 0, first: true, named: 0, alive: true, heap: [0; 3] };
                            if let Some(ended) = self.known.insert(id, new) {
                                self.ended.push((id, ended));
                            }
                        }
                    }
                }
                more = Thread32Next(snapshot, &mut entry);
            }
            CloseHandle(snapshot);
        }
        // Those that ended have a last line to give (`frame`).
        self.ended.extend(self.known.extract_if(|_, known| !known.alive));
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

    /// The frame's record: memory, and what each thread ran and took from
    /// the heap since the frame before.
    fn frame(&mut self, index: u64, end: u64, at: f64, frame: f64) {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: plain data the call fills in, of our own process.
        let memory = unsafe {
            let mut memory: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
            K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut memory).cast(), size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32);
            memory
        };
        let faults = self.faults.replace(memory.PageFaultCount).map_or(0, |last| memory.PageFaultCount.wrapping_sub(last));
        let card = crate::host::host().and_then(|host| host.video_memory()).unwrap_or([0; 4]);
        // The heap's blocks, to their threads; one not looked up yet (or
        // the shared place) has a line of its own.
        let mut others: Vec<(u32, [u64; 3])> = Vec::new();
        for (heap, last) in HEAPS.iter().zip(&mut self.heaps) {
            let now = [heap.given.load(Relaxed), heap.taken.load(Relaxed), heap.bytes.load(Relaxed)];
            let since = [now[0].wrapping_sub(last[0]), now[1].wrapping_sub(last[1]), now[2].wrapping_sub(last[2])];
            *last = now;
            if since == [0; 3] {
                continue;
            }
            let id = heap.thread.load(Relaxed);
            match self.known.get_mut(&id) {
                Some(known) => known.heap = since,
                None => others.push((id, since)),
            }
        }
        let sampled = crate::perf::ticks();
        self.record.extend((index as u32).to_le_bytes());
        self.record.extend(at.to_le_bytes());
        self.record.extend(end.to_le_bytes());
        self.record.extend(sampled.to_le_bytes());
        self.record.extend((frame as f32).to_le_bytes());
        self.record.extend(faults.to_le_bytes());
        for bytes in [memory.WorkingSetSize as u64, memory.PrivateUsage as u64, card[0], card[1], card[2], card[3]] {
            self.record.extend(bytes.to_le_bytes());
        }
        let count_at = self.record.len();
        self.record.extend(0u16.to_le_bytes());
        let mut count = 0u16;
        let mut line = |record: &mut Vec<u8>, id: u32, flags: u8, cycles: u64, heap: [u64; 3]| {
            record.extend(id.to_le_bytes());
            record.push(flags);
            record.extend(cycles.to_le_bytes());
            record.extend((heap[0].min(u64::from(u32::MAX)) as u32).to_le_bytes());
            record.extend((heap[1].min(u64::from(u32::MAX)) as u32).to_le_bytes());
            record.extend(heap[2].to_le_bytes());
            count = count.saturating_add(1);
        };
        for (&id, known) in &mut self.known {
            let cycles = cycles_of(known.handle);
            let ran = cycles.saturating_sub(std::mem::replace(&mut known.cycles, cycles));
            let heap = std::mem::take(&mut known.heap);
            let first = std::mem::take(&mut known.first);
            if ran != 0 || heap != [0; 3] {
                line(&mut self.record, id, u8::from(first), ran, heap);
            }
        }
        for (id, known) in self.ended.drain(..) {
            let ran = cycles_of(known.handle).saturating_sub(known.cycles);
            if ran != 0 {
                line(&mut self.record, id, 4 | u8::from(known.first), ran, [0; 3]);
            }
        }
        for (id, heap) in others {
            line(&mut self.record, id, 2, 0, heap);
        }
        self.record[count_at..count_at + 2].copy_from_slice(&count.to_le_bytes());
        self.put(FRAME);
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
