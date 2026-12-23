//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! A BCPack request from a file is served from the decoded-result store
//! when it holds the same request's bytes, and its decoded bytes are kept
//! there when not ([`store`]); every other request is decoded.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;

mod destinations;
mod store;


use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new(&FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        _ => E_NOINTERFACE,
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, _iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too; with
    // the flags as given, since the workers read at random.
    let handle = super::files::open_w_as_given(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(Object::new(&FILE_VTABLE), File::new(file, id));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    _name: *const c_char,
    _iid: *const Guid,
    out: Out,
) -> HRESULT {
    let entries = (0..capacity).map(|_| Entry {
        result: AtomicI32::new(S_OK),
        poll: AtomicU64::new(0),
    }).collect();
    let array = Instance::create(
        Object::new(&STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    _iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    let held = Arc::clone(&lane.held);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new(&QUEUE_VTABLE), Queue { id, held }),
    )
}

/// The title asks for 32 MiB and stops if this fails. Floor at [`STAGING`]
/// so our 12 workers are not throttled by the console's 32 MiB cap during
/// streaming bursts.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let effective = u64::from(size).max(STAGING);
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = effective;
    }
    S_OK
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing as *const (),            // 0x30 (2020: CPU affinity)
    missing as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing as *const (),
    create_queue as *const (), // 0x50
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
    /// Handles the workers read through, reopened from `file` and given
    /// back after each read. A synchronous handle runs one read at a time,
    /// so workers sharing `file` would wait for each other's reads.
    readers: Mutex<Vec<std::fs::File>>,
    /// What the decoded-result store knows it by (`None`: its size and
    /// time could not be read; nothing of it is stored).
    id: Option<store::FileId>,
    /// The file's length, asked of the host once ([`File::len`]).
    len: OnceLock<u64>,
}

impl File {
    fn new(file: std::fs::File, id: Option<store::FileId>) -> Self {
        File { file, readers: Mutex::new(Vec::new()), id, len: OnceLock::new() }
    }

    /// The file's length: asked of the host at the first read and kept. The
    /// title's files are read-only archives, the same length while open.
    fn len(&self) -> std::io::Result<u64> {
        if let Some(&len) = self.len.get() {
            return Ok(len);
        }
        let len = self.file.metadata()?.len();
        Ok(*self.len.get_or_init(|| len))
    }

    /// A handle of its own for one read: a returned one, else `file`
    /// reopened (`None` if the host refuses; read through `file` then).
    fn reader(&self) -> Option<std::fs::File> {
        if let Some(reader) = self.readers.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Some(reader);
        }
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
        const GENERIC_READ: u32 = 0x8000_0000;
        // SAFETY: `file` is an open handle; the new one is ours alone.
        let handle = unsafe { ReOpenFile(self.file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, 0) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return None;
        }
        // SAFETY: a handle we just opened and nobody else owns.
        let reader = unsafe { std::fs::File::from_raw_handle(handle) };
        low_io_priority(&reader);
        Some(reader)
    }
}

/// Asks the host to queue a pooled reader's reads behind normal ones
/// (`IoPriorityHintLow`): the bulk streaming reads then give way on the
/// drive's queue to the title's own synchronous reads, which go through the
/// file's first handle at normal priority. A host that refuses leaves the
/// reader as it is. From gimzzy/GimzzyLarp@d9fd3b1 (its
/// `LARP_DSTORAGE_LOW_IO_PRIO`, on by default there; no switch here).
fn low_io_priority(reader: &std::fs::File) {
    use windows_sys::Win32::Storage::FileSystem::{FILE_IO_PRIORITY_HINT_INFO, FileIoPriorityHintInfo, IoPriorityHintLow, SetFileInformationByHandle};
    // The host wants the structure on 8 bytes; its one field is 4.
    #[repr(C, align(8))]
    struct Aligned(FILE_IO_PRIORITY_HINT_INFO);
    let hint = Aligned(FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow });
    // SAFETY: an open handle of ours and a structure that lives through the call.
    unsafe {
        SetFileInformationByHandle(
            reader.as_raw_handle(),
            FileIoPriorityHintInfo,
            (&raw const hint.0).cast(),
            std::mem::size_of::<FILE_IO_PRIORITY_HINT_INFO>() as u32,
        );
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[Entry]>,
}

struct Entry {
    result: AtomicI32,
    /// Odd until the first poll of this enqueue, then twice its time in microseconds.
    poll: AtomicU64,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    let Some(entry) = entries.get(index as usize) else { return E_INVALIDARG };
    let token = entry.poll.load(Ordering::Acquire);
    let result = entry.result.load(Ordering::Acquire);
    if result == E_PENDING && token & 1 != 0 {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let us = START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1;
        let _ = entry.poll.compare_exchange(token, us << 1, Ordering::Relaxed, Ordering::Relaxed);
    }
    result
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler, and the commands it holds
/// until the title submits them.
struct Queue {
    id: u64,
    held: Arc<Mutex<Held>>,
}

/// A queue's commands the title enqueued and has not submitted, under a
/// lock of the queue's own (from fablinoo/kelvaroq@0.3.1-test.46,
/// `storage/dstorage.rs` `Held`): the title enqueues a batch of up to 4,095
/// requests one call each, and under the scheduler's lock each of them
/// stood in line with the twelve workers. Taken after the scheduler's lock
/// where both are held, never before it.
struct Held {
    commands: Vec<Command>,
    /// The ranges of title memory the held reads write by address: the
    /// scheduler's set has a read's from its submit on.
    destinations: destinations::Destinations,
    /// How many commands the queue may hold before its enqueue must look at
    /// the lane ([`Lane::room`], as of the last look: never more than there
    /// is, since what was submitted since only finishes).
    room: usize,
    closed: bool,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Held {}

impl Held {
    fn push(&mut self, command: Command) {
        if let Command::Read(r, _) = &command {
            self.destinations.add(r.address_destination());
        }
        self.commands.push(command);
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
    /// Workers that started; zero when every spawn failed, so
    /// [`scheduler`] reports none instead of queueing work no worker runs.
    /// (Upstream larpcity/larp `f13fbbd0`, #4373, by hand.)
    workers_started: AtomicUsize,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const PRIORITY_CLASSES: usize = 4;
const COST: [u64; PRIORITY_CLASSES] = [1000, 100, 10, 1];
/// Staging budget floor for our 32 GiB RAM / NVMe setup (4x the console's
/// 32 MiB default, sized for [`WORKERS`] = 12 concurrent reads).
const STAGING: u64 = 128 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

#[derive(Clone, Copy)]
struct BlockedWinner {
    lane: u64,
    seq: u64,
    bypasses: usize,
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    destinations: destinations::Destinations,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Blocked minimum-virtual-time winner and its bypass count for HoL fairness.
    blocked: Option<BlockedWinner>,
    /// Consecutive polled reads started ahead of the realtime ring head.
    overrides: u8,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; PRIORITY_CLASSES],
    now: u64,
    lane_now: [u64; PRIORITY_CLASSES],
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    held: Arc<Mutex<Held>>,
    /// Submitted, by sequence number: reads not started (with their
    /// destination: [`Command::Read`], and when they were submitted), status
    /// entries not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, QueuedRequest, Option<Destination>, std::time::Instant)>,
    statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
}

// SAFETY: requests point into title memory and our own objects; file sources
// and status arrays count their references atomically, and title buffers stay
// valid until the title has seen them complete.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: QueuedRequest,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    /// The queues were pressed when it started ([`pressed`]).
    pressed: bool,
    /// How long it waited from its Submit until it started, and the reads
    /// still queued then, for the frame log (`larp_gpu::perf::disk_read`).
    waited: std::time::Duration,
    waiting: usize,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// Decompression workers: this machine's (16 threads, 32 GB), as many as
/// the host's pipeline compilation leaves memory for.
const WORKERS: usize = 12;
/// Workers at normal priority, the rest below normal: a small share, as
/// workers share cores with frame threads, so write-watch/guard locks are
/// not preempted during camera turns.
const NORMAL_WORKERS: usize = 3;
/// Of the workers below normal, those that run a read at normal priority
/// while the queues are pressed ([`pressed`]) and go back below normal when
/// nothing is left to start: a burst of streaming is cleared by five
/// workers at the frame threads' priority, and the steady state keeps three.
const RAISED_WORKERS: usize = 2;
/// The queues are pressed from this many reads waiting, or from a read that
/// waited this long before it started.
const PRESSED_WAITING: usize = 8;
const PRESSED_AGE: std::time::Duration = std::time::Duration::from_millis(4);

fn pressed(waiting: usize, age: std::time::Duration) -> bool {
    waiting >= PRESSED_WAITING || age >= PRESSED_AGE
}

/// How a worker stands against the title's threads.
#[derive(Clone, Copy, PartialEq)]
enum Pace {
    Normal,
    Below,
    /// Below normal, normal for a read started while the queues are pressed.
    Raised,
}

/// Sets the calling worker's priority; false if the host refused.
fn set_priority(normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let priority = if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
    // SAFETY: the pseudo-handle is valid for the current thread.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    destinations: Default::default(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    starved: false,
                    blocked: None,
                    overrides: 0,
                    clock: [0; PRIORITY_CLASSES],
                    now: 0,
                    lane_now: [0; PRIORITY_CLASSES],
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
                workers_started: AtomicUsize::new(0),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let started = (0..WORKERS)
            .filter(|&i| {
                let pace = if i < NORMAL_WORKERS {
                    Pace::Normal
                } else if i < NORMAL_WORKERS + RAISED_WORKERS {
                    Pace::Raised
                } else {
                    Pace::Below
                };
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(move || work(scheduler, pace))
                    .is_ok()
            })
            .count();
        scheduler.workers_started.store(started, Ordering::Release);
    });
    available(scheduler)
}

/// The scheduler itself once a worker runs; none when none started, so
/// requests fail instead of waiting on `finished` for a worker that never ran.
fn available(scheduler: &'static Scheduler) -> Option<&'static Scheduler> {
    (scheduler.workers_started.load(Ordering::Acquire) > 0).then_some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Keeps BCPack requests' decoded bytes in `dir` (a folder of the cache)
/// across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler, pace: Pace) {
    if pace != Pace::Normal {
        // Excess decompression workers stay below title threads while the
        // `NORMAL_WORKERS` avoid lock inversion.
        set_priority(false);
    }
    // Whether this worker is at normal priority for a pressed read.
    let mut raised = false;
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start() else {
            if raised {
                // Nothing left to start: back below normal before the wait,
                // outside the lock (the call can take a while).
                drop(lanes);
                set_priority(false);
                raised = false;
                lanes = scheduler.lock();
                continue;
            }
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        if pace == Pace::Raised && job.pressed != raised && set_priority(job.pressed) {
            raised = job.pressed;
        }
        let started = std::time::Instant::now();
        let result = execute(&job.request, job.into.as_ref());
        // Release source staging budget before synchronous mip landing so another
        // queued read can enter staging without waiting on GPU upload scheduling.
        if matches!(job.into, Some(Destination::Buffer(_))) && job.staging > 0 {
            let mut lanes = scheduler.lock();
            lanes.release_staging(&mut job);
            if std::mem::take(&mut lanes.starved) {
                scheduler.work.notify_all();
            }
        }
        // A read into a mip handle's transient buffer: its bytes are in
        // (or failed), and the buffer it completes is detiled and its copy
        // queued here, before the status entry after it is written
        // (`Lanes::finish`): a view the title writes after the status never
        // names a level whose copy is not queued. Its hold on the buffer's
        // memory goes with it.
        if let Some(into) = job.into.take() {
            larp_gpu::mips::landed(into, result.is_ok());
        }
        // Release the file handle before taking the scheduler lock and before
        // `Lanes::finish` publishes status completion.
        job.request.release_file();
        let bytes = u64::from(job.request.destination_size.max(job.request.source_size));
        larp_gpu::perf::disk_read(bytes, job.waited, started.elapsed(), job.waiting);
        lanes = scheduler.lock();
        lanes.finish(&job, result.map(drop));
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Only reads ahead of the first status can help the title finish that wait.
    fn polled_realtime(&self, winner: u64, fits: impl Fn(u64) -> bool) -> Option<u64> {
        let (_, _, id) = self.lanes.iter().filter_map(|(&id, lane)| {
            if id == winner || lane.class != 3 { return None; }
            let (seq, request, ..) = lane.reads.front()?;
            let (barrier, status) = lane.statuses.front()?;
            if seq >= barrier { return None; }
            let poll = status.entry().poll.load(Ordering::Relaxed);
            (poll != 0 && poll & 1 == 0 && fits(staging_bytes(request))).then_some((poll, *seq, id))
        }).min()?;
        Some(id)
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its earliest submitted lane for realtime or the lane that has
    /// started the fewest bytes otherwise, if the staging buffer
    /// has room for it (or nothing else holds any). If the winning lane's
    /// front request exceeds remaining staging, allows up to `MAX_HOL_BYPASS`
    /// smaller front requests from other lanes to bypass, then pauses bypasses
    /// until in-flight staging drains enough for the blocked winner (or
    /// `staged == 0` for oversized requests).
    fn start(&mut self) -> Option<Job> {
        if let Some(blocked) = self.blocked {
            let still_front = self
                .lanes
                .get(&blocked.lane)
                .and_then(|l| l.reads.front())
                .is_some_and(|(seq, ..)| *seq == blocked.seq);
            if !still_front {
                self.blocked = None;
            }
        }

        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        // The title retires the sixteen realtime streaming queues in submission order.
        let key = |l: &Lane, seq: u64| (clock[l.class], l.class, if l.class == 3 { 0 } else { l.clock }, seq);
        let fits = |bytes: u64| staged == 0 || staged.saturating_add(bytes) <= staging;

        let (_, winner_id, winner_seq, winner_staging) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, req, ..) = l.reads.front()?;
                Some((key(l, *seq), id, *seq, staging_bytes(req)))
            })
            .min_by_key(|&(k, _, _, _)| k)?;

        let id = if fits(winner_staging) {
            if self.blocked.is_some_and(|b| b.seq == winner_seq) {
                self.blocked = None;
            }
            // The ring polls only its head. Another polled realtime queue is
            // a synchronous read. Help it up to three times before returning
            // to the head, without replacing a staging bypass or changing class.
            if self.lanes[&winner_id].class != 3 {
                winner_id
            } else if self.overrides < 3 && let Some(id) = self.polled_realtime(winner_id, fits) {
                self.overrides += 1;
                id
            } else {
                self.overrides = 0;
                winner_id
            }
        } else {
            // Preserve accumulated bypasses if another blocked leader takes
            // over while `staged > 0` so alternating leaders cannot starve.
            let bypasses = self.blocked.map_or(0, |b| b.bypasses);
            if self.blocked.is_none_or(|b| b.seq != winner_seq) {
                self.blocked = Some(BlockedWinner {
                    lane: winner_id,
                    seq: winner_seq,
                    bypasses,
                });
            }
            if bypasses >= MAX_HOL_BYPASS {
                self.starved = true;
                return None;
            }
            let Some(bypass_id) = self
                .lanes
                .iter()
                .filter_map(|(&id, l)| {
                    let (seq, req, ..) = l.reads.front()?;
                    fits(staging_bytes(req)).then_some((key(l, *seq), id))
                })
                .min_by_key(|&(k, _)| k)
                .map(|(_, id)| id)
            else {
                self.starved = true;
                return None;
            };
            if let Some(blocked) = &mut self.blocked {
                blocked.bypasses += 1;
            }
            bypass_id
        };
        let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (seq, request, into, at) = lane.reads.pop_front()?;
        let waited = at.elapsed();
        let pressed = pressed(waiting, waited);
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            into,
            staging,
            pressed,
            waited,
            waiting,
        })
    }

    fn release_staging(&mut self, job: &mut Job) {
        self.staged -= std::mem::take(&mut job.staging);
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            if let Some(dest) = lane.running.remove(&job.seq) { self.destinations.remove(dest); }
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers (on the title's
    /// Submit, or because the queue fills): whether a read was among them,
    /// the only work a submit gives the workers.
    fn submit(&mut self, id: u64) -> bool {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return false;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return false;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        // Start long >=4 MiB ZLIB inflates ahead of smaller reads within each
        // status-bounded sub-batch so worker threads overlap them instead of
        // waiting on a long inflate at the tail of the batch.
        let mut early = lane.reads.len();
        let commands = {
            let mut held = lane.held.lock().unwrap_or_else(|e| e.into_inner());
            held.room = lane.room().saturating_sub(held.commands.len());
            held.destinations = Default::default();
            std::mem::take(&mut held.commands)
        };
        let now = std::time::Instant::now();
        let mut read = false;
        for command in commands {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, into) => {
                    read = true;
                    self.destinations.add(request.address_destination());
                    let long = request.options & ZLIB != 0 && request.destination_size >= 4 << 20;
                    let tail = lane.reads.len();
                    lane.reads.push_back((seq, request, into, now));
                    if long {
                        lane.reads.swap(early, tail);
                        early += 1;
                    }
                }
                Command::Status(status) => {
                    early = lane.reads.len();
                    lane.statuses.push_back((seq, status));
                }
            }
        }
        lane.flush();
        read
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            held: Arc::new(Mutex::new(Held {
                commands: Vec::new(),
                destinations: Default::default(),
                room: usize::from(capacity.max(2)) - 1,
                closed: false,
            })),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
        }
    }

    /// How many unsubmitted commands the queue may hold beside what is
    /// submitted and not finished. One slot stays free, as the console's
    /// count of empty slots says.
    fn room(&self) -> usize {
        let used = self.reads.len() + self.statuses.len() + self.running.len();
        (self.capacity.max(2) - 1).saturating_sub(used)
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first_key_value().map(|r| *r.0)).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry().result
                .store(first.unwrap_or(S_OK), Ordering::Release);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain file reads count their source too
/// (into title memory it is a bounce buffer);
/// zlib before BCPack also holds the inflated source alongside the input.
fn staging_bytes(request: &Request) -> u64 {
    let file = request.options & MEMORY_SOURCE == 0;
    let two_stages = request.options & ZLIB != 0 && request.options & BCPACK != 0;
    u64::from(file) * u64::from(request.source_size)
        + u64::from(two_stages) * u64::from(request.intermediate_size)
}

/// Notifies `larp_gpu::mips` that an unrun read's transient mip buffer failed
/// so its buffer and open mip-change counter are released. Must be called
/// without holding the scheduler lock.
fn drop_unrun(command: Command) {
    if let Command::Read(_, Some(into)) = command {
        larp_gpu::mips::landed(into, false);
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut dropped = Vec::new();
    let mut dropped_requests = Vec::new();
    let mut lanes = scheduler.lock();
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    let held = {
        let mut held = lane.held.lock().unwrap_or_else(|e| e.into_inner());
        held.closed = true;
        held.destinations = Default::default();
        std::mem::take(&mut held.commands)
    };
    for command in held {
        if let Command::Read(r, into) = command {
            dropped_requests.push(r);
            if let Some(into) = into {
                dropped.push(into);
            }
        }
    }
    for (_, r, into, _) in lane.reads.drain(..) {
        destinations.remove(r.address_destination());
        dropped_requests.push(r);
        if let Some(into) = into {
            dropped.push(into);
        }
    }
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
    drop(lanes);
    drop(dropped_requests);
    for into in dropped {
        larp_gpu::mips::landed(into, false);
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    _page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    _tag: u64,
    _name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }

    /// Our file object for a file-backed request (`None` for memory sources,
    /// unsupported options that never dereference `source`, or null).
    fn file_source(&self) -> Option<*mut Instance<File>> {
        (self.options & !(ZLIB | BCPACK) == 0 && !self.source.is_null())
            .then(|| self.source.cast_mut().cast())
    }
}

/// A queued read request, holding a reference on its file source (if any) so
/// releasing an `IDStorageFile` after enqueueing cannot free it while the
/// request is still queued or running. (Upstream larpcity/larp `45a1509f`,
/// #5461, by hand.)
struct QueuedRequest {
    request: Request,
}

impl QueuedRequest {
    fn new(request: Request) -> Self {
        if let Some(file) = request.file_source() {
            add_ref_instance(file);
        }
        Self { request }
    }

    /// Releases the held file reference early (outside the scheduler lock and
    /// before status completion is published).
    fn release_file(&mut self) {
        if let Some(file) = self.request.file_source() {
            self.request.source = std::ptr::null();
            release(file);
        }
    }
}

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        self.release_file();
    }
}

impl std::ops::Deref for QueuedRequest {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in each `[at, at + len)` of `ranges` by address,
/// into `written` (an answer each), under one lock of the scheduler: the
/// streaming allocator's question before it hands a released block out
/// again (`larp_gpu::pager` `install`).
pub fn destinations_in_flight(ranges: &[(usize, usize)], written: &mut [bool]) {
    let Some(scheduler) = scheduler() else {
        written.fill(false);
        return;
    };
    let lanes = scheduler.lock();
    for (w, &(at, len)) in written.iter_mut().zip(ranges) {
        *w = lanes.destinations.meets(at, len);
    }
    // What a queue holds unsubmitted is in its own set.
    for lane in lanes.lanes.values() {
        let held = lane.held.lock().unwrap_or_else(|e| e.into_inner());
        for (w, &(at, len)) in written.iter_mut().zip(ranges) {
            *w = *w || held.destinations.meets(at, len);
        }
    }
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`larp_gpu::pager`), so every
/// read names its destination by address. A request with it fails
/// ([`execute`]).
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`larp_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`larp_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(QueuedRequest, Option<Destination>),
    Status(Status),
}


/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &Entry {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(QueuedRequest::new(request), into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    // A poll delayed across completion and reuse cannot mark a new enqueue.
    static TOKEN: AtomicU64 = AtomicU64::new(1);
    // (pending first: no poll sees the new token with the last enqueue's result)
    entry.result.store(E_PENDING, Ordering::Release);
    entry.poll.store(TOKEN.fetch_add(2, Ordering::Relaxed), Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before. The command goes to
/// the queue's own list ([`Held`]); the scheduler's lock is taken only when
/// that list has no room left as of the lane's last look.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let Queue { id, held } = &unsafe { &*this }.state;
    let Some(scheduler) = scheduler() else {
        drop_unrun(command);
        return;
    };
    // With room as of the lane's last look, the queue's own lock is all an
    // enqueue takes.
    {
        let mut kept = held.lock().unwrap_or_else(|e| e.into_inner());
        if kept.closed {
            drop(kept);
            drop_unrun(command);
            return; // closed: dropped (a status releases its array; mip reads land failed)
        }
        if kept.commands.len() < kept.room {
            kept.push(command);
            return;
        }
    }
    let mut lanes = scheduler.lock();
    while let Some(lane) = lanes.lanes.get(id) {
        let mut kept = held.lock().unwrap_or_else(|e| e.into_inner());
        if kept.closed {
            break;
        }
        kept.room = lane.room();
        if kept.commands.len() < kept.room {
            kept.push(command);
            return;
        }
        // Full with commands the title has not submitted: nothing would
        // ever make room. They go now.
        let submit = !kept.commands.is_empty();
        drop(kept);
        if submit {
            if lanes.submit(*id) {
                scheduler.work.notify_all();
            }
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    drop(lanes);
    drop_unrun(command);
}

extern "system" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let read = lanes.submit(id);
    // The workers are woken with the lanes' lock given back: woken under
    // it, each of them met the lock still taken and slept a second time.
    // A submit with no read wakes none: what a read's end or a credit
    // returned makes startable has wakes of its own.
    drop(lanes);
    if read {
        scheduler.work.notify_all();
    }
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reports a failed request; its result.
fn fail(request: &Request, hr: HRESULT) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
fn execute(request: &Request, into: Option<&Destination>) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT| fail(request, hr);
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        // A mip transient buffer is the layer's own memory, with no guard:
        // the file is read straight into it.
        let bounce = options & MEMORY_SOURCE == 0 && !matches!(into, Some(Destination::Buffer(_)));
        let bytes = if bounce {
            Some(read_file_bytes(request).map_err(|hr| fail(hr))?)
        } else { None };
        return into_destination(request, into, size, |out| {
            if let Some(data) = &bytes { out.copy_from_slice(&data[..]); }
            else { read_from(request, out)?; }
            Ok(size)
        })
        .map_err(|hr| fail(hr));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    // The store: a BCPack request from a file it holds is written from
    // there, through the same destination path as a decode.
    // A mip transient buffer, which nothing reads before the request has
    // ended, is handed to the store to read a large result straight into.
    let wanted = store::wanted(request, file_id(request));
    let mut hit = None;
    if let Some(wanted) = &wanted {
        if matches!(into, Some(Destination::Buffer(_))) {
            // (Not written there: an error, so that nothing is zeroed before the bytes are.)
            let _ = into_destination(request, into, size, |out| {
                hit = wanted.get(Some(out));
                match hit { Some(store::Hit::Into(n)) => Ok(n), _ => Err(E_PENDING) }
            });
        } else {
            hit = wanted.get(None);
        }
    }
    match hit {
        Some(store::Hit::Into(_)) => return Ok(()),
        Some(store::Hit::Read(stored)) => {
            let bytes = stored.bytes();
            let n = bytes.len().min(size);
            into_destination(request, into, size, |out| {
                out[..n].copy_from_slice(&bytes[..n]);
                Ok(n)
            })?;
            return Ok(());
        }
        None => {}
    }
    let source = unpacked_source(request, bc)?;
    let mut kept = None;
    into_destination(request, into, size, |out| {
        let n = unpack(request, bc, tables, &source, out)?;
        if let Some(wanted) = &wanted {
            kept = wanted.keep(&out[..n]);
        }
        Ok(n)
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    Ok(())
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; `QueuedRequest` holds a reference on
    // it until the request finishes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

/// The most bytes of a read buffer a thread keeps for its next request.
const SCRATCH_KEEP: usize = 16 << 20;

thread_local! {
    /// This thread's kept read buffers ([`Scratch`]): a request holds at most
    /// two at once, its source and what zlib inflates it to before BCPack.
    static SCRATCH: std::cell::RefCell<[Vec<u8>; 2]> = const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

/// A request's read buffer: `len` bytes its taker writes before it reads
/// them, in a buffer this thread kept from an earlier request where one is
/// long enough (larpcity #6506's reuse, without its process-wide budget).
/// A request made and zeroed its buffers anew, megabytes of them at a time
/// while the title streams; a kept buffer holds an earlier request's bytes
/// instead, which is why every taker fills what it reads ([`read_from`]
/// fills the whole or fails, [`inflate`] says how far it wrote). Buffers of
/// up to [`SCRATCH_KEEP`] go back to the thread when the request ends; so a
/// thread keeps at most twice that, and the 12 workers 384 MiB.
struct Scratch {
    bytes: Vec<u8>,
    len: usize,
}

impl Scratch {
    fn take(len: usize) -> Scratch {
        let bytes = Scratch::kept(len).unwrap_or_else(|| vec![0; len]);
        Scratch { bytes, len }
    }

    /// A buffer of at least `len` bytes this thread kept, if it has one.
    fn kept(len: usize) -> Option<Vec<u8>> {
        SCRATCH.try_with(|kept| {
            // The shorter of those long enough: the longer stays for a longer ask.
            let mut kept = kept.borrow_mut();
            let i = (0..2).filter(|&i| kept[i].len() >= len).min_by_key(|&i| kept[i].len())?;
            Some(std::mem::take(&mut kept[i]))
        })
        .ok()
        .flatten()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.bytes.is_empty() || self.bytes.len() > SCRATCH_KEEP {
            return;
        }
        let bytes = std::mem::take(&mut self.bytes);
        let _ = SCRATCH.try_with(|kept| {
            // In place of the shorter of the two kept, if it is shorter.
            let mut kept = kept.borrow_mut();
            let i = usize::from(kept[1].len() < kept[0].len());
            if kept[i].len() < bytes.len() {
                kept[i] = bytes;
            }
        });
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[..self.len]
    }
}

/// A compressed request's source: the title's memory, or a buffer of ours.
enum Source {
    Title(&'static [u8]),
    Ours(Scratch),
}

impl std::ops::Deref for Source {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Source::Title(bytes) => bytes,
            Source::Ours(bytes) => bytes,
        }
    }
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
fn unpacked_source(request: &Request, bc: u8) -> Result<Source, HRESULT> {
    let source = read_source(request).map_err(|hr| fail(request, hr))?;
    if bc != 0 && request.options & ZLIB != 0 {
        let len = request.intermediate_size as usize;
        let packed = match Scratch::kept(len) {
            Some(bytes) => {
                let mut packed = Scratch { bytes, len };
                packed.len = inflate(&source, &mut packed).map_err(|hr| fail(request, hr))?;
                packed
            }
            // No kept buffer is long enough: a new one, inflated into without zeroing it first.
            None => {
                let mut bytes = Vec::with_capacity(len);
                let n = inflate_uninit(&source, &mut bytes.spare_capacity_mut()[..len])
                    .map_err(|hr| fail(request, hr))?;
                // SAFETY: the inflate succeeded, so it wrote these first `n` bytes.
                unsafe { bytes.set_len(n) };
                Scratch { bytes, len: n }
            }
        };
        return Ok(Source::Ours(packed));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => bcpack::decode(bc, source, out, tables)
            .map(|()| out.len())
            .map_err(|_| fail(request, INVALID_DATA)),
        None => inflate(source, out).map_err(|hr| fail(request, hr)),
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required. libdeflate's whole-buffer decompressor
/// (one a thread), with its Adler-32 check; a stream that does not fit `out`
/// or is not whole fails.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    // SAFETY: MaybeUninit<u8> has u8's layout, and the inflate only writes bytes, so `out` stays initialized.
    inflate_uninit(source, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len()) })
}

/// [`inflate`] into storage that need not be initialized: an `Ok(n)` says the first `n` bytes are written.
fn inflate_uninit(source: &[u8], out: &mut [std::mem::MaybeUninit<u8>]) -> Result<usize, HRESULT> {
    thread_local! {
        static DECOMPRESSOR: std::cell::RefCell<Option<larp_deflate::Decompressor>> = const { std::cell::RefCell::new(None) };
    }
    DECOMPRESSOR.with_borrow_mut(|d| {
        if d.is_none() {
            *d = larp_deflate::Decompressor::new();
        }
        let d = d.as_mut().ok_or(E_OUTOFMEMORY)?;
        d.zlib_uninit(source, out).map_err(|_| INVALID_DATA)
    })
}

/// The BCPack format's constant tables (the built-in ones), parsed once
/// for the process. If they do not parse every BCPack request fails.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Option<Tables>> = OnceLock::new();
    TABLES.get_or_init(|| Tables::builtin().ok()).as_ref().ok_or(E_NOTIMPL)
}

/// Reads `request.source_size` bytes from `request.source` (`File`) after checking
/// the requested `[offset, offset + source_size)` lies within the file's length so
/// past-EOF requests never allocate multi-GiB scratch buffers before failing.
fn read_file_bytes(request: &Request) -> Result<Scratch, HRESULT> {
    let size = request.source_size as usize;
    if size == 0 {
        return Ok(Scratch { bytes: Vec::new(), len: 0 });
    }
    // SAFETY: a file object we created; `QueuedRequest` holds a reference on
    // it until the request finishes.
    let state = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let file_len = state.len().map_err(|error| from_win32(&error))?;
    if request
        .offset
        .checked_add(u64::from(request.source_size))
        .is_none_or(|end| end > file_len)
    {
        return Err(END_OF_FILE);
    }
    let mut bytes = Scratch::take(size);
    read_from(request, &mut bytes)?;
    Ok(bytes)
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Source, HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Source::Title(bytes));
    }
    Ok(Source::Ours(read_file_bytes(request)?))
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; `QueuedRequest` holds a reference on
    // it until the request finishes.
    let state = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let reader = state.reader();
    let file = reader.as_ref().unwrap_or(&state.file);
    let mut done = 0;
    let read = loop {
        if done == out.len() {
            break Ok(());
        }
        match file.seek_read(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => break Err(from_win32(&error)),
        }
    };
    if let Some(reader) = reader {
        state.readers.lock().unwrap_or_else(|e| e.into_inner()).push(reader);
    }
    read
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced, and the rest of its `destination_size`
/// bytes past what `fill` produced zeroed. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let out = unsafe {
                std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), request.destination_size as usize)
            };
            // The buffer starts unset and is read whole once every request
            // into it has landed: what `fill` does not produce is zeroed.
            let n = fill(&mut out[..len])?;
            out[n..].fill(0);
            return Ok(());
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    larp_gpu::kernel_wrote(request.destination as usize, len);
    done.map(drop)
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
/// Spare slots follow, as on the factory: a method a newer interface adds
/// logs its offset instead of jumping into whatever lies past the table.
static QUEUE_VTABLE: Methods<16> = Methods([
    missing as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing as *const (),    // 0x48 (2020: error event)
    missing as *const (),   // 0x50 (2020: error record)
    missing as *const (),   // 0x58 (2020: queue info)
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

