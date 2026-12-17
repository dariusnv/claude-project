//! A range capture: every metric the card has for each range of a frame,
//! taken with the range profiler of NVIDIA's library when the owner presses
//! F8 while the sampler runs ([`super`]). The ranges are three deep: the
//! frame, each pass in it by its name (`crate::gpuprof`), and in a pass
//! each draw or dispatch by its number in its list (`#3`). It answers what
//! the sampler cannot: which unit of the card limits one pass, and the
//! metrics the sampler takes in no configuration (the reasons a warp
//! stalls among them).
//!
//! The card counts a few hundred things at once, so the library takes the
//! whole set over many frames, a part of the counters in each, and one
//! depth of ranges at a time: as many frames as its configuration has
//! passes, times three. It is made for a frame that is drawn again each
//! time. The layer cannot have the title draw a frame again, so the frames
//! are the ones that follow each other and the owner stands still for the
//! seconds they take: what differs between them is noise in the result,
//! and the file says how many ranges each frame began. A range is known to
//! the library by its names from the frame down, so two with the same
//! names are one range: a pass's range is the pass in every list of the
//! frame, and draws with the same number in two lists of one pass share a
//! range.
//!
//! A capture has two parts ([`PARTS`]), each a session of the library's:
//! the frame and its passes, then the draws. A session keeps room for the
//! most ranges a frame may begin, and what the driver takes for it grows
//! with that room: the draws' is gigabytes (a frame has some ten thousand)
//! and does not begin where the system has not that much left to commit.
//! The passes' is a fraction of it, and so are its frames' times, since
//! the lists mark no draws meanwhile: what is asked for most, each pass's
//! numbers, is taken first and whatever becomes of the draws' part.
//!
//! A list marks a range where its pass begins and ends, and inside it at
//! every bind (`HostList::pass`, which a draw's or a dispatch's bind calls:
//! a list that marks keeps [`crate::gpuprof::RANGED`] in its pass, so every
//! call comes to the slow path, and no draw pays for this while no capture
//! runs). The layer's work in the middle of a draw (a copy of constants,
//! say) ends the draw's range and has one of its own in its own pass, with
//! the draw's number; the rest of the draw goes on under the draw's names,
//! which makes it the same range again. The marks are commands in the list
//! (the library's `PushRange` and `PopRange`), made where the list's own
//! are, by the thread that issues them. The frame's range and the library's
//! `BeginPass` and `EndPass` are calls to the graphics queue at the end of
//! each present, and the session is that queue's: the ranges of lists that
//! run on another are not taken (the library's rule), and the copy queue's
//! lists mark none.
//!
//! Who does what: the key asks; the present's thread counts one frame's
//! ranges, for the sizes; the frame log's thread ends the sampler's session
//! (the driver has one) and has the capture made, on a thread of its own;
//! the present's thread begins each part and steps it, a frame a pass; the
//! frame log's thread begins the sampler again and has the file written, on
//! a thread again, since working out some thousand values for some thousand
//! ranges takes seconds. The library needs one more thread while a part
//! runs, which waits on the card for it.
//!
//! The file, `perf-<date>-<time>.ranges-<n>.bin` beside the frame log
//! (`tools/gpuprof.py ranges` reads it, and the `LARPRNG1` of the captures
//! taken in one session):
//!
//! ```text
//! "LARPRNG2", u32 values, then per value u16 length and its name; u32
//! metrics left out, each u16 length and its name; u32 the configuration's
//! passes; u32 parts, then per part: u16 the least depth it takes, u16 how
//! many, u16 length and why it was not taken (nothing more of it follows
//! then), u32 the MiB the system's commit grew by as its session began,
//! u32 the most passes the card was behind by, u64 the frame it began in,
//! u32 ranges the library dropped, u64 bytes of marks it dropped, u32
//! frames, then per frame the u32 ranges begun in it; u32 ranges, then per
//! range u8 names, each u16 length and the name (the frame's, the pass's,
//! the draw's), and f32 per value.
//! ```

use std::ffi::{c_char, c_void};
use std::io::Write as _;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;
use windows::core::Interface;

use super::{Attributes, Catalogue, EVAL_REQUEST_BYTES, EvalRequest, Evaluate, Library};

/// A capture's parts, each with the least depth of ranges it takes and how
/// many (1: the frame, 2: a pass, 3: a draw): the frame and its passes,
/// then the draws.
const PARTS: [(u16, u16); 2] = [(1, 2), (3, 1)];
/// A range's name with its end, at most.
const NAME: usize = 128;
/// Frames the card may be behind the calls: the library keeps the marks of
/// so many passes.
const TRACES: usize = 8;
/// Frames the card is given to hand back the last passes.
const PATIENCE: u32 = 240;
/// `NVPA_ACTIVITY_KIND_PROFILER`.
const PROFILER: u32 = 1;
/// A range's name that is a draw's number in its list, not a pass's.
pub(crate) const DRAW: u32 = 1 << 31;

// `nvperf_d3d12_target.h` and `nvperf_target.h` of 2026.3, as in `super`.
params!(QueueAvailability { private: usize, queue: *mut c_void, bytes: usize } image: *mut u8);
params!(ImageOptions { prefix: *const u8, prefix_bytes: usize, ranges: u32, nodes: u32 } name_bytes: u32);
params!(ImageSize { private: usize, options_bytes: usize, options: *const ImageOptions } bytes: usize);
params!(ImageInit { private: usize, options_bytes: usize, options: *const ImageOptions, bytes: usize } image: *mut u8);
params!(DecodeSize { private: usize, bytes: usize, image: *mut u8 } scratch_bytes: usize);
params!(DecodeInit { private: usize, bytes: usize, image: *mut u8, scratch_bytes: usize } scratch: *mut u8);
params!(TraceSize { private: usize, ranges: usize, name_bytes: usize } bytes: usize);
params!(Begin { private: usize, queue: *mut c_void, traces: usize, trace_bytes: usize, ranges: usize } launches: usize);
params!(End { private: usize, queue: *mut c_void, timeout: u32 } expired: u8);
params!(Service { private: usize, queue: *mut c_void, operations: u32, timeout: u32 } expired: u8);
params!(SetConfig { private: usize, queue: *mut c_void, config: *const u8, config_bytes: usize, least: u16, levels: u16, pass: usize } level: u16);
params!(On { private: usize } on: *mut c_void); // BeginPass, PopRange (a queue's and a list's)
params!(PassEnd { private: usize, queue: *mut c_void, pass: usize, level: u16 } all: u8);
params!(Push { private: usize, on: *mut c_void, name: *const c_char } name_bytes: usize); // a queue's and a list's
params!(Decode { private: usize, queue: *mut c_void, bytes: usize, image: *mut u8, scratch_bytes: usize, scratch: *mut u8, ranges_dropped: usize, bytes_dropped: usize, one: u8, all: u8, config: *const u8 } pass: usize);
params!(Count { private: usize, image: *const u8 } ranges: usize);
params!(Descriptions { private: usize, image: *const u8, range: usize, count: usize } names: *mut *const c_char);

/// No capture.
const IDLE: u8 = 0;
/// One frame's ranges are counted, for the sizes the library is told.
const COUNT: u8 = 1;
/// The frame log's thread is to end the sampler's session and have the
/// capture made ([`prepare`]); it is being made.
pub(super) const PREPARE: u8 = 2;
const PREPARING: u8 = 3;
/// Made: the present begins it at the end of its frame, and steps it.
const READY: u8 = 4;
const RUN: u8 = 5;
/// Over: the frame log's thread is to begin the sampler again and have the
/// file written ([`write`]); it is being written.
pub(super) const DONE: u8 = 6;
const WRITE: u8 = 7;

static STATE: AtomicU8 = AtomicU8::new(IDLE);
/// Whether lists mark their ranges: while they are counted and while a
/// capture takes them. And whether they mark their draws, not their passes
/// alone.
static MARKS: AtomicBool = AtomicBool::new(false);
static DRAWS: AtomicBool = AtomicBool::new(false);
/// The sampler runs, so there is a library and a thread to take a capture.
static ARMED: AtomicBool = AtomicBool::new(false);
/// Whether F8 was held at the last poll.
static HELD: AtomicBool = AtomicBool::new(false);
/// Ranges begun since the last frame's end, the passes' among them, and
/// the ends of frames seen while counting.
static BEGUN: AtomicU32 = AtomicU32::new(0);
static PASSES: AtomicU32 = AtomicU32::new(0);
static COUNTED: AtomicU32 = AtomicU32::new(0);
/// The ranges of the frame counted: its passes', and all of them.
static MOST: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
/// Captures written in this session.
static WRITTEN: AtomicU32 = AtomicU32::new(0);
/// The library's calls that begin and end a range in a list, by address.
static PUSH: AtomicUsize = AtomicUsize::new(0);
static POP: AtomicUsize = AtomicUsize::new(0);

static CAPTURE: Mutex<Option<Capture>> = Mutex::new(None);

fn capture() -> std::sync::MutexGuard<'static, Option<Capture>> {
    CAPTURE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where a capture stands, for the frame log's thread.
pub(super) fn state() -> u8 {
    STATE.load(Relaxed)
}

/// The sampler runs: a press of the key takes a capture from now on.
pub(super) fn arm() {
    ARMED.store(true, Relaxed);
}

/// Whether a press of the key takes a capture.
#[inline]
pub(crate) fn armed() -> bool {
    ARMED.load(Relaxed)
}

/// Whether lists mark their ranges now.
#[inline]
pub(crate) fn marks() -> bool {
    MARKS.load(Relaxed)
}

/// Whether a list that marks its ranges marks its draws too.
#[inline]
pub(crate) fn draws() -> bool {
    DRAWS.load(Relaxed)
}

/// F8 is `held` or not at a poll of the keyboard: a press takes a capture,
/// where none is being taken.
pub(crate) fn key(held: bool) {
    if HELD.swap(held, Relaxed) || !held {
        return;
    }
    if STATE.compare_exchange(IDLE, COUNT, Relaxed, Relaxed).is_ok() {
        COUNTED.store(0, Relaxed);
        DRAWS.store(true, Relaxed);
        MARKS.store(true, Relaxed);
        println!("perf           range capture: asked for; stand still until it says its frames are done");
    }
}

/// Whether a capture takes ranges now. A list asks where it begins a range
/// with none open, and marks for the library ([`push`], [`pop`]) from there
/// to that range's end or not at all: so its marks are as many ends as
/// beginnings, whenever the capture begins and ends.
#[inline]
pub(crate) fn live() -> bool {
    STATE.load(Acquire) == RUN
}

/// A list begins a range, a `draw`'s or a pass's: counted, for the sizes
/// the library is told and for what the file says of each frame.
#[inline]
pub(crate) fn begun(draw: bool) {
    BEGUN.fetch_add(1, Relaxed);
    if !draw {
        PASSES.fetch_add(1, Relaxed);
    }
}

/// Marks the beginning of a range in the open list at `list` (an
/// `ID3D12GraphicsCommandList`): pass `name`'s, or with [`DRAW`] the draw's
/// of that number. For a list that found the capture [`live`].
pub(crate) fn push(list: *mut c_void, name: u32) {
    let mut text = [0u8; NAME];
    let length = if name & DRAW != 0 {
        let mut rest = &mut text[..NAME - 1];
        let _ = write!(rest, "#{}", name & !DRAW);
        NAME - 1 - rest.len()
    } else {
        crate::gpuprof::name(name, &mut text[..NAME - 1])
    };
    let mut p = Push::new();
    (p.on, p.name, p.name_bytes) = (list, text.as_ptr().cast(), length);
    // SAFETY: the library's `NVPW_D3D12_Profiler_CommandList_PushRange`,
    // looked up when the capture was made, with its own structure; an open
    // list no other thread records into, and a terminated name.
    unsafe {
        let call: unsafe extern "C" fn(*mut Push) -> u32 = std::mem::transmute(PUSH.load(Relaxed));
        call(&mut p);
    }
}

/// Marks the end of the range begun last in the open list at `list`.
pub(crate) fn pop(list: *mut c_void) {
    let mut p = On::new();
    p.on = list;
    // SAFETY: as [`push`], `NVPW_D3D12_Profiler_CommandList_PopRange`.
    unsafe {
        let call: unsafe extern "C" fn(*mut On) -> u32 = std::mem::transmute(POP.load(Relaxed));
        call(&mut p);
    }
}

/// A frame ended (`crate::perf::frame`, on the present's thread). While no
/// capture is asked for, one load.
#[inline]
pub(crate) fn frame() {
    if STATE.load(Relaxed) != IDLE {
        advance();
    }
}

#[cold]
fn advance() {
    match STATE.load(Relaxed) {
        // The frame between two ends is counted whole.
        COUNT => {
            let (begun, passes) = (BEGUN.swap(0, Relaxed), PASSES.swap(0, Relaxed));
            if COUNTED.fetch_add(1, Relaxed) == 1 {
                MARKS.store(false, Relaxed);
                MOST[0].store(passes, Relaxed);
                MOST[1].store(begun, Relaxed);
                STATE.store(PREPARE, Relaxed);
            }
        }
        READY | RUN => {
            let mut held = capture();
            let Some(capture) = held.as_mut() else { return };
            // The library's calls to the queue go behind every call of the
            // frame's that still waits in the line.
            crate::calls::drain();
            if capture.frame() {
                STATE.store(DONE, Relaxed);
            }
        }
        _ => {}
    }
}

/// Has the capture made for the frame just counted, with the library and
/// its name for the card (the sampler's, whose session has ended).
pub(super) fn prepare(library: Library, chip: *const c_char) {
    STATE.store(PREPARING, Relaxed);
    let chip = chip as usize;
    let made = std::thread::Builder::new().name("larp-ranges".into()).spawn(move || {
        below();
        match Capture::new(library, chip as *const c_char) {
            Ok(made) => {
                let (passes, draws) = (&made.parts[0], &made.parts[1]);
                println!(
                    "perf           range capture: {} values in {} passes of the card's counters; the frame and its passes over {} frames (room for {} ranges, {} MB), then the draws over {} (room for {}, {} MB)",
                    made.names.len(),
                    made.passes,
                    passes.frames,
                    passes.most,
                    passes.bytes() >> 20,
                    draws.frames,
                    draws.most,
                    draws.bytes() >> 20
                );
                *capture() = Some(made);
                STATE.store(READY, Relaxed);
            }
            Err(why) => {
                println!("perf           range capture: not taken: {why}");
                STATE.store(DONE, Relaxed);
            }
        }
    });
    if made.is_err() {
        STATE.store(DONE, Relaxed);
    }
}

/// Has the capture that is over written beside the sampler's file at
/// `beside`, if one was taken.
pub(super) fn write(beside: &Path) {
    let Some(taken) = capture().take() else {
        STATE.store(IDLE, Relaxed);
        return;
    };
    let (passes, draws) = (&taken.parts[0], &taken.parts[1]);
    if let Some(why) = &passes.failed {
        println!("perf           range capture: not taken: {why}");
        STATE.store(IDLE, Relaxed);
        return;
    }
    if let Some(why) = &draws.failed {
        println!("perf           range capture: its draws are not taken, its passes are: {why}");
    }
    STATE.store(WRITE, Relaxed);
    // (`perf-<date>-<time>.hw.bin`: both of its extensions go.)
    let path = beside.with_extension("").with_extension(format!("ranges-{}.bin", WRITTEN.fetch_add(1, Relaxed) + 1));
    println!(
        "perf           range capture: its frames are done, {} of the passes and {} of the draws (the library's sessions took {} and {} MiB, and the card was {} and {} passes behind at most); its file is being written, which takes a minute or two: keep the game open until it says taken",
        passes.begun.len(),
        draws.begun.len(),
        passes.session_mb,
        draws.session_mb,
        passes.behind,
        draws.behind
    );
    let _ = std::thread::Builder::new().name("larp-ranges".into()).spawn(move || {
        below();
        let began = std::time::Instant::now();
        match taken.write(&path) {
            Ok(ranges) => println!("perf           range capture: taken, {ranges} ranges in {} s: {}", began.elapsed().as_secs(), path.display()),
            Err(why) => println!("perf           range capture: not taken: {why}"),
        }
        STATE.store(IDLE, Relaxed);
    });
}

/// This thread runs below the title's and the layer's.
fn below() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
    // SAFETY: pseudo-handle of the current thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
}

/// What the system has committed and what it may commit yet, MiB.
fn commit() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data with its length set, which the call fills in.
    let status = unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut status);
        status
    };
    ((status.ullTotalPageFile - status.ullAvailPageFile) >> 20, status.ullAvailPageFile >> 20)
}

/// A frame's pass begins on `queue`, with the frame's range.
fn pass(library: Library, queue: *mut c_void) -> Result<(), String> {
    let mut p = On::new();
    p.on = queue;
    library.call(c"NVPW_D3D12_Profiler_Queue_BeginPass", &mut p)?;
    let mut p = Push::new();
    (p.on, p.name, p.name_bytes) = (queue, c"frame".as_ptr(), 5);
    library.call(c"NVPW_D3D12_Profiler_Queue_PushRange", &mut p)
}

/// A part of a capture: a session of the library's that takes some depths
/// of the ranges, with what the library was given for it and gave back.
struct Part {
    /// The least depth it takes, and how many.
    least: u16,
    levels: u16,
    /// The frames it takes: the configuration's passes at each depth.
    frames: usize,
    /// The counters of every range, as the library keeps them, and what it
    /// needs beside to fill them in.
    image: Vec<u8>,
    decode: Vec<u8>,
    /// The bytes of a pass's marks, and the ranges a pass may have.
    trace_bytes: usize,
    most: usize,
    /// The session began, and the system's commit grew by so many MiB as
    /// it did; the frame it began in, the ranges begun in each frame sent,
    /// and whether the library has every pass.
    began: bool,
    session_mb: u32,
    first: u64,
    begun: Vec<u32>,
    submitted: bool,
    /// Passes the card handed back, the most it was behind by after a
    /// frame's, and the frames waited for the last.
    decoded: usize,
    behind: usize,
    waited: u32,
    /// Ranges and bytes of marks the library dropped.
    dropped: (usize, usize),
    /// The card handed back every pass; or why the part was given up.
    taken: bool,
    failed: Option<String>,
}

impl Part {
    /// A part that takes `levels` depths from `least` on, with room for
    /// `most` ranges in a frame, for the configuration of `passes` passes
    /// whose counters `prefix` names.
    fn new(library: Library, prefix: &[u8], passes: usize, (least, levels): (u16, u16), most: usize) -> Result<Part, String> {
        let mut options = ImageOptions::new();
        (options.prefix, options.prefix_bytes) = (prefix.as_ptr(), prefix.len());
        (options.ranges, options.nodes, options.name_bytes) = (most as u32, 2 * most as u32, NAME as u32);
        let mut p = ImageSize::new();
        (p.options_bytes, p.options) = (options.size, &raw const options);
        library.call(c"NVPW_D3D12_Profiler_CounterDataImage_CalculateSize", &mut p)?;
        let mut image = vec![0u8; p.bytes];
        let mut p = ImageInit::new();
        (p.options_bytes, p.options, p.bytes, p.image) = (options.size, &raw const options, image.len(), image.as_mut_ptr());
        library.call(c"NVPW_D3D12_Profiler_CounterDataImage_Initialize", &mut p)?;
        let mut p = DecodeSize::new();
        (p.bytes, p.image) = (image.len(), image.as_mut_ptr());
        library.call(c"NVPW_D3D12_Profiler_CounterDataImage_CalculateScratchBufferSize", &mut p)?;
        let mut decode = vec![0u8; p.scratch_bytes];
        let mut p = DecodeInit::new();
        (p.bytes, p.image, p.scratch_bytes, p.scratch) = (image.len(), image.as_mut_ptr(), decode.len(), decode.as_mut_ptr());
        library.call(c"NVPW_D3D12_Profiler_CounterDataImage_InitializeScratchBuffer", &mut p)?;
        let mut trace = TraceSize::new();
        (trace.ranges, trace.name_bytes) = (most, NAME);
        library.call(c"NVPW_D3D12_Profiler_CalcTraceBufferSize", &mut trace)?;
        Ok(Part {
            least,
            levels,
            frames: passes * usize::from(levels),
            image,
            decode,
            trace_bytes: trace.bytes,
            most,
            began: false,
            session_mb: 0,
            first: 0,
            begun: Vec::new(),
            submitted: false,
            decoded: 0,
            behind: 0,
            waited: 0,
            dropped: (0, 0),
            taken: false,
            failed: None,
        })
    }

    /// The bytes kept for it here (the library's session has its own).
    fn bytes(&self) -> usize {
        self.image.len() + self.decode.len()
    }
}

/// A capture: its parts, and what they share.
struct Capture {
    /// The card's metrics as the range profiler has them.
    all: Catalogue,
    /// The graphics queue.
    queue: ID3D12CommandQueue,
    /// The card's configuration for its counters, and what the parts'
    /// images were made for and may still read.
    config: Vec<u8>,
    _prefix: Vec<u8>,
    /// The configuration's passes: a part takes so many frames for each
    /// of its depths.
    passes: usize,
    /// The values taken, as the evaluator is asked for them, and their
    /// names; and the metrics the profiler takes in no pass.
    requests: Vec<EvalRequest>,
    names: Vec<String>,
    left_out: Vec<String>,
    /// The parts ([`PARTS`]), and the one that runs.
    parts: Vec<Part>,
    at: usize,
}

// SAFETY: the queue is free-threaded, and the evaluator is used by one
// thread at a time: the one that holds the capture.
unsafe impl Send for Capture {}

impl Capture {
    fn new(library: Library, chip: *const c_char) -> Result<Capture, String> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        let host = crate::host::host().ok_or("no card")?;
        let queue = host.card_queues()[0].clone();
        let raw = queue.as_raw();
        for (name, to) in [(c"NVPW_D3D12_Profiler_CommandList_PushRange", &PUSH), (c"NVPW_D3D12_Profiler_CommandList_PopRange", &POP)] {
            // SAFETY: a loaded module and a terminated name.
            let call = unsafe { GetProcAddress(library.0 as _, name.as_ptr().cast()) }.ok_or_else(|| format!("the library has no {}", name.to_string_lossy()))?;
            to.store(call as usize, Relaxed);
        }
        // The counters the range profiler has on this queue.
        let mut p = QueueAvailability::new();
        p.queue = raw;
        library.call(c"NVPW_D3D12_Profiler_Queue_GetCounterAvailability", &mut p)?;
        let mut availability = vec![0u8; p.bytes];
        p.image = availability.as_mut_ptr();
        library.call(c"NVPW_D3D12_Profiler_Queue_GetCounterAvailability", &mut p)?;
        let all = Catalogue::new(library, chip, availability, c"NVPW_D3D12_MetricsEvaluator_CalculateScratchBufferSize", c"NVPW_D3D12_MetricsEvaluator_Initialize")?;

        // One configuration of every metric, in as many passes as the
        // library makes of it: every range is taken once in each.
        let order: Vec<usize> = (0..all.metrics.len()).collect();
        let mut placed = vec![false; all.metrics.len()];
        let made = all.configuration(c"NVPW_D3D12_RawCounterConfig_Create", PROFILER, &order, &mut placed, false)?.ok_or("the range profiler takes none of the card's metrics")?;

        // Room for twice the ranges of the frame counted: the title records
        // a frame's lists ahead of the frame's end, so that every other
        // frame begins nearly two frames' ranges and the next nearly none.
        let mut parts = Vec::new();
        for (&depths, counted) in PARTS.iter().zip(&MOST) {
            parts.push(Part::new(library, &made.prefix, made.passes, depths, counted.load(Relaxed) as usize * 2 + 1024)?);
        }

        Ok(Capture {
            queue,
            config: made.image,
            _prefix: made.prefix,
            passes: made.passes,
            requests: made.values.iter().map(|&v| all.requests[v as usize]).collect(),
            names: made.values.iter().map(|&v| all.names[v as usize].clone()).collect(),
            left_out: (0..all.metrics.len()).filter(|&m| !placed[m]).map(|m| all.metrics[m].name.clone()).collect(),
            all,
            parts,
            at: 0,
        })
    }

    /// A frame ended: the part that runs begins or goes a pass on, and
    /// when the card has handed back its last pass its session ends and
    /// the next part begins with the frame after. True: the capture is
    /// over, with every part or because one was given up.
    fn frame(&mut self) -> bool {
        let stepped = if self.parts[self.at].began { self.step() } else { self.begin().map(|()| false) };
        if stepped == Ok(false) {
            return false;
        }
        MARKS.store(false, Relaxed);
        let part = &mut self.parts[self.at];
        if part.began {
            let mut p = End::new();
            (p.queue, p.timeout) = (self.queue.as_raw(), u32::MAX);
            let _ = self.all.library.call(c"NVPW_D3D12_Profiler_Queue_EndSession", &mut p);
        }
        if let Err(why) = stepped {
            part.failed = Some(why);
            return true;
        }
        part.taken = true;
        self.at += 1;
        self.at == self.parts.len()
    }

    /// Begins the library's session on the queue for the part that runs,
    /// with the thread that waits on the card for it until the session
    /// ends, and the first frame's pass.
    fn begin(&mut self) -> Result<(), String> {
        let (library, queue) = (self.all.library, self.queue.as_raw());
        let part = &mut self.parts[self.at];
        let mut p = Begin::new();
        (p.queue, p.traces, p.trace_bytes, p.ranges, p.launches) = (queue, TRACES, part.trace_bytes, part.most, part.most);
        let (before, left) = commit();
        // (What the driver takes for the session is not ours to see but in
        // what the system has committed; a session it has no memory for
        // fails as an error of its own, with no reason.)
        library.call(c"NVPW_D3D12_Profiler_Queue_BeginSession", &mut p).map_err(|why| format!("{why}, where the system could commit {left} MiB more"))?;
        part.session_mb = commit().0.saturating_sub(before) as u32;
        part.began = true;
        part.first = crate::prof::frame_now();
        // (After the addresses of the library's calls: [`live`].)
        STATE.store(RUN, Release);
        let at = queue as usize;
        // (An exception to the rule against threads in AGENTS.md: the
        // library's, for the seconds a part runs.)
        std::thread::Builder::new()
            .name("larp-ranges".into())
            .spawn(move || {
                let mut p = Service::new();
                (p.queue, p.timeout) = (at as *mut c_void, u32::MAX);
                let _ = library.call(c"NVPW_D3D12_Queue_ServicePendingGpuOperations", &mut p);
            })
            .map_err(|e| format!("no thread for the library: {e}"))?;
        let mut p = SetConfig::new();
        (p.queue, p.config, p.config_bytes) = (queue, self.config.as_ptr(), self.config.len());
        (p.least, p.levels, p.level) = (part.least, part.levels, part.least);
        library.call(c"NVPW_D3D12_Profiler_Queue_SetConfig", &mut p)?;
        BEGUN.store(0, Relaxed);
        pass(library, queue)?;
        // (A draw is the third depth.)
        DRAWS.store(part.least + part.levels > 3, Relaxed);
        MARKS.store(true, Relaxed);
        Ok(())
    }

    /// A frame ended: its pass ends, what the card has finished of the
    /// passes sent is taken, and the next begins. True: the library has
    /// every pass of the part.
    fn step(&mut self) -> Result<bool, String> {
        let (library, queue) = (self.all.library, self.queue.as_raw());
        let part = &mut self.parts[self.at];
        if !part.submitted {
            part.begun.push(BEGUN.swap(0, Relaxed));
            let mut p = On::new();
            p.on = queue;
            library.call(c"NVPW_D3D12_Profiler_Queue_PopRange", &mut p)?;
            let mut p = PassEnd::new();
            p.queue = queue;
            library.call(c"NVPW_D3D12_Profiler_Queue_EndPass", &mut p)?;
            // The library says when it has every pass of every depth.
            if p.all != 0 {
                part.submitted = true;
                MARKS.store(false, Relaxed);
            }
        } else {
            part.waited += 1;
        }
        loop {
            let mut p = Decode::new();
            (p.queue, p.bytes, p.image) = (queue, part.image.len(), part.image.as_mut_ptr());
            (p.scratch_bytes, p.scratch) = (part.decode.len(), part.decode.as_mut_ptr());
            library.call(c"NVPW_D3D12_Profiler_Queue_DecodeCounters", &mut p)?;
            part.dropped.0 += p.ranges_dropped;
            part.dropped.1 += p.bytes_dropped;
            part.decoded += usize::from(p.one);
            if p.all != 0 {
                return Ok(true);
            }
            if p.one == 0 {
                break;
            }
        }
        part.behind = part.behind.max(part.begun.len().saturating_sub(part.decoded));
        if !part.submitted {
            if part.begun.len() > 2 * part.frames {
                return Err(format!("the library takes more than the {} frames it said", part.frames));
            }
            pass(library, queue)?;
        } else if part.waited > PATIENCE {
            return Err(format!("the card handed back {} of {} passes", part.decoded, part.begun.len()));
        }
        Ok(false)
    }

    /// Works out every value of every range of the parts taken and writes
    /// the file at `path`: the ranges written.
    fn write(&self, path: &Path) -> Result<usize, String> {
        let library = self.all.library;
        let mut out = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let text = |out: &mut std::io::BufWriter<std::fs::File>, name: &[u8]| {
            let _ = out.write_all(&(name.len() as u16).to_le_bytes());
            let _ = out.write_all(name);
        };
        let _ = out.write_all(b"LARPRNG2");
        for names in [&self.names, &self.left_out] {
            let _ = out.write_all(&(names.len() as u32).to_le_bytes());
            for name in names {
                text(&mut out, name.as_bytes());
            }
        }
        let _ = out.write_all(&(self.passes as u32).to_le_bytes());
        let _ = out.write_all(&(self.parts.len() as u32).to_le_bytes());
        let mut values = vec![0.0f64; self.requests.len()];
        let mut names: Vec<*const c_char> = Vec::new();
        let mut written = 0;
        for part in &self.parts {
            let _ = out.write_all(&part.least.to_le_bytes());
            let _ = out.write_all(&part.levels.to_le_bytes());
            text(&mut out, if part.taken { "" } else { part.failed.as_deref().unwrap_or("not begun") }.as_bytes());
            if !part.taken {
                continue;
            }
            let mut p = Attributes::new();
            (p.evaluator, p.image, p.bytes) = (self.all.evaluator, part.image.as_ptr(), part.image.len());
            library.call(c"NVPW_MetricsEvaluator_SetDeviceAttributes", &mut p)?;
            let mut count = Count::new();
            count.image = part.image.as_ptr();
            library.call(c"NVPW_CounterData_GetNumRanges", &mut count)?;
            let _ = out.write_all(&part.session_mb.to_le_bytes());
            let _ = out.write_all(&(part.behind as u32).to_le_bytes());
            let _ = out.write_all(&part.first.to_le_bytes());
            let _ = out.write_all(&(part.dropped.0 as u32).to_le_bytes());
            let _ = out.write_all(&(part.dropped.1 as u64).to_le_bytes());
            let _ = out.write_all(&(part.begun.len() as u32).to_le_bytes());
            for begun in &part.begun {
                let _ = out.write_all(&begun.to_le_bytes());
            }
            let _ = out.write_all(&(count.ranges as u32).to_le_bytes());
            for range in 0..count.ranges {
                let mut d = Descriptions::new();
                (d.image, d.range) = (part.image.as_ptr(), range);
                library.call(c"NVPW_CounterData_GetRangeDescriptions", &mut d)?;
                names.resize(d.count, std::ptr::null());
                d.names = names.as_mut_ptr();
                library.call(c"NVPW_CounterData_GetRangeDescriptions", &mut d)?;
                let _ = out.write_all(&[d.count as u8]);
                for &name in &names[..d.count] {
                    // SAFETY: a terminated name of the library's, in the image.
                    text(&mut out, unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes());
                }
                let mut p = Evaluate::new();
                (p.evaluator, p.requests, p.count) = (self.all.evaluator, self.requests.as_ptr(), self.requests.len());
                (p.request_bytes, p.stride) = (EVAL_REQUEST_BYTES, std::mem::size_of::<EvalRequest>());
                (p.image, p.image_bytes, p.range, p.values) = (part.image.as_ptr(), part.image.len(), range, values.as_mut_ptr());
                library.call(c"NVPW_MetricsEvaluator_EvaluateToGpuValues", &mut p)?;
                for &v in &values {
                    let _ = out.write_all(&(v as f32).to_le_bytes());
                }
            }
            written += count.ranges;
        }
        out.flush().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(written)
    }
}
