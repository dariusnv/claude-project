//! The pass profiler: what each of the title's passes cost on the card, in
//! every frame of a session, written beside the frame log (`crate::perf`) as
//! `perf-<date>-<time>.gpu.bin`. The owner asked for it, so it is, with the
//! frame log and the spike profiler (`crate::prof`), an exception to the rule
//! against statistics in AGENTS.md. `tools/gpuprof.py` reads the file and
//! compares two sessions pass by pass.
//!
//! A pass is the work a list records with pipelines of one name: a pipeline
//! is named by its pixel program, else its compute program, else its first
//! stage ([`pass_of`]; the title's containers carry their programs' names),
//! and the layer's own work by [`OWN`]. Where a list's pass changes
//! (`HostList::pass`, at a draw's or dispatch's bind) the card's timestamp
//! goes into the list; a pass's time is the time between its timestamp and
//! the next, so it holds the work the card was still doing for the pass
//! before. Nothing else is on the recording thread's way: a draw of the pass
//! the list is in costs one load and one compare, a change of pass one
//! captured command (`crate::record::Command::Stamp`), and neither a lock
//! nor an allocation.
//!
//! The timestamps come from a ring of [`SLOTS`] queries, taken by the lists
//! [`BLOCK`] at a time: a list writes into its block's slots in order, ends
//! the block with a timestamp of no pass, and resolves it into a read-back
//! buffer. Which pass a slot's timestamp begins is kept beside it
//! ([`Stamps::pass`]), and what a block holds in its head ([`Stamps::head`]),
//! all written by the thread that records and read by the frame log's
//! thread, which sums each frame's blocks as they come back ([`Passes`]).
//!
//! The file: `LARPGPU1`, the timestamps' ticks per second, then records,
//! each a byte of kind and four of length. Per frame the card's time (from
//! its first list's start to its last one's end, the time lists ran, and the
//! time two of them ran at once on the two queues); every second each pass's
//! time over the frames in it; and for each late frame (the spike profiler's
//! rule) its passes in full.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Timestamps a list takes at a time, the last of them the block's end.
pub(crate) const BLOCK: u32 = 32;
/// Blocks in the ring (a power of two): about a second of them in play.
const BLOCKS: u32 = 1 << 14;
const SLOTS: u32 = BLOCK * BLOCKS;
/// A list that takes no timestamps.
pub(crate) const NO_BLOCK: u32 = u32::MAX;
/// The pass of a timestamp that only ends the one before.
pub(crate) const END: u32 = u32::MAX;
/// The pass of a list's work before its first named pass (barriers, copies,
/// clears).
pub(crate) const UNNAMED: u32 = 0;

/// The layer's own passes, numbered from 1 in this order.
pub(crate) const OWN: [&str; 3] = ["larp:upscaler", "larp:ray-tracing structures", "larp:sharpen"];
pub(crate) const UPSCALER: u32 = 1;
pub(crate) const STRUCTURES: u32 = 2;
pub(crate) const SHARPEN: u32 = 3;

/// The owner's setting (`gpu_profiler`), and whether the frame log runs.
static ASKED: AtomicBool = AtomicBool::new(false);
static LOGGED: AtomicBool = AtomicBool::new(false);
static RUNS: AtomicBool = AtomicBool::new(false);

/// The owner's setting: whether passes are timed.
pub fn ask(on: bool) {
    ASKED.store(on, Relaxed);
    RUNS.store(on && LOGGED.load(Relaxed), Relaxed);
}

/// The owner's setting as it stands.
pub(crate) fn asked() -> bool {
    ASKED.load(Relaxed)
}

/// Whether lists opened now take timestamps.
#[inline]
pub(crate) fn runs() -> bool {
    RUNS.load(Relaxed)
}

/// The passes' names, a pass's number its place; [`UNNAMED`] first, then
/// [`OWN`].
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn names() -> std::sync::MutexGuard<'static, Vec<String>> {
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if names.is_empty() {
        names.push("(unnamed)".to_owned());
        names.extend(OWN.iter().map(|&n| n.to_owned()));
    }
    names
}

/// The pass of a pipeline with these `(stage, program name, hash)`: named
/// by its pixel program, else its compute program, else its first; by stage
/// and hash where the container has no name. Where pipelines are made.
pub(crate) fn pass_of<'a>(stages: impl Iterator<Item = (&'a str, Option<&'a str>, &'a str)>) -> u32 {
    let mut best: Option<(u8, String)> = None;
    for (stage, program, hash) in stages {
        let rank = match stage {
            "pixel" => 0,
            "compute" => 1,
            _ => 2,
        };
        if best.as_ref().is_none_or(|b| rank < b.0) {
            best = Some((rank, program.map_or_else(|| format!("{stage}:{hash}"), str::to_owned)));
        }
    }
    let Some((_, name)) = best else { return UNNAMED };
    let mut names = names();
    match names.iter().position(|n| *n == name) {
        Some(at) => at as u32,
        None => {
            names.push(name);
            names.len() as u32 - 1
        }
    }
}

/// The ring: the queries, the read-back buffer the lists resolve them into
/// (mapped), the pass each slot's timestamp begins, and each block's head:
/// bit 0 closed, bits 1 to 7 its timestamps, bits 8 to 39 the frame it was
/// opened in, bits 40 up its number (to tell a block from the next to take
/// its place).
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    data: usize,
    frequency: u64,
    pass: Box<[AtomicU32]>,
    head: Box<[AtomicU64]>,
}

// SAFETY: D3D12 objects are free-threaded; `data` is the mapped buffer's
// address: a block's slots are zeroed by the list that takes it and read by
// the frame log's thread once the list's resolve came back.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
/// Blocks taken so far.
static NEXT: AtomicU32 = AtomicU32::new(0);

fn stamps() -> Option<&'static Stamps> {
    STAMPS.get_or_init(make).as_ref()
}

fn make() -> Option<Stamps> {
    let host = crate::host::host()?;
    let frequency = host.timestamp_frequency()?;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = crate::host::buffer_desc(u64::from(SLOTS) * 8, D3D12_RESOURCE_FLAG_NONE);
    // SAFETY: plain object creation; the read-back buffer stays mapped.
    unsafe {
        host.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: SLOTS, NodeMask: 0 }, &mut heap)
            .and_then(|()| {
                host.device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            })
            .and_then(|()| back.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
            .ok()?;
    }
    Some(Stamps {
        heap: heap?,
        back: back?,
        data: data as usize,
        frequency,
        pass: (0..SLOTS).map(|_| AtomicU32::new(0)).collect(),
        head: (0..BLOCKS).map(|_| AtomicU64::new(0)).collect(),
    })
}

/// A list's place in the ring: its block's number ([`NO_BLOCK`] for none),
/// the timestamps it has in it, and the pass it is in. Written by the
/// thread that records the list.
pub(crate) struct OnList {
    pub(crate) block: AtomicU32,
    pub(crate) used: AtomicU32,
    pub(crate) pass: AtomicU32,
}

impl OnList {
    pub(crate) const fn new() -> Self {
        Self { block: AtomicU32::new(NO_BLOCK), used: AtomicU32::new(0), pass: AtomicU32::new(UNNAMED) }
    }
}

/// A block for a list opened now, its slots emptied (zero is a timestamp
/// not come back); [`NO_BLOCK`] without the ring.
pub(crate) fn block() -> u32 {
    let Some(s) = stamps() else { return NO_BLOCK };
    let mut n = NEXT.fetch_add(1, Relaxed);
    if n == NO_BLOCK {
        n = NEXT.fetch_add(1, Relaxed);
    }
    let at = n % BLOCKS;
    s.head[at as usize].store(u64::from(n) << 40 | u64::from(crate::prof::frame_now() as u32) << 8, Relaxed);
    // SAFETY: the block's slots, inside the mapped buffer.
    unsafe { std::ptr::write_bytes((s.data as *mut u64).add((at * BLOCK) as usize), 0, BLOCK as usize) };
    n
}

/// The slot of timestamp `used` of block `n`, which begins `pass`.
pub(crate) fn slot(n: u32, used: u32, pass: u32) -> u32 {
    let slot = n % BLOCKS * BLOCK + used;
    if let Some(Some(s)) = STAMPS.get() {
        s.pass[slot as usize].store(pass, Relaxed);
    }
    slot
}

/// Block `n` has its `used` timestamps and its resolve recorded.
pub(crate) fn closed(n: u32, used: u32) {
    if let Some(Some(s)) = STAMPS.get() {
        s.head[(n % BLOCKS) as usize].fetch_or(u64::from(used) << 1 | 1, Relaxed);
    }
}

/// Records the card's timestamp into `slot`.
pub(crate) fn stamp(list: &ID3D12GraphicsCommandList, slot: u32) {
    let Some(Some(s)) = STAMPS.get() else { return };
    // SAFETY: an open list; a query of our heap.
    unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot) };
}

/// Records the resolve of block `n`'s first `used` timestamps into the
/// read-back buffer.
pub(crate) fn resolve(list: &ID3D12GraphicsCommandList, n: u32, used: u32) {
    let Some(Some(s)) = STAMPS.get() else { return };
    let first = n % BLOCKS * BLOCK;
    // SAFETY: an open list; queries of our heap written earlier in it; the
    // buffer is in the copy destination's state for good (a read-back one)
    // and has room for every slot.
    unsafe { list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, first, used, &s.back, u64::from(first) * 8) };
}

/// A frame's sums until its blocks have come back.
struct Frame {
    index: u64,
    /// Seconds into the session at its end, and its time, once its row came.
    row: Option<(f64, f64)>,
    late: bool,
    /// Per pass: ticks and ranges.
    passes: HashMap<u32, (u64, u32)>,
    /// When each of its blocks began and ended.
    spans: Vec<(u64, u64)>,
}

/// A pass over a second: the frames it ran in, its ranges, its ticks and
/// the most in one frame.
#[derive(Default, Clone, Copy)]
struct Second {
    frames: u32,
    ranges: u32,
    ticks: u64,
    most: u64,
}

/// Frames after a frame's end at which it is written: its lists have run
/// by then.
const SETTLE: u64 = 6;

const NAME: u8 = 1;
const FRAME: u8 = 2;
const SECOND: u8 = 3;
const LATE: u8 = 4;

/// The writer of the file; on the frame log's thread.
pub(crate) struct Passes {
    out: Option<std::io::BufWriter<std::fs::File>>,
    /// The next block to look at, and those looked at and not come back.
    cursor: u32,
    pending: Vec<u32>,
    frames: VecDeque<Frame>,
    named: usize,
    second: HashMap<u32, Second>,
    second_frames: u32,
    second_from: f64,
    /// Blocks let go without their timestamps since the last frame written.
    lost: u32,
    record: Vec<u8>,
}

impl Passes {
    /// The file beside the frame log at `csv`.
    pub(crate) fn new(csv: &Path) -> Self {
        LOGGED.store(true, Relaxed);
        RUNS.store(ASKED.load(Relaxed), Relaxed);
        Passes {
            out: std::fs::File::create(csv.with_extension("gpu.bin")).ok().map(std::io::BufWriter::new),
            cursor: NEXT.load(Relaxed),
            pending: Vec::new(),
            frames: VecDeque::new(),
            named: 0,
            second: HashMap::new(),
            second_frames: 0,
            second_from: 0.0,
            lost: 0,
            record: Vec::new(),
        }
    }

    pub(crate) fn flush(&mut self) {
        if let Some(out) = self.out.as_mut() {
            let _ = out.flush();
        }
    }

    fn frame(&mut self, index: u64) -> &mut Frame {
        let at = match self.frames.iter().position(|f| f.index >= index) {
            Some(at) if self.frames[at].index == index => at,
            at => {
                let at = at.unwrap_or(self.frames.len());
                self.frames.insert(at, Frame { index, row: None, late: false, passes: HashMap::new(), spans: Vec::new() });
                at
            }
        };
        &mut self.frames[at]
    }

    /// A frame of the log: frame `index`, ended `at` seconds into the
    /// session, `frame` ms long, late or not by the spike profiler's rule.
    pub(crate) fn row(&mut self, index: u64, at: f64, frame: f64, late: bool) {
        let Some(Some(s)) = STAMPS.get() else { return };
        let next = NEXT.load(Relaxed);
        while self.cursor != next {
            if self.cursor != NO_BLOCK {
                self.pending.push(self.cursor);
            }
            self.cursor = self.cursor.wrapping_add(1);
        }
        let mut pending = std::mem::take(&mut self.pending);
        pending.retain(|&n| !self.take(s, n, next));
        self.pending = pending;
        let f = self.frame(index);
        (f.row, f.late) = (Some((at, frame)), late);
        while self.frames.front().is_some_and(|f| f.index + SETTLE <= index) {
            let f = self.frames.pop_front().expect("looked at");
            // A frame from before the log's first row has no time to give.
            if let Some(row) = f.row {
                self.write(s, &f, row);
            }
        }
    }

    /// Sums block `n` if its timestamps came back; whether it is done with
    /// (also a block whose place another took, and one half the ring old).
    fn take(&mut self, s: &Stamps, n: u32, next: u32) -> bool {
        let at = (n % BLOCKS) as usize;
        let head = s.head[at].load(Relaxed);
        let old = next.wrapping_sub(n) > BLOCKS / 2;
        if head >> 40 != u64::from(n) & 0xff_ffff {
            return true;
        }
        let used = (head >> 1 & 0x7f) as usize;
        let data = (s.data as *const u64).wrapping_add(at * BLOCK as usize);
        let mut ticks = [0u64; BLOCK as usize];
        // SAFETY: the block's slots, inside the mapped buffer; the card
        // writes them only by the block's resolve.
        let back = head & 1 != 0 && used >= 2 && unsafe {
            for (k, t) in ticks[..used].iter_mut().enumerate() {
                *t = data.add(k).read_volatile();
            }
            ticks[used - 1] != 0
        };
        if !back {
            self.lost += u32::from(old);
            return old;
        }
        let ticks = &ticks[..used];
        // A list run twice, or late in a block taken again, reads out of order.
        if ticks.windows(2).any(|w| w[1] < w[0]) {
            self.lost += 1;
            return true;
        }
        let frame = self.frame(head >> 8 & 0xffff_ffff);
        frame.spans.push((ticks[0], ticks[used - 1]));
        for (k, w) in ticks.windows(2).enumerate() {
            let pass = s.pass[at * BLOCK as usize + k].load(Relaxed);
            let sum = frame.passes.entry(pass).or_default();
            sum.0 += w[1] - w[0];
            sum.1 += 1;
        }
        true
    }

    fn put(&mut self, kind: u8) {
        if let Some(out) = self.out.as_mut() {
            let _ = out.write_all(&[kind]);
            let _ = out.write_all(&(self.record.len() as u32).to_le_bytes());
            let _ = out.write_all(&self.record);
        }
        self.record.clear();
    }

    fn write(&mut self, s: &Stamps, f: &Frame, (at, frame): (f64, f64)) {
        if self.named == 0 {
            if let Some(out) = self.out.as_mut() {
                let _ = out.write_all(b"LARPGPU1");
                let _ = out.write_all(&s.frequency.to_le_bytes());
            }
            self.second_from = at;
        }
        // Names new since the last frame written.
        let new: Vec<String> = names()[self.named..].to_vec();
        for name in new {
            self.record.extend((self.named as u32).to_le_bytes());
            self.record.extend(name.as_bytes());
            self.named += 1;
            self.put(NAME);
        }
        let ms = |ticks: u64| (ticks as f64 * 1e3 / s.frequency as f64) as f32;
        // The card's time: from the first list's start to the last one's
        // end, the time lists ran, and the sum of their times (more than
        // that where two ran at once).
        let mut spans = f.spans.clone();
        spans.sort_unstable();
        let (mut ran, mut sum, mut open) = (0u64, 0u64, None::<(u64, u64)>);
        for &(from, to) in &spans {
            sum += to - from;
            open = match open {
                Some((a, b)) if from <= b => Some((a, b.max(to))),
                Some((a, b)) => {
                    ran += b - a;
                    Some((from, to))
                }
                None => Some((from, to)),
            };
        }
        if let Some((a, b)) = open {
            ran += b - a;
        }
        let whole = spans.first().map_or(0, |first| spans.iter().map(|s| s.1).max().unwrap_or(0) - first.0);
        self.record.extend((f.index as u32).to_le_bytes());
        self.record.extend(at.to_le_bytes());
        for v in [frame as f32, ms(whole), ms(ran), ms(sum)] {
            self.record.extend(v.to_le_bytes());
        }
        self.record.extend((spans.len() as u16).to_le_bytes());
        self.record.extend((std::mem::take(&mut self.lost).min(0xffff) as u16).to_le_bytes());
        self.put(FRAME);
        if f.late {
            self.record.extend((f.index as u32).to_le_bytes());
            for (&pass, &(ticks, ranges)) in &f.passes {
                self.record.extend(pass.to_le_bytes());
                self.record.extend(ranges.to_le_bytes());
                self.record.extend(ms(ticks).to_le_bytes());
            }
            self.put(LATE);
        }
        for (&pass, &(ticks, ranges)) in &f.passes {
            let second = self.second.entry(pass).or_default();
            second.frames += 1;
            second.ranges += ranges;
            second.ticks += ticks;
            second.most = second.most.max(ticks);
        }
        self.second_frames += 1;
        if at - self.second_from >= 1.0 {
            self.second_from = at;
            self.record.extend(at.to_le_bytes());
            self.record.extend(std::mem::take(&mut self.second_frames).to_le_bytes());
            for (pass, second) in self.second.drain() {
                self.record.extend(pass.to_le_bytes());
                self.record.extend(second.frames.to_le_bytes());
                self.record.extend(second.ranges.to_le_bytes());
                self.record.extend(ms(second.ticks).to_le_bytes());
                self.record.extend(ms(second.most).to_le_bytes());
            }
            self.put(SECOND);
        }
    }
}
