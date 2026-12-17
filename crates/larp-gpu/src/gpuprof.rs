//! The pass profiler: what each of the title's passes cost on the card, in
//! every frame of a session, written beside the frame log (`crate::perf`) as
//! `perf-<date>-<time>.gpu.bin`. The owner asked for it, so it is, with the
//! frame log and the spike profiler (`crate::prof`), an exception to the rule
//! against statistics in AGENTS.md. `tools/gpuprof.py` reads the file and
//! compares two sessions pass by pass.
//!
//! A pass is the work a list records with pipelines of one name: a pipeline
//! is named by its pixel program, else its compute program, else its first
//! stage ([`pass_of`]; the title's containers carry their programs' names).
//! The layer's own work has the names of [`OWN`] (`larp:`), in the title's
//! lists (`HostList::pass_own` around it) and in lists of its own, which
//! are timed whole ([`own`]); the title's copies, clears and resolves have
//! names of their own too (`game:`). Where a list's pass changes
//! (`HostList::pass`, at a draw's or dispatch's bind) the card's timestamp
//! goes into the list. The card takes a timestamp when it has finished all
//! the work before it (Microsoft's "Timing (Direct3D 12 Graphics)"), so the
//! time between a pass's timestamp and the next is the time its own work
//! took to finish. Nothing else is on the recording thread's way: a draw of
//! the pass the list is in costs one load and one compare, a change of pass
//! one captured command (`crate::record::Command::Stamp`), and neither a
//! lock nor an allocation.
//!
//! The timestamps come from a ring of [`SLOTS`] queries, taken by the lists
//! [`BLOCK`] at a time: a list writes into its block's slots in order, ends
//! the block with a timestamp of no pass, and resolves it into a read-back
//! buffer. Which pass a slot's timestamp begins is kept beside it
//! ([`Stamps::pass`]), and what a block holds in its head ([`Stamps::head`]),
//! all written by the thread that records and read by the frame log's
//! thread, which writes each block as it comes back ([`Passes`]). The copy
//! queue's lists take their timestamps from a heap of the copy queue's kind
//! with the same slots, where the card has one.
//!
//! When a closed list goes to its queue ([`sent`], from `crate::calls`, where
//! every call to a queue is made) its first block is told the time and the
//! queue: with the clocks' records that is what tells the card waiting for
//! the processor from the card waiting for itself.
//!
//! The file: `LARPGPU2`, the ticks per second of the timestamps of the
//! graphics, the compute and the copy queue (0: none), then records, each a
//! byte of kind and four of length:
//!
//! - 1, a pass's name: its number, the name.
//! - 2, a frame: its number, the seconds into the session at its end, the
//!   time-stamp counter there, its time, and of the lists opened in it the
//!   card's time (from the first one's start to the last one's end, the time
//!   lists ran, and the sum of their times, more where two ran at once on
//!   two queues; the copy queue's are left out of these three), their count
//!   and the blocks let go without their timestamps.
//! - 3, a second: each pass's time over the frames in it.
//! - 4, a late frame (the spike profiler's rule): its passes in full.
//! - 5, the blocks come back since the last such record, each: its number,
//!   its list's first block, the frame it was opened in, who recorded it
//!   ([`TITLE`], [`LAYER`], [`WHOLE`]), its queue plus one (0: not known),
//!   its ranges' count, the time-stamp counter when its list went to the
//!   queue (0: not known), its first timestamp, then per range its pass and
//!   its ticks.
//! - 6, the clocks, once a second: the time-stamp counter, the performance
//!   counter and the time-stamp counter again, the performance counter's
//!   ticks per second, then per queue with timestamps its number, its
//!   timestamp and the performance counter at the same moment
//!   (`GetClockCalibration`).

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Timestamps a list takes at a time, the last of them the block's end.
pub(crate) const BLOCK: u32 = 32;
/// Blocks in the ring (a power of two): a block is in play from its list's
/// opening until the list has run and the frame log's thread has read it, a
/// few frames; a frame takes one for each list and one more for every 31
/// changes of pass.
const BLOCKS: u32 = 1 << 16;
const SLOTS: u32 = BLOCK * BLOCKS;
/// A list that takes no timestamps.
pub(crate) const NO_BLOCK: u32 = u32::MAX;
/// The pass of a timestamp that only ends the one before.
pub(crate) const END: u32 = u32::MAX;
/// The pass of a list's work before its first named pass (the barriers
/// ahead of it).
pub(crate) const UNNAMED: u32 = 0;
/// In the pass a list keeps ([`OnList::pass`]): the list marks its ranges
/// for a range capture (`crate::nvperf::ranges`). No pass has such a
/// number, so every bind of the list comes to `HostList::pass_changed` and
/// begins a range of its own there.
pub(crate) const RANGED: u32 = 1 << 31;

/// The passes with names of their own, numbered from 1 in this order: the
/// layer's work (`larp:`), in the title's lists and in lists of its own,
/// then the title's work that is no draw and no dispatch (`game:`).
pub(crate) const OWN: [&str; 22] = [
    "larp:upscaler",
    "larp:ray-tracing structures",
    "larp:sharpen",
    "larp:present",
    "larp:frame generation",
    "larp:ray reconstruction inputs",
    "larp:depth twins",
    "larp:constant copies",
    "larp:alias copies",
    "larp:indirect arguments",
    "larp:texture uploads",
    "larp:buffer uploads",
    "larp:fills",
    "larp:copy back",
    "larp:card copies",
    "larp:card compare",
    "larp:card fetch",
    "larp:read back",
    "larp:sync",
    "game:copies",
    "game:clears",
    "game:resolves",
];
/// DLSS, and the pass that stands in for it.
pub(crate) const UPSCALER: u32 = 1;
/// Acceleration structures built and copied, with the passes that feed them.
pub(crate) const STRUCTURES: u32 = 2;
pub(crate) const SHARPEN: u32 = 3;
/// The present's list: the picture into the back buffer, the planes and
/// panels over it.
pub(crate) const PRESENT: u32 = 4;
/// Frame generation's copies and its own lists.
pub(crate) const GENERATION: u32 = 5;
/// The guides Ray Reconstruction is given, and the copies they are made of.
pub(crate) const RECONSTRUCTION: u32 = 6;
/// A depth texture and its twin given each other's contents.
pub(crate) const TWINS: u32 = 7;
/// Constants copied on the card into a list's own buffer.
pub(crate) const CONSTANTS: u32 = 8;
/// A placed texture given what the one it shares memory with holds.
pub(crate) const ALIASES: u32 = 9;
/// A dispatch's record split for the host.
pub(crate) const INDIRECT: u32 = 10;
/// Textures' bytes sent up ahead of a submission.
pub(crate) const TEXTURE_UPLOADS: u32 = 11;
/// Buffers' bytes sent up ahead of a submission, most on the copy queue.
pub(crate) const BUFFER_UPLOADS: u32 = 12;
/// A list's prelude: the fills done on the card.
pub(crate) const FILLS: u32 = 13;
/// The list behind a submission: what it wrote, copied for the title to
/// read.
pub(crate) const COPY_BACK: u32 = 14;
/// Host copies in the card's memory brought up to date and hashed, and
/// the copies between them.
pub(crate) const CARD_COPIES: u32 = 15;
/// The compare of those copies behind a submission's lists.
pub(crate) const CARD_COMPARE: u32 = 16;
/// What the compare flagged, fetched.
pub(crate) const CARD_FETCH: u32 = 17;
/// A texture read back at once.
pub(crate) const READ_BACK: u32 = 18;
/// The title's wait for earlier work, in a list of its own.
pub(crate) const SYNC: u32 = 19;
pub(crate) const GAME_COPIES: u32 = 20;
pub(crate) const GAME_CLEARS: u32 = 21;
pub(crate) const GAME_RESOLVES: u32 = 22;

/// Who records a block's list: a title's list, a list of the layer's own
/// with passes in it, or one of the layer's own timed whole ([`own`]).
pub(crate) const TITLE: u8 = 0;
pub(crate) const LAYER: u8 = 1;
pub(crate) const WHOLE: u8 = 2;

/// In a list's first block's `info`: the list was opened again without
/// having gone to a queue.
const NOT_SENT: u32 = 1 << 16;

/// Closed lists that wait for their call to a queue at a time, at most (a
/// power of two): every list the layer has open or sent.
const WAITING: usize = 1 << 13;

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

/// Pass `id`'s name into `into`, cut where it is longer: its length. For a
/// range capture's ranges.
pub(crate) fn name(id: u32, into: &mut [u8]) -> usize {
    let names = names();
    let name = names.get(id as usize).map_or("(unnamed)", String::as_str).as_bytes();
    let length = name.len().min(into.len());
    into[..length].copy_from_slice(&name[..length]);
    length
}

/// As the keyboard is polled: a press of F8 takes a range capture
/// (`crate::nvperf::ranges`), every counter of the card's for each pass and
/// draw of a frame. `held` says whether the key is down, and is asked only
/// where a capture can be taken; while none can, one load.
#[inline]
pub fn capture_key(held: impl FnOnce() -> bool) {
    if crate::nvperf::ranges::armed() {
        crate::nvperf::ranges::key(held());
    }
}

/// The ring: the queries, the read-back buffer the lists resolve them into
/// (mapped), the pass each slot's timestamp begins, and each block's head:
/// bit 0 closed, bits 1 to 7 its timestamps, bits 8 to 39 the frame it was
/// opened in, bits 40 up its number (to tell a block from the next to take
/// its place).
struct Stamps {
    heap: ID3D12QueryHeap,
    /// The copy queue's lists' queries, as many: `None` where the card
    /// takes no timestamps on a copy queue.
    copy_heap: Option<ID3D12QueryHeap>,
    back: ID3D12Resource,
    data: usize,
    /// The graphics, the compute and the copy queue, as the file numbers
    /// them, and their timestamps' ticks per second (0: none).
    queues: [ID3D12CommandQueue; 3],
    frequency: [u64; 3],
    pass: Box<[AtomicU32]>,
    head: Box<[AtomicU64]>,
    /// Per block, the first block of its list: a list with more changes of
    /// pass than a block holds takes several.
    first: Box<[AtomicU32]>,
    /// Per block, who records it (bits 0 to 7); and of a list's first
    /// block, the queue the list went to plus one (bits 8 to 15).
    info: Box<[AtomicU32]>,
    /// Per block that is a list's first: the time-stamp counter when the
    /// list's call to its queue was made (0: not yet).
    sent: Box<[AtomicU64]>,
    /// The closed lists waiting for their call to a queue ([`waits`]), by
    /// address, and their first blocks.
    waiting: Box<[AtomicUsize]>,
    waiting_first: Box<[AtomicU32]>,
}

impl Stamps {
    /// The queries of a list of the copy queue (`copy`) or of the others.
    fn heap(&self, copy: bool) -> Option<&ID3D12QueryHeap> {
        if copy { self.copy_heap.as_ref() } else { Some(&self.heap) }
    }

    /// Whether block `n` still has its place in the ring.
    fn holds(&self, n: u32) -> bool {
        self.head[(n % BLOCKS) as usize].load(Relaxed) >> 40 == u64::from(n) & 0xff_ffff
    }
}

/// Where a list at `address` is looked for among the waiting ones first.
fn waiting_at(address: usize) -> usize {
    ((address as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & (WAITING - 1)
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
    let queues = host.card_queues().map(Clone::clone);
    // SAFETY: plain queries of our queues; one that takes no timestamps
    // fails.
    let frequency = queues.each_ref().map(|queue| unsafe { queue.GetTimestampFrequency() }.unwrap_or(0));
    if frequency[0] == 0 {
        return None;
    }
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut copy_heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = crate::host::buffer_desc(u64::from(SLOTS) * 8, D3D12_RESOURCE_FLAG_NONE);
    let queries = |kind| D3D12_QUERY_HEAP_DESC { Type: kind, Count: SLOTS, NodeMask: 0 };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    // SAFETY: plain object creation and a plain query; the read-back buffer
    // stays mapped.
    unsafe {
        host.device
            .CreateQueryHeap(&queries(D3D12_QUERY_HEAP_TYPE_TIMESTAMP), &mut heap)
            .and_then(|()| {
                host.device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            })
            .and_then(|()| back.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
            .inspect_err(|e| tracing::warn!(error = %e, "pass profiler: no timestamps"))
            .ok()?;
        // (A copy list's timestamps go to a heap of the copy queue's kind
        // only, where the card has them: Microsoft's "Timing".)
        let copies = host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, (&raw mut options).cast(), size_of_val(&options) as u32);
        if copies.is_ok() && options.CopyQueueTimestampQueriesSupported.as_bool() && frequency[2] != 0 {
            let _ = host.device.CreateQueryHeap(&queries(D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP), &mut copy_heap);
        }
    }
    Some(Stamps {
        heap: heap?,
        copy_heap,
        back: back?,
        data: data as usize,
        queues,
        frequency,
        pass: (0..SLOTS).map(|_| AtomicU32::new(0)).collect(),
        head: (0..BLOCKS).map(|_| AtomicU64::new(0)).collect(),
        first: (0..BLOCKS).map(|_| AtomicU32::new(0)).collect(),
        info: (0..BLOCKS).map(|_| AtomicU32::new(0)).collect(),
        sent: (0..BLOCKS).map(|_| AtomicU64::new(0)).collect(),
        waiting: (0..WAITING).map(|_| AtomicUsize::new(0)).collect(),
        waiting_first: (0..WAITING).map(|_| AtomicU32::new(NO_BLOCK)).collect(),
    })
}

/// A list's place in the ring: its block's number ([`NO_BLOCK`] for none),
/// the first block it took since it was opened, the timestamps it has in
/// its block, and the pass it is in (with [`RANGED`] while it marks
/// ranges). Then its ranges of a range capture: bit 0 a pass's is open,
/// bit 1 a draw's, and above them the draws' ranges it has begun. Written
/// by the thread that records the list.
pub(crate) struct OnList {
    pub(crate) block: AtomicU32,
    pub(crate) first: AtomicU32,
    pub(crate) used: AtomicU32,
    pub(crate) pass: AtomicU32,
    pub(crate) ranges: AtomicU32,
}

impl OnList {
    pub(crate) const fn new() -> Self {
        Self {
            block: AtomicU32::new(NO_BLOCK),
            first: AtomicU32::new(NO_BLOCK),
            used: AtomicU32::new(0),
            pass: AtomicU32::new(UNNAMED),
            ranges: AtomicU32::new(0),
        }
    }
}

/// A block for a list `who` records, opened now, its slots emptied (zero
/// is a timestamp not come back); `first`: the first block of the list it
/// goes on, [`NO_BLOCK`] for a list's first. [`NO_BLOCK`] without the ring.
pub(crate) fn block(who: u8, first: u32) -> u32 {
    let Some(s) = stamps() else { return NO_BLOCK };
    let mut n = NEXT.fetch_add(1, Relaxed);
    if n == NO_BLOCK {
        n = NEXT.fetch_add(1, Relaxed);
    }
    let at = (n % BLOCKS) as usize;
    s.head[at].store(u64::from(n) << 40 | u64::from(crate::prof::frame_now() as u32) << 8, Relaxed);
    s.first[at].store(if first == NO_BLOCK { n } else { first }, Relaxed);
    s.info[at].store(u32::from(who), Relaxed);
    s.sent[at].store(0, Relaxed);
    // SAFETY: the block's slots, inside the mapped buffer.
    unsafe { std::ptr::write_bytes((s.data as *mut u64).add(at * BLOCK as usize), 0, BLOCK as usize) };
    n
}

/// The list whose first block is `first` is opened again: if it never went
/// to a queue since it took the block, its blocks' timestamps never come,
/// and they are done with ([`Passes::take`]).
pub(crate) fn opened_again(first: u32) {
    let Some(Some(s)) = STAMPS.get() else { return };
    let at = (first % BLOCKS) as usize;
    if s.holds(first) && s.sent[at].load(Relaxed) == 0 {
        s.info[at].fetch_or(NOT_SENT, Relaxed);
    }
}

/// The list whose first block is `first`, just made, is a title's.
pub(crate) fn of_title(first: u32) {
    if let Some(Some(s)) = STAMPS.get()
        && s.holds(first)
    {
        s.info[(first % BLOCKS) as usize].fetch_and(!0xff, Relaxed);
    }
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

/// One of the layer's own lists, timed whole as one pass ([`own`]).
pub(crate) struct Own {
    block: u32,
    copy: bool,
    /// The list has the pass's range of a range capture open.
    ranged: bool,
}

/// `list`, of the layer's own and just opened, is timed whole as `pass`:
/// the card's timestamp here, and another where its recorder ends it
/// ([`Own::end`]) before it closes the list. `copy`: a list of the copy
/// queue's kind. While the profiler does not run, one load.
pub(crate) fn own(list: &ID3D12GraphicsCommandList, pass: u32, copy: bool) -> Own {
    let none = Own { block: NO_BLOCK, copy, ranged: false };
    if !runs() {
        return none;
    }
    let Some(heap) = stamps().and_then(|s| s.heap(copy)) else { return none };
    let n = block(WHOLE, NO_BLOCK);
    // SAFETY: an open list of the heap's kind; a query of our heap.
    unsafe { list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot(n, 0, pass)) };
    // (The library takes no ranges of a copy queue.)
    let ranged = !copy && crate::nvperf::ranges::marks() && {
        crate::nvperf::ranges::begun(false);
        crate::nvperf::ranges::live()
    };
    if ranged {
        crate::nvperf::ranges::push(list.as_raw(), pass);
    }
    Own { block: n, copy, ranged }
}

impl Own {
    /// Nothing was recorded into the list, which goes to no queue: its
    /// timestamps never come.
    pub(crate) fn unused(self) {
        if self.block != NO_BLOCK {
            opened_again(self.block);
        }
    }

    /// The list's work ends here: its second timestamp, the resolve of
    /// both, and the list waits for its call ([`waits`]).
    pub(crate) fn end(self, list: &ID3D12GraphicsCommandList) {
        if self.block == NO_BLOCK {
            return;
        }
        if self.ranged {
            crate::nvperf::ranges::pop(list.as_raw());
        }
        let Some((s, heap)) = STAMPS.get().and_then(Option::as_ref).and_then(|s| Some((s, s.heap(self.copy)?))) else { return };
        let first = self.block % BLOCKS * BLOCK;
        // SAFETY: as [`stamp`] and [`resolve`], with the heap of the list's
        // kind.
        unsafe {
            list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot(self.block, 1, END));
            list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, first, 2, &s.back, u64::from(first) * 8);
        }
        closed(self.block, 2);
        waits(list, self.block);
    }
}

/// A list with timestamps in it is about to be closed, and waits for its
/// call to a queue ([`sent`]): `first` is its first block.
pub(crate) fn waits(list: &ID3D12GraphicsCommandList, first: u32) {
    let Some(Some(s)) = STAMPS.get() else { return };
    // By the address a queue is given it at.
    let Ok(list) = list.cast::<ID3D12CommandList>() else { return };
    let address = list.as_raw() as usize;
    let mut at = waiting_at(address);
    for _ in 0..WAITING {
        let held = s.waiting[at].load(Relaxed);
        let mine = held == address
            || (held == 0 && s.waiting[at].compare_exchange(0, address, Relaxed, Relaxed).map_or_else(|now| now == address, |_| true));
        if mine {
            // (Closed before and never sent, a list of ours with nothing
            // for its submission: those timestamps never come.)
            let last = s.waiting_first[at].swap(first, Relaxed);
            if last != NO_BLOCK && last != first {
                opened_again(last);
            }
            return;
        }
        at = (at + 1) & (WAITING - 1);
    }
}

/// The lists of a call to queue `on` that is about to be made: those with
/// timestamps in them are told the time and the queue. From `crate::calls`,
/// where every call to a queue is made. While the profiler does not run,
/// one load.
pub(crate) fn sent(on: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    if !runs() {
        return;
    }
    let Some(Some(s)) = STAMPS.get() else { return };
    let queue = u32::from(queue_of(on));
    let now = crate::perf::ticks();
    for list in lists.iter().flatten() {
        let address = list.as_raw() as usize;
        let mut at = waiting_at(address);
        for _ in 0..WAITING {
            let held = s.waiting[at].load(Relaxed);
            if held == address {
                // (Once: a list sent again without timestamps taken since
                // has none to tell.)
                let first = s.waiting_first[at].swap(NO_BLOCK, Relaxed);
                if first != NO_BLOCK && s.holds(first) {
                    s.sent[(first % BLOCKS) as usize].store(now, Relaxed);
                    s.info[(first % BLOCKS) as usize].fetch_or(queue << 8, Relaxed);
                }
                break;
            }
            if held == 0 {
                break;
            }
            at = (at + 1) & (WAITING - 1);
        }
    }
}

/// Queue `on` as the files number it, plus one: 0 for one that is none of
/// the host's three (and before the first timestamps were taken).
pub(crate) fn queue_of(on: &ID3D12CommandQueue) -> u8 {
    let Some(Some(s)) = STAMPS.get() else { return 0 };
    s.queues.iter().position(|queue| queue.as_raw() == on.as_raw()).map_or(0, |queue| queue as u8 + 1)
}

/// The card's clocks against the processor's, as record 6 of the file has
/// them, into `record`.
fn clocks(s: &Stamps, record: &mut Vec<u8>) {
    use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    let (mut counter, mut per_second) = (0i64, 0i64);
    let before = crate::perf::ticks();
    // SAFETY: counts to fill.
    unsafe {
        QueryPerformanceCounter(&mut counter);
        QueryPerformanceFrequency(&mut per_second);
    }
    let after = crate::perf::ticks();
    for v in [before, counter as u64, after, per_second as u64] {
        record.extend(v.to_le_bytes());
    }
    for (number, queue) in s.queues.iter().enumerate().filter(|(number, _)| s.frequency[*number] != 0) {
        let (mut card, mut processor) = (0u64, 0u64);
        // SAFETY: a plain query of our queue, with counts to fill.
        if unsafe { queue.GetClockCalibration(&mut card, &mut processor) }.is_ok() {
            record.push(number as u8);
            record.extend(card.to_le_bytes());
            record.extend(processor.to_le_bytes());
        }
    }
}

/// A frame's sums until its blocks have come back.
struct Frame {
    index: u64,
    /// Seconds into the session at its end, the time-stamp counter there,
    /// and its time, once its row came.
    row: Option<(f64, u64, f64)>,
    late: bool,
    /// Per pass: ticks and ranges.
    passes: HashMap<u32, (u64, u32)>,
    /// When each of its blocks began and ended (not the copy queue's).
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
const BACK: u8 = 5;
const CLOCKS: u8 = 6;

/// The writer of the file; on the frame log's thread.
pub(crate) struct Passes {
    path: PathBuf,
    /// The file, made when the first timestamps are there to write.
    out: Option<std::io::BufWriter<std::fs::File>>,
    /// The next block to look at, and those looked at and not come back.
    cursor: u32,
    pending: Vec<u32>,
    frames: VecDeque<Frame>,
    /// The frames below this one are written.
    written: u64,
    named: usize,
    second: HashMap<u32, Second>,
    second_frames: u32,
    second_from: f64,
    /// Blocks let go without their timestamps since the last frame written.
    lost: u32,
    /// The blocks come back since the last record of them, as it has them.
    back: Vec<u8>,
    /// Seconds into the session at the last record of the clocks.
    clocked: Option<f64>,
    record: Vec<u8>,
}

impl Passes {
    /// The file beside the frame log at `csv`.
    pub(crate) fn new(csv: &Path) -> Self {
        LOGGED.store(true, Relaxed);
        RUNS.store(ASKED.load(Relaxed), Relaxed);
        Passes {
            path: csv.with_extension("gpu.bin"),
            out: None,
            cursor: NEXT.load(Relaxed),
            pending: Vec::new(),
            frames: VecDeque::new(),
            written: 0,
            named: 0,
            second: HashMap::new(),
            second_frames: 0,
            second_from: 0.0,
            lost: 0,
            back: Vec::new(),
            clocked: None,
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
    /// session with the time-stamp counter at `end`, `frame` ms long, late
    /// or not by the spike profiler's rule.
    pub(crate) fn row(&mut self, index: u64, end: u64, at: f64, frame: f64, late: bool) {
        let Some(Some(s)) = STAMPS.get() else { return };
        if self.out.is_none() {
            let Ok(file) = std::fs::File::create(&self.path) else { return };
            let mut out = std::io::BufWriter::new(file);
            let _ = out.write_all(b"LARPGPU2");
            for per_second in s.frequency {
                let _ = out.write_all(&per_second.to_le_bytes());
            }
            self.out = Some(out);
            self.second_from = at;
        }
        if self.clocked.is_none_or(|then| at - then >= 1.0) {
            self.clocked = Some(at);
            clocks(s, &mut self.record);
            self.put(CLOCKS);
        }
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
        if !self.back.is_empty() {
            std::mem::swap(&mut self.record, &mut self.back);
            self.put(BACK);
        }
        let f = self.frame(index);
        (f.row, f.late) = (Some((at, end, frame)), late);
        while self.frames.front().is_some_and(|f| f.index + SETTLE <= index) {
            let f = self.frames.pop_front().expect("looked at");
            self.written = f.index + 1;
            // A frame from before the log's first row has no time to give.
            if let Some(row) = f.row {
                self.write(s, &f, row);
            }
        }
    }

    /// Writes block `n` if its timestamps came back, and sums it into its
    /// frame; whether it is done with (also a block whose place another
    /// took, and one half the ring old).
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
            // Every one of them: the resolve can land while they are read,
            // and then the last is there beside a first read as still empty
            // (one block in 831,226 of a session, its first 64 bytes: a pass
            // as long as the card's clock had run, 57 years).
            ticks[..used].iter().all(|&t| t != 0)
        };
        // When and where the list went: its first block has it.
        let first = s.first[at].load(Relaxed);
        let of_list = s.holds(first).then(|| {
            let first = (first % BLOCKS) as usize;
            (s.sent[first].load(Relaxed), s.info[first].load(Relaxed))
        });
        if !back {
            // (A list a submission left out: nothing was lost.)
            if of_list.is_some_and(|(_, info)| info & NOT_SENT != 0) {
                return true;
            }
            self.lost += u32::from(old);
            return old;
        }
        let ticks = &ticks[..used];
        // A list run twice, or late in a block taken again, reads out of order.
        if ticks.windows(2).any(|w| w[1] < w[0]) {
            self.lost += 1;
            return true;
        }
        let (sent, queue) = of_list.map_or((0, 0), |(sent, info)| (sent, (info >> 8 & 0xff) as u8));
        let index = head >> 8 & 0xffff_ffff;
        for v in [n, first, index as u32] {
            self.back.extend(v.to_le_bytes());
        }
        self.back.extend([s.info[at].load(Relaxed) as u8, queue, used as u8 - 1, 0]);
        self.back.extend(sent.to_le_bytes());
        self.back.extend(ticks[0].to_le_bytes());
        for (k, w) in ticks.windows(2).enumerate() {
            self.back.extend(s.pass[at * BLOCK as usize + k].load(Relaxed).to_le_bytes());
            self.back.extend(((w[1] - w[0]).min(u64::from(u32::MAX)) as u32).to_le_bytes());
        }
        // The frame's sums, in the graphics queue's ticks; a block come back
        // after its frame was written is in the file's blocks alone.
        if index < self.written {
            return true;
        }
        let copy = queue == 3;
        let (per_second, graphics) = (s.frequency[usize::from(queue.max(1)) - 1], s.frequency[0]);
        let scaled = |ticks: u64| {
            if per_second == graphics || per_second == 0 { ticks } else { (u128::from(ticks) * u128::from(graphics) / u128::from(per_second)) as u64 }
        };
        let frame = self.frame(index);
        if !copy {
            frame.spans.push((ticks[0], ticks[used - 1]));
        }
        for (k, w) in ticks.windows(2).enumerate() {
            let pass = s.pass[at * BLOCK as usize + k].load(Relaxed);
            let sum = frame.passes.entry(pass).or_default();
            sum.0 += scaled(w[1] - w[0]);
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

    fn write(&mut self, s: &Stamps, f: &Frame, (at, end, frame): (f64, u64, f64)) {
        // Names new since the last frame written.
        let new: Vec<String> = names()[self.named..].to_vec();
        for name in new {
            self.record.extend((self.named as u32).to_le_bytes());
            self.record.extend(name.as_bytes());
            self.named += 1;
            self.put(NAME);
        }
        let ms = |ticks: u64| (ticks as f64 * 1e3 / s.frequency[0] as f64) as f32;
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
        self.record.extend(end.to_le_bytes());
        for v in [frame as f32, ms(whole), ms(ran), ms(sum)] {
            self.record.extend(v.to_le_bytes());
        }
        self.record.extend((spans.len().min(0xffff) as u16).to_le_bytes());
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
