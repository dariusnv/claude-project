//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! Root views of the engine's size are taken exactly that far, whole
//! (`crate::rootsize`, `Shadow::take_exact`).
//! The rules about ranges shaders write are the same there.
//!
//! The copy-back of what shaders wrote runs on a thread of its own (the
//! relay), beside the submitting thread and outside the submission lock;
//! `crate::host::Host::execute_late` says what it does. So a copy keeps:
//!
//! - the ranges shaders may be writing are counted per submission
//!   ([`Flights`]): a range two flights declared stays closed to refreshes
//!   until both have been copied back;
//! - the merge of what the card wrote never stores into memory the card
//!   may be writing ([`merge_piece`]): what it learns goes into title
//!   memory and into the copy's reference (the snapshot, or the CPU's side
//!   of a copy in the card's memory), under that reference's lock. Into
//!   title memory it stores only the bytes the card changed: the title's
//!   threads may be writing the bytes between them ([`store_runs`]);
//! - what goes up to a copy in the card's memory is numbered
//!   ([`card_dirty`]), so that a merge can tell the title's bytes the card
//!   had not received from bytes the card wrote.
//!
//! The table of title buffers' lock, and the lock of the uploads waiting
//! ([`first_sends`]), protect what they hold; a host call that makes memory
//! is made with no such lock held, since the frame's threads wait for
//! them, and its result is stored under the lock with the entry looked up
//! again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::{CHUNK, PAGE};

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    /// `buffer`'s bytes and creation flags, asked of the host once
    /// ([`Shadow::host_shape`]).
    host_shape: std::sync::OnceLock<(u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS)>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Per chunk of title memory from `start`'s on (`crate::watch::CHUNK`
    /// pages, 2 MiB): one more than the change of the write-watch journal
    /// (`crate::watch::Written::change`) at which a refresh left none of
    /// the chunk's pages in the buffer stale; 0: none did, or a page of it
    /// was noted copied apart from such a refresh since. While the journal
    /// has noted no page of the chunk since that change, a refresh there
    /// has nothing to copy ([`Shadow::update_free`]). As many as the copy
    /// had chunks at its making, each a word of its own: written inside
    /// `copied`'s lock, read with no lock.
    verified: Box<[AtomicU64]>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Pending>,
    /// How many ranges `pending` holds: stored under its lock wherever a
    /// range is added to it or taken from it. Where it is 0 nothing is
    /// declared, and whoever asks only for the ranges declared takes
    /// neither the lock nor a list (most copies, at most refreshes).
    pending_count: AtomicUsize,
    /// How many submissions not yet copied back declared each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// `buffer` is in the card's memory and `data` maps it there
    /// (write-combined, over the bus): the CPU writes it and must not read
    /// it ([`WINDOW_MAPPED_MOST`]).
    mapped: bool,
    /// The memory is the GPU's
    /// ([`Shadow::owned`]). `buffer` is in the card's memory and the only
    /// holder of the bytes; `data` is null and nothing is copied either way.
    owned: bool,
    /// Of such a copy: a buffer of the write-combined heap the GPU owns from
    /// its creation to its release (`crate::wcheap`), not the alias pool.
    taken: bool,
    /// Of such a copy: a buffer of pieces (`crate::pieces`), over the
    /// pieces' addresses of its slots, not a title buffer's.
    pieces: bool,
    /// Of such a copy: the title's graphics heap fed in the card's memory
    /// (`crate::heapfeed`, [`Shadow::fed_copy`]). Shaped as the copy of
    /// memory the GPU owns, but its truth is title memory, whose bytes go
    /// up to it at its making and at each range the title announces
    /// written; what shaders write stays in it.
    fed: bool,
    /// Of the fed heap: the host heap `buffer` is placed over, for buffers
    /// of the same bytes on another element grid ([`Shadow::on_element`]).
    lines: Option<Lines>,
    /// Of such a copy: a buffer object the CPU writes and the GPU only
    /// reads (`crate::bufobj`). Shaped as the copy of memory the GPU owns,
    /// but its truth is title memory, whose bytes go up to it at its first
    /// use and at each close of a write lock on it.
    uploaded: Option<Arc<crate::bufobj::Object>>,
    /// Of a buffer object's copy placed in card memory the CPU maps
    /// (`crate::ownedslab`'s mapped pools): where the CPU maps it, and the
    /// marks a close's write in place is decided by ([`in_place`]).
    direct: Option<Direct>,
    /// Of a buffer object's copy: `buffer` is a piece of a heap of ours
    /// (`crate::heaps`), which holds what the buffer before it held, not
    /// zeros: its first upload writes it to its end
    /// ([`Shadow::first_upload`]).
    unzeroed: bool,
    /// Of a taken buffer's copy: a readback object (`crate::copyback`),
    /// whose ranges the lists declare written are copied back into title
    /// memory behind their submission.
    readback: Option<Arc<crate::copyback::readbacks::Readback>>,
    /// What the copy holds of final ranges (streamed chunks, the
    /// write-combined heap's buffers), and at which generation
    /// (`crate::finals`).
    held: crate::finals::Held,
    /// Its place in a heap shared with other copies (`crate::ownedslab`).
    slab: Option<crate::ownedslab::Placed>,
    /// Its uploads of title memory ([`owned_upload`]) one at a time, in the
    /// order they take it, so that a later upload holds later bytes. Taken
    /// after the table's lock and before [`OWNED_SENDS`]. Under it: what a
    /// buffer object's copy keeps from one upload to the next ([`Last`]).
    upload_order: Mutex<Last>,
}

/// The host heap a copy's buffer is placed in, from [`LEAD`] to its end,
/// and the buffers placed in it from another 64 KiB line on
/// ([`Shadow::on_element`]).
struct Lines {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    /// The copy's buffer's bytes; the heap has [`LEAD`] more below them.
    bytes: u64,
    /// By the heap byte it starts at: the buffer from there to the heap's
    /// end. Made at the first view that needs it and kept while the copy
    /// stands.
    made: Mutex<Vec<(u64, ID3D12Resource)>>,
    /// The copy's buffer's first byte as the CPU maps it, where the heap is
    /// card memory the CPU maps ([`Shadow::fed_mapped`]); 0 where not.
    mapped: usize,
}

/// Bytes of a fed heap's host heap below its copy's buffer: two 64 KiB
/// lines, from which buffers start before the copy, for typed views in
/// its first lines off the copy's element grid (12-byte elements move
/// 4 bytes a line, so two lines below reach every dword) ([`grid_start`]).
const LEAD: u64 = 2 << 16;

/// For a view `offset` bytes into a copy placed `lead` bytes into its host
/// heap, with elements of `element` bytes: the heap byte, on a 64 KiB line
/// and not the copy's own first byte, from which a buffer has the view's
/// first byte a whole number of elements in. Lines above the copy's start
/// are tried before those below it, nearest first. `None` if no line up to
/// the view's byte has it, or `element` is 0.
fn grid_start(offset: u64, element: u64, lead: u64) -> Option<u64> {
    const LINE: u64 = 1 << 16;
    if element == 0 {
        return None;
    }
    let at = lead.checked_add(offset)?;
    // The grid repeats within `element` lines either way.
    let above = (1..element).map(|k| lead + k * LINE);
    let below = (1..element).filter_map(|k| lead.checked_sub(k * LINE));
    above.chain(below).find(|&from| from <= at && (at - from).is_multiple_of(element))
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some. With its GPU
    /// address, asked of the host once.
    before: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// The offsets that went from `dirty` to the card's side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    reserved: bool,
    /// The card side's place in a heap shared with other copies
    /// (`crate::ownedslab`), kept for its drop, which counts the bytes as
    /// let go; `None`: a buffer committed on its own.
    _slab: Option<crate::ownedslab::Placed>,
}


/// The host copies of big title buffers are in the card's own memory.
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers, and a skinning dispatch took the time of its loads one
/// after the other over the bus, not of the arithmetic.
///
/// A title buffer of [`CARD_LEAST`] bytes or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back_with`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// The smallest title buffer whose copy goes to the card's memory, in
/// bytes. From 1 MiB up and 2,048 MiB in all ([`CARD_MOST`]): the shader
/// writes of the smaller buffers are then found by the card's hashes too,
/// and with that the first room's walls are drawn.
const CARD_LEAST: u64 = 1 << 20;
/// The most bytes of copies in the card's memory (not counting the hashes
/// of a copy shaders write, 16 bytes a 64 KiB), still bounded by
/// `cardmem::may_place`.
const CARD_MOST: u64 = 2048 << 20;

/// Bytes alive of copies' card sides.
static CARD_BYTES: AtomicU64 = AtomicU64::new(0);

static RESERVED: Mutex<u64> = Mutex::new(0);

fn admission_with(cap: u64, size: u64, len: u64, used: u64, reserved: u64) -> Option<bool> {
    const KEEP: u64 = 64 << 20;
    if size > cap.saturating_sub(used) { return None; }
    let ordinary = used - reserved;
    if ordinary == 0 || size <= cap.saturating_sub(KEEP).saturating_sub(ordinary) {
        return Some(false);
    }
    (len >= 16 << 20 && size <= KEEP - reserved).then_some(true)
}

fn release_card(size: u64, reserved: bool) {
    let mut kept = RESERVED.lock().unwrap_or_else(|err| err.into_inner());
    CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    if reserved { *kept -= size; }
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Some copy's `dirty` got a range since the last [`card_dirty`] sweep:
/// set under that `dirty`'s lock after the push, cleared by the sweep
/// before it takes any lock, so a range marked during a sweep is taken by
/// it or leaves the hint set for the next one.
static CARD_ANY_DIRTY: AtomicBool = AtomicBool::new(false);
/// The copies whose `sent` holds notes, which only a sweep drops.
static CARD_SENT: AtomicUsize = AtomicUsize::new(0);

/// Whether a [`card_dirty`] sweep now may take or change anything, read
/// without taking the hint. False: a sweep would find nothing, so a
/// submission with nothing else for the card skips its work
/// (`Host::card_before`); a range marked after this test is the next
/// sweep's, as one marked just after a sweep always was.
pub(crate) fn card_dirty_pending() -> bool {
    CARD_ANY_DIRTY.load(Ordering::Acquire) || CARD_SENT.load(Ordering::Acquire) != 0
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

fn card_most() -> u64 {
    CARD_MOST
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: the size is at least [`CARD_LEAST`]
/// and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`). With it, whether its bytes
/// are of the room kept for the largest, and its place.
///
/// Up to 32 MiB it is placed in a heap shared with other copies, in a range
/// never placed before (`crate::ownedslab`), so zeroed as a committed buffer
/// is, with the same description and state (`Host::uav_buffer_from`); else,
/// or with no room, it is committed, as before.
fn card_for(size: u64, len: u64) -> Option<(ID3D12Resource, bool, Option<crate::ownedslab::Placed>)> {
    if len < CARD_LEAST || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room by the layer's budget
    // (`crate::cardmem::may_place`), and [`CARD_MOST`] at most.
    if !crate::cardmem::may_place(size) {
        return None;
    }
    let reserved = {
        let mut kept = RESERVED.lock().unwrap_or_else(|err| err.into_inner());
        let Some(reserved) = admission_with(card_most(), size, len, CARD_BYTES.load(Ordering::Relaxed), *kept) else {
            drop(kept);
            crate::cardmem::unplace(size);
            return None;
        };
        CARD_BYTES.fetch_add(size, Ordering::Relaxed);
        if reserved { *kept += size; }
        reserved
    };
    let mut slab = None;
    let placed = crate::ownedslab::place(size, crate::ownedslab::CopyKind::CardSide).and_then(|(heap, offset, place)| {
        let buffer = host.uav_buffer_from(&heap.heap, offset, size).filter(|b| heap.hold(b))?;
        slab = Some(place);
        Some(buffer)
    });
    let buffer = match placed {
        Some(buffer) => {
            // Its bytes are its heap's, held against the budget when the heap
            // was made: they are not counted a second time.
            crate::cardmem::unplace(size);
            Some(buffer)
        }
        None => {
            let buffer = host.uav_buffer(size);
            if buffer.is_none() {
                release_card(size, reserved);
                crate::cardmem::unplace(size);
            }
            buffer
        }
    };
    buffer.map(|buffer| (buffer, reserved, slab))
}

/// The most bytes of windows outside buffers whose copies are buffers in
/// the card's memory that the CPU maps (a GPU upload heap: write-combined
/// over the large BAR): 4,096 MB.
///
/// Windows hold what draws and dispatches read from the title's own
/// allocator (root views, vertices, indices, views of memory): with every
/// one in the PC's memory, every such read crossed the bus. A mapped window
/// is one buffer: the refresh copies title memory into it as before, the
/// stores going over the bus as the card's copies do now ("sent up"), and
/// shaders read it in the card's memory. Nothing is staged, hashed or sent.
///
/// What it needs is that the CPU never reads the copy: the refresh writes
/// it, and the paths that read a copy are those for shader writes (the
/// snapshot before a submission, the compare and copy-back after), which
/// windows do not take (if one does, it works, slowly).
///
/// A window is mapped while the bytes are under this number and the card
/// has room by the layer's budget, as for title buffers (`card_for`).
const WINDOW_MAPPED_MOST: u64 = 4096 << 20;

/// Bytes alive of mapped windows ([`WINDOW_MAPPED_MOST`]).
static MAPPED: AtomicU64 = AtomicU64::new(0);

/// A buffer of `size` bytes in the card's memory that the CPU maps, for a
/// window, if it is to be there ([`WINDOW_MAPPED_MOST`]).
fn window_mapped_most() -> u64 {
    WINDOW_MAPPED_MOST
}

fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    let room = crate::cardmem::may_place(size);
    if !room || MAPPED.fetch_add(size, Ordering::Relaxed) + size > window_mapped_most() {
        if room {
            MAPPED.fetch_sub(size, Ordering::Relaxed);
            crate::cardmem::unplace(size);
        }
        return None;
    }
    let made = host.card_mapped_buffer_as(size, true);
    if made.is_none() {
        MAPPED.fetch_sub(size, Ordering::Relaxed);
        crate::cardmem::unplace(size);
    }
    made
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    if !card_dirty_pending() {
        return out;
    }
    CARD_ANY_DIRTY.store(false, Ordering::Release);
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = std::mem::take(&mut *dirty);
                let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                let had = !sent.is_empty();
                sent.retain(|s| s.2 > fetched);
                sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
                match (had, sent.is_empty()) {
                    (false, false) => CARD_SENT.fetch_add(1, Ordering::AcqRel),
                    (true, true) => CARD_SENT.fetch_sub(1, Ordering::AcqRel),
                    _ => 0,
                };
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
        true
    });
    out
}

/// Ranges in order, those that overlap or touch as one (in the list given).
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut write = 0;
    for read in 0..ranges.len() {
        let (from, to) = ranges[read];
        if write > 0 && from <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(to);
        } else {
            ranges[write] = (from, to);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

/// `busy` (ranges that meet `[from, to)`) made the parts of `[from, to)`
/// outside them, in order, in its place: [`outside`] of them.
fn gaps_between(from: usize, to: usize, busy: &mut Vec<(usize, usize)>) {
    busy.sort_unstable();
    let (mut at, mut write) = (from, 0);
    for read in 0..busy.len() {
        let (a, e) = busy[read];
        // (At most one gap for each range read: `write` is not past `read`.)
        if a > at {
            busy[write] = (at, a);
            write += 1;
        }
        at = at.max(e);
    }
    busy.truncate(write);
    if at < to {
        busy.push((at, to));
    }
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// The number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// How many submissions that are not copied back yet declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
///
/// A map by range: a list was searched from the start at each of the
/// thousands of declarations a frame, with every flight in the air holding
/// its ranges.
/// A copy's ranges shaders may be writing ([`Shadow::writing`]), in the
/// order declared, with a set of them: whether a range is there already is
/// asked at every declaration, and a list of the ranges of every flight in
/// the air was searched from the start each time.
///
/// `closed` holds the ranges declared only by [`Shadow::closing`]: closed
/// to refreshes and with no snapshot (nothing of them is put back).
#[derive(Default)]
struct Pending {
    list: Vec<(usize, usize)>,
    set: crate::host::FastSet<(usize, usize)>,
    closed: crate::host::FastSet<(usize, usize)>,
}

impl Pending {
    fn contains(&self, range: &(usize, usize)) -> bool {
        self.set.contains(range)
    }

    fn push(&mut self, range: (usize, usize)) {
        if self.set.insert(range) {
            self.list.push(range);
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&(usize, usize)) -> bool) {
        let (set, closed) = (&mut self.set, &mut self.closed);
        self.list.retain(|r| {
            let kept = keep(r);
            if !kept {
                set.remove(r);
                closed.remove(r);
            }
            kept
        });
    }

    /// Whether `range` is declared only as closed ([`Shadow::closing`]).
    fn closed(&self, range: &(usize, usize)) -> bool {
        !self.closed.is_empty() && self.closed.contains(range)
    }

    /// Into `parts`: the parts of `range` (title addresses) that no other
    /// declared range holds, cut to the copy at `base` of `len` bytes, as
    /// offsets in it. A closed range holds no bytes in the snapshot. One
    /// pass: ranges over either end trim it (many views of a heap run to
    /// its end), the others are kept, nearby ones merged, and the gaps
    /// between them taken once sorted.
    fn snapshot_parts(&self, range: (usize, usize), base: usize, len: usize, parts: &mut Vec<(usize, usize)>) {
        let (mut from, mut to) = (range.0.max(base), range.1.min(base + len));
        parts.clear();
        if from >= to {
            return;
        }
        for &(a, b) in &self.list {
            // (Most declared ranges lie elsewhere in the copy.)
            if b <= from || a >= to || (a, b) == range || self.closed(&(a, b)) {
                continue;
            }
            if a <= from {
                from = b;
            } else if b >= to {
                to = a;
            } else if let Some(hit) = parts.iter_mut().rev().take(4).find(|r| a <= r.1 && b >= r.0) {
                (hit.0, hit.1) = (hit.0.min(a), hit.1.max(b));
            } else {
                parts.push((a, b));
            }
            if from >= to {
                parts.clear();
                return;
            }
        }
        // Each held part leaves at most one gap before it (with the ends
        // trimmed after it was kept): its place takes the gap.
        parts.sort_unstable();
        parts.retain_mut(|part| {
            let (start, end) = (from, part.0.min(to));
            from = from.max(part.1);
            *part = (start - base, end - base);
            start < end
        });
        if from < to {
            parts.push((from - base, to - base));
        }
    }
}

impl std::ops::Deref for Pending {
    type Target = [(usize, usize)];
    fn deref(&self) -> &[(usize, usize)] {
        &self.list
    }
}

#[derive(Default)]
struct Flights(crate::host::FastMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, 0));
        if f.0 == 0 || f.1 != number {
            f.0 += 1;
            f.1 = number;
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) => {
                    f.0 = f.0.saturating_sub(1);
                    if f.0 == 0 {
                        self.0.remove(range);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The merge of what the card wrote in a stretch of a copy. `now` is what
/// the card's memory holds there, read once; `was` is the copy's reference
/// for the stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `was`) goes into `title`; every other byte of
/// `title` keeps what was read, so a byte the title wrote and the card did
/// not keeps the title's value. The runs of changed bytes that title memory
/// did not already hold are added to `runs`, as (offset in the stretch plus
/// `at`, bytes): those, and only those, are stored into title memory
/// ([`store_runs`]). A byte between them is not stored, not even with the
/// value just read: a title thread may write it between the read and the
/// store, and nothing excludes it (title writes to write-watched memory
/// fault nowhere), so the store would undo the title's write.
///
/// Nothing is stored into `now`'s source here, and the relay's callers
/// store nothing there: the card may be writing it for a later flight at
/// this moment, and a store there, even of the value just read, could undo
/// that write. Each caller sets the reference itself. (The merge of a
/// waited-for submission stores the merged stretch back into the copy.)
fn merge_piece(now: &[u8], was: &[u8], title: &mut [u8], at: usize, runs: &mut Vec<(usize, usize)>) {
    changed_runs(now, was, |a, n| {
        let (card, title) = (&now[a..a + n], &mut title[a..a + n]);
        if title != card {
            title.copy_from_slice(card);
            runs.push((at + a, n));
        }
    });
}

/// Stores the runs of a merge ([`merge_piece`]) into title memory: `runs`
/// are (offset, bytes) in `bytes`, whose offset 0 is title address `start`,
/// in order. One [`crate::watch::our_write`] over the runs' cover, from the
/// first run's first byte to the last run's last: the notices of a layer
/// write (final ranges, buffer objects, the title's textures, the fed heap)
/// and the opening of the guarded blocks are made once for the cover, under
/// one hold of the guards' lock, and the runs are written one by one
/// inside it. The notices over the cover are more than was stored, never
/// less: each only makes its consumer take title memory again. The bytes
/// between runs are not written, so the kernel's write watch marks only
/// the pages of runs; a title write between them marks its own.
///
/// What it costs: one kernel write (`crate::host::write_mapped`) per run,
/// all of them inside the one hold of the guards' lock, which a title
/// write to a guarded block anywhere waits for. A stretch of values the
/// card changed in some bytes and not others (floats whose high byte
/// stays) is a run every few bytes. The bytes stored.
fn store_runs(start: usize, bytes: &[u8], runs: &[(usize, usize)]) -> usize {
    let (Some(&(first, _)), Some(&(last, n))) = (runs.first(), runs.last()) else {
        return 0;
    };
    crate::watch::our_write(start + first, last + n - first, || {
        for &(a, n) in runs {
            crate::host::write_mapped((start + a) as *mut u8, bytes[a..a + n].as_ptr(), n);
        }
    });
    let stored: usize = runs.iter().map(|&(_, n)| n).sum();
    stored
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    outside_ranges(&[(from, to)], skip)
}

/// `ranges` without the ranges of `skip`, in order: `ranges` in order and
/// apart, as [`joined`] gives them. One pass over `skip`, sorted once.
fn outside_ranges(ranges: &[(usize, usize)], mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut skip = skip.into_iter().peekable();
    let mut out = Vec::new();
    for &(from, to) in ranges {
        let mut at = from;
        while let Some(&(a, b)) = skip.peek() {
            if a >= to {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
            if b > to {
                // (it may reach into the next ranges too)
                break;
            }
            skip.next();
        }
        if at < to {
            out.push((at, to));
        }
    }
    out
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved.
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Maximum total capacity (256 MiB) and single-buffer ceiling retained in [`POOL`].
const SNAPSHOT_POOL_KEPT: usize = 256 << 20;

/// Returns a snapshot buffer to the pool: refuses zero-capacity buffers and
/// single buffers larger than [`SNAPSHOT_POOL_KEPT`], keeps at most 8 buffers
/// totaling at most [`SNAPSHOT_POOL_KEPT`] bytes, and drops evictions outside
/// [`POOL`]'s lock.
fn give_back(v: Vec<u8>) {
    if v.capacity() == 0 || v.capacity() > SNAPSHOT_POOL_KEPT {
        return;
    }
    let dropped = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(v);
        pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
        let mut dropped = if pool.len() > 8 {
            pool.drain(8..).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut total = 0usize;
        let mut i = 0;
        while i < pool.len() {
            let next = total.saturating_add(pool[i].capacity());
            if next <= SNAPSHOT_POOL_KEPT {
                total = next;
                i += 1;
            } else {
                dropped.push(pool.remove(i));
            }
        }
        dropped
    };
    drop(dropped);
}

const NOT_WATCHED: u8 = 2;

const _: () = assert!(
    cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512bw")
        && cfg!(target_feature = "bmi1")
        && cfg!(target_feature = "lzcnt")
);

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    use std::arch::x86_64::{
        _mm512_cmpneq_epi8_mask, _mm512_loadu_si512, _mm512_mask_cmpneq_epi8_mask,
        _mm512_maskz_loadu_epi8,
    };
    let len = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    // SAFETY: every load stays within `len <= a.len(), b.len()`; masked tail
    // loads suppress faults on inactive lanes for `rem in 1..64`.
    unsafe {
        while i + 128 <= len {
            let a0 = _mm512_loadu_si512(ap.add(i).cast());
            let b0 = _mm512_loadu_si512(bp.add(i).cast());
            let a1 = _mm512_loadu_si512(ap.add(i + 64).cast());
            let b1 = _mm512_loadu_si512(bp.add(i + 64).cast());
            let m0 = _mm512_cmpneq_epi8_mask(a0, b0);
            let m1 = _mm512_cmpneq_epi8_mask(a1, b1);
            if (m0 | m1) != 0 {
                return Some(if m0 != 0 {
                    i + m0.trailing_zeros() as usize
                } else {
                    i + 64 + m1.trailing_zeros() as usize
                });
            }
            i += 128;
        }
        if i + 64 <= len {
            let m0 = _mm512_cmpneq_epi8_mask(
                _mm512_loadu_si512(ap.add(i).cast()),
                _mm512_loadu_si512(bp.add(i).cast()),
            );
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            i += 64;
        }
        let rem = len - i;
        if rem != 0 {
            let k = (1u64 << rem) - 1;
            let a0 = _mm512_maskz_loadu_epi8(k, ap.add(i).cast());
            let b0 = _mm512_maskz_loadu_epi8(k, bp.add(i).cast());
            let m0 = _mm512_mask_cmpneq_epi8_mask(k, a0, b0);
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
        }
    }
    None
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    use std::arch::x86_64::{
        _mm512_cmpneq_epi8_mask, _mm512_loadu_si512, _mm512_mask_cmpneq_epi8_mask,
        _mm512_maskz_loadu_epi8,
    };
    let len = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = len;
    // SAFETY: every load stays within `len <= a.len(), b.len()`; masked tail
    // loads suppress faults on inactive lanes for `rem in 1..64`.
    unsafe {
        let rem = len & 63;
        if rem != 0 {
            i -= rem;
            let k = (1u64 << rem) - 1;
            let a0 = _mm512_maskz_loadu_epi8(k, ap.add(i).cast());
            let b0 = _mm512_maskz_loadu_epi8(k, bp.add(i).cast());
            let m0 = _mm512_mask_cmpneq_epi8_mask(k, a0, b0);
            if m0 != 0 {
                return Some(i + (63 - m0.leading_zeros() as usize));
            }
        }
        while i >= 128 {
            i -= 128;
            let a1 = _mm512_loadu_si512(ap.add(i + 64).cast());
            let b1 = _mm512_loadu_si512(bp.add(i + 64).cast());
            let a0 = _mm512_loadu_si512(ap.add(i).cast());
            let b0 = _mm512_loadu_si512(bp.add(i).cast());
            let m1 = _mm512_cmpneq_epi8_mask(a1, b1);
            let m0 = _mm512_cmpneq_epi8_mask(a0, b0);
            if (m0 | m1) != 0 {
                return Some(if m1 != 0 {
                    i + 64 + (63 - m1.leading_zeros() as usize)
                } else {
                    i + (63 - m0.leading_zeros() as usize)
                });
            }
        }
        if i >= 64 {
            i -= 64;
            let m0 = _mm512_cmpneq_epi8_mask(
                _mm512_loadu_si512(ap.add(i).cast()),
                _mm512_loadu_si512(bp.add(i).cast()),
            );
            if m0 != 0 {
                return Some(i + (63 - m0.leading_zeros() as usize));
            }
        }
    }
    None
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges.
//
// Both ran range by range on the submitting thread, a range on several
// threads only if it was 16 MiB or more. The ranges left on the CPU's side
// since the big buffers went to the card are small and many, thousands a
// frame, none of 16 MiB: their snapshots and compares ran on one thread,
// bound by one core's memory speed.
//
// So a submission's snapshots are noted as it is prepared
// and taken together when its refreshes are done, just before it goes to
// the card ([`take_snapshots`]), and the compares of everything declared
// run together after the card ([`find_all`]), both cut into pieces of
// work of about 1 MiB for a few threads that are kept ([`wide`]). The
// bytes taken and the bytes compared are the same ones: a range's bytes
// cannot change between the moment it is declared and the end of the
// preparing (a declared range is left alone by every refresh, the title's
// own copies write title memory and not the copy, and the card runs the
// lists only afterwards).

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, a batch to each call
/// of it, and the word that there is something.
struct Workers {
    jobs: Mutex<Vec<WideBatch>>,
    more: std::sync::Condvar,
}

/// The jobs of one call of [`wide`] not yet taken: the call's number and
/// the jobs.
struct WideBatch {
    jobs: std::collections::VecDeque<Job>,
}


/// The next job: the first batch's; empty batches are let go.
fn next_job(batches: &mut Vec<WideBatch>) -> Option<Job> {
    let pick = batches.iter().position(|b| !b.jobs.is_empty())?;
    let job = batches[pick].jobs.pop_front();
    batches.retain(|b| !b.jobs.is_empty());
    job
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(Vec::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        for i in 0..WIDE_THREADS {
            let _ = std::thread::Builder::new().name(format!("larp-wide-{i}")).spawn(move || {
                // (Whoever gave the jobs waits for the last of them.)
                crate::host::frame_priority();
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = next_job(&mut jobs) {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _span = crate::prof::span(crate::prof::Site::Wide);
                    job();
                }
            });
        }
    });
    workers
}

/// The threads kept for [`wide`]: a quarter of the 7800X3D's 16.
const WIDE_THREADS: usize = 4;

/// The price of a fan-out of [`wide`]: under this much work (nanoseconds,
/// all threads' sum) a call runs on the calling thread. The calling thread
/// pays some microseconds a helper woken, and a woken helper starts 4 to
/// 21 us later; a submission's flush of four small copies woke every kept
/// thread, and the wakes and the join cost more than the refreshes.
const WIDE_PRICE_NS: u64 = 60_000;

/// A call of [`wide`]'s work, estimated by its caller: nanoseconds, all
/// threads' sum. The weights lean long: work wrongly run here costs the
/// calling thread its length, work wrongly spread only the fan-out's price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Work(u64);

impl Work {
    /// Work not priced: every helper the jobs can use is woken.
    pub(crate) const UNPRICED: Work = Work(u64::MAX);

    /// `count` items of `ns` nanoseconds and `bytes` of `ps` picoseconds.
    fn of(count: usize, ns: u64, bytes: usize, ps: u64) -> Work {
        Work((count as u64).saturating_mul(ns).saturating_add((bytes as u64).saturating_mul(ps) / 1000))
    }

    /// `count` copies' refreshes of `bytes` in all: about 1 us a refresh
    /// idle, 15 while the title runs; taken as 10 us and 100 ps a byte.
    pub(crate) fn refreshes(count: usize, bytes: usize) -> Work {
        Work::of(count, 10_000, bytes, 100)
    }

    /// `count` pieces of memory copied or compared, `bytes` in all (10 GB/s).
    fn bytes(count: usize, bytes: usize) -> Work {
        Work::of(count, 10_000, bytes, 100)
    }
}

/// The helpers a call of [`wide`] wakes for `jobs` jobs of `work`, of
/// `threads` kept: none under [`WIDE_PRICE_NS`] (all run here); above it
/// one for each [`WIDE_PRICE_NS`] of work, one at least, at most one fewer
/// than the jobs (this thread takes one).
fn wide_wakes(work: Work, jobs: usize, threads: usize) -> usize {
    if jobs < 2 || work.0 < WIDE_PRICE_NS {
        return 0;
    }
    ((work.0 / WIDE_PRICE_NS) as usize).clamp(1, (jobs - 1).min(threads))
}

/// Runs `jobs` (about `work` in all) on the kept threads and on this one,
/// and returns when all of them are done. Fewer helpers woken only moves
/// jobs to this thread, which takes from the queue whatever no helper took.
fn wide(work: Work, jobs: Vec<Job>) {
    let wake = wide_wakes(work, jobs.len(), WIDE_THREADS);
    if wake == 0 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let jobs = jobs
            .into_iter()
            .map(|job| {
                let left = left.clone();
                Box::new(move || {
                    job();
                    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                    *n -= 1;
                    if *n == 0 {
                        left.1.notify_all();
                    }
                }) as Job
            })
            .collect();
        queue.push(WideBatch { jobs });
    }
    for _ in 0..wake {
        workers.more.notify_one();
    }
    loop {
        let job = {
            let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
            // Whatever is at the head of the line.
            next_job(&mut queue)
        };
        match job {
            Some(job) => {
                job()
            }
            None => break,
        }
    }
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(work: Work, jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(work, jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

thread_local! {
    /// A thread's list for [`Shadow::writing`]'s parts of a range no
    /// declared range holds yet, kept between calls.
    static PARTS: std::cell::RefCell<Vec<(usize, usize)>> = std::cell::RefCell::default();
}

/// The snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// When a submission's refreshes are done and before its lists go to the
/// card: takes the snapshots [`Shadow::writing`] noted.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    // One piece of work ([`copy_jobs`] would make one job of them, run
    // here): copied as they stand, with no job made.
    if one_job(snaps.iter().map(|s| s.2)) {
        for (src, dst, len) in snaps.into_iter().filter(|s| s.2 > 0) {
            // SAFETY: as in `copy_jobs`.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
        return;
    }
    let work = Work::bytes(snaps.len(), snaps.iter().map(|s| s.2).sum());
    wide(work, copy_jobs(snaps));
}

/// Whether work of these sizes is one piece of work for [`wide`]: no more
/// than [`WIDE_JOB`] bytes together.
fn one_job(mut sizes: impl Iterator<Item = usize>) -> bool {
    sizes.try_fold(WIDE_JOB, usize::checked_sub).is_some()
}

/// `m` locked.
fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            g
        }
    }
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// For each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// (offset, bytes), as [`Shadow::relay_merge`] takes them; found on several
/// threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    find_pieces(scans(work), |now, old| first_difference(now, old).is_some().then_some(now.len()))
}

/// [`find_all`], each piece with where in it its bytes first and last
/// differ, as (offset, (bytes, first, last)), as [`Shadow::copy_back_with`]
/// takes them.
pub(crate) fn find_all_stretches(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, (usize, usize, usize))>> {
    find_pieces(scans(work), |now, old| {
        let first = first_difference(now, old)?;
        Some((now.len(), first, last_difference(now, old).unwrap_or(first)))
    })
}

/// What [`find_pieces`] looks through for each of `work`.
fn scans(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<(usize, usize, usize, usize, usize)> {
    work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect()
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` for which `look` (the
/// copy's bytes of the piece, the snapshot's) finds something, as (offset,
/// what it found) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces<T: Clone + Send + 'static>(
    scans: Vec<(usize, usize, usize, usize, usize)>,
    look: fn(&[u8], &[u8]) -> Option<T>,
) -> Vec<Vec<(usize, T)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found<T> = Vec<(usize, usize, Vec<(usize, T)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    // The pieces of offsets `[from, to)` of a scan.
    fn pieces<T>(look: fn(&[u8], &[u8]) -> Option<T>, data: usize, before: usize, start: usize, from: usize, to: usize) -> Vec<(usize, T)> {
        let mut pieces = Vec::new();
        let mut at = from;
        while at < to {
            let n = (PIECE - (start + at) % PIECE).min(to - at);
            // SAFETY: inside the copy's mapping and its snapshot
            // (which holds the copy's bytes at the copy's offsets);
            // nothing writes either while a submission's results
            // are compared.
            let (now, old) = unsafe {
                (
                    std::slice::from_raw_parts((data + at) as *const u8, n),
                    std::slice::from_raw_parts((before + at) as *const u8, n),
                )
            };
            if let Some(t) = look(now, old) {
                pieces.push((at, t));
            }
            at += n;
        }
        pieces
    }
    // One piece of work (below it would be one job with each scan whole,
    // run here): each scan as it stands, with no job made.
    if one_job(scans.iter().map(|s| s.4.saturating_sub(s.3))) {
        return scans.into_iter().map(|(data, before, start, from, to)| pieces(look, data, before, start, from, to)).collect();
    }
    let found: Arc<Mutex<Found<T>>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found<T> = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                mine.push((which, place, pieces(look, data, before, start, from, to)));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    let mut scanned = 0;
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            scanned += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    let work = Work::bytes(count, scanned);
    wide(work, jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        if out[which].is_empty() {
            out[which] = pieces;
        } else {
            out[which].extend(pieces);
        }
    }
    out
}

/// What [`Shadow::copy_back_with`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last (`first`, `last`, as
/// [`find_all_stretches`] found them), title memory is read into
/// `title` (scratch, given that stretch's length by the read) by `read` (the
/// stretch's offset in the piece, where to, its length), the GPU's bytes
/// are put in ([`merge_piece`])
/// and `host` takes the result. The stretch's offset in the piece, with
/// `runs` (scratch) holding the runs to store, as offsets in the stretch
/// (the bytes are `title`'s); none if nothing differs or title memory is
/// not there.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    (first, last): (usize, usize),
    title: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut Vec<u8>, usize) -> bool,
) -> Option<usize> {
    // From the first byte that differs to the last: title memory is read
    // there only (a shader that sets a few words of a piece cost a read, a
    // walk and a write of all 64 KiB of it).
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    if !read(first, title, n) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn (a title write after the read marks its page written,
    // and the copy's next refresh takes it).
    runs.clear();
    merge_piece(host, old, title, 0, runs);
    host.copy_from_slice(title);
    (!runs.is_empty()).then_some(first)
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order, each given to `run`: every differing byte is
/// in a run and no equal byte is.
fn changed_runs(now: &[u8], was: &[u8], mut run: impl FnMut(usize, usize)) {
    use std::arch::x86_64::{
        _mm512_cmpneq_epi8_mask, _mm512_loadu_si512, _mm512_mask_cmpneq_epi8_mask,
        _mm512_maskz_loadu_epi8,
    };

    #[inline(always)]
    fn drain_mask(base: usize, mut diff: u64, open: &mut usize, run: &mut impl FnMut(usize, usize)) {
        if *open != usize::MAX {
            if diff == u64::MAX {
                return;
            }
            let eq_at = (!diff).trailing_zeros() as usize;
            run(*open, base + eq_at - *open);
            *open = usize::MAX;
            if eq_at > 0 {
                diff &= !((1u64 << eq_at) - 1);
            }
        }
        while diff != 0 {
            let start = diff.trailing_zeros() as usize;
            let ones = (!(diff >> start)).trailing_zeros() as usize;
            if start + ones == 64 {
                *open = base + start;
                return;
            }
            run(base + start, ones);
            diff &= !(((1u64 << ones) - 1) << start);
        }
    }

    let n = now.len().min(was.len());
    let now_ptr = now.as_ptr();
    let was_ptr = was.as_ptr();
    let mut i = 0usize;
    let mut open = usize::MAX;
    // SAFETY: every load stays within `n <= now.len(), was.len()`; masked tail
    // loads suppress faults on inactive lanes for `rem in 1..64`.
    unsafe {
        while i + 128 <= n {
            let a0 = _mm512_loadu_si512(now_ptr.add(i).cast());
            let b0 = _mm512_loadu_si512(was_ptr.add(i).cast());
            let a1 = _mm512_loadu_si512(now_ptr.add(i + 64).cast());
            let b1 = _mm512_loadu_si512(was_ptr.add(i + 64).cast());
            let m0 = _mm512_cmpneq_epi8_mask(a0, b0);
            let m1 = _mm512_cmpneq_epi8_mask(a1, b1);
            if (m0 | m1) == 0 {
                if open != usize::MAX {
                    run(open, i - open);
                    open = usize::MAX;
                }
            } else {
                if m0 != 0 || open != usize::MAX {
                    drain_mask(i, m0, &mut open, &mut run);
                }
                if m1 != 0 || open != usize::MAX {
                    drain_mask(i + 64, m1, &mut open, &mut run);
                }
            }
            i += 128;
        }
        if i + 64 <= n {
            let m0 = _mm512_cmpneq_epi8_mask(
                _mm512_loadu_si512(now_ptr.add(i).cast()),
                _mm512_loadu_si512(was_ptr.add(i).cast()),
            );
            if m0 != 0 || open != usize::MAX {
                drain_mask(i, m0, &mut open, &mut run);
            }
            i += 64;
        }
        let rem = n - i;
        if rem != 0 {
            let k = (1u64 << rem) - 1;
            let a0 = _mm512_maskz_loadu_epi8(k, now_ptr.add(i).cast());
            let b0 = _mm512_maskz_loadu_epi8(k, was_ptr.add(i).cast());
            let m0 = _mm512_mask_cmpneq_epi8_mask(k, a0, b0);
            if m0 != 0 || open != usize::MAX {
                drain_mask(i, m0, &mut open, &mut run);
            }
        }
        if open != usize::MAX {
            run(open, n - open);
        }
    }
}


impl Drop for Shadow {
    fn drop(&mut self) {
        // A buffer object's bytes kept between its uploads, counted off.
        self.upload_order.get_mut().unwrap_or_else(|e| e.into_inner()).forget();
        // Never counted (`Shadow::pieces`).
        if self.pieces {
            return;
        }
        if self.mapped {
            MAPPED.fetch_sub(self.len, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if !card.sent.get_mut().unwrap_or_else(|e| e.into_inner()).is_empty() {
                CARD_SENT.fetch_sub(1, Ordering::AcqRel);
            }
            release_card(card.size, card.reserved);
        }
    }
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
const IDLE_SHADOW_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Groups retired items into `<= IDLE_SHADOW_BATCH_BYTES` chunks so `retire_release`
/// locks are amortized while oversized evictions stay bounded in `bury`.
fn batch_shadow_chunks<T>(
    items: Vec<T>,
    len_of: impl Fn(&T) -> u64,
    mut emit: impl FnMut(usize, Vec<T>),
) {
    let mut batch: Vec<T> = Vec::new();
    let mut batch_bytes: usize = 0;
    for item in items {
        let len = usize::try_from(len_of(&item)).unwrap_or(usize::MAX);
        if !batch.is_empty() && batch_bytes.saturating_add(len) > IDLE_SHADOW_BATCH_BYTES {
            emit(batch_bytes, std::mem::take(&mut batch));
            batch_bytes = 0;
        }
        batch_bytes = batch_bytes.saturating_add(len);
        batch.push(item);
    }
    if !batch.is_empty() {
        emit(batch_bytes, batch);
    }
}

/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    // How long a loose shadow in the PC's memory may stand idle.
    const RAM_IDLE_MS: u64 = 5_000;
    // Registered buffers leave weak references even without loose windows.
    // Clean submissions skip the dirty sweep that would otherwise drop them.
    if let Ok(mut carded) = CARDED.try_lock() {
        carded.retain(|weak| weak.strong_count() != 0);
    }
    if LOOSE_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    // With the card's memory at its target, a window whose copy is in
    // it goes after the shortest wait, whatever the PC's memory says.
    let vram_tight = crate::cardmem::figures().is_some_and(|f| f.used + f.reserve() >= f.target());
    let vram_idle_ms = if vram_tight { 2_000 } else { RAM_IDLE_MS };
    let idle = |s: &Arc<Shadow>| {
        // A window of memory the GPU owns holds its bytes alone: kept.
        let limit_ms = if s.mapped || s.card.is_some() { vram_idle_ms } else { RAM_IDLE_MS };
        !s.owned
            && Arc::strong_count(s) == 1
            && crate::host::long_ago(s.used.load(Ordering::Relaxed), limit_ms, IDLE_FRAMES)
            && crate::host::references(&s.buffer) == 1
    };
    // Looked for under the read lock, which the recording threads' asks
    // share ([`loose`]): most looks find none, and the map is then never
    // locked against them.
    let found: Vec<(u64, u64)> = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        map.iter().filter(|(_, s)| idle(s)).map(|(key, _)| *key).collect()
    };
    if found.is_empty() {
        return;
    }
    let gone: Vec<Arc<Shadow>> = {
        // Asked again under the write lock, held from that look to the
        // removal: an ask since the first look may have taken the window,
        // and `loose` inserts under the write lock too.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<Arc<Shadow>> = found
            .into_iter()
            .filter_map(|key| if map.get(&key).is_some_and(&idle) { map.remove(&key) } else { None })
            .collect();
        LOOSE_LEN.store(map.len(), Ordering::Release);
        gone
    };
    if gone.is_empty() {
        return;
    }
    // Hand off release-only Shadow drops in <=16 MiB batches to bounded
    // larp-reaper once in-flight submissions complete.
    batch_shadow_chunks(gone, |s| s.len, |batch_bytes, batch| {
        crate::host::retire_release(batch_bytes, batch);
    });
}

/// Lets go of copies in the card's memory, the least recently asked for
/// first, until `bytes` of them are gone: title buffers' copies (the entry
/// stays, and its copy is made again at the next ask), then windows
/// outside buffers. Only a copy nothing holds and nothing asked for in
/// the last 2 seconds and 4 frames, of title memory (not the GPU's, the
/// fed heap's, the pieces' or a buffer object's), as [`let_go_idle`] takes
/// one.
pub(crate) fn let_go_pressed(bytes: u64) {
    let may_go = |s: &Arc<Shadow>| {
        !s.owned
            && (s.card.is_some() || s.mapped)
            && !s.fed
            && !s.pieces
            && Arc::strong_count(s) == 1
            && crate::host::long_ago(s.used.load(Ordering::Relaxed), 2_000, 4)
            && crate::host::references(&s.buffer) == 1
    };
    let mut freed = 0u64;
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = buffers_mut();
        let mut picks: Vec<(u64, (u64, usize))> = map
            .map
            .iter()
            .filter(|(_, e)| !e.taken && e.object.is_none())
            .filter_map(|(key, e)| e.shadow.as_ref().filter(|s| may_go(s)).map(|s| (s.used.load(Ordering::Relaxed), *key)))
            .collect();
        picks.sort_unstable();
        for (_, key) in picks {
            if freed >= bytes {
                break;
            }
            if let Some(entry) = map.map.get_mut(&key)
                && let Some(copy) = entry.shadow.take()
            {
                // Views staged of the copy are made again (as for a stale one).
                crate::descriptor::stage::changed(key.0, entry.end);
                freed += copy.len;
                gone.push(copy);
            }
        }
    }
    if freed < bytes && LOOSE_LEN.load(Ordering::Acquire) != 0 {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let mut picks: Vec<(u64, (u64, u64))> =
            map.iter().filter(|(_, s)| may_go(s)).map(|(key, s)| (s.used.load(Ordering::Relaxed), *key)).collect();
        picks.sort_unstable();
        for (_, key) in picks {
            if freed >= bytes {
                break;
            }
            if let Some(copy) = map.remove(&key) {
                freed += copy.len;
                gone.push(copy);
            }
        }
        LOOSE_LEN.store(map.len(), Ordering::Release);
    }
    if gone.is_empty() {
        return;
    }
    // As `let_go_idle` hands them off.
    batch_shadow_chunks(gone, |s| s.len, |batch_bytes, batch| {
        crate::host::retire_release(batch_bytes, batch);
    });
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Bytes from a title address to the end of the host buffer: a copy in
    /// the card's memory is made on 64 KiB ([`Shadow::owned_copy`],
    /// [`Shadow::uploaded_copy`]), so a view the host wants on 256 bytes
    /// has room past the title's last byte.
    pub(crate) fn room(&self, address: u64) -> u64 {
        let width = if self.owned { self.len.next_multiple_of(1 << 16) } else { self.len };
        (self.start + width).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// An answer of [`find`] the bind path kept (`crate::draw`) is used again: a window's use is noted
    /// as [`loose`] notes each ask, so that [`let_go_idle`] lets it go only
    /// after the idle time from its last use.
    pub(crate) fn used_again(&self) {
        if self.window {
            crate::host::note_used(&self.used);
        }
    }

    /// A use by `list` of `len` bytes at `address` of a copy it asked for
    /// already ([`Shadow::refresh`]) with nothing emptied since
    /// (`HostList::refresh_key`): the list holds the copy and brings it up
    /// to date, so what is left of the ask is the window's use noted
    /// ([`Shadow::used_again`]) and, for a buffer object's copy, the list's
    /// use of it while a write lock on it is open (a lock may open between
    /// two uses).
    pub(crate) fn used_by(self: &Arc<Self>, list: &HostList) {
        self.used_again();
        if let Some(object) = &self.uploaded
            && object.lock_open()
        {
            list.note_open_use(object);
        }
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // The layer's card buffer: only held.
        if self.owned {
            self.owned_use(list);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// Whether the copy's card buffer is the layer's own (memory the GPU
    /// owns, a buffer of pieces, and unlike [`Shadow::owned`] also a buffer
    /// object's copy and the fed heap): what a list needs of it is only
    /// that the list holds it ([`Shadow::owned_use`]).
    pub(crate) fn only_held(&self) -> bool {
        self.owned
    }

    /// Whether [`Shadow::owned_use`] only needs [`HostList::hold_copy`] (no
    /// uploaded buffer object or fed heap check).
    pub(crate) fn is_simple_owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// Clamps `len` starting at `address` to the end of this copy.
    pub(crate) fn clamp_len(&self, address: u64, len: u64) -> u64 {
        len.min(self.start + self.len - address)
    }

    /// An ask of `list` for `asked` bytes at `address` (by `ask`) of a copy
    /// whose card buffer is the layer's ([`Shadow::only_held`]): nothing to
    /// bring up to date; the copy, and with it its buffer, lives until the
    /// list is reset, and the submission's plan counts it as read by the
    /// list (`HostList::hold_copy`, once per list). Whether this was the
    /// list's first hold of it. A buffer object's copy also notes the use
    /// if a write lock on the object is open now: a list's read of it under
    /// an open lock is asked here, or follows an ask in the same list made
    /// while that lock was open (`crate::bufobj::opened`).
    pub(crate) fn owned_use(self: &Arc<Self>, list: &HostList) -> bool {
        let first = list.hold_copy(self);
        // A buffer object's copy: its truth is title memory, which is not
        // the GPU's. A list that uses it while a write lock on it is open is
        // noted.
        if let Some(object) = &self.uploaded {
            if object.lock_open() {
                list.note_open_use(object);
            }
            return first;
        }
        // The fed heap: its truth is title memory, not the GPU's. With the
        // feed's check the list notes the read, for its submission.
        if self.fed {
            return first;
        }
        first
    }

    /// Brings exactly `len` bytes at `address` up to date when `list` is
    /// submitted, copied whole from title memory with nothing asked of the
    /// guards or the write watch ([`Shadow::take_exact`]): a root view read
    /// by the engine's size (`crate::rootsize`). Keeps the copy alive until
    /// the list is reset.
    pub(crate) fn refresh_exact(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.owned {
            self.owned_use(list);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_exact(self, address as usize, len as usize);
    }

    /// The host buffer's bytes and its creation flags: what every buffer
    /// view made on it is bounded and typed by. Asked of the host once, a
    /// call into it otherwise at every view.
    pub(crate) fn host_shape(&self) -> (u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS) {
        *self.host_shape.get_or_init(|| {
            // SAFETY: a live buffer.
            let d = unsafe { self.buffer.GetDesc() };
            (d.Width, d.Flags)
        })
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        Shadow {
            buffer,
            host_shape: std::sync::OnceLock::new(),
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            verified: (0..((start + len).div_ceil(PAGE as u64) as usize).div_ceil(CHUNK) - start as usize / PAGE / CHUNK).map(|_| AtomicU64::new(0)).collect(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            pending_count: AtomicUsize::new(0),
            flights: Mutex::default(),
            before: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            card: None,
            window: false,
            mapped: false,
            owned: false,
            taken: false,
            pieces: false,
            fed: false,
            lines: None,
            uploaded: None,
            direct: None,
            unzeroed: false,
            readback: None,
            held: Default::default(),
            slab: None,
            upload_order: Mutex::new(Last::default()),
        }
    }

    /// The host copy object of a buffer of pieces (`crate::pieces`):
    /// `buffer` holds the pieces at addresses `[start, start + len)` (`start`
    /// on 64 KiB), and the copy is memory the GPU owns, as
    /// [`Shadow::owned_copy`]'s, with no page of it noted and not counted
    /// with the copies.
    pub(crate) fn pieces(buffer: ID3D12Resource, start: u64, len: u64) -> Shadow {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, 0);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.pieces = true;
        shadow
    }

    /// Whether this is a buffer of pieces (`crate::pieces`).
    pub(crate) fn pieces_buffer(&self) -> bool {
        self.pieces
    }

    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`): a buffer in the card's memory of the
    /// copy's size on 64 KiB, made zeroed, that no CPU maps. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A copy of 1 MiB or less is placed in a heap shared with other such
    /// copies, in a range never placed before (`crate::ownedslab`), so it
    /// is still zeroed.
    ///
    /// A taken buffer's copy (not a readback's) is placed so in card memory
    /// the CPU maps, as a buffer object's is ([`Shadow::uploaded_copy`]):
    /// its first bytes and a close of a write lock on it are then written
    /// there in place where that is as safe as the queued upload
    /// ([`first_in_place`], [`in_place`]). Where it does not fit there it is
    /// placed as any other.
    fn owned_copy(start: u64, len: u64, window: bool) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let taken = !window && crate::regions::in_taken(start as usize, len as usize);
        let readback = if taken { crate::copyback::readbacks::of(start as usize, len as usize) } else { None };
        let host = host()?;
        // Placed with other copies (`crate::ownedslab`), zeroed as a
        // committed buffer is.
        let mut slab = None;
        let mut direct = None;
        let mapped = (taken && readback.is_none())
            .then(|| crate::ownedslab::place(size, crate::ownedslab::CopyKind::Taken))
            .flatten()
            .and_then(|(heap, offset, place)| {
                let buffer = host.uav_buffer_from(&heap.heap, offset, size).filter(|b| heap.hold(b))?;
                slab = Some(place);
                direct = heap.mapped(offset).map(Direct::new);
                Some(buffer)
            });
        let placed = mapped.or_else(|| {
            crate::ownedslab::place(size, crate::ownedslab::CopyKind::Owned).and_then(|(heap, offset, place)| {
                let buffer = host.owned_title_buffer(size, Some((&heap.heap, offset))).filter(|buffer| heap.hold(buffer))?;
                slab = Some(place);
                Some(buffer)
            })
        });
        let buffer = match placed {
            Some(buffer) => buffer,
            None => host.owned_title_buffer(size, None)?,
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.owned = true;
        shadow.slab = slab;
        shadow.taken = taken;
        shadow.readback = readback;
        shadow.direct = direct;
        Some(shadow)
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    pub(crate) fn owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// The title's graphics heap fed (`crate::heapfeed`): a buffer in the
    /// card's memory of the heap's title buffer's size on 64 KiB, made
    /// zeroed, placed over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). The heap is card memory
    /// the CPU maps (the owner's card has Resizable BAR), which the feed
    /// alone writes, through [`Shadow::fed_mapped`]; nothing reads the
    /// mapping, and to everything else the copy is one no CPU maps. (Where
    /// such a heap cannot be made there is no fed copy, and the heap is not
    /// fed.) Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let host = host()?;
        let (buffer, heap, data) = host.uav_buffer_in_mapped_heap(size, LEAD)?;
        let mapped = data as usize;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fed = true;
        shadow.lines = Some(Lines { heap, bytes: size, made: Mutex::new(Vec::new()), mapped });
        Some(shadow)
    }

    /// The fed heap's buffer as the CPU maps it: the place of the first
    /// byte of the copy's title range ([`Shadow::span`]), write-combined,
    /// for the feed to write and nothing to read. `None` where the copy's
    /// heap is not card memory the CPU maps ([`Shadow::fed_copy`]).
    pub(crate) fn fed_mapped(&self) -> Option<*mut u8> {
        self.lines.as_ref().map(|lines| lines.mapped as *mut u8).filter(|mapped| !mapped.is_null())
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// The fed heap's copy is placed in a heap of the layer's for this
    /// ([`Shadow::fed_copy`]), [`LEAD`] bytes up: the buffers from its other
    /// lines take no memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// A view in the copy's first lines has no line above the copy's start
    /// below it: its buffer starts in the [`LEAD`] lines below the copy,
    /// whose bytes no view reads (a view begins in the copy). Every other
    /// copy is a buffer of its own with no heap to place in: its views off
    /// its elements are left null. Unordered views off an element are not
    /// made here at all (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(&self, address: u64, element: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let lines = self.lines.as_ref()?;
        let offset = address.checked_sub(self.start)?;
        let from = grid_start(offset, element, LEAD)?;
        let end = LEAD + lines.bytes;
        if from >= end {
            return None;
        }
        let bytes = end - from;
        let at = LEAD + offset - from;
        let mut made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = made.iter().find(|m| m.0 == from) {
            return Some((buffer.1.clone(), at, bytes));
        }
        let buffer = host()?.uav_buffer_from(&lines.heap, from, bytes)?;
        made.push((from, buffer.clone()));
        Some((buffer, at, bytes))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed
    }

    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    pub(crate) fn writes_stay(&self) -> bool {
        self.fed
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a buffer in the card's memory of the
    /// object's size on 64 KiB, made zeroed, that no CPU maps; counted
    /// apart from the copies of memory the GPU owns.
    ///
    /// With the thread that makes their heaps ahead (`crate::ahead`) it is
    /// placed with other copies (`crate::ownedslab`: up to 1 MiB with the
    /// copies of memory the GPU owns, up to 32 MiB in the larger heaps), in
    /// a range never placed before, so zeroed as a committed buffer is, and
    /// with the same description and state (`Host::uav_buffer_from`).
    ///
    /// Else, or where there is no room (the heap placed in is full and the
    /// next is not made: not yet, or the card's budget or the bound of the
    /// heaps kept refuses it), it was committed: a call into the kernel of 3
    /// to 50 ms on the recording thread whose bind asked for the copy. With
    /// `piece` it is then a piece of a heap in the card's memory that there
    /// is (`Host::uav_buffer_existing`), placed with no such call. A piece
    /// is not zeroed, so the copy's first upload, which goes ahead of the
    /// first submission that can name it, writes the buffer to its end
    /// ([`Shadow::first_upload`]): every byte of it reads as the committed
    /// one's did. With no piece free it is committed, as before.
    ///
    /// Placed, it is in card memory the CPU maps (`crate::ownedslab`), and
    /// a close of a write lock writes it there in place where that is as
    /// safe as the queued upload ([`in_place`]). Committed or in a piece it
    /// is uploaded through the copy queue, as before.
    fn uploaded_copy(object: Arc<crate::bufobj::Object>, piece: bool) -> Option<Shadow> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        let host = host()?;
        let mut slab = None;
        let mut direct = None;
        let placed = if crate::ahead::running() {
            crate::ownedslab::place(size, crate::ownedslab::CopyKind::Uploaded).and_then(|(heap, offset, place)| {
                let buffer = host.uav_buffer_from(&heap.heap, offset, size).filter(|b| heap.hold(b))?;
                slab = Some(place);
                direct = heap.mapped(offset).map(Direct::new);
                Some(buffer)
            })
        } else {
            None
        };
        let (buffer, unzeroed) = match placed {
            Some(buffer) => (buffer, false),
            None => match piece.then(|| host.uav_buffer_existing(size)).flatten() {
                Some(buffer) => (buffer, true),
                None => (host.uav_buffer(size)?, false),
            },
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.uploaded = Some(object);
        shadow.direct = direct;
        shadow.unzeroed = unzeroed;
        shadow.slab = slab;
        Some(shadow)
    }

    /// The bytes of the copy's first upload ([`first_sends`]): the title's,
    /// and for a copy in a piece that is not zeroed (`unzeroed`) zeros from
    /// there to the buffer's end (its size on 64 KiB), which a view may read
    /// ([`Shadow::room`]) and a zeroed buffer holds as zeros.
    fn first_upload(&self) -> u64 {
        if self.unzeroed { self.len.next_multiple_of(1 << 16) } else { self.len }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // The fed heap: what shaders write stays in its card buffer, and
        // nothing comes back (the title's CPU reads none of it). The list
        // holds it, as any copy it uses.
        if self.fed {
            list.hold_copy(self);
            return;
        }
        let len = len.min(self.left(address));
        // A buffer object's copy: shaders writing it is a fault of the
        // class's rule. The object leaves the class (mirrored from its next
        // lookup); what these shaders write stays in this copy.
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            list.hold_copy(self);
            return;
        }
        // Memory the GPU owns: what shaders write stays in the copy; of a
        // readback object it is copied back behind the submission.
        if self.owned {
            if self.pieces {
                crate::pieces::gpu_written(address);
            }
            list.hold_copy(self);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            }
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission: a card copy of a flight writes `[address, address +
    /// len)` of this copy from another copy's bytes (`crate::host`'s
    /// refreshes done on the card, its `Closed` ranges). As [`Shadow::writing`]
    /// for refreshes (they leave the range alone until the flight lands)
    /// and for the flights' counts, but with no snapshot: nothing of such a
    /// range is put back into title memory, and the title's bytes are not
    /// put in beside it either ([`Shadow::merge_under_writes`]: the card
    /// copy would write over them).
    ///
    /// These ranges were declared with `writing` before, and in windows
    /// mapped in the card's memory ([`WINDOW_MAPPED_MOST`]) its snapshot read
    /// them over the bus, write-combined: under 1 MB a frame made the
    /// snapshots ten times slower.
    pub(crate) fn closing(&self, address: usize, len: usize) {
        if self.owned {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        if pending.contains(&range) {
            return;
        }
        pending.push(range);
        pending.closed.insert(range);
        self.pending_count.store(pending.len(), Ordering::Release);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.owned {
            return;
        }
        let range = (address, address + len);
        let mut pending = locked(&self.pending);
        // Counted for this submission (once), whether or not an earlier one
        // still holds the range (the copy-back runs on its own thread).
        {
            let mut flights = locked(&self.flights);
            flights.declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times. A range
        // declared closed only (`closing`) has no snapshot yet: it gets one
        // now, as a range shaders write.
        if pending.contains(&range) {
            if !pending.closed(&range) || self.card.is_some() {
                return;
            }
            pending.closed.remove(&range);
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.pending_count.store(pending.len(), Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        // (In the thread's kept list.)
        let mut parts = PARTS.take();
        pending.snapshot_parts(range, self.start as usize, self.len as usize, &mut parts);
        pending.push(range);
        self.pending_count.store(pending.len(), Ordering::Release);
        let total = self.len as usize;
        let mut before = locked(&self.before);
        let snapshot = before.get_or_insert_with(|| {
            pooled(total)
        });
        let at = snapshot.as_mut_ptr() as usize;
        let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        let data = self.data as usize;
        snaps.extend(parts.drain(..).filter(|&(from, to)| from < to).map(|(from, to)| (data + from, at + from, to - from)));
        PARTS.set(parts);
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). So not the
    /// title's bytes either, as they were read a moment before: only the
    /// runs of bytes the GPU changed are stored ([`merge_piece`],
    /// [`store_runs`]). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`]. `found` is the pieces of the range that
    /// differ from the snapshot, with where they differ, found beforehand
    /// ([`find_all_stretches`]) once the submission had run: what may write
    /// the declared ranges since (the merge under writes) puts the same
    /// bytes into the copy and the snapshot, so the stretch found holds
    /// every byte that differs now.
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Vec<(usize, (usize, usize, usize))>) -> usize {
        // (Memory the GPU owns has no declared ranges to put back.)
        if self.owned {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: title memory read only where the GPU wrote.
            let differing = found;
            // The pieces' guards opened together.
            self.opening(differing.iter().map(|&(at, (n, _, _))| (at, n)));
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut runs) = (Vec::new(), Vec::new());
            for (at, (n, first, last)) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut Vec<u8>, n: usize| crate::host::read_title_into((start + at + first) as *const u8, title, n);
                let Some(first) = back_piece(host, old, (first, last), &mut title, &mut runs, read) else {
                    continue;
                };
                // Only the runs the GPU changed ([`merge_piece`]).
                written += store_runs(start + at + first, &title, &runs);
            }
        }
        written
    }

    /// The relay, for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, those
    /// bytes only ([`merge_piece`]), and the stretch from the first to the
    /// last of them into the snapshot, so that the next flight's merge
    /// finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || self.owned || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_title_into((start + at) as *const u8, title, n) {
            return 0;
        }
        let mut runs = Vec::new();
        merge_piece(now, held, title, 0, &mut runs);
        held.copy_from_slice(now);
        store_runs(start + at, title, &runs)
    }

    /// After [`Shadow::copy_back_with`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// Several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
        if !free.is_empty() {
            if free.len() <= 8 {
                pending.retain(|r| !free.contains(r));
            } else {
                let free: crate::host::FastSet<(usize, usize)> = free.into_iter().collect();
                pending.retain(|r| !free.contains(r));
            }
            self.pending_count.store(pending.len(), Ordering::Release);
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = before.take() {
            drop(before);
            give_back(bytes);
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) != 0 && !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind, and why: a range shaders may be writing holds a
    /// page the title wrote since the copy last took it. The answer comes
    /// from the write-watch journal alone, as the submission's one asking
    /// left it (`crate::watch::asked`); where the journal cannot say it is
    /// yes. A page the copy never took whole counts as written if the title
    /// ever wrote it. Why: 0 the memory
    /// is not write-watched, 1 the submission's asking did not cover the
    /// range (view memory that is guarded and not write-watched), 2 the
    /// journal has a page there that the title wrote since the copy took
    /// it (whole 64 KiB pages: the title may have written other bytes of
    /// the page than the declared ones).
    pub(crate) fn stale_why(&self, address: usize, len: usize) -> Option<usize> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to || self.pending_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return None;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return Some(0);
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().find_map(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => written
                .iter()
                .any(|&(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                .then_some(2),
            None => Some(1),
        })
    }

    /// Where [`Shadow::stale_why`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::Host::execute_late`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        // Memory the GPU owns: the title's bytes are never put in.
        if from >= to || self.owned {
            return false;
        }
        // Not the closed ranges ([`Shadow::closing`]): a card copy of a
        // flight writes them over whatever is put in now, and the step
        // that reads them is itself done on the card behind it.
        let busy: Vec<(usize, usize)> = {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending
                .iter()
                .filter(|&&(a, e)| a < to && e > from && !pending.closed(&(a, e)))
                .map(|&(a, e)| (a.max(from), e.min(to)))
                .collect()
        };
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        // Made at the first stale page (most calls find none).
        let mut title: Vec<u8> = Vec::new();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched: the
            // flights were settled several times a frame for nothing.
            let Some((now, written)) = crate::watch::writes(a, e) else {
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                written
                    .iter()
                    .filter(|&&(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                    .map(|&(page, _)| page)
                    .collect()
            };
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                if title.len() < n {
                    title.resize(n, 0);
                }
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread (the module's notes) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_title(lo as *const u8, title) {
                    continue;
                }
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    runs.clear();
                    changed_runs(title, held, |r, m| runs.push((r, m)));
                    if runs.len() > *runs_left {
                        return true;
                    }
                    *runs_left -= runs.len();
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        self.card_changed(at + r, at + r + m);
                    }
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    runs.clear();
                    changed_runs(title, held, |r, m| runs.push((r, m)));
                    for &(r, m) in &runs {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                        // (Found stale before this lock: not as a refresh's walk notes it.)
                        self.verified[page / CHUNK - base / CHUNK].store(0, Ordering::Release);
                    }
                }
            }
        }
        false
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // Memory the GPU owns: the copy holds its bytes.
        if self.owned {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        // (Nothing declared: no lock, no list.)
        let mut busy: Vec<(usize, usize)> = if self.pending_count.load(Ordering::Acquire) == 0 {
            Vec::new()
        } else {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect()
        };
        // Around ranges shaders are writing: the gaps between them, found
        // once, in the list's place.
        let writes = !busy.is_empty();
        if writes {
            gaps_between(from, to, &mut busy);
        }
        let whole = [(from, to)];
        let gaps: &[(usize, usize)] = if writes { &busy } else { &whole };
        // Final ranges there (`crate::finals`): taken once per generation,
        // never asked about; the rest as below.
        if crate::finals::touches(from, to) {
            if let Some(bytes) = self.update_final(gaps) {
                return bytes;
            }
        }
        if writes {
            // The gaps, each as below (in the world most submissions have
            // such ranges; copying the gaps whole cost ~1 s per frame).
            return gaps.iter().map(|&(a, e)| self.update_free(a, e)).sum();
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `gaps` (in order, apart; where no shader
    /// writes) when final ranges lie there (`crate::finals::refresh`):
    /// their parts the copy does not hold at their generation are copied,
    /// the others left alone with nothing asked, and the rest of each gap
    /// is brought up to date as
    /// [`Shadow::update_free`] does ([`Shadow::update_pieces`]). `None`
    /// (nothing done) if no final range meets a gap.
    fn update_final(&self, gaps: &[(usize, usize)]) -> Option<usize> {
        let mut any = false;
        let mut bytes = 0;
        // The parts outside final ranges, each with its gap.
        let mut pieces: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &(from, to) in gaps {
            let once = |a: usize, b: usize| {
                self.copy(a, b)
            };
            match crate::finals::refresh(&self.held, from, to, once) {
                Some((plain, copied)) => {
                    any = true;
                    bytes += copied;
                    pieces.extend(plain.into_iter().map(|(a, b)| (a, b, (from, to))));
                }
                None => pieces.push((from, to, (from, to))),
            }
        }
        if !any {
            return None;
        }
        Some(bytes + self.update_pieces(&pieces))
    }

    /// Brings `pieces` (in order, apart; each with the gap of
    /// [`Shadow::update`] it lies in) up to date as [`Shadow::update_free`]
    /// does, where the rest of their gaps is final ranges just brought up
    /// to date. The pieces of a gap whose pages meet are one asking of the
    /// write watch or the guards; a final range that covers a whole page
    /// between two pieces splits them, and its pages are not asked about. A
    /// page is noted copied if its gap holds all of it that is in the copy:
    /// the bytes of it outside the pieces are final and in the copy.
    fn update_pieces(&self, pieces: &[(usize, usize, (usize, usize))]) -> usize {
        let mut bytes = 0;
        let mut i = 0;
        while i < pieces.len() {
            let span = pieces[i].2;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].2 == span && pieces[k].0 / PAGE <= (pieces[k - 1].1 - 1) / PAGE + 1 {
                k += 1;
            }
            let group: Vec<(usize, usize)> = pieces[i..k].iter().map(|&(a, b, _)| (a, b)).collect();
            i = k;
            let (first, last) = (group[0].0, group[group.len() - 1].1);
            if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
                if let Some((now, written)) = crate::watch::writes(first, last) {
                    self.watched.store(1, Ordering::Relaxed);
                    let copied = self.copy_stale_pieces(&group, span, now, &written);
                    bytes += copied;
                    continue;
                }
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            // Not watched (or nothing asked): copied whole.
            bytes += group.iter().map(|&(a, b)| self.update_free(a, b)).sum::<usize>();
        }
        bytes
    }

    /// [`Shadow::copy_stale`] of the pieces of one asking (in order, apart,
    /// in the gap `span`): which pages are stale is decided for all of
    /// them before any page is noted, so a page two pieces share is copied
    /// in both; a page is noted copied at `now` if `span` holds all of it
    /// that is in the copy.
    fn copy_stale_pieces(&self, pieces: &[(usize, usize)], span: (usize, usize), now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let first = pieces[0].0 / PAGE;
        let last = (pieces[pieces.len() - 1].1 - 1) / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().skip_while(|&&(p, _)| p < first).peekable();
        // Per page of the pieces: stale, and why.
        let mut stale: Vec<Option<bool>> = Vec::with_capacity(last + 1 - first);
        for page in first..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            if *at == 0 || write > *at {
                stale.push(Some(*at == 0));
                if (page * PAGE).max(start) >= span.0 && ((page + 1) * PAGE).min(end) <= span.1 {
                    *at = now;
                }
                self.verified[page / CHUNK - base / CHUNK].store(0, Ordering::Release);
            } else {
                stale.push(None);
            }
        }
        let mut bytes = 0;
        for &(a, b) in pieces {
            let mut run: Option<usize> = None;
            let (lo, hi) = (a / PAGE, (b - 1) / PAGE);
            for page in lo..=hi + 1 {
                let is_stale = page <= hi && stale[page - first].is_some();
                if is_stale {
                    run.get_or_insert(page);
                } else if let Some(r) = run.take() {
                    bytes += self.copy((r * PAGE).max(a), (page * PAGE).min(b));
                }
            }
        }
        bytes
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            // Nothing noted written in the range's chunks since refreshes
            // that left none of their pages stale: the journal would give
            // for them what it gave then, and the walk below would copy and
            // note nothing (most refreshes of a frame; the walk is by page,
            // 256 of them for 16 MiB, here and in the journal).
            {
                let base = self.start as usize / PAGE / CHUNK;
                if crate::watch::unchanged(from, to, |chunk| self.verified[chunk - base].load(Ordering::Acquire)) {
                    return 0;
                }
            }
            if let Some((now, written)) = crate::watch::writes(from, to) {
                self.watched.store(1, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written, written.change());
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        self.copy(from, to);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking; `change`: the journal's change they were read at), whole
    /// pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)], change: u64) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = base..base + copied.len();
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run) = (0, None);
        let last = (to - 1) / PAGE;
        // Of the walk's pages in the chunk at hand: whether one was stale,
        // and whether one is left so ([`Shadow::verified`]).
        let (mut stale, mut left) = (false, false);
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            if *at == 0 || write > *at {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                stale = true;
                left |= *at == 0 || write > *at;
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
            }
            // The walk's last page in its chunk: the chunk is verified if
            // the walk held all of its pages in the buffer and left none
            // stale, and no longer if the walk found one stale.
            if page == last || (page + 1) % CHUNK == 0 {
                let chunk = page / CHUNK;
                let whole = (chunk * CHUNK).max(from / PAGE) <= (chunk * CHUNK).max(pages.start)
                    && page + 1 >= ((chunk + 1) * CHUNK).min(pages.end);
                let seen = &self.verified[chunk - pages.start / CHUNK];
                if whole && !left {
                    seen.store(change + 1, Ordering::Release);
                } else if stale {
                    seen.store(0, Ordering::Release);
                }
                (stale, left) = (false, false);
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            bytes += self.copy((first * PAGE).max(from), ((last + 1) * PAGE).min(to));
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// At submission, the ranges of title memory a submission's lists read
    /// through views of the engine's size (`crate::rootsize`), in any
    /// order: each is copied whole ([`Shadow::take_exact`]) but where
    /// shaders of a submission not yet copied back may be writing (those
    /// parts are left as [`Shadow::update`] leaves them), and where final
    /// ranges the copy holds lie (`crate::finals`).
    /// Returns the ranges after joining, the bytes copied and the bytes
    /// left alone under shader writes.
    pub(crate) fn take_exact(&self, ranges: Vec<(usize, usize)>) -> (usize, usize, usize) {
        if self.owned {
            return (0, 0, 0);
        }
        let ranges = self.cut(ranges);
        let (Some(&(from, _)), Some(&(_, to))) = (ranges.first(), ranges.last()) else {
            return (0, 0, 0);
        };
        let count = ranges.len();
        let asked: usize = ranges.iter().map(|r| r.1 - r.0).sum();
        let busy = self.busy(from, to);
        let free = if busy.is_empty() { ranges } else { outside_ranges(&ranges, busy) };
        let mut copied = 0;
        for &(lo, hi) in &free {
            // Final ranges there (`crate::finals`): taken once per
            // generation, then left alone.
            let once = |a: usize, b: usize| self.copy(a, b);
            match crate::finals::refresh(&self.held, lo, hi, once) {
                Some((plain, bytes)) => {
                    copied += bytes;
                    for (a, b) in plain {
                        copied += self.copy(a, b);
                    }
                }
                // (No final range there, as for nearly every range: no
                // list of one made.)
                None => copied += self.copy(lo, hi),
            }
        }
        let free_bytes: usize = free.iter().map(|r| r.1 - r.0).sum();
        (count, copied, asked - free_bytes)
    }

    /// `ranges` of title memory cut to the buffer, in order, those that
    /// overlap or touch as one (in the list given).
    fn cut(&self, mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        ranges.retain_mut(|r| {
            *r = (r.0.max(start), r.1.min(end));
            r.0 < r.1
        });
        joined(ranges)
    }

    /// The ranges shaders of a submission not yet copied back may be
    /// writing, cut to title memory `[from, to)`: what a refresh leaves
    /// alone, as [`Shadow::update`] does.
    fn busy(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if self.pending_count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect()
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
        CARD_ANY_DIRTY.store(true, Ordering::Release);
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the GPU
    /// address of the card side's bytes from before if made yet, and their
    /// size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<u64>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|b| b.1);
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size).map(|made| {
            // SAFETY: a live buffer.
            let gpu = unsafe { made.GetGPUVirtualAddress() };
            (made, gpu)
        });
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// Before a copy-back puts `pieces` (offset in the copy, bytes) into
    /// title memory: their guards opened together
    /// (`crate::watch::opening`).
    pub(crate) fn opening(&self, pieces: impl Iterator<Item = (usize, usize)>) {
        let start = self.start as usize;
        crate::watch::opening(pieces.map(|(at, n)| (start + at, n)));
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, those bytes only, as
    /// [`Shadow::copy_back_with`] puts them; the CPU's side takes the
    /// stretch from the first to the last of them merged (the title's
    /// bytes as read between them) and sends it up before the next
    /// submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        let mut written = 0;
        if crate::host::read_title_into((start + at) as *const u8, title, n) {
            // As in `copy_back_with`: the card's byte where it is not what
            // it was before the submission, else the title's as read; the
            // CPU's side takes that, and only the card's runs are stored.
            let mut runs = Vec::new();
            merge_piece(gpu, old, title, 0, &mut runs);
            old.copy_from_slice(title);
            written = store_runs(start + at, title, &runs);
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, those bytes
    /// only ([`merge_piece`]), and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_title((start + at) as *const u8, title);
        let mut runs = Vec::new();
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            merge_piece(&gpu[a..b], &held[a..b], &mut title[a..b], a, &mut runs);
            held[a..b].copy_from_slice(&gpu[a..b]);
        }
        if !mapped {
            return 0;
        }
        store_runs(start + at, title, &runs)
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// its copy is made in the card's memory, never from title memory.
    taken: bool,
    /// Of such a buffer: title memory holds bytes the CPU wrote (initial
    /// data, a write lock closed) that go up to the copy once it is made.
    upload: bool,
    /// A buffer object of `crate::bufobj`, in its class or not: while in
    /// the class its copy is [`Shadow::uploaded_copy`], made at its first
    /// use; once it has left the class, a mirrored copy.
    object: Option<Arc<crate::bufobj::Object>>,
}

/// Title buffers by (start address, resource), with their copy once made,
/// plus a max-end segment tree (`BufferIndex`), patched with every key added
/// or removed, for O(log n) containment queries without the `.take(64)`
/// truncation bug on deeply nested buffers.
/// Read by every lookup ([`find`]) of every recording thread; written where
/// an entry is registered, removed or reclassed, or its copy is made or let
/// go.
static BUFFERS: RwLock<Buffers> = RwLock::new(Buffers::new());

struct Buffers {
    map: BTreeMap<(u64, usize), Entry>,
    index: BufferIndex,
}

impl Buffers {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            index: BufferIndex { keys: Vec::new(), ends: Vec::new(), size: 0 },
        }
    }

    fn index(&self) -> &BufferIndex {
        &self.index
    }

    /// `map.insert`, with the index patched to match.
    fn insert(&mut self, key: (u64, usize), entry: Entry) -> Option<Entry> {
        self.index.insert(key, entry.end);
        let old = self.map.insert(key, entry);
        debug_assert!(self.index.matches(&self.map));
        old
    }

    /// `map.remove`, with the index patched to match.
    fn remove(&mut self, key: &(u64, usize)) -> Option<Entry> {
        let old = self.map.remove(key);
        if old.is_some() {
            self.index.remove(*key);
            debug_assert!(self.index.matches(&self.map));
        }
        old
    }

    /// An entry, to set its copy or its upload: never its `end`, which the
    /// index holds.
    fn get_mut(&mut self, key: &(u64, usize)) -> Option<&mut Entry> {
        self.map.get_mut(key)
    }

    /// The entries in `range`, to set their copy or their upload: never
    /// their `end`, which the index holds.
    fn range_mut(&mut self, range: std::ops::RangeInclusive<(u64, usize)>) -> impl Iterator<Item = &mut Entry> {
        self.map.range_mut(range).map(|(_, e)| e)
    }
}

impl std::ops::Deref for Buffers {
    type Target = BTreeMap<(u64, usize), Entry>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

/// Power-of-two max-end segment tree over `Buffers::map` in sorted key order.
/// Answers "rightmost buffer starting at or below `address` with `end >= end_req`"
/// and range-maximum `end` queries in O(log n).
///
/// Patched in place as keys come and go ([`BufferIndex::insert`],
/// [`BufferIndex::remove`]); it never shrinks. No query reads past the
/// leaves of `keys`, so all that `size` must give is room (`size >=
/// keys.len()`, a power of two or 0 when empty) with the unused leaves 0.
struct BufferIndex {
    keys: Vec<(u64, usize)>,
    ends: Vec<u64>,
    size: usize,
}

impl BufferIndex {
    /// The key `key` with the end `end`: a new leaf in its place, the leaves
    /// after it moved up by one, or the leaf of a key already there set.
    fn insert(&mut self, key: (u64, usize), end: u64) {
        let at = self.keys.partition_point(|k| *k < key);
        if self.keys.get(at) == Some(&key) {
            self.ends[self.size + at] = end;
            self.lift(at, at + 1);
            return;
        }
        let len = self.keys.len();
        if len == self.size {
            self.grow();
        }
        let size = self.size;
        self.keys.insert(at, key);
        self.ends.copy_within(size + at..size + len, size + at + 1);
        self.ends[size + at] = end;
        self.lift(at, len + 1);
    }

    /// The key `key`, which is there, out: the leaves after it moved down
    /// by one and the last one left 0.
    fn remove(&mut self, key: (u64, usize)) {
        let at = self.keys.partition_point(|k| *k < key);
        let len = self.keys.len();
        let size = self.size;
        self.keys.remove(at);
        self.ends.copy_within(size + at + 1..size + len, size + at);
        self.ends[size + len - 1] = 0;
        self.lift(at, len);
    }

    /// Twice the leaves (one for an empty tree), the leaves laid out again
    /// and every inner node recomputed.
    fn grow(&mut self) {
        let len = self.keys.len();
        let size = (self.size * 2).max(1);
        let mut ends = vec![0u64; 2 * size];
        ends[size..size + len].copy_from_slice(&self.ends[self.size..self.size + len]);
        for node in (1..size).rev() {
            ends[node] = ends[2 * node].max(ends[2 * node + 1]);
        }
        self.ends = ends;
        self.size = size;
    }

    /// Recomputes the inner nodes above the leaves `[from, to)`.
    fn lift(&mut self, from: usize, to: usize) {
        let (mut l, mut r) = (self.size + from, self.size + to - 1);
        while l > 1 {
            l >>= 1;
            r >>= 1;
            for node in l..=r {
                self.ends[node] = self.ends[2 * node].max(self.ends[2 * node + 1]);
            }
        }
    }

    /// Whether this is the index [`BufferIndex::of`] builds for `map`,
    /// apart from `size`: the same keys and leaves, the unused leaves 0,
    /// and each inner node the larger of its two children.
    fn matches(&self, map: &BTreeMap<(u64, usize), Entry>) -> bool {
        let built = Self::of(map);
        let len = self.keys.len();
        self.keys == built.keys
            && self.size >= len
            && self.ends.len() == 2 * self.size
            && (0..self.size).all(|at| self.ends[self.size + at] == if at < len { built.ends[built.size + at] } else { 0 })
            && (1..self.size).all(|node| self.ends[node] == self.ends[2 * node].max(self.ends[2 * node + 1]))
    }

    fn of(map: &BTreeMap<(u64, usize), Entry>) -> Self {
        let size = map.len().next_power_of_two().max(1);
        let mut ends = vec![0u64; 2 * size];
        let mut keys = Vec::with_capacity(map.len());
        for (at, (key, entry)) in map.iter().enumerate() {
            keys.push(*key);
            ends[size + at] = entry.end;
        }
        for node in (1..size).rev() {
            ends[node] = ends[2 * node].max(ends[2 * node + 1]);
        }
        Self { keys, ends, size }
    }

    /// Index in `keys` of the rightmost buffer starting at or below `address`
    /// whose `end >= end_req`.
    fn find_index(&self, address: u64, end_req: u64) -> Option<(usize, usize)> {
        let below = self.keys.partition_point(|key| *key <= (address, usize::MAX));
        let last = below.checked_sub(1)?;
        let mut node = self.size + last;
        if self.ends[node] < end_req {
            loop {
                if node == 1 {
                    return None;
                }
                if node & 1 == 1 && self.ends[node - 1] >= end_req {
                    node -= 1;
                    break;
                }
                node >>= 1;
            }
            while node < self.size {
                node = if self.ends[2 * node + 1] >= end_req {
                    2 * node + 1
                } else {
                    2 * node
                };
            }
        }
        let idx = node - self.size;
        (idx < self.keys.len()).then_some((idx, below))
    }

    /// Maximum `end` over `keys[l..r]` (0 if `l >= r`).
    fn max_end(&self, mut l: usize, mut r: usize) -> u64 {
        if l >= r || l >= self.keys.len() {
            return 0;
        }
        r = r.min(self.keys.len());
        l += self.size;
        r += self.size;
        let mut best = 0u64;
        while l < r {
            if l & 1 == 1 {
                best = best.max(self.ends[l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                best = best.max(self.ends[r]);
            }
            l >>= 1;
            r >>= 1;
        }
        best
    }

    fn find(&self, address: u64, end_req: u64) -> Option<(u64, usize)> {
        let (idx, _) = self.find_index(address, end_req)?;
        self.keys.get(idx).copied()
    }

    fn find_span(&self, address: u64, end_req: u64) -> Option<((u64, usize), u64, u64)> {
        let (holder, below) = self.find_index(address, end_req)?;
        let from = self.keys[below - 1].0;
        let passed = self.max_end(holder + 1, below);
        let until = self.keys.get(below).map_or(u64::MAX, |k| k.0);
        Some((self.keys[holder], from.max(passed), until))
    }

    fn meets_range(&self, start: u64, end: u64) -> bool {
        let below = self.keys.partition_point(|key| key.0 < end);
        self.max_end(0, below) > start
    }
}

fn buffers() -> std::sync::RwLockReadGuard<'static, Buffers> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// Write lock for a change of the table: bumps [`OPENED`]. The segment-tree
/// index is patched by the change itself ([`Buffers::insert`],
/// [`Buffers::remove`]).
fn buffers_mut() -> std::sync::RwLockWriteGuard<'static, Buffers> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // Under the lock, before anything changes: an answer a thread kept
    // ([`Kept`]) is given no more.
    OPENED.fetch_add(1, Ordering::Release);
    map
}

/// How often the table of title buffers was opened for a change
/// ([`buffers_mut`]).
static OPENED: AtomicU64 = AtomicU64::new(0);

/// An answer of [`lookup`] a thread keeps: while the table is as it was
/// (`opened`), every ask `[address, end)` with `from <= address < until` and
/// `end <= self.end` finds the same buffer, whose copy is `copy`.
///
/// The fed heap's answer holds the copy (counted on this thread alone): an
/// ask it answers takes a count of the thread's and writes nothing another
/// thread reads ([`Found`]). A copy the table has let go stays with the
/// thread until its next ask no answer meets ([`found`]): at most [`KEPT`]
/// copies, with a thread that asks no more. Any other buffer's answer holds
/// its copy weakly ([`KeptCopy`]), for a copy with no uploads
/// ([`Shadow::uploaded`] none): what the table gives for such a buffer is
/// its copy, whatever the class of its object. An uploaded copy is the
/// answer only while its object is in its class, which it may leave with
/// the table as it was (`crate::bufobj::Object::leave`): its answer holds
/// the object (`class`) and gives nothing once the object has left (it
/// never comes back).
///
/// Why the span answers alike ([`holding_span`]): the buffer that holds an
/// ask is the first, going down from the ask's address among the buffers
/// that start at or below it, that ends at or past the ask's end. From
/// `from` to `until` the buffers that start at or below the address are the
/// same ones in the same order, and those passed over before the holder end
/// at or below `from`, so they hold no ask that begins there.
struct Kept {
    opened: u64,
    from: u64,
    until: u64,
    end: u64,
    copy: KeptCopy,
    class: Option<Arc<crate::bufobj::Object>>,
}

impl Kept {
    #[inline]
    fn answers(&self, opened: u64, address: u64, end: u64) -> bool {
        self.opened == opened
            && self.from <= address
            && address < self.until
            && end <= self.end
            && self.class.as_ref().is_none_or(|o| o.in_class())
    }
}

/// How a kept answer ([`Kept`]) holds its copy.
enum KeptCopy {
    /// The fed heap's, counted on the thread alone ([`Found::Kept`]).
    Fed(std::rc::Rc<Arc<Shadow>>),
    /// Any other buffer's, weakly: the answer never keeps a copy the table
    /// let go, and gives it with a count on the copy itself.
    Regular(std::sync::Weak<Shadow>),
}

/// A copy [`found`] gives. One a thread's kept answer for the fed heap
/// gives ([`Kept`]), or the thread's copy of a slot of pieces
/// (`crate::pieces::answer`), is counted on that thread alone: taking it and letting
/// it go write nothing the other recording threads read, where a count on
/// the copy itself is
/// one line of memory all of them write at every view made and every
/// address looked up. [`Found::shared`] takes the copy's own count, for
/// what outlives the ask or leaves the thread.
pub(crate) enum Found {
    Kept(std::rc::Rc<Arc<Shadow>>),
    Shared(Arc<Shadow>),
}

impl std::ops::Deref for Found {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Arc<Shadow> {
        match self {
            Found::Kept(copy) => copy,
            Found::Shared(copy) => copy,
        }
    }
}

impl Found {
    /// The copy, counted on itself.
    pub(crate) fn shared(self) -> Arc<Shadow> {
        match self {
            Found::Kept(copy) => Arc::clone(&copy),
            Found::Shared(copy) => copy,
        }
    }
}

/// Answers a thread keeps at a time.
const KEPT: usize = 16;

thread_local! {
    /// The thread's kept answers and the place of the next one.
    static KEPT_ANSWERS: std::cell::RefCell<(Vec<Kept>, usize)> = const { std::cell::RefCell::new((Vec::new(), 0)) };
}

/// `f` of the copy a kept answer of the calling thread gives for `[address,
/// end)`, if one does.
fn kept<R>(address: u64, end: u64, f: impl FnOnce(&KeptCopy) -> R) -> Option<R> {
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow(|(kept, _)| {
        kept.iter()
            .find(|k| k.answers(opened, address, end))
            .map(|k| f(&k.copy))
    })
}

/// One pass over a thread's kept answers for `[address, end)`: returns the
/// copy of the first matching live answer; on a miss, drops any entries whose
/// table generation ended.
fn kept_answer(kept: &mut Vec<Kept>, opened: u64, address: u64, end: u64) -> Option<Found> {
    let mut ended = false;
    for k in kept.iter() {
        if k.answers(opened, address, end) {
            let found = match &k.copy {
                KeptCopy::Fed(copy) => Some(Found::Kept(std::rc::Rc::clone(copy))),
                KeptCopy::Regular(copy) => copy.upgrade().map(Found::Shared),
            };
            if found.is_some() {
                return found;
            }
        }
        ended |= k.opened != opened;
    }
    if ended {
        kept.retain(|k| k.opened == opened);
    }
    None
}

/// The calling thread keeps `answer`, and lets go the answers the table's
/// change has ended, with their copies; with none ended and no place free,
/// in the place of the oldest.
fn keep(answer: Kept) {
    KEPT_ANSWERS.with_borrow_mut(|(kept, next)| {
        kept.retain(|k| k.opened == answer.opened);
        if kept.len() < KEPT {
            kept.push(answer);
        } else {
            *next %= KEPT;
            kept[*next] = answer;
            *next = (*next + 1) % KEPT;
        }
    });
}

/// How the layer registers a title buffer (`crate::wcheap::registering`).
pub(crate) enum Registered {
    /// Mirrored, as any title memory.
    Mirrored,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// with whether it has bytes the CPU wrote (initial data).
    Taken(bool),
    /// A buffer object of `crate::bufobj`.
    Uploaded(Arc<crate::bufobj::Object>),
}

/// A title buffer exists at `start` (`len` bytes). Inside the title's
/// creation of a buffer the write-combined heap gives to the GPU
/// (`crate::wcheap::registering`), it is taken here, before anything can
/// ask for its copy: a copy of another title buffer still registered over
/// its bytes (the buffer that had the address before, kept past its
/// release) is let go first. Inside the
/// creation of a buffer object of `crate::bufobj` this registration is the
/// object's, and other title buffers still registered over its bytes are
/// let go the same way.
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let class = crate::wcheap::registering(start as usize, len as usize);
    insert(resource, start, len, class);
}

/// The buffer object `object` (`crate::bufobj`), which no resource of the
/// API registered inside its creation, at the creation's return: with
/// count x stride, under no resource (key 0).
pub(crate) fn register_object(object: Arc<crate::bufobj::Object>) {
    let (start, len) = (object.start as u64, object.len as u64);
    insert(0, start, len, Registered::Uploaded(object));
}

/// Whether a registered title buffer shares a byte with `[start, start +
/// len)`.
pub(crate) fn meets_registered(start: usize, len: usize) -> bool {
    let (start, end) = (start as u64, (start + len.max(1)) as u64);
    buffers().index().meets_range(start, end)
}

fn insert(resource: usize, start: u64, len: u64, class: Registered) {
    let end = start + len;
    let take = match class {
        Registered::Taken(data) => Some(data),
        _ => None,
    };
    let uploaded = matches!(class, Registered::Uploaded(_));
    let mut stale: Vec<Arc<Shadow>> = Vec::new();
    // The end of an entry this one replaces under the same key, if longer:
    // its range is told changed too.
    let mut told = end;
    {
        let mut map = buffers_mut();
        if take.is_some() || uploaded {
            // Every entry that starts in the range meets it; of those that
            // start below it (one may run into it), the nearest 256 are
            // looked at.
            let mut below = 0;
            let over: Vec<(u64, usize)> = map
                .range(..(end, 0))
                .rev()
                .take_while(|(k, _)| {
                    below += usize::from(k.0 < start);
                    below <= 256
                })
                .filter(|(k, e)| e.end > start && (k.1 != resource || uploaded))
                .map(|(k, _)| *k)
                .collect();
            for key in over {
                let gone = map.remove(&key);
                if let Some(entry) = &gone {
                    crate::descriptor::stage::changed(key.0, entry.end);
                }
                let gone = gone.and_then(|e| e.shadow);
                stale.extend(gone);
            }
        }
        let (taken, upload, object) = match class {
            Registered::Mirrored => (false, false, None),
            Registered::Taken(data) => (true, data, None),
            Registered::Uploaded(object) => (false, false, Some(object)),
        };
        if let Some(old) = map.insert((start, resource), Entry { end, shadow: None, taken, upload, object }) {
            told = told.max(old.end);
            stale.extend(old.shadow);
        }
        // The buffer answers for its range from now on (and the one it
        // replaced no more for its own). Told under the lock, as every
        // other change is: no find sees the new map with the old count.
        crate::descriptor::stage::changed(start, told);
    }
    if !stale.is_empty() {
        crate::host::retire(stale);
    }
}

/// The buffer object `object` (`crate::bufobj`) is released, or another
/// creation took its memory: its entries go, however they were registered,
/// with their copies, which the lists and uploads that hold them keep
/// alive.
pub(crate) fn let_go_object(object: &Arc<crate::bufobj::Object>) {
    let start = object.start as u64;
    let gone: Vec<Arc<Shadow>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> = map
            .range((start, 0)..=(start, usize::MAX))
            .filter(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .map(|(k, _)| *k)
            .collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k))
            .filter_map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect()
    };
    if !gone.is_empty() {
        crate::host::retire(gone);
    }
}

/// A write lock on the buffer object `object` (`crate::bufobj`) closed:
/// its bytes go up from title memory to its copy, ordered before the next
/// submission ([`owned_sends`]): the whole object at the first close, and
/// from then on the parts the title changed since the last upload
/// ([`changed`]). Before its first use nothing does (that use reads title
/// memory).
pub(crate) fn object_written(object: &Arc<crate::bufobj::Object>) -> crate::bufobj::Closed {
    let start = object.start as u64;
    let shadow = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.uploaded.is_some())
    };
    match shadow {
        Some(shadow) => {
            owned_upload(&shadow);
            crate::bufobj::Closed::Sent
        }
        None => crate::bufobj::Closed::BeforeUse,
    }
}

/// The taken buffer at `start` (`crate::wcheap`) closed a write lock: the
/// whole buffer goes up from title memory to its copy, ordered before the
/// next submission ([`owned_sends`]), or when the copy is made if it is not
/// yet. Some(true) if it went up now, Some(false) if it waits for the copy,
/// None if no taken buffer is registered there.
pub(crate) fn taken_written(start: u64) -> Option<bool> {
    // Its copy made, as at most closes: found with the table left as it is.
    let made = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| e.shadow.clone().filter(|s| s.taken));
    if let Some(shadow) = made {
        owned_upload(&shadow);
        return Some(true);
    }
    let shadow = {
        let mut map = buffers_mut();
        let entry = map.range_mut((start, 0)..=(start, usize::MAX)).find(|e| e.taken)?;
        match &entry.shadow {
            Some(shadow) if shadow.taken => shadow.clone(),
            _ => {
                entry.upload = true;
                return Some(false);
            }
        }
    };
    owned_upload(&shadow);
    Some(true)
}

/// The readback object at `start` (`crate::copyback`) holds a CPU write
/// found at a lock's close: the whole object goes up from title memory to
/// its copy ahead of the next submission, or when the copy is made if it is
/// not yet. True if it went up now.
pub(crate) fn readback_written(start: u64) -> bool {
    let shadow = {
        let mut map = buffers_mut();
        let Some(entry) = map.range_mut((start, 0)..=(start, usize::MAX)).find(|e| e.taken) else {
            return false;
        };
        match &entry.shadow {
            Some(shadow) if shadow.readback.is_some() => shadow.clone(),
            _ => {
                entry.upload = true;
                return false;
            }
        }
    };
    owned_upload(&shadow);
    true
}

/// The taken buffer at `start` is released (`crate::wcheap`): out of the
/// table with its copy, which the lists that hold it keep alive. Returns
/// whether one was there.
pub(crate) fn let_go_taken(start: u64) -> bool {
    let gone: Vec<Option<Arc<Shadow>>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> =
            map.range((start, 0)..=(start, usize::MAX)).filter(|(_, e)| e.taken).map(|(k, _)| *k).collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k))
            .map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect()
    };
    let any = !gone.is_empty();
    let gone: Vec<Arc<Shadow>> = gone.into_iter().flatten().collect();
    if !gone.is_empty() {
        crate::host::retire(gone);
    }
    any
}

/// An upload of title memory to a copy in the card's memory, waiting for
/// the next submission ([`owned_sends`]): the caller makes its copies
/// ([`OwnedSend::copies`]) out of the `len` bytes from `offset` in `upload`
/// ahead of the submission's lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: crate::staging::UploadBuffer,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    /// The parts of `copy` those bytes are, one after the other in
    /// `upload`: where each begins in `copy` and its bytes ([`changed`]).
    /// Empty: all of them go to the start of `copy`.
    parts: Vec<(u64, u64)>,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    arena: Option<usize>,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none()
    }

    /// The copies it is, in the order of their bytes: where each begins in
    /// `copy`, where its bytes begin in `upload`, and how many they are.
    pub(crate) fn copies(&self) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
        let whole = self.parts.is_empty().then_some((0, self.offset, self.len));
        let mut from = self.offset;
        whole.into_iter().chain(self.parts.iter().map(move |&(at, len)| {
            let offset = from;
            from += len;
            (at, offset, len)
        }))
    }
}

/// What a buffer object's copy keeps from one upload to the next, under
/// its upload lock (`Shadow::upload_order`), so that a close of a write
/// lock sends up only what the title changed ([`changed`]; larpcity #3900).
#[derive(Default)]
struct Last {
    /// The object's bytes as its copy on the card has them once every
    /// upload queued so far has run. None: not kept (before the object's
    /// first close, out of the class or of the sizes kept, past
    /// [`LAST_ALL`], given up), and an upload sends the whole object.
    bytes: Option<Vec<u8>>,
    /// The uploads in a row that found most of the object changed.
    whole: u8,
    /// The write watch's asking at the last upload that read the object
    /// (`crate::watch::written_since`): only the pages written since are
    /// read at the next. [`UNWATCHED`]: the object is read whole.
    asked: u64,
}

/// [`Last::asked`] of an object read whole at every upload: smaller than
/// [`WATCH_LEAST`], its memory not write-watched, or the kernel wrote it.
const UNWATCHED: u64 = u64::MAX;

impl Last {
    /// The bytes are kept no more: the next upload sends the whole object.
    fn forget(&mut self) {
        if let Some(bytes) = self.bytes.take() {
            LAST_BYTES.fetch_sub(bytes.len() as u64, Ordering::Relaxed);
        }
    }
}

/// The smallest and the largest buffer object whose bytes are kept between
/// its uploads.
const LAST_LEAST: u64 = 256;
const LAST_MOST: u64 = 8 << 20;
/// The most bytes kept so for all buffer objects; one past it is sent whole
/// at every close, as before.
const LAST_ALL: u64 = 256 << 20;
/// The bytes kept so now.
static LAST_BYTES: AtomicU64 = AtomicU64::new(0);
/// The bytes compared at once: a part sent up is a run of these blocks.
const LAST_BLOCK: usize = 256;
/// Title memory is read this many bytes at a time for the compare (a
/// multiple of [`LAST_BLOCK`]; each thread that closes locks keeps one).
const LAST_READ: usize = 64 << 10;
/// More parts than this go up as one, from the first's start to the last's
/// end.
const LAST_PARTS: usize = 32;
/// After this many uploads in a row that found three quarters of an object
/// changed, its bytes are kept no more: the title rewrites it whole.
const LAST_WHOLE: u8 = 8;
/// The smallest buffer object of which only the pages the write watch names
/// are read ([`changed`]): an asking costs about 1 µs, reading and comparing
/// 256 KiB about 7.5 on this PC (measured Dec 19, all cores busy).
const WATCH_LEAST: usize = 256 << 10;

/// What goes up of the copy `shadow` at this upload, `last` being what it
/// keeps (its upload lock held): the parts of a buffer object the title
/// changed since its last upload, as where each begins in the copy and its
/// bytes, in order and apart. Their bytes are in `last.bytes` from here on.
/// None: the whole copy, read from title memory by the caller.
///
/// A buffer object of the class is written by the CPU alone (anything else
/// takes it out of the class, `crate::bufobj`), and every upload of its
/// copy is queued under the copy's upload lock, in order. So the copy on
/// the card, once the uploads queued have run, holds the bytes of the last
/// upload, and bytes equal to those need not go up again. The whole object
/// went up at every close: 16.6 MB a frame in 73 uploads on upstream's
/// measure, of which 0.5 MB had changed.
///
/// The first close keeps the object's bytes and sends them whole (an object
/// written once keeps nothing). A later one reads title memory
/// [`LAST_READ`] bytes at a time, compares it with the bytes kept by
/// [`LAST_BLOCK`], and takes each block that differs into the bytes kept;
/// blocks a block apart or less are one part. Nothing changed: no parts,
/// and nothing goes up.
///
/// Of an object of [`WATCH_LEAST`] bytes or more only the pages the write
/// watch names written since its last reading are read
/// (`crate::watch::written_since`; Bandaid's BUFOBJ_DIFF_WATCH): reading
/// was the cost. The asking resets the kernel's marks before any byte is
/// read, so a page written after the last reading is named, by the kernel
/// or by the journal of another asking that reset it; a write during the
/// reading is named by the next. The class is written by the CPU alone;
/// where the kernel or a storage request writes (the watch need not see a
/// device's fill) the object is read whole from then on
/// (`crate::bufobj::Object::watchable`).
fn changed(shadow: &Shadow, last: &mut Last) -> Option<Vec<(u64, u64)>> {
    let object = shadow.uploaded.as_ref()?;
    if last.whole == LAST_WHOLE || !object.in_class() || !(LAST_LEAST..=LAST_MOST).contains(&shadow.len) {
        last.forget();
        return None;
    }
    let (start, len) = (shadow.start as *const u8, shadow.len as usize);
    let end = start as usize + len;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        static SPANS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let watch = len >= WATCH_LEAST && object.watchable();
    let Some(kept) = last.bytes.as_mut() else {
        if LAST_BYTES.fetch_add(len as u64, Ordering::Relaxed) + len as u64 > LAST_ALL {
            LAST_BYTES.fetch_sub(len as u64, Ordering::Relaxed);
            return None;
        }
        // The watch starts before the bytes are read.
        last.asked = match watch {
            true => SPANS.with_borrow_mut(|spans| crate::watch::written_since(start as usize, end, 0, spans)),
            false => None,
        }
        .unwrap_or(UNWATCHED);
        let mut bytes = Vec::new();
        if !crate::host::read_title_into(start, &mut bytes, len) {
            LAST_BYTES.fetch_sub(len as u64, Ordering::Relaxed);
            return None;
        }
        last.bytes = Some(bytes);
        return Some(vec![(0, len as u64)]);
    };
    let mut parts: Vec<(u64, u64)> = Vec::new();
    let mut differ = 0;
    let read = SPANS.with_borrow_mut(|spans| {
        // What is read, as `[from, to)` in the object by whole blocks: the
        // parts written since the last reading, or the whole object.
        let asked = match watch && last.asked != UNWATCHED {
            true => crate::watch::written_since(start as usize, end, last.asked, spans),
            false => None,
        };
        match asked {
            Some(now) => {
                last.asked = now;
                let mut done = 0;
                for span in spans.iter_mut() {
                    let from = ((span.0 - start as usize) / LAST_BLOCK * LAST_BLOCK).max(done);
                    let to = (span.1 - start as usize).next_multiple_of(LAST_BLOCK).min(len).max(from);
                    *span = (from, to);
                    done = to;
                }
            }
            None => {
                last.asked = UNWATCHED;
                spans.clear();
                spans.push((0, len));
            }
        }
        READ.with_borrow_mut(|read| {
            read.resize(LAST_READ, 0);
            for &(span_from, span_to) in spans.iter() {
                for at in (span_from..span_to).step_by(LAST_READ) {
                    let n = (span_to - at).min(LAST_READ);
                    let (now, kept) = (&mut read[..n], &mut kept[at..at + n]);
                    if !crate::host::read_title(start.wrapping_add(at), now) {
                        return false;
                    }
                    if now == kept {
                        continue;
                    }
                    for from in (0..n).step_by(LAST_BLOCK) {
                        let to = (from + LAST_BLOCK).min(n);
                        if now[from..to] == kept[from..to] {
                            continue;
                        }
                        kept[from..to].copy_from_slice(&now[from..to]);
                        differ += to - from;
                        let (from, to) = ((at + from) as u64, (at + to) as u64);
                        match parts.last_mut() {
                            Some(part) if from <= part.0 + part.1 + LAST_BLOCK as u64 => part.1 = to - part.0,
                            _ => parts.push((from, to - from)),
                        }
                    }
                }
            }
            true
        })
    });
    if !read {
        // A page that cannot be read: the bytes kept are part new, part
        // old, and the whole object goes up as it did (zeros for it).
        last.forget();
        return None;
    }
    let most = differ * 4 >= len * 3;
    last.whole = if most { last.whole + 1 } else { 0 };
    if most || parts.len() > LAST_PARTS {
        let (from, to) = (parts[0].0, parts.last().map_or(0, |part| part.0 + part.1));
        parts.clear();
        parts.push((from, to - from));
    }
    Some(parts)
}

/// The uploads waiting, and the upload memory they are cut from.
struct Sends {
    sends: Vec<OwnedSend>,
    staging: crate::staging::Staging,
}

static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new(),
});

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    // The arenas let go are released after the lock is.
    let _released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => return,
    };
}

/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
static OWNED_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes that found no upload buffer (said once).
static OWNED_UPLOADS: AtomicU64 = AtomicU64::new(0);

/// [`OWNED_SENDS`] taken for a copy's first upload by
/// [`lookup`], with the piece of upload memory cut for it: under the table's
/// write lock, before the copy is stored in the table and before that lock
/// is let go. The caller stores the copy, lets the table go and queues the
/// upload ([`owned_upload_held`]). Another thread finds the copy only once
/// the table is let go, so its next submission ([`owned_sends`]) waits for
/// this lock and takes the upload, and a close's upload of the copy
/// ([`object_written`], [`taken_written`], [`readback_written`]) queues
/// behind it, with later bytes. A submission asks first whether any upload
/// waits ([`owned_sends_waiting`]): told so here, before the table is let
/// go.
///
/// The piece is cut here, before anything is stored: `Err` where upload
/// memory must be made first. The caller then stores nothing, lets the
/// locks go, makes it ([`crate::staging::Want::make`]) and tries the store
/// again with it (`made`), so that the copy is never in the table while its
/// first upload is not queued and [`OWNED_SENDS`] is free. What of `made`
/// is not used stays in it, for the caller to drop with no lock held.
///
/// The one place the table's lock and [`OWNED_SENDS`] nest. The locks an
/// upload holds are taken in one order: the table's, the copy's
/// (`upload_order`, taken by the caller before this), [`OWNED_SENDS`].
/// Nothing done under [`OWNED_SENDS`] or a copy's lock takes the table's
/// lock or another copy's, or waits for a thread that holds one; nothing
/// under [`OWNED_SENDS`] makes memory on the host: the cut from upload
/// memory made already, the store of the copy with what goes with it (the buffer
/// object's first use, the readback's note of its copy, the staged views'
/// change: locks of their own, under which nothing else is taken), the
/// read of title memory (it does not wait for a change of the mapping,
/// `crate::safecopy::read`), and the counts' and checks' own locks. Its
/// cost: the table's write lock, which every recording thread's
/// find waits for, is held while this waits for another thread's hold of
/// [`OWNED_SENDS`] (a cut or a queueing, or another copy's first upload),
/// at a copy's first use only; this copy's own bytes are read with the
/// table let go.
fn first_sends(
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(std::sync::MutexGuard<'static, Sends>, crate::staging::Piece), crate::staging::Want> {
    let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let piece = sends.staging.cut_from(len, made)?;
    OWNED_WAITING.store(true, Ordering::Release);
    Ok((sends, piece))
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). The whole upload holds the copy's own lock
/// ([`Shadow`]'s `upload_order`), so a later upload of a copy holds later
/// bytes, whichever threads make them; uploads of different copies are
/// independent. The piece is cut, and the upload queued, in two short
/// sections of [`OWNED_SENDS`]; the bytes are read between them, into the
/// piece, which is the caller's alone until it is queued (its arena is not
/// used again meanwhile, `crate::staging`). Upload memory is made with
/// [`OWNED_SENDS`] let go: the submitting thread waits for that lock.
///
/// Of a buffer object's copy only the parts the title changed since its
/// last upload go up ([`changed`]), found under the copy's lock before
/// anything is cut: nothing, where nothing changed.
fn owned_upload(shadow: &Arc<Shadow>) {
    let mut last = shadow.upload_order.lock().unwrap_or_else(|e| e.into_inner());
    let parts = changed(shadow, &mut last);
    let len = match &parts {
        Some(parts) if parts.is_empty() => return,
        Some(parts) => parts.iter().map(|part| part.1).sum(),
        None => shadow.len,
    };
    // A buffer object's or a taken buffer's copy in card memory the CPU
    // maps: written there now, where nothing queued or in flight is in the way.
    if let Some(direct) = &shadow.direct
        && in_place(direct)
    {
        match &parts {
            Some(parts) => {
                let bytes = last.bytes.as_deref().unwrap_or_default();
                for &(at, n) in parts {
                    let part = &bytes[at as usize..(at + n) as usize];
                    // SAFETY: the copy is mapped whole at `map` (its size on
                    // 64 KiB); written only under its upload lock, held.
                    unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), (direct.map + at as usize) as *mut u8, part.len()) };
                }
            }
            None => {
                // SAFETY: as above; title memory is read into it, nothing read back.
                let into = unsafe { std::slice::from_raw_parts_mut(direct.map as *mut u8, shadow.len as usize) };
                if !crate::host::read_title(shadow.start as *const u8, into) {
                    into.fill(0);
                }
            }
        }
        // SAFETY: a plain store fence: the write-combined stores reach the
        // card before the close returns, so before any submission the title
        // makes after it.
        unsafe { core::arch::x86_64::_mm_sfence() };
        return;
    }
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        match sends.staging.cut_from(len, &mut made) {
            Ok(piece) => {
                drop(sends);
                let send = match parts {
                    Some(parts) => owned_parts(piece, shadow, last.bytes.as_deref().unwrap_or_default(), parts),
                    None => owned_bytes(piece, shadow, shadow.len),
                };
                queue_send(OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner()), send);
                // (Made for another length: dropped unlocked.)
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        // The bytes kept hold what did not go up.
                        last.forget();
                        no_upload(shadow);
                        return;
                    }
                }
            }
        }
    }
}

/// A buffer object's or a taken buffer's copy in card memory the CPU maps
/// (`Shadow::uploaded_copy`, `Shadow::owned_copy`): a close of a write lock on it writes
/// its bytes there in place, on the closing thread, instead of queueing an
/// upload for the copy queue that every submission then waits for
/// ([`in_place`]).
struct Direct {
    /// Where the CPU maps the copy's buffer (write-combined: written, never read).
    map: usize,
    /// The newest submission whose take of the uploads ([`owned_sends`])
    /// took an upload of the copy ([`PENDING`] while one waits for a take),
    /// and the first submission that can see the copy's newest write in place.
    marks: [AtomicU64; 2],
}

impl Direct {
    fn new(map: *mut u8) -> Direct {
        Direct { map: map as usize, marks: [AtomicU64::new(0), AtomicU64::new(0)] }
    }
}

/// A [`Direct`] copy's first mark while an upload of it waits for a take.
const PENDING: u64 = u64::MAX;

/// The newest host submission past its take of the uploads ([`cut`]): a
/// write in place from here on is first seen by the next one.
static CUT: AtomicU64 = AtomicU64::new(0);

/// Host submission `number` is past the point where it takes the uploads
/// ([`owned_sends`]), whether it took any or not (`Host::submit`, and the
/// layer's own submissions, which take none).
pub(crate) fn cut(number: u64) {
    CUT.fetch_max(number, Ordering::Relaxed);
}

/// Whether a write in place is as safe as the queued upload it replaces,
/// for a copy whose marks are `copy` and `direct` ([`Direct::marks`]), with
/// submissions up to `cut` past their take and up to `finished` done: the
/// newest queued upload of the copy has run (else it would overwrite the
/// newer bytes), and no submission on the card is the first to see the
/// copy's newest write in place.
fn may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    copy <= finished && !(direct > finished && direct <= cut)
}

/// A close's upload of the copy of `direct` may be written in place
/// ([`may_write`]): if so its second mark is set, all under
/// [`OWNED_SENDS`], so in order with the uploads queued and taken around it.
/// The caller then writes the bytes with [`OWNED_SENDS`] let go and the
/// copy's upload lock held.
fn in_place(direct: &Direct) -> bool {
    let _sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let cut = CUT.load(Ordering::Relaxed);
    let marks = (direct.marks[0].load(Ordering::Relaxed), direct.marks[1].load(Ordering::Relaxed));
    if !may_write(marks.0, marks.1, crate::host::finished(), cut) {
        return false;
    }
    direct.marks[1].fetch_max(cut + 1, Ordering::Relaxed);
    true
}

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said once).
fn no_upload(shadow: &Shadow) {
    if shadow.uploaded.is_none() && OWNED_UPLOADS.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer"
        );
    }
}

/// How a copy's first upload goes ([`lookup`]): queued, with [`OWNED_SENDS`]
/// held and the piece of upload memory cut for it ([`first_sends`]); or
/// written in place ([`first_in_place`]), with [`OWNED_SENDS`] held.
enum First {
    Queued((std::sync::MutexGuard<'static, Sends>, crate::staging::Piece)),
    InPlace(std::sync::MutexGuard<'static, Sends>),
}

/// A copy's first upload ([`Shadow::first_upload`]) written straight into
/// its buffer in card memory the CPU maps (`Shadow::direct`), with
/// [`OWNED_SENDS`] held (`sends`, taken before the copy could be found, with
/// `OWNED_WAITING` set) and the copy's upload lock held by the caller: a
/// submission that took the copy's list waits for the lock in
/// [`owned_sends`] until the bytes are in, as it waits for a queued first
/// upload to be queued. Nothing is queued or in flight for a new copy, so
/// the write is the copy's first; its mark says which submission is the
/// first to see it, as [`in_place`]'s does for a close.
fn first_in_place(sends: std::sync::MutexGuard<'static, Sends>, shadow: &Arc<Shadow>) {
    let Some(direct) = &shadow.direct else { return };
    // SAFETY: the copy is mapped whole at `map` (its size on 64 KiB, at
    // least `first_upload`); nobody else writes it before the locks go.
    let into = unsafe { std::slice::from_raw_parts_mut(direct.map as *mut u8, shadow.first_upload() as usize) };
    let (into, past) = into.split_at_mut(shadow.len as usize);
    past.fill(0);
    if !crate::host::read_title(shadow.start as *const u8, into) {
        into.fill(0);
    }
    // SAFETY: a plain store fence, as for a close written in place.
    unsafe { core::arch::x86_64::_mm_sfence() };
    direct.marks[1].fetch_max(CUT.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
    drop(sends);
}

/// [`owned_upload`] with [`OWNED_SENDS`] held already (`sends`) and the
/// piece of upload memory cut in that same section (`piece`, of the bytes
/// of the copy's first upload at least, [`Shadow::first_upload`]): the bytes
/// are read and the upload queued with the lock held throughout (a copy's
/// first use, [`first_sends`]).
fn owned_upload_held(
    sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
) {
    let send = owned_bytes(piece, shadow, shadow.first_upload());
    queue_send(sends, send);
}

/// Queues `send` for the next submission ([`owned_sends`]), `sends` being
/// [`OWNED_SENDS`] held.
fn queue_send(mut sends: std::sync::MutexGuard<'static, Sends>, send: OwnedSend) {
    if let Some(direct) = &send.copy.direct {
        direct.marks[0].store(PENDING, Ordering::Relaxed);
    }
    sends.sends.push(send);
    OWNED_WAITING.store(true, Ordering::Release);
}

/// The bytes of title memory under the copy `shadow`, now, read into
/// `piece` (of `len` bytes at least, `shadow.len` or more), and zeros from
/// them to `len` (a copy's first upload, [`Shadow::first_upload`]): the
/// upload to queue.
fn owned_bytes(piece: crate::staging::Piece, shadow: &Arc<Shadow>, len: u64) -> OwnedSend {
    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
    // SAFETY: the upload memory's mapping, `len` bytes at least.
    let (into, past) = unsafe { std::slice::from_raw_parts_mut(data, len as usize) }.split_at_mut(shadow.len as usize);
    past.fill(0);
    match &shadow.uploaded {
        Some(_) => {
            if !crate::host::read_title(shadow.start as *const u8, into) {
                into.fill(0);
            }
        }
        None => {
            // A readback object: what goes up is what the layer left on the
            // card, read beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = Vec::new();
                crate::copyback::readbacks::upload_snapshot(rb, &mut beside);
                into.copy_from_slice(&beside);
            } else if !crate::host::read_title(shadow.start as *const u8, into) {
                // A page not readable reads as zeros.
                into.fill(0);
            }
        }
    }
    OwnedSend { copy: shadow.clone(), upload, offset, len, parts: Vec::new(), arena }
}

/// The parts `parts` of the copy `shadow` (where each begins and its
/// bytes, [`changed`]), out of the object's bytes `bytes`, into `piece`
/// one after the other (it has room for them all): the upload to queue.
fn owned_parts(piece: crate::staging::Piece, shadow: &Arc<Shadow>, bytes: &[u8], parts: Vec<(u64, u64)>) -> OwnedSend {
    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
    let mut len = 0;
    for &(at, n) in &parts {
        let part = &bytes[at as usize..(at + n) as usize];
        // SAFETY: the upload memory's mapping, which holds the parts' bytes
        // one after the other; nothing else writes the piece.
        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), data.add(len as usize), part.len()) };
        len += n;
    }
    OwnedSend { copy: shadow.clone(), upload, offset, len, parts, arena }
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]).
pub(crate) fn owned_sends_waiting() -> bool {
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    OWNED_WAITING.store(false, Ordering::Release);
    let sends = std::mem::take(&mut s.sends);
    for send in &sends {
        s.staging.taken(send.arena, number);
        if let Some(direct) = &send.copy.direct {
            direct.marks[0].store(number, Ordering::Relaxed);
        }
    }
    sends
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers_mut();
    // Another buffer or a window answers for its range from now on (told
    // under the lock).
    let Some(entry) = map.remove(&(start, resource)) else { return };
    crate::descriptor::stage::changed(start, entry.end);
    drop(map);
    // Its copy let go with the table's lock let go, once the submissions
    // running now have finished.
    if let Some(shadow) = entry.shadow {
        // A copy of the layer's own let go at a frame reset is held with
        // the reset's targets (`crate::resethold`).
        let shadow = if shadow.owned() && !shadow.pieces {
            let bytes = shadow.len.next_multiple_of(1 << 16);
            crate::resethold::hold(shadow, bytes).err()
        } else {
            Some(shadow)
        };
        if let Some(shadow) = shadow {
            crate::host::retire(shadow);
        }
    }
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    found(address, len).map(Found::shared)
}

/// Whether `[address, address + len.max(1))` is covered by a streaming piece
/// or a registered buffer in `BUFFERS`, without making or touching any loose
/// 4 MiB window ([`crate::draw::should_skip_stale_taken_slot`], upstream
/// #5071).
pub(crate) fn has_registered(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len.max(1)) else {
        return false;
    };
    if crate::pieces::holds(address) {
        return true;
    }
    let map = buffers();
    holding_span(&map, address, end).is_some()
}

/// [`find`], with the copy as the calling thread has it ([`Found`]): for an
/// ask that uses the copy and lets it go.
pub(crate) fn found(address: u64, len: u64) -> Option<Found> {
    let end = address.checked_add(len.max(1))?;
    // A piece's address (`crate::pieces`): its buffer's host copy object. An
    // ask that starts below the pieces' range and runs into it has no answer:
    // the range is only reserved, never title memory, and a window made over
    // it would hold zeros there and be copied whole at every refresh (it
    // spans two reservations, which the write watch does not answer for).
    if crate::pieces::meets(address, end) {
        return crate::pieces::answer(address);
    }
    // A buffer asked about by the thread before, the table as it was then:
    // the same copy, with no lock taken. On a miss, drops entries the table's
    // change has ended in the same single TLS pass.
    let opened = OPENED.load(Ordering::Acquire);
    if let Some(copy) = KEPT_ANSWERS.with_borrow_mut(|(kept, _)| kept_answer(kept, opened, address, end)) {
        return Some(copy);
    }
    lookup(address, end).map(Found::Shared)
}

/// The first 64 KiB of the address space: never mapped on Windows, and no
/// title memory on the console.
///
/// An ask for title memory there outside any buffer gets no copy, nor an
/// ask outside buffers whose window would begin there (`loose`): the caller
/// then does what it does for memory with no copy (a view is left null, a
/// vertex buffer unbound, an indexed draw dropped), and a root constant
/// buffer or shader resource view there is bound to a buffer of zeros
/// (`crate::draw`, [`zeros`]): what a null view reads. Such an ask would
/// otherwise make the 4 MiB window at 0, whose bytes are whatever the host
/// has from 0x10000 on.
///
/// The window at 0 was refreshed about every frame, each time all 4 MiB
/// from 0: only a root shader resource view brings a copy up to date from
/// its address to the copy's end (`crate::draw`'s `root_view`), so that is
/// a root view at address 0.
const NULL_PAGE: u64 = 0x1_0000;

/// Whether `address` lies in the first 64 KiB, where nothing is mapped.
pub(crate) fn in_null_page(address: u64) -> bool {
    address < NULL_PAGE
}

/// A buffer of zeros of 64 KiB, made once, that nothing writes: what a
/// root view at a null address reads ([`NULL_PAGE`]). Its GPU address,
/// or `None` if it could not be made.
pub(crate) fn zeros() -> Option<u64> {
    kept_zeros().map(|z| z.1)
}

/// The buffer of [`zeros`] itself, for a view that is made over it, or
/// `None` if it could not be made.
pub(crate) fn zeros_buffer() -> Option<&'static ID3D12Resource> {
    kept_zeros().map(|z| &z.0)
}

/// The buffer of [`zeros`] and its GPU address, the one copy the layer keeps.
fn kept_zeros() -> Option<&'static (ID3D12Resource, u64)> {
    static ZEROS: std::sync::OnceLock<Option<(ID3D12Resource, u64)>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            // A committed resource starts zeroed.
            let (buffer, _) = host()?.shared_buffer(NULL_PAGE)?;
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, gpu))
        })
        .as_ref()
}

/// The innermost title buffer holding `[address, end)`, found in O(log n)
/// via [`BufferIndex`].
fn holding(map: &Buffers, address: u64, end: u64) -> Option<(u64, usize)> {
    map.index().find(address, end)
}

/// The outermost registered title buffer of the graphics heap that holds
/// the buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// title's resource over its transient pool, frame heaps and pools), inside
/// which every other buffer of the heap lies. `None` if `key` is not in the
/// graphics heap.
fn heap_buffer(map: &Buffers, key: (u64, usize)) -> Option<(u64, u64)> {
    let end = map.get(&key)?.end;
    if !crate::regions::in_graphics_heap(key.0 as usize, end as usize) {
        return None;
    }
    map.range(..=(key.0, usize::MAX))
        .filter(|(k, e)| e.end >= end && crate::regions::in_graphics_heap(k.0 as usize, e.end as usize))
        .map(|(k, e)| (k.0, e.end))
        .min_by_key(|&(start, end)| (start, std::cmp::Reverse(end)))
}

/// [`holding`], with the span of addresses whose asks ending at or below
/// the holder's end find the same holder while the table is as it is
/// ([`Kept`]): from the start of the first buffer at or below `address`, or
/// the furthest end of the buffers passed over if that is higher, up to the
/// start of the next buffer above `address`.
fn holding_span(map: &Buffers, address: u64, end: u64) -> Option<((u64, usize), u64, u64)> {
    map.index().find_span(address, end)
}

/// The bytes from `base` a buffer view described as `[base, base + width)`
/// is found by, the view's elements ending at `read_end`: `width`, or the
/// size of the buffer registered at `base` where the description pads it.
///
/// The title describes the placed views of its vertex and index buffers
/// with the buffer's count x stride rounded up to 16 B
/// (`desc_create_buffer_srv_r16_q` 0x1415E6C70, `desc_create_buffer_srv_raw_q`
/// 0x144EC5A70; `gbuf_create_resource` 0x14006DC20 sizes their API resource
/// so too), while their memory is count x stride, allocated on 16 B, and
/// such a buffer with no API resource is registered with count x stride
/// (`crate::bufobj`). The view's elements end inside count x stride; the 4
/// to 12 bytes past it are the allocation's alignment. Found by the padded
/// width, no registered buffer held the view and the lookup made a window
/// outside buffers over it. So when
/// no registered buffer holds `[base, base + width)`, `width` is the
/// longest buffer at `base` rounded up to 16 B and the view's elements end
/// inside that buffer, the view is that buffer's.
pub(crate) fn view_extent(base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else { return width };
    // (A kept answer: a registered buffer holds it.)
    if kept(base, end, |_| ()).is_some() {
        return width;
    }
    let map = buffers();
    if holding(&map, base, end).is_some() {
        return width;
    }
    let Some((_, entry)) = map.range((base, 0)..=(base, usize::MAX)).max_by_key(|(_, e)| e.end) else {
        return width;
    };
    let len = entry.end - base;
    let padded = len.next_multiple_of(16) == width;
    let inside = read_end <= entry.end;
    if padded && inside { len } else { width }
}

/// How [`lookup`] makes a title buffer's copy: decided under the table's
/// read lock, made with no lock held.
enum Plan {
    /// A buffer object in its class (`crate::bufobj`): its copy
    /// ([`Shadow::uploaded_copy`]), to which title memory's bytes go up
    /// ahead of the next submission.
    Uploaded(Arc<crate::bufobj::Object>),
    /// Memory the GPU owns (`crate::regions::owned`): a copy in the card's
    /// memory and nothing else ([`Shadow::owned_copy`]).
    Owned,
    /// The title's graphics heap while it is fed (`crate::heapfeed`): the
    /// fed heap's copy, which the heap's title buffer `[.0, .1)` is made
    /// and filled as if it is not yet ([`fed_for`]).
    Fed(u64, u64),
    /// Any other title memory: a copy of its own ([`mirrored`]).
    Mirrored,
}

/// What [`lookup`] read of a table entry when it decided its [`Plan`]:
/// the copy made is stored only in an entry that is still so.
struct Seen {
    end: u64,
    taken: bool,
    object: Option<Arc<crate::bufobj::Object>>,
    in_class: bool,
}

impl Seen {
    fn of(entry: &Entry) -> Seen {
        Seen {
            end: entry.end,
            taken: entry.taken,
            object: entry.object.clone(),
            in_class: entry.object.as_ref().is_some_and(|o| o.in_class()),
        }
    }

    fn holds(&self, entry: &Entry) -> bool {
        entry.end == self.end
            && entry.taken == self.taken
            && match (&entry.object, &self.object) {
                (None, None) => true,
                (Some(now), Some(then)) => Arc::ptr_eq(now, then) && now.in_class() == self.in_class,
                _ => false,
            }
    }
}

thread_local! {
    /// Set when [`lookup`] makes a copy on this thread (`crate::bufahead`
    /// counts the copies it makes, not those it finds).
    pub(crate) static MADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`found`] by the table of title buffers.
///
/// The table's lock protects the table; the host's calls that make a copy
/// are made with no lock of the table held, since every recording thread's
/// find waits for its write lock. So an ask that finds no copy decides what
/// to make under the read lock ([`Plan`], [`Seen`]), makes it with no lock
/// held, and stores it under the write lock with the entry looked up again:
/// if the buffer that holds the ask, its end or its class changed
/// meanwhile, it starts over; if another thread stored a usable copy
/// first, that one is the answer. A copy made and not stored is dropped
/// with the table let go; no submission named it, so it is not retired.
/// What its making counted (the host's account of its memory, the bytes of
/// copies in the card's memory) its drop takes back (`impl Drop for Shadow`).
fn lookup(address: u64, end: u64) -> Option<Arc<Shadow>> {
    // Upload memory made for a copy's first upload ([`first_sends`]),
    // carried to the next try. Declared before the table's guards: what is
    // left of it is dropped after they are let go.
    let mut upload: Option<crate::staging::Made> = None;
    'ask: loop {
        // Most asks find the buffer's copy made and its class as it was:
        // under the read lock, which all recording threads share. Else what
        // to make is decided there.
        let (key, seen, plan) = {
            let map = buffers();
            let Some((key, from, until)) = holding_span(&map, address, end) else {
                return missed(map, address, end);
            };
            let entry = &map[&key];
            if let Some(shadow) = &entry.shadow {
                // The fed heap, which is no buffer object's: its copy stands
                // until the table is opened, and the thread keeps the answer
                // (under the read lock: the count is the table's as read).
                // A copy with no uploads is the answer whatever its object's
                // class ([`Kept`]): kept weakly; an uploaded copy, while its
                // object is in its class.
                let (copy, class) = if entry.object.is_none() && shadow.fed {
                    (Some(KeptCopy::Fed(std::rc::Rc::new(shadow.clone()))), None)
                } else if shadow.uploaded.is_none() {
                    (Some(KeptCopy::Regular(Arc::downgrade(shadow))), None)
                } else {
                    match &entry.object {
                        Some(object) if object.in_class() => (Some(KeptCopy::Regular(Arc::downgrade(shadow))), Some(object.clone())),
                        _ => (None, None),
                    }
                };
                if let Some(copy) = copy {
                    keep(Kept { opened: OPENED.load(Ordering::Acquire), from, until, end: entry.end, copy, class });
                }
                match &entry.object {
                    // A buffer object in its class: its copy as made.
                    Some(object) if object.in_class() => return Some(shadow.clone()),
                    // One that left its class: once its uploaded copy is
                    // replaced (below), the mirrored copy.
                    Some(_) if shadow.uploaded.is_some() => {}
                    _ => {
                        return Some(shadow.clone());
                    }
                }
            }
            let bytes = entry.end - key.0;
            let plan = match &entry.object {
                // A buffer object in its class: its copy is made at its first
                // use, and title memory's bytes go up to it ahead of the next
                // submission. Once it has left the class: its copy goes (the
                // lists and views holding it keep it) and another is made as
                // for any title buffer.
                Some(object) if object.in_class() => Plan::Uploaded(object.clone()),
                _ if crate::regions::owned(key.0 as usize, bytes as usize) => Plan::Owned,
                // The title's graphics heap, whatever the size: fed in the
                // card's memory, another title buffer inside it sharing its
                // copy. While the card buffer is not yet made, the heap's own
                // title buffer is what is fed, whichever buffer of the heap is
                // asked for first ([`heap_buffer`]).
                _ if crate::regions::in_graphics_heap(key.0 as usize, (key.0 + bytes) as usize)
                    && crate::heapfeed::feeding(key.0, bytes) =>
                {
                    let heap = if crate::heapfeed::on() && !crate::heapfeed::made() { heap_buffer(&map, key) } else { None };
                    let (from, to) = heap.unwrap_or((key.0, key.0 + bytes));
                    Plan::Fed(from, to)
                }
                _ => Plan::Mirrored,
            };
            (key, Seen::of(entry), plan)
        };
        let bytes = seen.end - key.0;
        // Made with no lock held.
        let mut copy = match plan {
            Plan::Uploaded(object) => Arc::new(Shadow::uploaded_copy(object, true)?),
            Plan::Owned => Arc::new(Shadow::owned_copy(key.0, bytes, false)?),
            Plan::Fed(from, to) => match fed_for(key.0, bytes, from, to) {
                Some(fed) => fed,
                None => Arc::new(mirrored(key.0, bytes)?),
            },
            Plan::Mirrored => Arc::new(mirrored(key.0, bytes)?),
        };
        MADE.set(true);
        // Whether no upload memory could be made for its first upload: it
        // is stored without one.
        let mut no_memory = false;
        // Stored under the write lock, the entry found again.
        loop {
            let mut map = buffers_mut();
            let entry = match holding(&map, address, end) {
                Some(k) if k == key => map.get_mut(&key).filter(|e| seen.holds(e)),
                _ => None,
            };
            let Some(entry) = entry else {
                drop(map);
                lost(copy);
                continue 'ask;
            };
            // An uploaded copy of a buffer object that left its class is
            // replaced; any other copy another thread stored is the answer.
            let stale = !seen.in_class && entry.shadow.as_ref().is_some_and(|s| s.uploaded.is_some());
            if !stale && let Some(shadow) = &entry.shadow {
                let shadow = shadow.clone();
                drop(map);
                lost(copy);
                return Some(shadow);
            }
            // A taken buffer whose title memory holds bytes the CPU wrote
            // (read here: a close may have said so since the plan) and a
            // buffer object: their bytes go up once, ahead of the next
            // submission, queued before another thread can find the copy
            // ([`first_sends`]).
            let first = copy.uploaded.is_some() || (entry.taken && entry.upload && copy.taken);
            let sends = if first && !no_memory {
                // The copy's upload lock first (nobody else sees the copy
                // yet): a close's upload of it, once it is found, takes it
                // before [`OWNED_SENDS`] too.
                let order = copy.upload_order.lock().unwrap_or_else(|e| e.into_inner());
                // In card memory the CPU maps: written there in place, with
                // [`OWNED_SENDS`] held from here until it is
                // ([`first_in_place`]), no upload memory cut.
                if copy.direct.is_some() {
                    let sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
                    OWNED_WAITING.store(true, Ordering::Release);
                    Some((order, First::InPlace(sends)))
                } else {
                    match first_sends(copy.first_upload(), &mut upload) {
                        Ok(sends) => Some((order, First::Queued(sends))),
                        Err(want) => {
                            // Nothing stored: the locks let go while it is made.
                            drop(order);
                            drop(map);
                            drop(upload.take());
                            match want.make() {
                                Some(made) => upload = Some(made),
                                None => {
                                    no_memory = true;
                                    // Stored with no upload, a piece that is not
                                    // zeroed would show what it held before: a
                                    // zeroed buffer in its place, as before.
                                    if copy.unzeroed
                                        && let Some(object) = copy.uploaded.clone()
                                    {
                                        lost(std::mem::replace(&mut copy, Arc::new(Shadow::uploaded_copy(object, false)?)));
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }
            } else {
                None
            };
            if first && copy.uploaded.is_none() {
                entry.upload = false;
            }
            let old = if stale { entry.shadow.take() } else { None };
            if old.is_some() {
                crate::descriptor::stage::changed(key.0, entry.end);
            }
            entry.shadow = Some(copy.clone());
            drop(map);
            // (Moved in whole: the copy's lock goes before the copy does.)
            match { sends } {
                Some((order, First::Queued((sends, piece)))) => {
                    owned_upload_held(sends, piece, &copy);
                    drop(order);
                }
                Some((order, First::InPlace(sends))) => {
                    first_in_place(sends, &copy);
                    drop(order);
                }
                None if first => no_upload(&copy),
                None => {}
            }
            if let Some(old) = old {
                crate::host::retire(old);
            }
            if copy.card.is_some() {
                CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&copy));
            }
            return Some(copy);
        }
    }
}

/// A copy [`lookup`] made and did not store, let go with no lock of the
/// table held. The fed heap's copy is not lost: the feed holds it.
fn lost(copy: Arc<Shadow>) {
    drop(copy);
}

/// The fed heap's copy for the title buffer `[start, start + len)` of the
/// graphics heap, made and filled if it is not yet (`crate::heapfeed`
/// [`fill`](crate::heapfeed::fill)) as the copy of the heap's title buffer
/// `[from, to)`. `None` where the heap is not fed, or the card buffer is
/// made and does not hold the buffer: the buffer then has a copy of its own.
///
/// Made with no lock of the table held, under a lock of its own: it is made
/// once a run, and two threads would each make a card buffer of the heap's
/// size and the upload memory of its first fill.
fn fed_for(start: u64, len: u64, from: u64, to: u64) -> Option<Arc<Shadow>> {
    static MAKING: Mutex<()> = Mutex::new(());
    let making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::heapfeed::feeding(start, len) {
        return None;
    }
    if let Some(fed) = crate::heapfeed::holding(start, len) {
        return Some(fed);
    }
    if crate::heapfeed::made() {
        return None;
    }
    let fed = Shadow::fed_copy(from, to - from).map(Arc::new);
    if let Some(fed) = &fed
        && crate::heapfeed::fill(fed)
    {
        return Some(fed.clone());
    }
    let filled = crate::heapfeed::holding(start, len);
    if filled.is_none() {
        crate::heapfeed::refused();
    }
    // What was made and not filled goes with the lock let go.
    drop(making);
    drop(fed);
    filled
}

/// A mirrored copy of the title buffer `[start, start + len)`: a buffer in
/// the PC's memory of its size on 64 KiB (views ending in the buffer's last
/// 256 bytes fit; shaders write some buffers, so not upload memory), and,
/// for a big one with `cards`, a buffer in the card's memory that shaders
/// see, the one in the PC's memory then the CPU's side ([`card_for`]).
///
/// The buffer in the PC's memory, of 32 MiB or less, is placed in a heap
/// shared with other such copies (those of 1 MiB or less in heaps of their
/// own), in a range never placed before
/// (`crate::ownedslab`): zeroed, as the committed one is, of the same
/// description, state and memory, and mapped whole
/// (`Host::shared_buffer_from`). Else, or with no room, it is committed.
fn mirrored(start: u64, len: u64) -> Option<Shadow> {
    let size = len.next_multiple_of(1 << 16);
    let host = host()?;
    let mut slab = None;
    let placed = crate::ownedslab::place(size, crate::ownedslab::CopyKind::Mirrored).and_then(|(heap, offset, place)| {
        let made = host.shared_buffer_from(&heap.heap, offset, size).filter(|(b, _)| heap.hold(b))?;
        slab = Some(place);
        Some(made)
    });
    let (buffer, data) = match placed {
        Some(made) => made,
        None => host.shared_buffer(size)?,
    };
    let (buffer, card) = match card_for(size, len) {
        Some((on_card, reserved, card_slab)) => {
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size,
                reserved,
                _slab: card_slab,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.card = card;
    shadow.slab = slab;
    Some(shadow)
}

/// An ask that no registered title buffer holds (`map`, the table as the
/// lookup read it, is let go first): no copy in the first 64 KiB, else the
/// window outside buffers ([`loose`]).
fn missed<M: std::ops::Deref<Target = Buffers>>(map: M, address: u64, end: u64) -> Option<Arc<Shadow>> {
    drop(map);
    // An ask in the first 64 KiB, which nothing maps.
    if address < NULL_PAGE {
        return None;
    }
    loose(address, end)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read: most windows
/// are asked for without a length, a root view that reads from its address
/// to the window's end. Cut on a 256 KiB grid, windows of draws that bound
/// different ranges of the same memory each copied their range: about three
/// times the bytes copied and write-watch askings a frame, and windows let
/// go by the thousand.
const WINDOW: u64 = 4 << 20;

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = RwLock::new(BTreeMap::new());
/// Serializes cold window creation outside [`LOOSE`]'s read lock so warm
/// lookups never block on heap/mapping allocations.
static LOOSE_MAKING: Mutex<()> = Mutex::new(());
/// Number of entries in [`LOOSE`], maintained under it so [`let_go_idle`]
/// can short-circuit lock-free before querying RAM/VRAM.
static LOOSE_LEN: AtomicUsize = AtomicUsize::new(0);

fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    let (start, len) = window_of(address, end, WINDOW);
    // A window that would begin in the first 64 KiB, for an ask above it
    // ([`NULL_PAGE`]): none either. Refusing every ask below 0x10000 still
    // left the window at 0: an ask at 0x10000 or a little above, outside every buffer,
    // makes the 4 MiB window from 0 all the same. Such asks come from the
    // directory of title memory by address (`crate::memory`), which makes
    // a copy for a 64 KiB page a shader reached by a raw address (the
    // structure builder's stages reached page 0x10000) and asks for the page's start
    // without a length.
    if start < NULL_PAGE {
        return None;
    }
    let note = |shadow: &Shadow| crate::host::note_used(&shadow.used);
    let check_existing = |shadow: &Arc<Shadow>| {
        note(shadow);
        shadow.clone()
    };
    // The window of this ask among those made: the whole one, or one cut down around a taken
    // buffer (below), which begins inside the whole one's range, at or under the ask, and
    // holds all of the ask. The parts cut around taken buffers do not overlap, so the last
    // that begins at or under the ask is the only one that can hold it.
    let made = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| -> Option<Arc<Shadow>> {
        if let Some(shadow) = map.get(&(start, len)) {
            return Some(check_existing(shadow));
        }
        let (&(s, l), shadow) = map.range((start, 0)..=(address, u64::MAX)).next_back()?;
        (end <= s + l).then(|| check_existing(shadow))
    };
    // Warm path: readers share [`LOOSE`]'s read lock concurrently.
    if let Some(shadow) = made(&LOOSE.read().unwrap_or_else(|e| e.into_inner())) {
        return Some(shadow);
    }
    // Cold creation: serialize makers without blocking warm readers.
    let _making = LOOSE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = made(&LOOSE.read().unwrap_or_else(|e| e.into_inner())) {
        return Some(shadow);
    }
    // A window that would lie partly over a taken buffer (`crate::wcheap`) is cut down to the
    // part around the ask that holds none of it (larpcity #6706): title memory there holds
    // bytes the GPU no longer keeps in it, which a view reading past its own range would be
    // shown, and which every refresh of the window copied and watched for nothing.
    let (start, len) = crate::regions::clamp_outside_taken(address as usize, end as usize, start as usize, len as usize)
        .map_or((start, len), |(s, l)| (s as u64, l as u64));
    // Memory the GPU owns: a window of its own in the card's memory, kept
    // for the run. Outside buffers there it shows bytes no buffer's copy
    // shares.
    if crate::regions::owned(start as usize, len as usize) {
        let shadow = Arc::new(Shadow::owned_copy(start, len, true)?);
        {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            note(&shadow);
            map.insert((start, len), shadow.clone());
            LOOSE_LEN.store(map.len(), Ordering::Release);
        }
        crate::descriptor::stage::changed(start, start + len);
        return Some(shadow);
    }
    // Still partly over a taken buffer where the ask itself reaches into one (or no cut holds
    // the ask): mirrored as any window, its bytes there title memory's. That is wrong only for
    // an ask that reads them: an ask inside a buffer gets the buffer's copy (`lookup`), and a
    // view through the window reads its own range alone.
    // Mapped in the card's memory, with room (`WINDOW_MAPPED_MOST`).
    let mapped = window_mapped_for(len);
    let is_mapped = mapped.is_some();
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host()?.shared_buffer(len)?,
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.mapped = is_mapped;
    let shadow = Arc::new(shadow);
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        note(&shadow);
        map.insert((start, len), shadow.clone());
            LOOSE_LEN.store(map.len(), Ordering::Release);
    }
    crate::descriptor::stage::changed(start, start + len);
    Some(shadow)
}
