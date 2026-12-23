//! Buffers of streamed memory on the card: pieces of the layer's own
//! buffers, named by addresses of the layer's.
//!
//! **What the title does.** A buffer object (`rage_gpu_buffer`) holds its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4
//! a constant-view record made from it). The title's `gbuf_create_resource`
//! is the one writer of both for the buffers it creates and those placed in
//! a streamed resource; on the console the two are the same bytes. The
//! streaming allocator's arena (`crate::pager`) holds the system copy of
//! every streamed buffer: the bytes the loader read, final from the place
//! to the release (`crate::streamed`), and a vertex copy's bytes, written
//! at each of its fills.
//!
//! **What is done with it.** The front end replaces `gbuf_create_resource`
//! (`apps/larp` `pieces.rs`): a buffer whose memory lies in the arena
//! gets a piece here ([`make`]), its +0x18 stays the system copy and its
//! +0x38 is the piece's address, and the title's readers of +0x38 as a GPU
//! address (the root view setters, the ray-tracing geometry, its views and
//! resource objects, made from it by the title's own callers) name the
//! piece. Its readers of +0x18 as one are rewritten to read +0x38.
//!
//! - **The address.** A range the front end reserves beside the arena at
//!   start-up, by the same call, and never backs with memory ([`open`]): a
//!   piece's address is a number under the title's 40 bits, held wherever
//!   the title and the layer hold a title address (views, records, the
//!   raw-view directory), told apart by a range test ([`holds`]), and a CPU
//!   access through one faults at once. Each [`LARGE`] bytes of the range
//!   is a slot: a large buffer's, or one of an own buffer's.
//! - **The buffers.** Large buffers: buffers on the card of [`LARGE`]
//!   bytes (one raw-view section, `crate::memory`), which shaders may write
//!   (the compute graph's constants are written by programs), made as they
//!   are needed; pieces take their first [`LARGE`] - [`TAIL`] bytes, so a
//!   read rounded up past a piece at the end (a constant view's size to
//!   256, the packed indices' estimate) stays inside the buffer. A piece
//!   over half of one gets a committed buffer of its own, of its size and
//!   the tail.
//! - **A large buffer's memory** is where its pieces lie. The buffer is a
//!   reserved one (`crate::sparse`), its memory mapped in chunks of
//!   [`CHUNK`] on the copy queue, ahead of the first bytes that go into
//!   them: a piece holds the chunks it lies on from its making until its
//!   space is free again, and a chunk no piece holds is unmapped after
//!   [`IDLE_US`]. Pieces are placed first fit, which keeps them low, the
//!   chunks few and the buffers few. Where no reserved buffer can be made
//!   the buffer is committed whole. The memory (a large buffer's or a
//!   piece's own) is not zeroed at the making: a piece's bytes go up before
//!   anything reads them, and what lies past them is another piece's or
//!   nothing's.
//! - **A piece** is a range of one: on 256 bytes (a constant view's
//!   alignment), its length the buffer's count times stride rounded up to
//!   256. Free space per large buffer: a first-fit list in 256-byte units.
//! - **Bytes up.** At the making the system copy's bytes are read into
//!   upload memory on the making thread (a placed buffer's are final then);
//!   a vertex copy's go up again at each fill ([`filled`]). The copies go
//!   to the copy queue ahead of the next host submission, which runs behind
//!   them (`Host::pieces_send`, [`take`]). Upload bytes waiting are bounded
//!   ([`MOST`]): a making past the bound waits for a submission to take
//!   them or for an upload to be given up, at most a second. The table's
//!   lock protects the table: upload memory is made with no lock held and
//!   installed under the lock afterwards ([`upload`]), as a new large
//!   buffer is ([`large_buffer`]), and a new piece's chunks are taken with
//!   the lock let go ([`make`]). The copies waiting and their bytes have
//!   a lock of their own ([`PENDING`]), so a submission's [`take`] never
//!   waits behind a making or a release holding the table.
//! - **A piece lives as long as its buffer object.** It is made where the
//!   title makes the object's resource (`gbuf_create_resource`) and
//!   released where the title ends it: `gbuf_release`, which every buffer
//!   class's destructor reaches while the object has memory or a resource,
//!   and which the title also calls on an object it will make again
//!   ([`ended`], told by the front end's detour). Some placed objects the
//!   title never ends: their headers are file data in a chunk, gone when
//!   the chunk is used again.
//!   Those are released
//!   with the system copy: every piece whose system range meets memory the
//!   streaming allocator takes back, a block or a small page's slots
//!   (`crate::pager`, [`released`]), whatever the memory was handed out
//!   for. A released piece's space, and an own buffer's slots, are free
//!   again once the host submissions started before the release have
//!   finished. The title releases memory and waits for no GPU work, and
//!   nothing of its ties a release to the lists that name the buffer:
//!   a list it recorded before a release and sends after the rest reads
//!   what the space holds by then, as the console's card reads memory the
//!   title has freed.
//! - **Several buffer objects over the same bytes.** The title makes more
//!   than one buffer object over one range, or over a part of another's (a
//!   geometry's vertex buffer and its meshlet descriptors' buffers; the
//!   instance lists of map data, each a part of the data another object
//!   holds). Each object has a piece of its own, with the bytes as they
//!   are at its making: nothing is concluded from two objects' addresses
//!   meeting, as nothing tells whether the earlier one is still the
//!   title's. The title's CPU code writes no placed buffer's bytes after
//!   the load, so the copies are equal; a program's write through one
//!   object is not seen through another (the compute graph's constants,
//!   the one place the title does that, name their source's piece:
//!   [`alias_source`]).
//! - **Found** by address (a bind; the layer's reads, [`system`]), by
//!   system range (the release, the fills) and by buffer object (the
//!   compute graph's constants, [`alias_source`]).
//!
//! **A bind.** Each large or own buffer has one host copy object
//! (`Shadow::pieces`), owned (the card's memory is the only holder) and
//! never refreshed; `crate::shadow` `found` answers an address in the range
//! with it ([`answer`]) before anything else, so every path that reaches
//! the card through a title address serves pieces with no change. Shader
//! writes declared into one mark the piece ([`gpu_written`]): it is the
//! GPU's from then on, and nothing is copied back.
//!
//! **Where the layer itself reads or writes memory at an address it was
//! given**, a piece's address is not memory. A read goes to the piece's
//! system copy ([`readable`]); a write is refused; none is
//! expected. A copy to or from a piece is made on the card (`crate::list`
//! `copy_owned`).

use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::{Found, Shadow};
use crate::sparse::{Span, Sparse};

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes.
const TAIL: u64 = 1 << 20;
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// The units of a large buffer pieces may take.
const UNITS: u32 = ((LARGE - TAIL) / UNIT) as u32;
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
/// The bytes of a large buffer that get their memory together: many pieces
/// lie on one, and few bytes of one with a piece on it have none.
const CHUNK: u64 = 1 << 20;
/// How long a chunk stands mapped with no piece on it, in microseconds: what
/// streams out and in again meanwhile maps nothing.
const IDLE_US: u64 = 10_000_000;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own. Sized to 16 MiB (matching
/// `staging::ARENA` and dividing `heaps::HEAP = 128 MiB` evenly) to avoid
/// 32 MiB external fragmentation and 128 MiB upload-heap churn.
const UPLOAD: u64 = 16 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The arena's bytes one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the
/// front end, beside the arena, before the title runs).
pub fn open(base: usize, len: usize) {
    let slots = len as u64 / LARGE;
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
    *shadows = vec![None; slots as usize];
    SHADOWS_EPOCH.fetch_add(1, Ordering::Release);
}

/// The address range could not be reserved: no buffer gets a piece (said).
pub fn not_reserved(len: usize) {
    tracing::warn!(
        len = format_args!("{len:#x}"),
        "pieces: their address range could not be reserved; streamed buffers are served from title memory"
    );
}

/// Whether `at` is in the range of pieces' addresses.
#[inline]
pub fn holds(at: u64) -> bool {
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    at.wrapping_sub(base) < size
}

/// Whether `[start, end)` has a byte in the range of pieces' addresses: it
/// starts there, or starts below it and runs into it.
#[inline]
pub(crate) fn meets(start: u64, end: u64) -> bool {
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    size != 0 && start < end && end > base && start < base.saturating_add(size)
}

struct Piece {
    /// Which making this is (a copy queued for an older one is dropped).
    id: u64,
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses
    /// (count x stride).
    system: usize,
    used: usize,
    object: usize,
    /// A program was declared to write it.
    written: bool,
    /// The chunks of its buffer it lies on, where the buffer is a reserved
    /// one: they keep their memory while this is held.
    span: Option<Span>,
}

impl Piece {
    fn meets(&self, a: usize, b: usize) -> bool {
        self.system < b && a < self.system + self.used.max(1)
    }
}

/// A buffer of pieces: a large one (its free units) or one of its own.
struct Buffer {
    resource: ID3D12Resource,
    /// The slots it takes.
    slots: u32,
    /// A large buffer's free units: first unit → units, apart.
    free: Option<BTreeMap<u32, u32>>,
    /// Upper bound on the largest contiguous free run in `free` (0 for own
    /// buffers): lets [`State::room`] skip full or overly fragmented large
    /// buffers in O(1) without scanning their `BTreeMap`, while preserving
    /// exact first-fit placement.
    max_free: u32,
    /// A large buffer that is a reserved one.
    sparse: Option<Arc<Sparse>>,
}

/// What waits for the submissions started at a release to finish.
enum Rest {
    /// Units of a large buffer, with the chunks the piece held: a list
    /// started before the release may still read them.
    Units(u32, u32, u32, Option<Span>),
    /// An own buffer's slots.
    Own(u32),
}

struct Upload {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
}

/// An own buffer or a piece's chunks removed from `State` during
/// [`State::settle`] to be dropped after releasing `STATE` (and offloaded to
/// `larp-reaper` on the submit path).
#[allow(dead_code)]
enum SettledDrop {
    Buffer(Buffer),
    Span(Span),
}
// SAFETY: `ID3D12Resource` is free-threaded, as a `Span` is.
unsafe impl Send for SettledDrop {}

#[derive(Default)]
struct State {
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    /// By each [`REACH`] bytes of the arena its system copy meets (pieces'
    /// system ranges may meet each other's).
    by_system: crate::host::FastMap<usize, Vec<u64>>,
    /// A buffer object's piece.
    by_object: crate::host::FastMap<usize, u64>,
    resting: VecDeque<(u64, Rest)>,
    upload: Option<Upload>,
    next_id: u64,
}
// SAFETY: D3D12 objects are free-threaded; the upload mapping is written
// only by the thread that cut its range.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The copies waiting for the next submission and the upload bytes counted.
/// Locked alone, or inside `STATE` (a copy is queued while its piece is
/// known live), never the other way round.
static PENDING: Mutex<Pending> = Mutex::new(Pending { copies: Vec::new(), bytes: 0, refills: false });
/// Lock-free mirrors of `Pending::copies` non-empty and the earliest
/// `State::resting` submission number so [`take`] skips both locks when idle.
static HAS_COPIES: AtomicBool = AtomicBool::new(false);
static NEXT_REST: AtomicU64 = AtomicU64::new(u64::MAX);
/// Signalled when a submission took what waited, or an upload was given up.
static DRAINED: Condvar = Condvar::new();

struct Pending {
    copies: Vec<crate::host::CopyUp>,
    /// Their bytes, and those of uploads still being prepared with no lock
    /// held ([`wait_for_room`]).
    bytes: u64,
    /// Whether one of `copies` writes a live piece's bytes again (a vertex
    /// copy's fill, [`filled`]), which lists already sent may still read
    /// ([`Taken::refills`]).
    refills: bool,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pending {}

fn pending() -> std::sync::MutexGuard<'static, Pending> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lock-free counting filter mirroring the keys currently in `State::by_object`.
///
/// Updated strictly under `STATE` whenever `by_object` gains or loses a key. A
/// zero bucket proves `object` is absent from `by_object`, letting non-arena
/// `make` and `ended` calls skip `STATE.lock()` with a single atomic load.
const OBJECT_FILTER_BUCKETS: usize = 16_384; // 64 KiB

struct ObjectFilter {
    counts: [AtomicU32; OBJECT_FILTER_BUCKETS],
}

impl ObjectFilter {
    const fn new() -> Self {
        Self {
            counts: [const { AtomicU32::new(0) }; OBJECT_FILTER_BUCKETS],
        }
    }

    #[inline]
    fn bucket(object: usize) -> usize {
        let mut x = object as u64;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        (x as usize) & (OBJECT_FILTER_BUCKETS - 1)
    }

    #[inline]
    fn inc(&self, object: usize) {
        self.counts[Self::bucket(object)].fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    fn dec(&self, object: usize) {
        self.counts[Self::bucket(object)].fetch_sub(1, Ordering::AcqRel);
    }

    #[inline]
    fn may_contain(&self, object: usize) -> bool {
        self.counts[Self::bucket(object)].load(Ordering::Acquire) != 0
    }
}

static OBJECT_FILTER: ObjectFilter = ObjectFilter::new();

/// Publishes `object -> address` in `map` while maintaining `filter`'s
/// conservative bucket counts: increments `filter` *before* inserting a new
/// key so lock-free `may_contain` readers can never observe `false` once the
/// entry is visible.
fn by_object_publish(
    map: &mut crate::host::FastMap<usize, u64>,
    filter: &ObjectFilter,
    object: usize,
    address: u64,
) {
    match map.entry(object) {
        std::collections::hash_map::Entry::Occupied(mut e) => {
            e.insert(address);
        }
        std::collections::hash_map::Entry::Vacant(e) => {
            filter.inc(object);
            e.insert(address);
        }
    }
}

/// Removes `object` from `map` (when `expected` is `None` or matches the
/// current address) and decrements `filter` only after removal so lock-free
/// readers never see a zero bucket while the entry is still present.
fn by_object_remove_if(
    map: &mut crate::host::FastMap<usize, u64>,
    filter: &ObjectFilter,
    object: usize,
    expected: Option<u64>,
) -> bool {
    let matches = match (expected, map.get(&object)) {
        (Some(addr), Some(&cur)) => cur == addr,
        (None, Some(_)) => true,
        _ => false,
    };
    if matches {
        map.remove(&object);
        filter.dec(object);
        true
    } else {
        false
    }
}

#[derive(Clone)]
struct ShadowSlot {
    shadow: Arc<Shadow>,
    /// Large 256 MiB piece buffers remain installed for the lifetime of the
    /// range (`open`), so worker threads can cache them in TLS without ever
    /// retaining released `Rest::Own` buffers.
    large: bool,
}

/// Generation counter governing the lifetime of [`LOCAL_SHADOWS`] TLS caches.
///
/// Lifetime & invalidation invariant:
/// - Only [`open`] resets/replaces [`SHADOWS`], and it increments `SHADOWS_EPOCH`
///   with `Ordering::Release` while holding `SHADOWS.write()`.
/// - Within an epoch, `large` (256 MiB) slots are write-once and remain installed
///   for the full lifetime of that epoch (`Rest::Own` buffers have `large == false`
///   and are never stored in [`LOCAL_SHADOWS`]).
/// - [`LOCAL_SHADOWS`] holds its copies counted on the thread alone
///   (`Rc<Arc<Shadow>>`, [`Found::Kept`]): a bind takes and lets go of one
///   with no write to the line every recording thread shares. A thread lets
///   go of an epoch's copies at its first ask in the next one ([`open`] runs
///   once, before the title runs, so no buffer is kept past its epoch).
/// - Readers load `epoch = SHADOWS_EPOCH.load(Ordering::Acquire)` before consulting
///   [`LOCAL_SHADOWS`]: a mismatch clears all cached slots before lookup, and on
///   a TLS miss the reader re-checks `SHADOWS_EPOCH` (`Acquire`) before storing a
///   copy so a slot fetched before a concurrent [`open`] can
///   never be cached under the new epoch.
static SHADOWS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The host copy object of each slot (an own buffer's in each of its
/// slots), read at every bind without the state's lock.
static SHADOWS: RwLock<Vec<Option<ShadowSlot>>> = RwLock::new(Vec::new());

struct LocalShadows<T = Shadow> {
    epoch: u64,
    slots: Vec<Option<Rc<Arc<T>>>>,
}

impl<T> LocalShadows<T> {
    const fn new() -> Self {
        Self {
            epoch: 0,
            slots: Vec::new(),
        }
    }

    fn get_or_reset(&mut self, epoch: u64, slot: usize) -> Option<Rc<Arc<T>>> {
        if self.epoch != epoch {
            self.slots.clear();
            self.epoch = epoch;
            return None;
        }
        self.slots.get(slot).and_then(|s| s.clone())
    }

    fn store(&mut self, epoch: u64, slot: usize, shadow: &Arc<T>) {
        if self.epoch != epoch {
            self.slots.clear();
            self.epoch = epoch;
        }
        if self.slots.len() <= slot {
            self.slots.resize(slot + 1, None);
        }
        self.slots[slot] = Some(Rc::new(shadow.clone()));
    }
}

thread_local! {
    static LOCAL_SHADOWS: std::cell::RefCell<LocalShadows> =
        const { std::cell::RefCell::new(LocalShadows::new()) };
}

fn slot_of(address: u64) -> u32 {
    ((address - RANGE[0].load(Relaxed)) / LARGE) as u32
}

fn slot_address(slot: u32) -> u64 {
    RANGE[0].load(Relaxed) + u64::from(slot) * LARGE
}

impl State {
    /// The piece holding `address`.
    fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
        let mut found = Vec::new();
        for part in a / REACH..=(b.max(a + 1) - 1) / REACH {
            let Some(there) = self.by_system.get(&part) else { continue };
            found.extend(there.iter().copied().filter(|address| self.pieces.get(address).is_some_and(|p| p.meets(a, b))));
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// [`State::meeting`] for a release of `[a, b)`, whose pieces the caller
    /// releases under the same lock. Every piece listed for a page the range
    /// covers whole meets it, so where `[a, b)` is whole pages their lists
    /// are taken out once instead of filtered piece by piece, and
    /// [`State::release`] then only edits the lists of pages a piece crosses
    /// into outside the range.
    fn take_for_release(&mut self, a: usize, b: usize) -> Vec<u64> {
        if !a.is_multiple_of(REACH) || !b.is_multiple_of(REACH) {
            return self.meeting(a, b);
        }
        let mut pages = (a / REACH..b / REACH).filter_map(|part| self.by_system.remove(&part));
        let mut found = pages.next().unwrap_or_default();
        for page in pages {
            found.extend(page);
        }
        // In address order, a piece over several pages once, as `meeting`.
        found.sort_unstable();
        found.dedup();
        found
    }

    /// What waited for submissions that have now finished is free again.
    /// Returns detached buffers and spans so the caller drops them outside
    /// `STATE`.
    fn settle(&mut self) -> Vec<SettledDrop> {
        let finished = crate::host::submissions().1;
        let mut dropped = Vec::new();
        while self.resting.front().is_some_and(|r| r.0 <= finished) {
            let Some((_, rest)) = self.resting.pop_front() else { break };
            match rest {
                Rest::Units(slot, first, n, span) => {
                    if let Some(b) = self.buffers.get_mut(&slot)
                        && let Some(free) = b.free.as_mut()
                    {
                        give(free, &mut b.max_free, first, n);
                    }
                    dropped.extend(span.map(SettledDrop::Span));
                }
                Rest::Own(slot) => {
                    if let Some(b) = self.buffers.remove(&slot) {
                        let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
                        for s in slot..slot + b.slots {
                            self.taken[s as usize] = false;
                            if let Some(e) = shadows.get_mut(s as usize) {
                                *e = None;
                            }
                        }
                        // Views staged there answer no more.
                        let start = slot_address(slot);
                        crate::descriptor::stage::changed(start, start + u64::from(b.slots) * LARGE);
                        // Lists not yet run that still hold the host copy
                        // keep the buffer; drop outside `STATE`.
                        dropped.push(SettledDrop::Buffer(b));
                    }
                }
            }
        }
        NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.0), Ordering::Release);
        dropped
    }

    /// The first run of `n` free slots.
    fn free_slots(&self, n: u32) -> Option<u32> {
        let mut run = 0;
        for (i, &t) in self.taken.iter().enumerate() {
            run = if t { 0 } else { run + 1 };
            if run == n {
                return Some(i as u32 + 1 - n);
            }
        }
        None
    }

    /// The first run of `n` free slots for a new buffer (said once where
    /// the range has none).
    fn slots_for(&mut self, n: u32) -> Option<u32> {
        if self.taken.is_empty() {
            self.taken = vec![false; (RANGE[1].load(Relaxed) / LARGE) as usize];
        }
        let slot = self.free_slots(n);
        if slot.is_none() {
            said_once(&SAID_SLOTS, "pieces: their address range is full; buffers made from now on are served from title memory (said once)");
        }
        slot
    }

    /// A buffer of `slots` slots, `size` bytes, its host copy over its
    /// slots' addresses: `made`, a large buffer the caller made
    /// ([`large_buffer`]), with all its units free; with none, an own
    /// buffer, made here.
    fn new_buffer(&mut self, slots: u32, size: u64, made: Option<Large>) -> Option<u32> {
        let slot = self.slots_for(slots)?;
        let large = made.is_some();
        // (An own buffer's memory is not zeroed either: module comment.)
        let made = made.or_else(|| Some((crate::host::host()?.uav_buffer_not_zeroed(size)?, None)));
        let Some((resource, sparse)) = made else {
            said_once(&SAID_BUFFER, NO_BUFFER);
            return None;
        };
        let start = slot_address(slot);
        let shadow = Arc::new(Shadow::pieces(resource.clone(), start, size));
        {
            let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
            for s in slot..slot + slots {
                self.taken[s as usize] = true;
                if let Some(e) = shadows.get_mut(s as usize) {
                    *e = Some(ShadowSlot {
                        shadow: shadow.clone(),
                        large,
                    });
                }
            }
            crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
        }
        let free = large.then(|| BTreeMap::from([(0, UNITS)]));
        let max_free = if large { UNITS } else { 0 };
        self.buffers.insert(slot, Buffer { resource, slots, free, max_free, sparse });
        Some(slot)
    }

    /// Room for a piece of `len` bytes. Where no large buffer has it, a new
    /// one is `made` if the caller brought it, and is asked for if not
    /// ([`Room::Large`]): the caller makes it with `STATE` let go and asks
    /// again ([`make`]).
    fn room(&mut self, len: u64, made: &mut Option<Large>) -> Room {
        if len > OWN {
            let size = (len + TAIL).next_multiple_of(1 << 16);
            return match self.new_buffer(size.div_ceil(LARGE) as u32, size, None) {
                Some(slot) => Room::At(slot, 0),
                None => Room::None,
            };
        }
        let n = (len / UNIT) as u32;
        let mut found = None;
        for (&slot, b) in &mut self.buffers {
            if b.max_free < n {
                continue;
            }
            let Some(free) = b.free.as_mut() else { continue };
            if let Some(first) = take_units(free, &mut b.max_free, n) {
                found = Some((slot, first));
                break;
            }
        }
        let found = found.or_else(|| {
            let slot = self.new_buffer(1, LARGE, Some(made.take()?))?;
            let b = self.buffers.get_mut(&slot)?;
            let free = b.free.as_mut()?;
            Some((slot, take_units(free, &mut b.max_free, n)?))
        });
        match found {
            Some((slot, first)) => Room::At(slot, u64::from(first) * UNIT),
            // (none was brought: one is asked for while the range has a slot for it)
            None if made.is_none() && self.slots_for(1).is_some() => Room::Large,
            None => Room::None,
        }
    }

    /// The piece at `address` is released: its space rests until the
    /// submissions started now have finished. Gives the piece's range, where
    /// the staged views' entries of the views the title made of it end: the
    /// caller ends them with `STATE` let go ([`views_left`]).
    fn release(&mut self, address: u64) -> Option<(u64, u64)> {
        let p = self.pieces.remove(&address)?;
        for part in p.system / REACH..=(p.system + p.used.max(1) - 1) / REACH {
            if let Some(there) = self.by_system.get_mut(&part) {
                there.retain(|&a| a != address);
                if there.is_empty() {
                    self.by_system.remove(&part);
                }
            }
        }
        by_object_remove_if(&mut self.by_object, &OBJECT_FILTER, p.object, Some(address));
        let started = crate::host::submissions().0;
        let own = self.buffers.get(&p.slot).is_some_and(|b| b.free.is_none());
        let rest = if own { Rest::Own(p.slot) } else { Rest::Units(p.slot, (p.offset / UNIT) as u32, (p.len / UNIT) as u32, p.span) };
        self.resting.push_back((started, rest));
        NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.0), Ordering::Release);
        Some((address, address + p.len.max(1)))
    }

    /// `len` bytes of upload memory, cut from the current upload buffer, or
    /// what must be made first. `made`, memory made for an earlier `Want`
    /// of the same `len`: a buffer of its own is taken; an upload buffer
    /// replaces the current one only if that still lacks room. What is not
    /// used any more (the made buffer, or the one it replaced) is handed
    /// back, to be let go after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len16 = len.next_multiple_of(16);
        let spare = if self.upload.as_ref().is_none_or(|a| a.used + len16 > UPLOAD) {
            match made {
                Some(Made::Upload(a)) => self.upload.replace(a).map(Made::Upload),
                _ => return Err(Want::Upload),
            }
        } else {
            made
        };
        let a = self.upload.as_mut().ok_or(Want::Upload)?;
        let at = a.used;
        a.used += len16;
        // SAFETY: inside the upload buffer's mapping (`UPLOAD` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

/// What [`State::room`] found for a piece.
enum Room {
    /// Its slot and its offset there.
    At(u32, u64),
    /// No large buffer has room: a new one is to be made ([`large_buffer`]).
    Large,
    /// None: the range is full, or the card has no buffer for it.
    None,
}

/// A large buffer, and the same as a reserved one where it is.
type Large = (ID3D12Resource, Option<Arc<Sparse>>);

/// A new large buffer: a reserved one, in the common state as a committed one
/// is, or one committed whole. Called with no lock held: a creation is a
/// driver call (tens of milliseconds for a whole one), and a submission's
/// [`take`] waits for `STATE`. (Its memory is not zeroed: module comment.)
fn large_buffer() -> Option<Large> {
    let state = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON;
    if let Some(sparse) = Sparse::new(LARGE, CHUNK, IDLE_US, state, true) {
        return Some((sparse.resource().clone(), Some(sparse)));
    }
    let made = crate::host::host()?.uav_buffer_not_zeroed(LARGE).map(|whole| (whole, None));
    if made.is_none() {
        said_once(&SAID_BUFFER, NO_BUFFER);
    }
    made
}

/// Upload memory a cut lacks ([`State::cut`]): a buffer of its own of that
/// many bytes, or a new upload buffer.
enum Want {
    Own(u64),
    Upload,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(ID3D12Resource, *mut u8),
    Upload(Upload),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(len)?;
            Made::Own(buffer, data)
        }
        Want::Upload => {
            let (buffer, data) = host.upload_buffer(UPLOAD)?;
            Made::Upload(Upload { buffer, data, used: 0 })
        }
    })
}

/// `len` bytes of upload memory: the buffer, the offset in it, where the
/// CPU writes them. `STATE` protects the table only: memory to be made (a
/// new upload buffer, or a buffer of its own over [`OWN_UPLOAD`]) is made
/// with the lock let go ([`make_upload`]), so that a submission's [`take`]
/// is not held up by a creation; then the lock is taken again and the cut
/// made with the new memory, which replaces the current buffer only if that
/// still lacks room (another cut may have made one meanwhile; the spare is
/// let go after the lock).
fn upload(len: u64) -> Option<Cut> {
    let want = {
        let mut g = state();
        match g.get_or_insert_with(State::default).cut(len, None) {
            Ok((cut, _)) => return Some(cut),
            Err(want) => want,
        }
    };
    let made = make_upload(want)?;
    let mut g = state();
    let (cut, spare) = g.get_or_insert_with(State::default).cut(len, Some(made)).ok()?;
    drop(g);
    drop(spare);
    Some(cut)
}

/// `n` units from the first free run that has them, tightening `max_free` to
/// the exact maximum run length when no run fits `n`.
fn take_units(free: &mut BTreeMap<u32, u32>, max_free: &mut u32, n: u32) -> Option<u32> {
    let mut seen_max = 0u32;
    let mut found = None;
    for (&first, &len) in free.iter() {
        if len >= n {
            found = Some((first, len));
            break;
        }
        seen_max = seen_max.max(len);
    }
    let Some((first, len)) = found else {
        *max_free = seen_max;
        return None;
    };
    free.remove(&first);
    if len > n {
        free.insert(first + n, len - n);
    }
    if free.is_empty() {
        *max_free = 0;
    }
    Some(first)
}

/// Units `[first, first + n)` free again, joined with their neighbours.
fn give(free: &mut BTreeMap<u32, u32>, max_free: &mut u32, first: u32, mut n: u32) {
    // The run after joined by one removal, the one before grown in place.
    if let Some(len) = free.remove(&(first + n)) {
        n += len;
    }
    if let Some((&a, len)) = free.range_mut(..first).next_back()
        && a + *len == first
    {
        *len += n;
        n = *len;
    } else {
        free.insert(first, n);
    }
    *max_free = (*max_free).max(n);
}

/// The staged views' entries of the views the title made of a released
/// piece end (`crate::descriptor::stage::left`), for the range
/// [`State::release`] gave: called with `STATE` let go.
fn views_left(range: Option<(u64, u64)>) {
    if let Some((start, end)) = range {
        crate::descriptor::stage::left(start, end);
    }
}

static SAID_SLOTS: std::sync::Once = std::sync::Once::new();
static SAID_BUFFER: std::sync::Once = std::sync::Once::new();
static SAID_UPLOAD: std::sync::Once = std::sync::Once::new();
const NO_BUFFER: &str =
    "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory (said once)";

fn said_once(once: &'static std::sync::Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{text}"));
}

/// The title creates buffer object `object` (its vtable `vtable`, bind
/// `bind`) over `len` bytes of memory at `system` (`gbuf_create_resource`,
/// replaced by the front end). Memory in the arena gets a piece: its
/// address, which the object's +0x38 holds from now on, its bytes as they
/// are now on their way up. None for memory outside the arena, and
/// when the card or the range has no room: the buffer is then
/// served from title memory as any other.
pub fn make(object: usize, system: usize, len: usize) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !crate::pager::in_arena(system, len.max(1)) {
        // The object was made before, over memory in the arena, and not
        // ended since: that piece is not its any more.
        if OBJECT_FILTER.may_contain(object) {
            let gone = state().as_mut().and_then(|s| {
                let old = s.by_object.get(&object).copied()?;
                s.release(old)
            });
            views_left(gone);
        }
        return None;
    }
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    let mut settled_drop = Vec::new();
    let mut gone = Vec::new();
    // A new large buffer for the piece, made with `STATE` let go and asked
    // for once ([`large_buffer`]); let go after the lock where another
    // making brought one meanwhile.
    let mut large = None;
    let mut asked = false;
    let found = loop {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        settled_drop.append(&mut s.settle());
        // The same object made again with no end between: its piece is
        // not the title's any more.
        if let Some(&old) = s.by_object.get(&object) {
            gone.extend(s.release(old));
        }
        match s.room(plen, &mut large) {
            Room::At(slot, offset) => {
                break Some((slot, offset, s.buffers.get(&slot).and_then(|b| b.sparse.clone())));
            }
            Room::Large if !asked => {
                drop(g);
                asked = true;
                large = large_buffer();
                if large.is_none() {
                    break None;
                }
                continue;
            }
            Room::Large | Room::None => break None,
        }
    };
    // The chunks of a reserved buffer the piece lies on, taken with `STATE`
    // let go (one with no memory may take a new heap); its units are nobody
    // else's meanwhile. Where the card has no memory for one, they are free
    // again and the buffer is served from title memory.
    let made = found.and_then(|(slot, offset, sparse)| {
        let reserved = sparse.is_some();
        let span = sparse.and_then(|s| s.span(offset, plen));
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        if reserved && span.is_none() {
            if let Some(b) = s.buffers.get_mut(&slot)
                && let Some(free) = b.free.as_mut()
            {
                give(free, &mut b.max_free, (offset / UNIT) as u32, (plen / UNIT) as u32);
            }
            return None;
        }
        let address = slot_address(slot) + offset;
        s.next_id += 1;
        let id = s.next_id;
        s.pieces.insert(
            address,
            Piece {
                id,
                slot,
                offset,
                len: plen,
                system,
                used: len,
                object,
                written: false,
                span,
            },
        );
        for part in system / REACH..=(system + len.max(1) - 1) / REACH {
            s.by_system.entry(part).or_default().push(address);
        }
        by_object_publish(&mut s.by_object, &OBJECT_FILTER, object, address);
        Some((address, id))
    });
    drop(large);
    for range in gone {
        views_left(Some(range));
    }
    if !settled_drop.is_empty() {
        crate::host::reap_now(0, settled_drop);
    }
    let (address, id) = made?;
    go_up(address, id, system, len, 0, false);
    Some(address)
}

/// The piece made at `address` was not used after all (the title's
/// creation failed after it): released at once.
pub fn unmade(address: u64) {
    let gone = state().as_mut().and_then(|s| s.release(address));
    views_left(gone);
}

/// The title ends buffer object `object`, whose memory is at `system`
/// (`gbuf_release`, before it runs): its piece is released.
pub fn ended(object: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    if !OBJECT_FILTER.may_contain(object) {
        return;
    }
    let gone = state().as_mut().and_then(|s| {
        let address = s.by_object.get(&object).copied()?;
        s.release(address)
    });
    views_left(gone);
}

/// `len` bytes of the system copy at `system` go up to `at` bytes into the
/// piece `id` at `address`, queued for the next submission; dropped if the
/// piece is gone by then. `refill`: the piece's bytes were up before
/// ([`filled`]). The first time, zeros go up behind them to the piece's end: a constant view shows
/// whole 256s, and what an earlier piece left there would be read past the title's bytes.
fn go_up(address: u64, id: u64, system: usize, len: usize, at: u64, refill: bool) {
    if len == 0 {
        return;
    }
    let whole = if refill { len } else { len.next_multiple_of(UNIT as usize) };
    wait_for_room(whole as u64);
    let upload = upload(whole as u64);
    if upload.is_some() {
        crate::perf::flow(crate::perf::Flow::Buffers, whole as u64);
    }
    let Some((buffer, offset, data)) = upload else {
        said_once(&SAID_UPLOAD, "pieces: no upload memory; a piece's bytes did not go up (said once)");
        release_room(whole as u64);
        return;
    };
    // SAFETY: the upload memory cut for these `whole` bytes.
    let (into, past) = unsafe { std::slice::from_raw_parts_mut(data, whole) }.split_at_mut(len);
    past.fill(0);
    // Memory that could not be read whole (a page let go meanwhile): its
    // readable pages, zeros for the others, not the upload memory's old
    // bytes (larpcity@a6e488ff6).
    if !crate::host::read_title(system as *const u8, into) {
        into.fill(0);
        crate::host::copy_mapped(into.as_mut_ptr(), system as *const u8, len, false);
    }
    let g = state();
    let Some(to) = g
        .as_ref()
        .and_then(|s| s.pieces.get(&address).filter(|p| p.id == id).and_then(|p| Some((s.buffers.get(&p.slot)?.resource.clone(), p.offset))))
    else {
        drop(g);
        release_room(whole as u64);
        return;
    };
    let (to, offset_in) = to;
    // Queued with the table still held: a release of the piece comes before
    // the check above or after the copy is queued.
    let mut p = pending();
    p.copies.push(crate::host::CopyUp {
        to,
        from: buffer,
        offset,
        at: offset_in + at,
        len: whole as u64,
    });
    p.refills |= refill;
    drop(p);
    HAS_COPIES.store(true, Ordering::Release);
    drop(g);
}

/// Waits, if upload bytes over the bound wait for a submission, until one
/// took them or an upload was given up (at most a second); then counts
/// `len` with them, from here through the upload's preparation and its
/// wait in the queue, until its copy is taken ([`take`]) or it is given up
/// ([`release_room`]).
fn wait_for_room(len: u64) {
    let mut p = pending();
    let busy = |p: &Pending| p.bytes > 0 && p.bytes + len > MOST;
    if busy(&p) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while busy(&p) {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                break;
            }
            p = DRAINED.wait_timeout(p, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    p.bytes += len;
}

/// An upload counted by [`wait_for_room`] is given up: its `len` bytes are
/// counted no more, and who waits for room is woken with the lock let go
/// (larpcity@45fb5606e: unwoken, it slept out its second or until the next
/// submission).
fn release_room(len: u64) {
    let mut p = pending();
    p.bytes = p.bytes.saturating_sub(len);
    drop(p);
    DRAINED.notify_all();
}

/// What [`take`] hands a submission.
#[derive(Default)]
pub(crate) struct Taken {
    pub(crate) copies: Vec<crate::host::CopyUp>,
    /// Whether a copy writes bytes of a live piece again (a vertex copy's
    /// fill): host lists sent before may still read them, on either host
    /// queue, so the copy queue goes behind them first
    /// (`Host::pieces_behind_queues`). A piece's first bytes need no such
    /// wait: its space is free only once the submissions started before
    /// its last release have finished.
    pub(crate) refills: bool,
}

/// The copies waiting for the submission about to start (`Host::pieces_send`,
/// ahead of its lists).
pub(crate) fn take() -> Taken {
    // What rests is settled only where the table is free: a making or a
    // release holding it settles itself, or the next submission does.
    if NEXT_REST.load(Ordering::Acquire) <= crate::host::submissions().1 {
        let settled_drop = match STATE.try_lock() {
            Ok(mut g) => g.as_mut().map(State::settle),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().as_mut().map(State::settle),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        if let Some(settled_drop) = settled_drop.filter(|d| !d.is_empty()) {
            crate::host::reap_now(0, settled_drop);
        }
    }
    if !HAS_COPIES.load(Ordering::Acquire) {
        return Taken::default();
    }
    let mut p = pending();
    let copies = std::mem::take(&mut p.copies);
    let refills = std::mem::take(&mut p.refills);
    HAS_COPIES.store(false, Ordering::Release);
    // Only the copies taken: the bytes of uploads still being prepared
    // (counted, not queued yet) stay counted until their copies are taken
    // in turn (larpcity@45fb5606e).
    let taken: u64 = copies.iter().map(|c| c.len).sum();
    p.bytes = p.bytes.saturating_sub(taken);
    drop(p);
    if taken != 0 {
        DRAINED.notify_all();
    }
    Taken { copies, refills }
}

/// The title finished writing a vertex copy whose vertex buffer uses `len`
/// bytes at `system` (`crate::streamed::filled`): those bytes of its pieces
/// go up again.
pub(crate) fn filled(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 || len == 0 {
        return;
    }
    let found: Vec<(u64, u64, usize, usize, u64)> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let (a, b) = (system, system + len);
        let meeting = s.meeting(a, b);
        meeting
            .into_iter()
            .filter_map(|address| {
                let p = s.pieces.get_mut(&address)?;
                let from = a.max(p.system);
                let to = b.min(p.system + p.used);
                (to > from).then(|| (address, p.id, from, to - from, (from - p.system) as u64))
            })
            .collect()
    };
    for (address, id, from, n, at) in found {
        go_up(address, id, from, n, at, true);
    }
}

/// The streaming allocator takes the memory `[system, system + len)` back
/// (`crate::pager`): the pieces whose system copies meet it are released.
pub(crate) fn released(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let gone: Vec<(u64, u64)> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        s.take_for_release(system, system + len.max(1)).into_iter().filter_map(|address| s.release(address)).collect()
    };
    for range in gone {
        views_left(Some(range));
    }
}

/// The host copy object of the buffer that holds `address`, a piece's
/// address (`crate::shadow` `found`, before anything else); None outside the
/// range or in a slot with no buffer.
pub(crate) fn answer(address: u64) -> Option<Found> {
    if !holds(address) {
        return None;
    }
    let slot = slot_of(address) as usize;
    let epoch = SHADOWS_EPOCH.load(Ordering::Acquire);
    let cached = LOCAL_SHADOWS
        .try_with(|cell| cell.try_borrow_mut().ok()?.get_or_reset(epoch, slot))
        .ok()
        .flatten();
    if let Some(copy) = cached {
        return Some(Found::Kept(copy));
    }
    let entry = SHADOWS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(slot)
        .and_then(|s| s.as_ref())
        .cloned()?;
    if entry.large && SHADOWS_EPOCH.load(Ordering::Acquire) == epoch {
        let _ = LOCAL_SHADOWS.try_with(|cell| {
            if let Ok(mut local) = cell.try_borrow_mut() {
                local.store(epoch, slot, &entry.shadow);
            }
        });
    }
    Some(Found::Shared(entry.shadow))
}

/// The system copy of piece address `address`: where the CPU finds the
/// bytes the piece was made from. None for an address with no live piece.
pub fn system(address: u64) -> Option<u64> {
    if !holds(address) {
        return None;
    }
    let g = state();
    let (a, p) = g.as_ref()?.at(address)?;
    Some(p.system as u64 + (address - a))
}

/// Where the layer reads `[at, at + len)` (an address it was given): a
/// piece's system copy for a piece's address, else `at`.
pub(crate) fn readable(at: u64) -> u64 {
    if !holds(at) {
        return at;
    }
    let g = state();
    let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
        return at;
    };
    p.system as u64 + (at - a)
}

/// Which piece a system address was found in ([`readable_piece`]), for
/// the read of its bytes later, with the table's lock let go in between.
#[derive(Clone, Copy)]
pub(crate) struct PieceRead {
    base: u64,
    id: u64,
}

impl PieceRead {
    /// Runs `copy`, which reads the `len` bytes of the piece's system copy
    /// at `from`, with the table's lock held: only if the piece is still
    /// the one found (not released, nor another made at its address
    /// since), the bytes are all in its system copy and no program was
    /// declared to write it meanwhile; else None, and nothing is read. The
    /// lock keeps the piece's system copy the piece's over the copy: the
    /// streaming allocator releases the pieces of memory it takes back
    /// under its own lock ([`released`], which waits for this one) before
    /// it hands that memory out again. `copy` reads with a read that fails
    /// instead of faulting (`crate::safecopy::copy_known`), and takes no
    /// lock of the allocator's nor waits for a change of mapping.
    pub(crate) fn with_source<T>(self, from: usize, len: usize, copy: impl FnOnce() -> Option<T>) -> Option<T> {
        let g = state();
        let p = g.as_ref()?.pieces.get(&self.base)?;
        if p.id != self.id || p.written || from.checked_sub(p.system)?.checked_add(len)? > p.used {
            return None;
        }
        let result = copy();
        drop(g);
        result
    }
}

/// Where the layer reads `[at, at + len)` of a piece no program was
/// declared to write: the address in its system copy, how many of the
/// `len` bytes lie in it (at least one; the piece's room on the card is
/// rounded up past them, and a view may reach past the piece), and the
/// piece they were found in ([`PieceRead::with_source`] asks again before
/// the bytes are read). None for an address with no live piece, past a
/// piece's system copy, or in a piece a program was declared to write
/// (its bytes on the card are not the system copy's).
pub(crate) fn readable_piece(at: u64, len: usize) -> Option<(usize, usize, PieceRead)> {
    if !holds(at) {
        return None;
    }
    let g = state();
    let (a, p) = g.as_ref()?.at(at)?;
    let offset = usize::try_from(at - a).ok()?;
    if p.written || offset >= p.used {
        return None;
    }
    Some((p.system + offset, len.min(p.used - offset), PieceRead { base: *a, id: p.id }))
}

/// Shaders were declared to write `[address, address + len)`, piece
/// addresses (`Shadow::gpu_writes`): the piece is the GPU's from now on.
pub(crate) fn gpu_written(address: u64) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let Some(a) = s.at(address).map(|(a, _)| *a) else {
        return;
    };
    let Some(p) = s.pieces.get_mut(&a) else { return };
    p.written = true;
}

/// The compute graph's source object `object` (`gbuf_uav_alias_slot_create_q`,
/// replaced by the front end) asks for `size` bytes over its buffer: its
/// piece's address, the memory the title's new buffer is made at. None
/// for a source with no piece.
pub fn alias_source(object: usize) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !OBJECT_FILTER.may_contain(object) {
        return None;
    }
    let g = state();
    let s = g.as_ref()?;
    let Some(&address) = s.by_object.get(&object) else {
        return None;
    };
    Some(address)
}




