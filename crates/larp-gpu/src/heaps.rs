//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and the buffers a
//! copy on the card goes through (`crate::list`). Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap_of`), but for a buffer object's copy
//! that has no room among the copies' own heaps (`crate::shadow`'s
//! `uploaded_copy`): its first upload writes the buffer to its end before
//! anything reads it.
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory (`crate::sparse`), whose takers write every byte before it is
//! read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released once it has stayed empty for
//! [`PC_EMPTY_HOLD`], but for one spare of each kind kept empty for the next
//! buffers: made and let go every frame, they would otherwise make and
//! release a heap at the boundary, a driver call of 16 to 74 ms in the
//! title's and the recording threads each way. Of the card's memory at
//! most [`CARD_EMPTY_MOST`] empty heaps are kept; one emptied beyond them is
//! released at once. So memory the reserved buffers give back is the
//! card's again, but for one heap, once the hold has passed.
//! Upload memory keeps more than the one spare: as many heaps as held a piece
//! at once in the last [`MOST_HELD`] to twice that ([`Most`]), so a burst of
//! uploads that comes again (streaming after a turn of the camera or a zoom)
//! finds the heaps of the last one. The host's RAM floor still takes them
//! ([`trim_one`]). A heap that goes, of any kind, is released by
//! `crate::ahead`'s thread, not by the thread that found it empty (the one
//! that submits, or one that destroys a buffer): at most [`HANDED_MOST`]
//! wait for it, and one beyond them is released where it was found
//! ([`release`]).
//!
//! **Heaps made ahead.** Where no heap of upload memory, or of the card's
//! memory, has a free piece of [`MOST`] bytes left, the next one is made by
//! `crate::ahead`'s thread ([`reserve_ahead`]) and installed empty: it is
//! the kind's spare, cut from only when no other heap has the piece, so the
//! thread that needs it (a recording thread, for the card's) does not make
//! it. One of the card's memory is made only while the card's use with it
//! stays within the layer's target (`crate::cardmem`).
//! A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` has one lock per kind, which protects the kind's
//! table of heaps and their free pieces; nothing holds two of them.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Grace period before releasing an extra empty heap of any kind. Stops
/// bursty streaming frames from rapidly creating and destroying 128 MiB heaps
/// (and triggering OS page-zeroing stutters for system memory), while still
/// returning truly idle heaps.
const PC_EMPTY_HOLD: std::time::Duration = std::time::Duration::from_secs(60);
/// How long the most heaps of upload memory in use at once is remembered ([`Most`]).
const MOST_HELD: std::time::Duration = std::time::Duration::from_secs(300);
/// The most empty heaps of the card's memory kept (512 MiB, its spare
/// included); one emptied beyond them is released at once.
const CARD_EMPTY_MOST: usize = 4;

/// How long the spare empty heap of the card's memory has been empty before it goes back while
/// the card's use is past the layer's target ([`trim_idle`]); past the budget it goes at once.
const CARD_SPARE_IDLE: std::time::Duration = std::time::Duration::from_secs(5);

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

struct Heap<H = ID3D12Heap> {
    heap: H,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// How many of them are `MOST` bytes or longer.
    big: u32,
    /// When this heap last became completely empty (`free_bytes == HEAP`), if so.
    empty_since: Option<std::time::Instant>,
}

impl<H> Heap<H> {
    fn empty(&self) -> bool {
        self.free_bytes == HEAP
    }
}

struct Pool<H = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<H>>>,
    /// When the host last refused a heap of this kind: none more is made
    /// until [`REFUSE_COOLDOWN`] has passed or a heap of the kind was
    /// released ([`put_back`]).
    refused_at: Option<std::time::Instant>,
    /// Upload memory's: the most heaps in use at once of late.
    most: Most,
}

/// The most heaps of a pool that held a piece at once, over the last
/// [`MOST_HELD`] to twice that: the count of the span that runs and of the
/// span before it.
struct Most {
    now: usize,
    before: usize,
    /// When the running span began; none before the first note.
    since: Option<std::time::Instant>,
}

impl Most {
    const fn new() -> Most {
        Most { now: 0, before: 0, since: None }
    }

    /// `busy` heaps hold a piece at `at`.
    fn note(&mut self, busy: usize, at: std::time::Instant) {
        let passed = at.saturating_duration_since(*self.since.get_or_insert(at));
        if passed >= MOST_HELD {
            self.before = if passed >= 2 * MOST_HELD { 0 } else { self.now };
            self.now = 0;
            self.since = Some(at);
        }
        self.now = self.now.max(busy);
    }

    fn held(&self) -> usize {
        self.now.max(self.before)
    }
}

/// How long a kind's heaps are not tried again after the host refused one.
const REFUSE_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(5);

impl<H> Pool<H> {
    /// Whether the host refused a heap of this kind within [`REFUSE_COOLDOWN`].
    fn refused(&self) -> bool {
        self.refused_at.is_some_and(|at| at.elapsed() < REFUSE_COOLDOWN)
    }

    /// The heaps that hold a piece.
    fn busy(&self) -> usize {
        self.heaps.iter().flatten().filter(|h| !h.empty()).count()
    }

    /// How many empty heaps stay at `now`: the one spare; of upload memory (`kind`), as many
    /// more as bring the heaps to the most in use at once of late ([`Most`]).
    fn spares(&mut self, kind: usize, now: std::time::Instant) -> usize {
        if kind != Kind::Upload as usize {
            return 1;
        }
        let busy = self.busy();
        self.most.note(busy, now);
        self.most.held().saturating_sub(busy).max(1)
    }
}

impl<H> Default for Pool<H> {
    fn default() -> Self {
        Self { heaps: Vec::new(), refused_at: None, most: Most::new() }
    }
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool<ID3D12Heap> {}

static POOLS: [Mutex<Pool>; 4] = [const { Mutex::new(Pool { heaps: Vec::new(), refused_at: None, most: Most::new() }) }; 4];

/// Serializes slow-path `CreateHeap(128 MiB)` per heap kind so concurrent
/// callers that miss the fast path wait and re-check the newly installed
/// 128 MiB heap instead of stampeding into duplicate 128 MiB creations.
/// Lock ordering is strictly `MAKE_LOCK` -> `POOLS`; `POOLS` is never held
/// across `CreateHeap` so `put_back` and fast-path `take` stay unblocked.
static MAKE_LOCK: [Mutex<()>; 4] = [Mutex::new(()), Mutex::new(()), Mutex::new(()), Mutex::new(())];

fn try_take_locked<H: Clone>(pool: &mut Pool<H>, len: u64) -> Option<(H, usize, u64)> {
    // The fullest heap with a free piece that long, the first of equals. A
    // heap's pieces are looked through only if it has the bytes and fewer
    // free than the one found so far, and no heap after one whose free
    // bytes are just the piece's.
    let mut fullest: Option<(u64, usize, u64, u64)> = None;
    for (i, h) in pool.heaps.iter().enumerate() {
        let Some(h) = h else { continue };
        if h.free_bytes < len || fullest.is_some_and(|(free, ..)| free <= h.free_bytes) {
            continue;
        }
        if let Some((&at, &n)) = h.free.iter().find(|&(_, &n)| n >= len) {
            fullest = Some((h.free_bytes, i, at, n));
            if h.free_bytes == len {
                break;
            }
        }
    }
    let (_, i, at, n) = fullest?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n >= MOST {
        h.big -= 1;
    }
    if n > len {
        h.free.insert(at + len, n - len);
        if n - len >= MOST {
            h.big += 1;
        }
    }
    h.free_bytes -= len;
    h.empty_since = None;
    Some((h.heap.clone(), i, at))
}

fn pool(kind: usize) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[kind].lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap of `kind` made; `None` where the host refuses. With
/// `latch`, the kind is committed for a while ([`refuse`]); a heap made ahead does not latch: its
/// failure stops nothing but itself.
fn create(device: &ID3D12Device, kind: Kind, latch: bool) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        // What is cut from these heaps is written before it is read, and a
        // piece taken again holds what the buffer before it held: a new
        // heap in the card's memory need not start zeroed either, and the
        // 128 MiB clear stays off the driver's paging queue, ahead of the
        // lists sent next (Nerr b463df7). Memory the CPU maps stays as it
        // was.
        Flags: if kind == Kind::Card {
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
        } else {
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
        },
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        refuse(&mut pool(kind as usize), latch);
        return None;
    };
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    Some(heap)
}

/// A heap of `kind` the host refused to make: with `latch`, the kind is committed for
/// [`REFUSE_COOLDOWN`] or until one of its heaps is released; without, nothing.
fn refuse(pool: &mut Pool, latch: bool) {
    if latch {
        pool.refused_at = Some(std::time::Instant::now());
    }
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room, if `may_make` (else `None`).
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once make a heap each; one
/// that empties goes by the rule for empty heaps, as any other.
fn take(device: &ID3D12Device, kind: Kind, len: u64, may_make: bool) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut pool = pool(kind as usize);
        if let Some(hit) = try_take_locked(&mut pool, len) {
            took(kind, &mut pool);
            return Some(hit);
        }
        if pool.refused() || !may_make {
            return None;
        }
    }
    let _making = MAKE_LOCK[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut pool = pool(kind as usize);
        if let Some(hit) = try_take_locked(&mut pool, len) {
            took(kind, &mut pool);
            return Some(hit);
        }
        if pool.refused() || !may_make {
            return None;
        }
    }
    let heap = create(device, kind, true)?;
    let mut free = BTreeMap::new();
    if HEAP > len {
        free.insert(len, HEAP - len);
    }
    let made =
        Heap { heap: heap.clone(), free, free_bytes: HEAP - len, big: (HEAP - len >= MOST) as u32, empty_since: None };
    let mut pool = pool(kind as usize);
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    took(kind, &mut pool);
    Some((heap, number, 0))
}

/// After a piece was cut from a heap of `pool`: upload memory notes how many of its heaps hold
/// a piece now ([`Most`]); it and the card's memory ask for room ahead ([`reserve_ahead`]).
fn took(kind: Kind, pool: &mut Pool) {
    if kind == Kind::Upload {
        let busy = pool.busy();
        pool.most.note(busy, std::time::Instant::now());
    }
    reserve_ahead(kind, pool);
}

/// Puts a made, empty heap in the pool, in the first free number.
fn put_in(pool: &mut Pool, made: Heap) {
    match pool.heaps.iter().position(Option::is_none) {
        Some(i) => pool.heaps[i] = Some(made),
        None => pool.heaps.push(Some(made)),
    }
}

/// At most this many heaps of upload memory (2 GiB of the PC's memory) are made ahead.
const AHEAD_MOST: usize = 16;

/// Whether a heap of `pool` has a free piece of `MOST` bytes (an upload arena's).
fn has_room(pool: &Pool) -> bool {
    pool.heaps.iter().flatten().any(|h| h.big > 0)
}

/// Where no heap of upload memory has a piece of `MOST` bytes free, the
/// thread of memory made ahead is asked for one ([`make_upload_ahead`]), so that the next buffer
/// finds it (`take` would make it, 16 to 74 ms, in the title's or a storage thread). The same
/// for the card's memory ([`make_card_ahead`]), whose heaps a recording thread made. The caller
/// holds `POOLS`; asking takes no lock.
fn reserve_ahead(kind: Kind, pool: &Pool) {
    let job = match kind {
        Kind::Upload if pool.heaps.iter().flatten().count() < AHEAD_MOST => crate::ahead::Job::UploadHeap,
        Kind::Card => crate::ahead::Job::CardHeap,
        _ => return,
    };
    if pool.refused() || has_room(pool) {
        return;
    }
    crate::ahead::want(job);
}

/// `crate::ahead`'s job: a heap of the card's memory made ahead and installed empty, if still
/// needed: none while a heap has a piece of `MOST` bytes free (one was given back meanwhile) or
/// the kind is refused. While the card's use with one more heap would pass the layer's target
/// it waits (the buffer that finds no room makes the heap itself, as before). A failed make
/// backs off, with no latch on the kind. So at most one heap is made that no buffer has asked
/// for yet: 128 MiB of the card's memory, the kind's empty spare (module comment).
pub(crate) fn make_card_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    let needed = |pool: &Pool| !pool.refused() && !has_room(pool);
    if !needed(&pool(Kind::Card as usize)) {
        return Step::Done;
    }
    // (Asked with no pool's lock held.)
    if crate::cardmem::figures().is_some_and(|f| f.used.saturating_add(HEAP) > f.target()) {
        return Step::Later;
    }
    let made = crate::host::host().and_then(|host| create(&host.device, Kind::Card, false));
    let Some(heap) = made else { return Step::Failed };
    let surplus = {
        let mut pool = pool(Kind::Card as usize);
        if needed(&pool) {
            let since = Some(std::time::Instant::now());
            put_in(&mut pool, Heap { heap, free: BTreeMap::from([(0, HEAP)]), free_bytes: HEAP, big: 1, empty_since: since });
            None
        } else {
            Some(heap)
        }
    };
    // After the lock.
    drop(surplus);
    Step::Done
}

/// The upload heap job ([`reserve_ahead`]): what it finds, under the lock.
enum UploadNeed {
    /// A heap has an arena's room already (one was given back meanwhile).
    Room,
    /// At [`AHEAD_MOST`], or the kind refused: none is made ahead.
    None,
    /// One is to be made.
    Make,
}

/// `crate::ahead`'s job: a heap of upload memory made ahead and installed empty, if still needed.
/// An arena waiting for room (`crate::texevents`) is asked for again once there is room, and let
/// go where none will be made; under the host's RAM floor it waits, and the next sample that
/// finds RAM again asks again. A failed make backs off, with no latch on the kind.
pub(crate) fn make_upload_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    let need = {
        let pool = pool(Kind::Upload as usize);
        if has_room(&pool) {
            UploadNeed::Room
        } else if pool.refused() || pool.heaps.iter().flatten().count() >= AHEAD_MOST {
            UploadNeed::None
        } else {
            UploadNeed::Make
        }
    };
    match need {
        UploadNeed::Room => {
            crate::texevents::upload_room();
            return Step::Done;
        }
        UploadNeed::None => {
            crate::texevents::upload_room_dropped();
            return Step::Done;
        }
        UploadNeed::Make => {}
    }
    if !crate::ahead::ram_ok() {
        return Step::Done;
    }
    // A make that fails lets a waiting arena go (the job's retries are capped): the next
    // three-quarters cut then asks for the arena itself again, not this job, as it does while one
    // waits.
    let made = crate::host::host().and_then(|host| create(&host.device, Kind::Upload, false));
    let Some(heap) = made else {
        crate::texevents::upload_room_dropped();
        return Step::Failed;
    };
    let surplus = {
        let mut pool = pool(Kind::Upload as usize);
        if pool.heaps.iter().flatten().count() >= AHEAD_MOST {
            // The takes reached the cap meanwhile: whether one left an arena's room decides what
            // a waiting arena does.
            Some((heap, has_room(&pool)))
        } else {
            let since = Some(std::time::Instant::now());
            put_in(&mut pool, Heap { heap, free: BTreeMap::from([(0, HEAP)]), free_bytes: HEAP, big: 1, empty_since: since });
            None
        }
    };
    match surplus {
        // After the lock.
        Some((heap, room)) => {
            drop(heap);
            if room {
                crate::texevents::upload_room();
            } else {
                crate::texevents::upload_room_dropped();
            }
        }
        None => {
            crate::texevents::upload_room();
        }
    }
    Step::Done
}

/// Emptied heaps of any kind handed to the thread of memory made ahead for their release, and
/// those it is releasing now. A leaf lock.
struct Handed {
    queue: Vec<ID3D12Heap>,
    releasing: usize,
}

static HANDED: Mutex<Handed> = Mutex::new(Handed { queue: Vec::new(), releasing: 0 });

/// At most this many heaps wait for their release or are being released (512 MiB).
const HANDED_MOST: usize = 4;

fn handed() -> std::sync::MutexGuard<'static, Handed> {
    HANDED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether one more heap may be handed over.
fn has_slot(h: &Handed) -> bool {
    h.queue.len() + h.releasing < HANDED_MOST
}

/// An emptied heap, out of `POOLS` (the caller let the lock go): to the thread of memory
/// made ahead if it runs and has a slot, released here otherwise (as before).
fn hand_or_release(heap: ID3D12Heap) {
    let left = if crate::ahead::running() {
        let mut h = handed();
        if has_slot(&h) {
            h.queue.push(heap);
            None
        } else {
            Some(heap)
        }
    } else {
        Some(heap)
    };
    match left {
        None => {
            crate::ahead::want(crate::ahead::Job::Release);
        }
        Some(heap) => drop(heap),
    }
}

/// Gives a heap's slot back when its release is over (an unwind included).
struct Slot;

impl Drop for Slot {
    fn drop(&mut self) {
        handed().releasing -= 1;
    }
}

/// `crate::ahead`'s job: one heap handed over is released; more to do while others wait.
pub(crate) fn release_one() -> crate::ahead::Step {
    let heap = {
        let mut h = handed();
        let Some(heap) = h.queue.pop() else { return crate::ahead::Step::Done };
        h.releasing += 1;
        heap
    };
    let _slot = Slot;
    drop(heap);
    if handed().queue.is_empty() { crate::ahead::Step::Done } else { crate::ahead::Step::More }
}

/// An emptied heap of `kind` goes back to the host, with no lock held. The host's release of a
/// heap is a driver call of tens of milliseconds, and the threads that get here are the one that
/// submits ([`trim_idle`], from `host::sweep`) and whichever destroys a buffer ([`put_back`]): so
/// the heap is handed to the thread of memory made ahead ([`hand_or_release`]; vodka v0.7.3
/// `8ae22b02`, which hands every kind's heaps to a thread of their own, where only upload
/// memory's were). `short`: the host refused a heap of the kind of late (or the card is over its
/// target and the heap is card memory), so the memory is given
/// back before the caller returns, as before, and the make allowed again finds it; upload
/// memory's are handed over all the same, as they were.
fn release(kind: usize, heap: ID3D12Heap, short: bool) {
    if short && kind != Kind::Upload as usize {
        drop(heap);
    } else {
        hand_or_release(heap);
    }
}

/// Under the host's RAM floor: one empty upload heap beyond the kind's one spare is taken out and
/// released (handed over); `true` if one was, so the caller goes on next pass.
pub(crate) fn trim_one() -> bool {
    let taken = {
        let mut pool = pool(Kind::Upload as usize);
        let empty: Vec<usize> =
            pool.heaps.iter().enumerate().filter(|(_, h)| h.as_ref().is_some_and(Heap::empty)).map(|(i, _)| i).collect();
        if empty.len() > 1 { pool.heaps[empty[0]].take() } else { None }
    };
    let Some(h) = taken else { return false };
    hand_or_release(h.heap);
    true
}

/// Indices of extra empty system-memory heaps whose idle hold has expired,
/// releasing the oldest first while always preserving `keep` (one or more) empty spares.
fn expired_extra_empty(
    empty_since: impl IntoIterator<Item = (usize, Option<std::time::Instant>)>,
    now: std::time::Instant,
    hold: std::time::Duration,
    keep: usize,
) -> Vec<usize> {
    let mut empty: Vec<(usize, std::time::Instant)> = empty_since
        .into_iter()
        .filter_map(|(i, t)| t.map(|since| (i, since)))
        .collect();
    if empty.len() <= keep {
        return Vec::new();
    }
    empty.sort_by_key(|&(_, since)| since);
    let max_release = empty.len() - keep;
    empty
        .into_iter()
        .take(max_release)
        .filter(|&(_, since)| now.saturating_duration_since(since) >= hold)
        .map(|(i, _)| i)
        .collect()
}

fn take_expired_extra_empty<H>(
    pool: &mut Pool<H>,
    kind: usize,
    now: std::time::Instant,
    hold: std::time::Duration,
) -> Vec<Heap<H>> {
    let empty_count = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
    if empty_count <= 1 {
        return Vec::new();
    }
    let keep = pool.spares(kind, now);
    let to_drop = expired_extra_empty(
        pool.heaps.iter().enumerate().map(|(i, slot)| {
            (i, slot.as_ref().filter(|h| h.empty()).and_then(|h| h.empty_since))
        }),
        now,
        hold,
        keep,
    );
    let mut out = Vec::with_capacity(to_drop.len());
    for idx in to_drop {
        if let Some(h) = pool.heaps[idx].take() {
            out.push(h);
        }
    }
    out
}

fn put_back_locked<H>(
    pool: &mut Pool<H>,
    kind: usize,
    heap: usize,
    mut at: u64,
    mut len: u64,
    now: impl FnOnce() -> std::time::Instant,
) -> Vec<Heap<H>> {
    let Some(Some(h)) = pool.heaps.get_mut(heap) else { return Vec::new() };
    h.free_bytes += len;
    if let Some((&before, &n)) = h.free.range(..at).next_back()
        && before + n == at
    {
        h.free.remove(&before);
        if n >= MOST {
            h.big -= 1;
        }
        at = before;
        len += n;
    }
    if let Some(&n) = h.free.get(&(at + len)) {
        h.free.remove(&(at + len));
        if n >= MOST {
            h.big -= 1;
        }
        len += n;
    }
    h.free.insert(at, len);
    if len >= MOST {
        h.big += 1;
    }
    let became_empty = h.empty();
    let mut now_fn = Some(now);
    let mut cached_now = None;
    let mut now = || *cached_now.get_or_insert_with(|| (now_fn.take().expect("evaluated at most once"))());
    if became_empty {
        h.empty_since.get_or_insert_with(&mut now);
    }
    let mut out = Vec::new();
    let mut empty_count = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
    if kind == Kind::Card as usize
        && became_empty
        && empty_count > CARD_EMPTY_MOST
        && let Some(h) = pool.heaps[heap].take()
    {
        out.push(h);
        empty_count -= 1;
    }
    if empty_count > 1 {
        out.extend(take_expired_extra_empty(pool, kind, now(), PC_EMPTY_HOLD));
    }
    out
}

/// Releases any extra empty heaps whose [`PC_EMPTY_HOLD`] grace period has
/// expired, called periodically from `host::sweep` so idle systems reclaim
/// extra 128 MiB heaps even when no further buffers are returned. While the
/// card's memory in use is over the layer's target (`crate::cardmem`), its
/// empty heaps but the spare go at once, not after the hold: the title's
/// own memory needs the room more than the next buffers do. A card heap
/// released here lets the kind be made again at once, as one released by
/// [`put_back`] does. Skips a kind whose lock is contended. The heaps
/// taken out are released by the thread of memory made ahead ([`release`]):
/// this runs on the thread that submits.
pub(crate) fn trim_idle() {
    let mut now = None;
    // Asked before any pool's lock is taken.
    let figures = crate::cardmem::figures();
    let card_over = figures.is_some_and(|f| f.used > f.target());
    // The spare too: its 128 MiB are the card's while nothing uses them. Past the target it
    // goes once it has been empty [`CARD_SPARE_IDLE`], past the budget at once; it is made
    // again ahead when the use with one more heap is under the target ([`make_card_ahead`]).
    let spare_idle = match figures {
        Some(f) if f.used > f.budget => Some(std::time::Duration::ZERO),
        Some(_) if card_over => Some(CARD_SPARE_IDLE),
        _ => None,
    };
    for kind in 0..POOLS.len() {
        let (released, short) = {
            let Ok(mut pool) = POOLS[kind].try_lock() else { continue };
            let empty = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
            let spare_idle = spare_idle.filter(|_| kind == Kind::Card as usize);
            if empty == 0 || (empty == 1 && spare_idle.is_none()) {
                continue;
            }
            let now = *now.get_or_insert_with(std::time::Instant::now);
            let hold = if kind == Kind::Card as usize && card_over { std::time::Duration::ZERO } else { PC_EMPTY_HOLD };
            let mut released = take_expired_extra_empty(&mut pool, kind, now, hold);
            if let Some(idle) = spare_idle {
                for slot in &mut pool.heaps {
                    let idle_long = |h: &Heap| {
                        h.empty() && h.empty_since.is_some_and(|since| now.saturating_duration_since(since) >= idle)
                    };
                    if slot.as_ref().is_some_and(idle_long) {
                        released.extend(slot.take());
                    }
                }
            }
            // Over the card's target, card memory comes back before the caller returns too
            // (vodka 8ae22b02 does not defer then either).
            let short = pool.refused() || (kind == Kind::Card as usize && card_over);
            if kind == Kind::Card as usize && !released.is_empty() {
                pool.refused_at = None;
            }
            (released, short)
        };
        for h in released {
            release(kind, h.heap, short);
        }
    }
}

/// A piece free again: joined with the free pieces beside it. An extra empty
/// heap is released once it has remained empty for [`PC_EMPTY_HOLD`] (by
/// `put_back` or periodic [`trim_idle`]); a `Kind::Card` heap it leaves empty
/// beyond [`CARD_EMPTY_MOST`] empty ones is released at once.
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let (released, short) = {
        let mut pool = pool(kind);
        let released = put_back_locked(&mut pool, kind, heap, at, len, std::time::Instant::now);
        // Memory given back to the host: a heap of the kind may be made again at once.
        let short = pool.refused();
        if !released.is_empty() {
            pool.refused_at = None;
        }
        (released, short)
    };
    // Over the card's target, card memory comes back before the caller returns too.
    let short = short
        || (kind == Kind::Card as usize
            && !released.is_empty()
            && crate::cardmem::figures().is_some_and(|f| f.used > f.target()));
    // Released outside the lock (the host's release of the heap waits in the
    // driver), by the thread of memory made ahead where it runs.
    for h in released {
        release(kind, h.heap, short);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods).
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            put_back(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    match place(device, kind, size, state, flags, true) {
        Existing::Placed(buffer) => Some(buffer),
        Existing::NoRoom | Existing::Failed => None,
    }
}

/// What [`buffer_existing`] found.
pub(crate) enum Existing<T> {
    /// Placed in a heap there was.
    Placed(T),
    /// No heap had the piece (or it is too large for one); none is made.
    NoRoom,
    /// The host refused the placement (its piece is given back).
    Failed,
}

/// [`buffer`], in the heaps there are only: no heap is made for it, and the caller commits
/// nothing (memory made ahead, `crate::texevents`).
pub(crate) fn buffer_existing(
    device: &ID3D12Device,
    kind: Kind,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Existing<ID3D12Resource> {
    place(device, kind, size, state, flags, false)
}

/// The state a placed buffer of a heap of `kind` is made in, whatever
/// state its maker asked for (`requested`): by D3D12's rules, a buffer of a
/// default or custom heap starts in COMMON (an acceleration structure on
/// the card in its own state), one of an upload heap in GENERIC_READ, of a
/// read-back heap in COPY_DEST. A buffer's first use promotes it from
/// COMMON; another state passed was against the rules, which the debug
/// layer reports and a stricter runtime may refuse.
fn placed_buffer_state(kind: Kind, requested: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_STATES {
    match kind {
        Kind::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
        Kind::ReadBack => D3D12_RESOURCE_STATE_COPY_DEST,
        Kind::Card if requested == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE => requested,
        Kind::Card | Kind::Shared => D3D12_RESOURCE_STATE_COMMON,
    }
}

fn place(
    device: &ID3D12Device,
    kind: Kind,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    may_make: bool,
) -> Existing<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return Existing::NoRoom;
    }
    let Some((heap, number, at)) = take(device, kind, len, may_make) else { return Existing::NoRoom };
    let desc = crate::host::buffer_desc(size.max(1), flags);
    let state = placed_buffer_state(kind, state);
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.ok().and(made) else {
        put_back(kind as usize, number, at, len);
        return Existing::Failed;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
    }
    Existing::Placed(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`), given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len, true)?;
    Some(Tiles { heap, number, at, len, kind })
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_placed_buffer_starts_in_the_state_its_heap_requires() {
        use super::{Kind, placed_buffer_state};
        use windows::Win32::Graphics::Direct3D12::*;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let structure = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
        assert_eq!(placed_buffer_state(Kind::Card, uav), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(placed_buffer_state(Kind::Card, structure), structure);
        assert_eq!(placed_buffer_state(Kind::Shared, uav), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(placed_buffer_state(Kind::Upload, D3D12_RESOURCE_STATE_COMMON), D3D12_RESOURCE_STATE_GENERIC_READ);
        assert_eq!(placed_buffer_state(Kind::ReadBack, D3D12_RESOURCE_STATE_COMMON), D3D12_RESOURCE_STATE_COPY_DEST);
    }
}
