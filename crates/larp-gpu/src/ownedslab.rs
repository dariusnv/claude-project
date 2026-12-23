//! Host copies of memory the GPU owns (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap ([`hold`]), so a heap goes with the last
//! copy in it, after the card is done with that copy. The heap placed in is
//! let go too once no copy lives in it, where the next is made already or it
//! has no room ([`trim_idle`]). A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.
//!
//! **Copies placed ahead.** With `crate::ahead`'s thread, buffer objects'
//! copies (`Shadow::uploaded_copy`) are placed here too, and no heap is made
//! on the thread that places a copy:
//! the next heap is made ahead by `crate::ahead`'s thread ([`make_ahead`]),
//! asked for when the heap placed in is three quarters used, at the start,
//! and by a copy that finds no room (it is committed, as before, and the heap
//! placed in stays for smaller copies). The bound above holds for the heap
//! made ahead too (an admission test, checked before each). A heap made after
//! an owned copy's miss takes no budget, as when it was made inline; the
//! others are held against the card's budget for copies while they are made
//! (`crate::cardmem::reserve`).
//!
//! **Larger copies in the card's memory.** The card's side of a big title
//! buffer's copy (`crate::shadow`'s `card_for`, 1 MiB and more) and a buffer
//! object's copy over [`LARGEST`] were committed too. Up to 32 MiB they are
//! placed in a pool of their own ([`Pool::CardLarge`]) of 64 MiB heaps
//! ([`LARGE`]), made ahead and held against the card's budget as the others,
//! with counts and the same bound of their own. A copy that does not fit
//! while more than an eighth of the heap placed in is unused is committed
//! and the heap stays: what a heap let go had unused is never placed.
//!
//! **Mirrored copies.** A title buffer's mirrored copy (`crate::shadow`'s
//! `mirrored`) of [`LARGEST`] or less was a committed buffer too, in the PC's
//! memory that the CPU maps, made at the first look that needed it: by the
//! hundred in the frames of a streaming burst (aiming in, zooming). They are
//! placed the same way in heaps of their own ([`Pool::Shared`]): system memory
//! as `Host::shared_buffer`'s, made zeroed, a range never placed twice, with
//! counts and a bound of their own (the heaps kept within twice the copies
//! alive and [`SLACK`]) and their next heap made ahead. Their heaps take none
//! of the card's budget.
//! A mirrored copy over [`LARGEST`], up to 32 MiB, was still committed: those
//! are placed in a second pool of the PC's memory ([`Pool::SharedLarge`]) of
//! the larger heaps' shape ([`LARGE`]), under the same rules.
//!
//! **Buffer objects' copies in card memory the CPU maps.** A buffer
//! object's copy (`Shadow::uploaded_copy`) is placed in pools of their own
//! ([`Pool::MappedCard`], [`Pool::MappedCardLarge`]) of the same shapes,
//! whose heaps are GPU upload heaps (the card's memory, mapped through
//! Resizable BAR): a buffer over the whole heap is mapped once when the heap
//! is made ([`Slab::span`]), and a close of a write lock on the object
//! writes its bytes there in place (`crate::shadow`'s `in_place`) instead of
//! through the copy queue. A copy placed there holds the mapped buffer,
//! which holds the heap.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_MEMORY_POOL_L0, D3D12_RANGE,
    ID3D12Heap, ID3D12Resource,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;

/// A pool's heaps: their bytes, the largest copy placed in one, and the most
/// bytes of the heap placed in that may be left unused when it is let go for
/// the next: a copy that does not fit while more is unused is committed, and
/// the heap stays for smaller copies. (A range is never placed twice, so what
/// a heap let go had unused stays unused while a copy keeps the heap.)
#[derive(Clone, Copy)]
struct Shape {
    heap: u64,
    largest: u64,
    tail: u64,
}

/// Of the copies of [`LARGEST`] or less. (One that does not fit leaves less
/// than its own bytes unused: the heap placed in is always let go for it.)
const SMALL: Shape = Shape { heap: HEAP, largest: LARGEST, tail: LARGEST };
/// Of the larger copies ([`Pool::CardLarge`], [`Pool::SharedLarge`]): a heap
/// holds two of the largest, and an eighth of it at most is left unused.
const LARGE: Shape = Shape { heap: 64 << 20, largest: 32 << 20, tail: 8 << 20 };

/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now), of one pool.
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

/// By [`Pool`].
static COUNTS: [Counts; POOLS] = [const { Counts { live: AtomicU64::new(0), kept: AtomicU64::new(0) } }; POOLS];

/// The heaps copies are placed in, by the memory they are in: each pool has
/// its heaps, its counts (so its own bound) and its job of `crate::ahead`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Pool {
    /// The card's memory: copies of memory the GPU owns and of buffer
    /// objects, of [`LARGEST`] or less.
    Card = 0,
    /// The PC's memory that the CPU maps, as `Host::shared_buffer`'s: title
    /// buffers' mirrored copies.
    Shared = 1,
    /// The card's memory, in larger heaps ([`LARGE`]): the card's sides of
    /// big title buffers' copies, and buffer objects' copies over [`LARGEST`].
    CardLarge = 2,
    /// The PC's memory as [`Pool::Shared`]'s, in larger heaps ([`LARGE`]):
    /// title buffers' mirrored copies over [`LARGEST`].
    SharedLarge = 3,
    /// The card's memory that the CPU maps (GPU upload heaps): buffer
    /// objects' copies of [`LARGEST`] or less.
    MappedCard = 4,
    /// As [`Pool::MappedCard`], in larger heaps ([`LARGE`]): buffer objects'
    /// copies over [`LARGEST`].
    MappedCardLarge = 5,
}
const POOLS: usize = 6;

impl Pool {
    /// The pool a copy of `size` bytes of `kind` is placed in.
    fn of(kind: CopyKind, size: u64) -> Pool {
        match kind {
            CopyKind::Mirrored if size <= LARGEST => Pool::Shared,
            CopyKind::Mirrored => Pool::SharedLarge,
            CopyKind::Owned => Pool::Card,
            CopyKind::Uploaded | CopyKind::Taken if size <= LARGEST => Pool::MappedCard,
            CopyKind::Uploaded | CopyKind::Taken => Pool::MappedCardLarge,
            CopyKind::CardSide => Pool::CardLarge,
        }
    }

    fn shape(self) -> Shape {
        match self {
            Pool::Card | Pool::Shared | Pool::MappedCard => SMALL,
            Pool::CardLarge | Pool::SharedLarge | Pool::MappedCardLarge => LARGE,
        }
    }

    /// Whether its heaps are in the PC's memory: none of the card's budget.
    fn in_pc_memory(self) -> bool {
        matches!(self, Pool::Shared | Pool::SharedLarge)
    }

    fn counts(self) -> &'static Counts {
        &COUNTS[self as usize]
    }

    fn slabs(self) -> std::sync::MutexGuard<'static, Slabs<Slab>> {
        SLABS[self as usize].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The job of `crate::ahead` that makes its next heap.
    fn job(self) -> crate::ahead::Job {
        match self {
            Pool::Card => crate::ahead::Job::CopiesHeap,
            Pool::Shared => crate::ahead::Job::SharedCopiesHeap,
            Pool::CardLarge => crate::ahead::Job::LargeCopiesHeap,
            Pool::SharedLarge => crate::ahead::Job::SharedLargeCopiesHeap,
            Pool::MappedCard => crate::ahead::Job::MappedCopiesHeap,
            Pool::MappedCardLarge => crate::ahead::Job::MappedLargeCopiesHeap,
        }
    }
}

/// A heap copies are placed in.
#[derive(Clone)]
pub(crate) struct Slab {
    pub(crate) heap: ID3D12Heap,
    /// Of a heap in card memory the CPU maps ([`Pool::MappedCard`],
    /// [`Pool::MappedCardLarge`]): a buffer over the whole heap, mapped for
    /// its life, and where the CPU maps the heap's first byte
    /// (write-combined: written, never read).
    pub(crate) span: Option<(ID3D12Resource, usize)>,
}

impl Slab {
    /// `resource`, placed in this heap, holds it (through the mapped buffer
    /// over it, where there is one, so the mapping lasts as long) until the
    /// host destroys it. `false` where it cannot be made to: the caller lets
    /// the resource go and makes the copy on its own.
    pub(crate) fn hold(&self, resource: &ID3D12Resource) -> bool {
        match &self.span {
            // SAFETY: a plain call on a live object, as in [`hold`].
            Some((span, _)) => unsafe { resource.SetPrivateDataInterface(&KEY, span) }.is_ok(),
            None => hold(resource, &self.heap),
        }
    }

    /// Where the CPU maps byte `offset` of the heap, if it is mapped.
    pub(crate) fn mapped(&self, offset: u64) -> Option<*mut u8> {
        self.span.as_ref().map(|&(_, base)| (base + offset as usize) as *mut u8)
    }
}

/// A heap's share of `Counts::kept` (its bytes), given back when the last
/// copy in it and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
    heap: u64,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.heap, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap of `heap` bytes whose next free offset is `next` a buffer
/// of `size` bytes goes (the offset, and the next free one after it); `None`
/// if it does not fit.
fn fit(next: u64, size: u64, heap: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= heap).then_some((at, end))
}

/// Whether one more heap of `heap` bytes may be made for a copy of `size`
/// bytes, with `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64, heap: u64) -> bool {
    kept.saturating_add(heap)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    shape: Shape,
    now: Option<Now<H>>,
    /// The heap made ahead (`crate::ahead`), counted in
    /// `kept` from its install by its book.
    next: Option<(H, Arc<Book>)>,
    /// The early ask (the heap placed in three quarters used) was made for
    /// this `now`.
    early_asked: bool,
    /// A copy of memory the GPU owns, and one of another kind, did not fit
    /// and nothing was ahead, since the last heap made ahead was installed.
    missed_owned: bool,
    missed_other: bool,
}

/// Whose copy is placed: of memory the GPU owns (`Shadow::owned_copy`), of
/// a taken buffer the CPU writes (`Shadow::owned_copy`, in card memory the
/// CPU maps), of a buffer object (`Shadow::uploaded_copy`), a title buffer's mirrored
/// copy in the PC's memory (`crate::shadow`'s `mirrored`), or the card's side
/// of a big title buffer's (`crate::shadow`'s `card_for`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CopyKind {
    Owned,
    Taken,
    Uploaded,
    Mirrored,
    CardSide,
}

/// Whether a placement asks for a heap made ahead, and how: an owned copy's
/// miss may skip a back-off for a refused budget (`ahead::want_now`): its heap
/// takes no budget, as when it was made on the placing thread.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ask {
    No,
    Plain,
    Now,
}

/// What a placement gave: the heap, the offset and the place to keep with
/// the copy (`None`: commit it on its own); the heap placed in before, if it
/// was let go, to drop once the lock is let go (it may be the last reference
/// to the heap, and its release waits in the driver); and the ask for a heap
/// made ahead.
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
    ask: Ask,
}

impl<H: Clone> Slabs<H> {
    const fn new(counts: &'static Counts, shape: Shape) -> Self {
        Slabs {
            counts,
            shape,
            now: None,
            next: None,
            early_asked: false,
            missed_owned: false,
            missed_other: false,
        }
    }

    /// Whether a heap may be made, by the copies alive and the heaps kept.
    fn may_grow(&self) -> bool {
        may_grow(self.counts.live.load(Relaxed), self.counts.kept.load(Relaxed), ALIGN, self.shape.heap)
    }

    /// The early ask: once per `now`, when it is three quarters used and
    /// nothing is ahead.
    fn early_ask(&mut self) -> Ask {
        let late = self.now.as_ref().is_some_and(|n| n.next * 4 > self.shape.heap * 3);
        if !self.early_asked && self.next.is_none() && late && self.may_grow() {
            self.early_asked = true;
            Ask::Plain
        } else {
            Ask::No
        }
    }

    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes of `kind`; no placement for a copy to commit on its own.
    ///
    /// With `ahead` (`crate::ahead`'s thread running), no heap is made
    /// here: a copy that does not fit the heap placed in goes to the heap
    /// made ahead, or, with none, is committed and asks for one (the heap
    /// placed in stays, for smaller copies). A copy that does not fit while
    /// more than the shape's `tail` of the heap placed in is unused goes to
    /// the heap made ahead when one is ready; with none it is committed, the
    /// heap stays, and one is asked for (once per heap, as the early ask), so
    /// a run of big copies is not committed until smaller ones fill the
    /// heap. Without, a heap is made by
    /// `make` when the last does not hold the copy, as before.
    fn place(&mut self, size: u64, kind: CopyKind, make: impl FnOnce() -> Option<H>, ahead: bool) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None, ask: Ask::No };
        let Shape { heap: heap_bytes, largest, tail } = self.shape;
        if size == 0 || size > largest {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit(n.next, bytes, heap_bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            if ahead {
                out.ask = self.early_ask();
            }
            return out;
        }
        if ahead {
            if self.next.is_none() && self.now.as_ref().is_some_and(|n| heap_bytes - n.next > tail) {
                if !self.early_asked && self.may_grow() {
                    self.early_asked = true;
                    out.ask = Ask::Plain;
                }
                return out;
            }
            let Some((heap, book)) = self.next.take() else {
                // A miss is noted (and asks) only where a heap may be made: one noted past the
                // bound would later exempt a heap of the other kind from its gate.
                if self.may_grow() {
                    if kind == CopyKind::Owned {
                        self.missed_owned = true;
                    } else {
                        self.missed_other = true;
                    }
                    out.ask = if kind == CopyKind::Owned { Ask::Now } else { Ask::Plain };
                } else {
                    (self.missed_owned, self.missed_other) = (false, false);
                }
                return out;
            };
            // The heap made ahead takes over; the last is let go (after the lock).
            out.gone = self.now.take().map(|n| n.heap);
            let Some((at, end)) = fit(0, bytes, heap_bytes) else { return out };
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: book.clone(),
                bytes,
            };
            self.now = Some(Now {
                heap: heap.clone(),
                next: end,
                book,
            });
            self.early_asked = false;
            out.placed = Some((heap, at, placed));
            out.ask = self.early_ask();
            return out;
        }
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_bytes) {
            return out;
        }
        let Some(heap) = make() else { return out };
        let Some((at, end)) = fit(0, bytes, heap_bytes) else { return out };
        // The last heap is let go here, once the next is made: the copies in
        // it hold it. Its book goes now (an atomic); the heap after the lock.
        out.gone = self.now.take().map(|n| n.heap);
        counts.kept.fetch_add(heap_bytes, Relaxed);
        let book = Arc::new(Book { counts, heap: heap_bytes });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        out.placed = Some((heap, at, placed));
        out
    }
}

/// By [`Pool`].
static SLABS: [Mutex<Slabs<Slab>>; POOLS] = [
    Mutex::new(Slabs::new(&COUNTS[Pool::Card as usize], SMALL)),
    Mutex::new(Slabs::new(&COUNTS[Pool::Shared as usize], SMALL)),
    Mutex::new(Slabs::new(&COUNTS[Pool::CardLarge as usize], LARGE)),
    Mutex::new(Slabs::new(&COUNTS[Pool::SharedLarge as usize], LARGE)),
    Mutex::new(Slabs::new(&COUNTS[Pool::MappedCard as usize], SMALL)),
    Mutex::new(Slabs::new(&COUNTS[Pool::MappedCardLarge as usize], LARGE)),
];

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes of `kind`, and the place to keep with the copy; `None` for a
/// copy to commit on its own.
///
/// Only an owned copy's heap is ever made on the thread that places it (with
/// no thread of `crate::ahead`, as before it): without that thread the
/// copies of the other kinds are committed.
pub(crate) fn place(size: u64, kind: CopyKind) -> Option<(Slab, u64, Placed)> {
    let ahead = crate::ahead::running();
    if !ahead && kind != CopyKind::Owned {
        return None;
    }
    let pool = Pool::of(kind, size);
    let p = pool.slabs().place(size, kind, || make(pool), ahead);
    // After the lock: asking takes no lock, and the heap let go goes to the
    // reaper, which releases it after the running submissions, off this
    // thread, where this was its last reference.
    match p.ask {
        Ask::Now => {
            crate::ahead::want_now(pool.job());
        }
        Ask::Plain => {
            crate::ahead::want(pool.job());
        }
        Ask::No => {}
    }
    if let Some(heap) = p.gone {
        crate::host::retire_release(pool.shape().heap as usize, heap);
    }
    p.placed
}

/// Lets go of each pool's heap placed in that holds no copy
/// ([`Slabs::take_drained`]), once a second from `host::sweep`; one whose
/// lock is taken waits for the next. A buffer the card may still use holds
/// the heap itself ([`hold`]), so the reaper takes this reference at once.
pub(crate) fn trim_idle() {
    for slabs in &SLABS {
        let drained = slabs.try_lock().ok().and_then(|mut s| Some((s.shape.heap, s.take_drained()?)));
        if let Some((bytes, heap)) = drained {
            crate::host::reap_now(bytes as usize, heap);
        }
    }
}

/// Why a heap is made ahead, and so whether one in the card's memory is
/// held against the card's budget: a heap after an owned copy's miss is not
/// (it was made on the placing thread with no budget before; a committed
/// copy would take the same bytes); the others are, whole, while being made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reason {
    OwnedMiss,
    OtherMiss,
    Prewarm,
    Early,
}

impl<H: Clone> Slabs<H> {
    /// The heap placed in, if every copy placed in it is gone and letting it
    /// go costs no later copy its place: the heap made ahead takes over, or
    /// it has no room left. (One with room and none ahead stays: a copy that
    /// found neither would be committed.)
    fn take_drained(&mut self) -> Option<H> {
        let n = self.now.as_ref()?;
        let spent = self.shape.heap - n.next < ALIGN;
        if Arc::strong_count(&n.book) > 1 || !(spent || self.next.is_some()) {
            return None;
        }
        self.now.take().map(|n| n.heap)
    }

    /// Why a heap is to be made ahead now, if one is: none while one is
    /// ahead; none past the bound of the heaps kept (the miss flags then
    /// cleared: no miss is left to exempt a heap later); none for an ask
    /// already answered (a heap installed and taken up since, the heap placed
    /// in not yet three quarters used).
    fn wanted(&mut self) -> Option<Reason> {
        if self.next.is_some() {
            return None;
        }
        if !self.may_grow() {
            (self.missed_owned, self.missed_other) = (false, false);
            return None;
        }
        match &self.now {
            _ if self.missed_owned => Some(Reason::OwnedMiss),
            _ if self.missed_other => Some(Reason::OtherMiss),
            None => Some(Reason::Prewarm),
            Some(n) if n.next * 4 > self.shape.heap * 3 => Some(Reason::Early),
            Some(_) => None,
        }
    }
}

/// `crate::ahead`'s job `CopiesHeap`: the next heap in the card's memory.
pub(crate) fn make_ahead() -> crate::ahead::Step {
    make_ahead_in(Pool::Card)
}

/// `crate::ahead`'s job `SharedCopiesHeap`: the next heap for mirrored copies.
pub(crate) fn make_shared_ahead() -> crate::ahead::Step {
    make_ahead_in(Pool::Shared)
}

/// `crate::ahead`'s job `LargeCopiesHeap`: the next heap for the larger
/// copies in the card's memory.
pub(crate) fn make_large_ahead() -> crate::ahead::Step {
    make_ahead_in(Pool::CardLarge)
}

/// `crate::ahead`'s job `SharedLargeCopiesHeap`: the next heap for mirrored
/// copies over [`LARGEST`].
pub(crate) fn make_shared_large_ahead() -> crate::ahead::Step {
    make_ahead_in(Pool::SharedLarge)
}

/// `crate::ahead`'s job `MappedCopiesHeap`: the next heap for buffer
/// objects' copies, in card memory the CPU maps.
pub(crate) fn make_mapped_ahead() -> crate::ahead::Step {
    make_ahead_in(Pool::MappedCard)
}

/// `crate::ahead`'s job `MappedLargeCopiesHeap`: the next heap for buffer
/// objects' copies over [`LARGEST`], in card memory the CPU maps.
pub(crate) fn make_mapped_large_ahead() -> crate::ahead::Step {
    make_ahead_in(Pool::MappedCardLarge)
}

/// The next heap of `pool`, made ahead and installed as `next`, if one is
/// still wanted and may be made.
///
/// In the card's memory: after a buffer object's copy missed, early, and at
/// the start, a heap is held against the card's budget while it is made
/// (`crate::cardmem::reserve`); a refusal waits but at the start, where the
/// ask is let go. After an owned copy's miss, only the bound of the heaps
/// kept applies, as before.
///
/// In the PC's memory: the bound of the heaps kept.
fn make_ahead_in(pool: Pool) -> crate::ahead::Step {
    use crate::ahead::Step;
    use crate::cardmem::Reserve;
    let heap_bytes = pool.shape().heap;
    let Some(reason) = pool.slabs().wanted() else { return Step::Done };
    let reservation = if pool.in_pc_memory() {
        None
    } else if reason == Reason::OwnedMiss {
        None
    } else {
        // A refusal waits (the ask kept) after a miss and early on (`wanted` says early only
        // while the heap placed in is past three quarters, so the retries end with an install, a
        // miss or the bound); at the start it is let go. Without figures nothing is waited for:
        // the copies are committed as before, and the next miss asks again.
        let wait = if reason == Reason::Prewarm { Step::Done } else { Step::Later };
        match crate::cardmem::reserve(heap_bytes) {
            Reserve::Granted(r) => Some(r),
            Reserve::NoFigures => {
                return Step::Done;
            }
            Reserve::Refused => {
                return wait;
            }
        }
    };
    // (`reservation` is given back if this returns or unwinds before the commit.)
    let Some(heap) = make(pool) else { return Step::Failed };
    let surplus = {
        let mut s = pool.slabs();
        if s.next.is_some() {
            Some(heap)
        } else {
            pool.counts().kept.fetch_add(heap_bytes, Relaxed);
            s.next = Some((heap, Arc::new(Book { counts: pool.counts(), heap: heap_bytes })));
            (s.missed_owned, s.missed_other) = (false, false);
            None
        }
    };
    match surplus {
        None => {
            if let Some(r) = reservation {
                r.commit();
            }
        }
        Some(heap) => {
            drop(reservation);
            drop(heap);
        }
    }
    Step::Done
}

/// A heap of `pool`, made zeroed (no flag asks the host to leave it as it
/// was), in the memory and at the residency priority of the committed
/// buffers its copies were (`Host::uav_buffer`, `Host::shared_buffer`).
/// Of a pool in card memory the CPU maps, with the buffer over it mapped
/// ([`Slab::span`]).
fn make(pool: Pool) -> Option<Slab> {
    let host = crate::host::host()?;
    let (properties, priority) = match pool {
        Pool::Card | Pool::CardLarge => (
            D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            crate::residency::Priority::Elevated,
        ),
        Pool::MappedCard | Pool::MappedCardLarge => (
            D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
            crate::residency::Priority::Elevated,
        ),
        Pool::Shared | Pool::SharedLarge => (
            D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            crate::residency::Priority::Low,
        ),
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: pool.shape().heap,
        Properties: properties,
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let heap = made.ok().and(heap)?;
    crate::residency::set_heap(&host.device, &heap, priority);
    if !matches!(pool, Pool::MappedCard | Pool::MappedCardLarge) {
        return Some(Slab { heap, span: None });
    }
    let span = host.uav_buffer_from(&heap, 0, pool.shape().heap)?;
    let mut data = std::ptr::null_mut();
    // SAFETY: a buffer over a heap the CPU maps, mapped for its life; nothing read.
    let mapped = unsafe { span.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data)) };
    if mapped.is_err() || data.is_null() {
        return None;
    }
    Some(Slab { heap, span: Some((span, data as usize)) })
}

/// The private data under which a placed copy holds its heap ([`hold`]).
// {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to: the caller lets the resource go and
/// makes the copy on its own.
pub(crate) fn hold(resource: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    unsafe { resource.SetPrivateDataInterface(&KEY, heap) }.is_ok()
}

