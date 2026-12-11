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
//! copy in it, after the card is done with that copy. A copy larger than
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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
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

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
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
    now: Option<Now<H>>,
    /// The heap made ahead (`crate::ahead`), counted in
    /// `kept` from its install by its book.
    next: Option<(H, Arc<Book>)>,
    /// The early ask (the heap placed in three quarters used) was made for
    /// this `now`.
    early_asked: bool,
    /// A copy of each kind did not fit and nothing was ahead, since the last
    /// heap made ahead was installed.
    missed_owned: bool,
    missed_uploaded: bool,
}

/// Whose copy is placed: of memory the GPU owns (`Shadow::owned_copy`), or
/// of a buffer object (`Shadow::uploaded_copy`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CopyKind {
    Owned,
    Uploaded,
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
    const EMPTY: Self = Slabs {
        counts: &COUNTS,
        now: None,
        next: None,
        early_asked: false,
        missed_owned: false,
        missed_uploaded: false,
    };

    /// Whether a heap may be made, by the copies alive and the heaps kept.
    fn may_grow(&self) -> bool {
        may_grow(self.counts.live.load(Relaxed), self.counts.kept.load(Relaxed), ALIGN)
    }

    /// The early ask: once per `now`, when it is three quarters used and
    /// nothing is ahead.
    fn early_ask(&mut self) -> Ask {
        let late = self.now.as_ref().is_some_and(|n| n.next * 4 > HEAP * 3);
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
    /// placed in stays, for smaller copies). Without, a heap is made by
    /// `make` when the last does not hold the copy, as before.
    fn place(&mut self, size: u64, kind: CopyKind, make: impl FnOnce() -> Option<H>, ahead: bool) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None, ask: Ask::No };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit(n.next, bytes)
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
            let Some((heap, book)) = self.next.take() else {
                // A miss is noted (and asks) only where a heap may be made: one noted past the
                // bound would later exempt a heap of the other kind from its gate.
                if self.may_grow() {
                    match kind {
                        CopyKind::Owned => self.missed_owned = true,
                        CopyKind::Uploaded => self.missed_uploaded = true,
                    }
                    out.ask = if kind == CopyKind::Owned { Ask::Now } else { Ask::Plain };
                } else {
                    (self.missed_owned, self.missed_uploaded) = (false, false);
                }
                return out;
            };
            // The heap made ahead takes over; the last is let go (after the lock).
            out.gone = self.now.take().map(|n| n.heap);
            let Some((at, end)) = fit(0, bytes) else { return out };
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
        // The last heap is let go here: the copies in it hold it. Its book
        // goes now (an atomic); the heap after the lock.
        out.gone = self.now.take().map(|n| n.heap);
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
            return out;
        }
        let Some(heap) = make() else { return out };
        let Some((at, end)) = fit(0, bytes) else { return out };
        counts.kept.fetch_add(HEAP, Relaxed);
        let book = Arc::new(Book { counts });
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

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::EMPTY);

fn slabs() -> std::sync::MutexGuard<'static, Slabs<ID3D12Heap>> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes of `kind`, and the place to keep with the copy; `None` for a
/// copy to commit on its own.
pub(crate) fn place(size: u64, kind: CopyKind) -> Option<(ID3D12Heap, u64, Placed)> {
    let ahead = crate::ahead::running();
    let p = slabs().place(size, kind, make, ahead);
    // After the lock: asking takes no lock, and the heap let go may be
    // released here.
    match p.ask {
        Ask::Now => {
            crate::ahead::want_now(crate::ahead::Job::CopiesHeap);
        }
        Ask::Plain => {
            crate::ahead::want(crate::ahead::Job::CopiesHeap);
        }
        Ask::No => {}
    }
    drop(p.gone);
    p.placed
}

/// Why a heap is made ahead, and so whether it is held against the card's
/// budget: a heap after an owned copy's miss is not (it was made on the
/// placing thread with no budget before; a committed copy would take the
/// same bytes); the others are, whole, while being made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reason {
    OwnedMiss,
    UploadedMiss,
    Prewarm,
    Early,
}

impl<H: Clone> Slabs<H> {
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
            (self.missed_owned, self.missed_uploaded) = (false, false);
            return None;
        }
        match &self.now {
            _ if self.missed_owned => Some(Reason::OwnedMiss),
            _ if self.missed_uploaded => Some(Reason::UploadedMiss),
            None => Some(Reason::Prewarm),
            Some(n) if n.next * 4 > HEAP * 3 => Some(Reason::Early),
            Some(_) => None,
        }
    }
}

/// `crate::ahead`'s job: the next heap for copies, made ahead and installed
/// as `next`, if one is still wanted and may be made.
///
/// After a buffer object's copy missed, early, and at the start, a heap is
/// held against the card's budget while it is made
/// (`crate::cardmem::reserve`); a refusal waits but at the start, where the
/// ask is let go. After an owned copy's miss, only the bound of the heaps
/// kept applies, as before.
pub(crate) fn make_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    use crate::cardmem::Reserve;
    let Some(reason) = slabs().wanted() else { return Step::Done };
    let reservation = if reason == Reason::OwnedMiss {
        None
    } else {
        // A refusal waits (the ask kept) after a miss and early on (`wanted` says early only
        // while the heap placed in is past three quarters, so the retries end with an install, a
        // miss or the bound); at the start it is let go. Without figures nothing is waited for:
        // the copies are committed as before, and the next miss asks again.
        let wait = if reason == Reason::Prewarm { Step::Done } else { Step::Later };
        match crate::cardmem::reserve(HEAP) {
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
    let Some(heap) = make() else { return Step::Failed };
    let surplus = {
        let mut s = slabs();
        if s.next.is_some() {
            Some(heap)
        } else {
            COUNTS.kept.fetch_add(HEAP, Relaxed);
            s.next = Some((heap, Arc::new(Book { counts: &COUNTS })));
            (s.missed_owned, s.missed_uploaded) = (false, false);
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

fn make() -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Elevated);
    Some(heap)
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

