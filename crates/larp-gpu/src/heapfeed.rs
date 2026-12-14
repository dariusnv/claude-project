//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! Where the card buffer lies in card memory the CPU maps
//! (`Shadow::fed_mapped`: a GPU upload heap, which the owner's card has
//! with Resizable BAR), none of that queue is used: [`written`] copies the
//! range from title memory straight into the card buffer, on the caller's
//! thread, behind a store fence, with no lock taken ([`MAPPED`]). The card
//! sees the bytes from the announcement on, as the console's does from the
//! title's write-back on; no upload memory is cut, no copy is recorded, no
//! submission waits for the copy queue on the heap's account, and the
//! submitting thread, which copied some 25 MB a frame for it, copies none.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, UploadBuffer, Want};

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: set at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused();
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused();
        return false;
    }
    true
}

/// The heap is not fed from now on: each title buffer in it has a host
/// copy of its own, as other title memory.
pub(crate) fn refused() {
    NOT_FED.store(true, Ordering::Release);
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: UploadBuffer,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut.
    pieces: u32,
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    /// Deferred title-memory byte ranges `[from, to)` announced via [`written`]
    /// since the last submission; sorted, coalesced (bridging small non-`cards_own`
    /// gaps), and copied into contiguous staging pieces at submission time.
    dirty: Vec<(usize, usize)>,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    dirty: Vec::new(),
    staging: Staging::new(),
    cards_own: Vec::new(),
});

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    // The arenas let go are released after the lock is.
    let _released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// The card buffer's first byte as the CPU maps it (the place of the heap's
/// first byte), where the fed heap lies in card memory the CPU maps
/// (`Shadow::fed_mapped`); 0 where it does not. Set once, in [`fill`],
/// before [`RANGE`]: an announcement that finds the range finds this.
static MAPPED: AtomicUsize = AtomicUsize::new(0);

/// The card's own ranges ([`cards_own`]) as an announcement reads them with
/// no lock: [`OWN_LEN`] of them in [`OWN`], from and to. [`OWN_SEQ`] is odd
/// while [`cards_own`] writes them (under the feed's lock, so one writer)
/// and moves by two at each change: a reader keeps what it read if the
/// count was even and is the same after ([`own_now`]).
const OWN_MOST: usize = 8;
static OWN_SEQ: AtomicU64 = AtomicU64::new(0);
static OWN_LEN: AtomicUsize = AtomicUsize::new(0);
static OWN: [AtomicUsize; OWN_MOST * 2] = [const { AtomicUsize::new(0) }; OWN_MOST * 2];

/// The card's own ranges as they are now, into `own`: how many. `None` if
/// they are more than `own` holds, or [`cards_own`] is long at writing them
/// (its thread taken off its processor): the caller asks under the feed's
/// lock.
fn own_now(own: &mut [(usize, usize); OWN_MOST]) -> Option<usize> {
    for _ in 0..64 {
        let seq = OWN_SEQ.load(Ordering::SeqCst);
        if seq & 1 == 0 {
            let n = OWN_LEN.load(Ordering::SeqCst);
            if n > OWN_MOST {
                return None;
            }
            for (i, range) in own[..n].iter_mut().enumerate() {
                *range = (OWN[2 * i].load(Ordering::SeqCst), OWN[2 * i + 1].load(Ordering::SeqCst));
            }
            if OWN_SEQ.load(Ordering::SeqCst) == seq {
                return Some(n);
            }
        }
        std::hint::spin_loop();
    }
    None
}

/// Title bytes `pieces` (ranges of the heap, which begins at `start`)
/// straight into the card buffer mapped at `mapped` ([`MAPPED`]), and the
/// CPU's write-combined stores drained before the caller goes on: a
/// submission made after the announcement finds the bytes in the card's
/// memory (write-combined stores are not ordered by a lock or a call).
fn write_through(mapped: usize, start: usize, pieces: OutsidePieces) {
    let mut any = false;
    for (a, b) in pieces {
        take(a, (mapped + (a - start)) as *mut u8, b - a);
        any = true;
    }
    if any {
        // SAFETY: a plain store fence.
        unsafe { core::arch::x86_64::_mm_sfence() };
    }
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread under the feed's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

/// The most bytes between two copies that are filled to make them one
/// ([`gap_fillable`]).
const GAP_MOST: usize = 4096;

/// Whether `[from, to)` meets none of `own` (sorted and apart).
#[inline]
fn disjoint(from: usize, to: usize, own: &[(usize, usize)]) -> bool {
    let i = own.partition_point(|&(_, b)| b <= from);
    own.get(i).is_none_or(|&(a, _)| a >= to)
}

/// The pad a copy of `len` bytes ending at title address `to` may add: the
/// cut's bytes past `len` ([`Staging::piece`]), taken from title memory too,
/// when they lie within the fed heap `[.., end)` and outside the ranges the
/// card alone writes `own`. Queued with the copy, they make its upload piece
/// and its destination both end on the piece's bound, so a copy that begins
/// there coalesces with it.
fn pad_fillable(len: u64, to: usize, end: usize, own: &[(usize, usize)]) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let pad = (Staging::piece(len) - len) as usize;
    if pad == 0 {
        return None;
    }
    let pad_end = to.checked_add(pad)?;
    (pad_end <= end && disjoint(to, pad_end, own)).then_some(pad)
}

/// The gap `[last, at)` before a copy of `piece_len` bytes at title address
/// `at` of the fed heap `[start, end)`: filled when it is at most
/// [`GAP_MOST`] bytes, inside the heap, outside the ranges the card alone
/// writes `own`, and only where filling it makes one copy of both neighbours:
/// the copy before it from a staging arena `last_arena`, and the copy after it
/// not a buffer of its own ([`Staging::from_arena`]). Its length must also be
/// the whole of its cut ([`Staging::piece`]): a shorter cut's pad would lie
/// over the next copy's destination, and the cut would be wasted.
fn gap_fillable(
    last_arena: Option<usize>,
    last: usize,
    at: usize,
    piece_len: u64,
    start: usize,
    end: usize,
    own: &[(usize, usize)],
) -> Option<usize> {
    if at <= last || last_arena.is_none() || !Staging::from_arena(piece_len) {
        return None;
    }
    let gap = at - last;
    (Staging::piece(gap as u64) == gap as u64
        && gap <= GAP_MOST
        && last >= start
        && at <= end
        && disjoint(last, at, own))
    .then_some(gap)
}

/// Whether a gap piece of `gap_len` bytes, cut at `gap_offset` of
/// `gap_arena`, is one copy with the piece cut next at `offset` of `arena`:
/// from the same arena buffer, the gap's cut ending where the next begins.
/// The gap's length must be the whole of its cut (on the piece's bound): its
/// pad would lie over the next piece's destination.
fn gap_joins(gap_arena: Option<usize>, gap_offset: u64, gap_len: u64, arena: Option<usize>, offset: u64) -> bool {
    gap_arena.is_some() && gap_arena == arena && gap_offset.checked_add(gap_len) == Some(offset)
}

/// Whether a gap piece of `gap_len` bytes, cut at `gap_offset` of
/// `gap_arena`, continues the copy queued last (`last_arena`, `last_offset`,
/// `last_len`): from the same arena buffer, the gap's cut beginning where that
/// copy's ends. A gap that does not is no copy with it (a rollover, or a pad
/// of the last cut left unqueued): filling it would only add a copy.
fn gap_continues(
    last_arena: Option<usize>,
    last_offset: u64,
    last_len: u64,
    gap_arena: Option<usize>,
    gap_offset: u64,
) -> bool {
    gap_arena.is_some()
        && gap_arena == last_arena
        && last_offset.checked_add(last_len) == Some(gap_offset)
}

impl Feed {
    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    fn push_queued(&mut self, buffer: UploadBuffer, offset: u64, arena: Option<usize>, at: u64, len: u64) {
        if let Some(prev) = self.queued.last_mut()
            && prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            return;
        }
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { buffer, offset, arena, at, len, pieces: 1 });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Title bytes `[from, to)` of the heap `[start, end)` into upload memory,
    /// and their copy queued, in this one section of the feed's lock. The
    /// cut's pad, and the gap before it, are filled where that only coalesces
    /// copies ([`pad_fillable`], [`gap_fillable`], [`gap_joins`]).
    /// `made`: upload memory made for this range's [`Want`] with the lock let
    /// go, taken first; what of it is not used stays there for the caller to
    /// drop with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, end: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let len = (to - from) as u64;
        // The gap before this copy is cut first, so that its upload and its
        // destination both continue the copy queued before it: kept only if
        // the announced piece's cut then joins it ([`gap_joins`]) and it
        // continues that copy ([`gap_continues`]).
        let mut gap: Option<(usize, Piece)> = None;
        if let Some(last) = self.queued.last() {
            let last_end = start + last.at as usize + last.len as usize;
            if let Some(gap_len) = gap_fillable(last.arena, last_end, from, len, start, end, &self.cards_own) {
                gap = Some((last_end, self.staging.cut_from(gap_len as u64, made)?));
            }
        }
        let piece = match self.staging.cut_from(len, made) {
            Ok(piece) => piece,
            Err(want) => {
                // The gap's cut was not queued: given back (it is cut again
                // when the announced range is retried).
                if let Some((_, gap)) = gap {
                    self.staging.taken(gap.arena, 0);
                }
                return Err(want);
            }
        };
        let Piece { buffer, offset, data, arena } = piece;
        if let Some((last_end, gap)) = gap {
            let continues = self
                .queued
                .last()
                .is_some_and(|last| gap_continues(last.arena, last.offset, last.len, gap.arena, gap.offset));
            if continues && gap_joins(gap.arena, gap.offset, (from - last_end) as u64, arena, offset) {
                self.queue_piece(start, last_end, from, None, gap.buffer, gap.offset, gap.data, gap.arena);
            } else {
                // Not one copy with both neighbours: the cut is given back,
                // nothing of it queued.
                self.staging.taken(gap.arena, 0);
            }
        }
        // The cut's pad, filled with the title's bytes there when it may be
        // (it makes the copy after it coalesce).
        let pad = if arena.is_some() { pad_fillable(len, to, end, &self.cards_own) } else { None };
        self.queue_piece(start, from, to, pad, buffer, offset, data, arena);
        Ok(())
    }

    /// Title bytes `[from, to)` taken into `data` (a cut at `offset` of
    /// `arena`, whose copy goes to heap offset `from - start`), and their copy
    /// queued; `pad` bytes after `to` too, from the cut's pad, when given.
    fn queue_piece(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        pad: Option<usize>,
        buffer: UploadBuffer,
        offset: u64,
        data: *mut u8,
        arena: Option<usize>,
    ) {
        let len = to - from;
        let queued = (len + pad.unwrap_or(0)) as u64;
        take(from, data, len);
        if let Some(pad) = pad {
            // SAFETY: the cut holds `Staging::piece(len)` bytes, and `pad` is
            // what lies of it past `len`.
            take(to, unsafe { data.add(len) }, pad);
        }
        self.push_queued(buffer, offset, arena, (from - start) as u64, queued);
    }

    /// The queued copies, cut to what the card does not write now
    /// (`cards_own` at this moment: a flip since they were queued may have
    /// made ranges of theirs the card's), in order, draining them. Each
    /// copy's staging cuts are taken by submission `number`: the first part
    /// of a cut copy carries them ([`take_queued_pieces`]), a copy dropped
    /// whole takes its own here.
    fn trim_queued(&mut self, number: u64) -> Vec<Queued> {
        let queued = std::mem::take(&mut self.queued);
        let start = self.heap.as_ref().map_or(0, |heap| heap.start);
        let mut kept = Vec::with_capacity(queued.len());
        for q in queued {
            let from = start + q.at as usize;
            let to = from + q.len as usize;
            // The common case: nothing the card writes lies over it.
            if disjoint(from, to, &self.cards_own) {
                kept.push(q);
                continue;
            }
            let mut pieces = q.pieces;
            for (a, b) in copy_parts(q.at, q.len, start, &self.cards_own) {
                kept.push(Queued {
                    buffer: q.buffer.clone(),
                    offset: q.offset + (a as u64 - q.at),
                    arena: q.arena,
                    at: a as u64,
                    len: (b - a) as u64,
                    pieces: std::mem::take(&mut pieces),
                });
            }
            // Wholly in the card's own ranges: nothing of its is sent, its
            // cuts taken all the same.
            for _ in 0..pieces {
                self.staging.taken(q.arena, number);
            }
        }
        kept
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        // In card memory the CPU maps: the whole range straight into it,
        // and every announcement after it ([`written`]).
        let mapped = shadow.fed_mapped();
        if let Some(mapped) = mapped {
            take(start, mapped, end - start);
            // SAFETY: a plain store fence.
            unsafe { core::arch::x86_64::_mm_sfence() };
            MAPPED.store(mapped as usize, Ordering::Release);
        }
        if mapped.is_none()
            && let Err(want) = feed.queue(start, end, start, end, &mut made)
        {
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// The parts of a queued copy at heap offset `at` of `len` bytes outside the
/// card's own ranges `own` (title addresses, `start` the heap's), as heap
/// offsets in order ([`outside`]): what of it is still sent.
fn copy_parts(at: u64, len: u64, start: usize, own: &[(usize, usize)]) -> OutsidePieces {
    let from = start + at as usize;
    let mut parts = OutsidePieces::new();
    for (a, b) in outside(from, from + len as usize, own) {
        parts.push((a - start, b - start));
    }
    parts
}

/// Maximum destination gap (bytes) bridged when coalescing deferred fed-heap
/// writes at submission time.
const COALESCE_GAP: usize = 4096;

/// Cap a single coalesced staging block at 2 MiB (`<= staging::ARENA_PIECE_MOST`)
/// so cuts always fit inside reused 16 MiB staging arenas with minimal tail slack
/// and zero per-frame standalone `CreateCommittedResource` upload buffers.
const MAX_COALESCE_BLOCK: usize = 2 << 20;
const _: () = assert!(MAX_COALESCE_BLOCK as u64 <= crate::staging::ARENA_PIECE_MOST);

/// Sorts, subtracts `cards_own`, and coalesces deferred `[from, to)`
/// title-memory ranges into disjoint ascending blocks (each `<= max_block`),
/// bridging gaps up to `max_gap` bytes only when the gap does not intersect
/// any GPU-owned range in `cards_own` (sorted and disjoint).
fn coalesce_dirty_into(
    dirty: &mut Vec<(usize, usize)>,
    cards_own: &[(usize, usize)],
    max_gap: usize,
    max_block: usize,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    dirty.retain(|&(a, b)| a < b);
    if dirty.is_empty() {
        return;
    }
    dirty.sort_unstable();
    // 1. Merge overlapping and touching raw dirty spans in-place so subtracting
    //    `cards_own` visits each byte once and emits strictly ascending pieces.
    let mut merged = 0usize;
    for i in 1..dirty.len() {
        let (a, b) = dirty[i];
        if a <= dirty[merged].1 {
            dirty[merged].1 = dirty[merged].1.max(b);
        } else {
            merged += 1;
            dirty[merged] = (a, b);
        }
    }
    let merged_spans = &dirty[..=merged];

    // 2. Re-filter every span against the latest `cards_own` (closing any
    //    ownership change between `written` and submission flush), then bridge
    //    safe gaps <= `max_gap` while capping each block at `max_block`.
    let max_block = max_block.max(1);
    let mut push_chunked = |mut a: usize, b: usize| {
        while a < b {
            let next = a.saturating_add(max_block).min(b);
            out.push((a, next));
            a = next;
        }
    };
    let mut cur: Option<(usize, usize)> = None;
    for &(sa, sb) in merged_spans {
        for (a, b) in outside(sa, sb, cards_own) {
            match cur {
                None => cur = Some((a, b)),
                Some((cur_a, cur_b)) => {
                    let gap = a.saturating_sub(cur_b);
                    let crosses_card = cards_own.iter().any(|&(ca, cb)| ca < a && cb > cur_b);
                    if gap <= max_gap && !crosses_card && b - cur_a <= max_block {
                        cur = Some((cur_a, b));
                    } else {
                        push_chunked(cur_a, cur_b);
                        cur = Some((a, b));
                    }
                }
            }
        }
    }
    if let Some((cur_a, cur_b)) = cur {
        push_chunked(cur_a, cur_b);
    }
}

/// These bytes of title memory, `[address, address + len)`, are final now.
/// Cut to the heap's range: their copy into the card buffer is queued, with
/// the bytes as they are now, ahead of the next host submission; what lies
/// in the card's own ranges ([`cards_own`]) is refused. Before the card
/// buffer is made they are dropped: its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock. Load `RANGE[1]`
    // first (Acquire) so seeing `stop != 0` synchronizes with `fill`'s
    // Release stores of `MAPPED`, `RANGE[0]`, and `RANGE[1]` in that order.
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    if stop != 0 {
        let start = RANGE[0].load(Ordering::Acquire) as usize;
        if address >= stop || end <= start {
            return;
        }
        // In card memory the CPU maps: the bytes go there now, from this thread,
        // with no lock (the heap's range and the card's own ranges are read as
        // they stand; an announcement at the moment of a flip is as one just
        // before it: the card writes a range it was given only in lists
        // recorded after the flip).
        let mapped = MAPPED.load(Ordering::Acquire);
        if mapped != 0 {
            let (from, to) = (address.max(start), end.min(stop));
            let mut own = [(0, 0); OWN_MOST];
            let pieces = match own_now(&mut own) {
                // Clear of the card's own ranges, as nearly every
                // announcement is: its bytes go as one piece, with no list
                // of pieces made. (The list came back from `outside` as one
                // 64-byte load of what 8-byte stores had just written, which
                // waits for every store before it to reach memory, the
                // title's own of the range among them: 0.7 ms a frame
                // summed over the job threads at that one load.)
                Some(n) if own[..n].iter().all(|&(a, b)| to <= a || from >= b) => {
                    take(from, (mapped + (from - start)) as *mut u8, to - from);
                    // SAFETY: a plain store fence ([`write_through`]).
                    unsafe { core::arch::x86_64::_mm_sfence() };
                    return;
                }
                Some(n) => outside(from, to, &own[..n]),
                None => outside(from, to, &feed().cards_own),
            };
            write_through(mapped, start, pieces);
            return;
        }
    }
    // Fast deferred path: record non-`cards_own` dirty ranges under `FEED`
    // without allocating staging or copying per announcement. Ranges are
    // sorted, re-filtered against the latest `cards_own`, coalesced into
    // contiguous blocks, and copied outside `FEED` at submission time
    // (`take_for_send`), collapsing thousands of CopyBufferRegion calls a
    // frame into a few contiguous transfers.
    let mut feed = feed();
    let Some(heap) = &feed.heap else {
        return;
    };
    let (from, to) = (address.max(heap.start), end.min(heap.end));
    if from < to {
        let pieces = outside(from, to, &feed.cards_own);
        // (The card buffer was made, mapped, while this waited for the lock.)
        let mapped = MAPPED.load(Ordering::Acquire);
        if mapped != 0 {
            let start = heap.start;
            drop(feed);
            write_through(mapped, start, pieces);
            return;
        }
        let mut kept = 0usize;
        for (a, b) in pieces {
            feed.dirty.push((a, b));
            kept += b - a;
        }
        // (Stored only when it changes: every thread that announces reads
        // the line of memory it lies in.)
        if kept > 0 && !QUEUED.load(Ordering::Relaxed) {
            QUEUED.store(true, Ordering::Release);
        }
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let end = RANGE[1].load(Ordering::Acquire) as usize;
    if end != 0 {
        let start = RANGE[0].load(Ordering::Acquire) as usize;
        if at < end && at.saturating_add(len) > start {
            written(at, len);
        }
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let mut feed = feed();
    // For the announcements that read them with no lock ([`own_now`]).
    OWN_SEQ.fetch_add(1, Ordering::SeqCst);
    OWN_LEN.store(joined.len(), Ordering::SeqCst);
    for (i, &(a, b)) in joined.iter().take(OWN_MOST).enumerate() {
        OWN[2 * i].store(a, Ordering::SeqCst);
        OWN[2 * i + 1].store(b, Ordering::SeqCst);
    }
    OWN_SEQ.fetch_add(1, Ordering::SeqCst);
    feed.cards_own = joined;
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Drains queued and deferred fed-heap copies for submission `number` so
/// `Host::submit` can batch them with disjoint `small_send` copies in one
/// `copy_send` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    thread_local! {
        static DIRTY_SCRATCH: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        static BLOCKS_SCRATCH: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut dirty = DIRTY_SCRATCH.with(|s| {
        let mut v = std::mem::take(&mut *s.borrow_mut());
        v.clear();
        v
    });
    let mut own_inline = [(0usize, 0usize); 8];
    let mut own_inline_len = 0usize;
    let mut own_spilled: Vec<(usize, usize)> = Vec::new();
    let (mut queued, heap_start, buffer) = {
        let mut feed = feed();
        QUEUED.store(false, Ordering::Release);
        if feed.queued.is_empty() && feed.dirty.is_empty() {
            drop(feed);
            DIRTY_SCRATCH.with(|s| *s.borrow_mut() = dirty);
            return None;
        }
        // Against the card's own ranges as they are now: a flip since these
        // copies were queued may have given the card ranges they cross.
        let queued = feed.trim_queued(number);
        std::mem::swap(&mut feed.dirty, &mut dirty);
        take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| feed.staging.taken(arena, number));
        let Some(heap) = feed.heap.as_ref() else {
            drop(feed);
            DIRTY_SCRATCH.with(|s| *s.borrow_mut() = dirty);
            return None;
        };
        if !dirty.is_empty() {
            if feed.cards_own.len() <= own_inline.len() {
                own_inline_len = feed.cards_own.len();
                own_inline[..own_inline_len].copy_from_slice(&feed.cards_own);
            } else {
                own_spilled = feed.cards_own.clone();
            }
        }
        (queued, heap.start, heap.shadow.buffer.clone())
    };
    if !dirty.is_empty() {
        let cards_own: &[(usize, usize)] = if own_spilled.is_empty() { &own_inline[..own_inline_len] } else { &own_spilled };
        let mut blocks = BLOCKS_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        coalesce_dirty_into(&mut dirty, cards_own, COALESCE_GAP, MAX_COALESCE_BLOCK, &mut blocks);
        // Cut staging pieces under `FEED` (releasing lock if an arena must be
        // allocated), mark each piece taken by `number`, then copy title bytes
        // into the exclusively-owned staging slices OUTSIDE `FEED`.
        let mut cuts: Vec<(usize, usize, Piece)> = Vec::with_capacity(blocks.len());
        let mut made: Option<Made> = None;
        let mut idx = 0usize;
        while idx < blocks.len() {
            let mut wanted: Option<Want> = None;
            {
                let mut feed = feed();
                while idx < blocks.len() {
                    let (a, b) = blocks[idx];
                    let len = (b - a) as u64;
                    match feed.staging.cut_from(len, &mut made) {
                        Ok(piece) => {
                            feed.staging.taken(piece.arena, number);
                            cuts.push((a, b, piece));
                            idx += 1;
                        }
                        Err(want) => {
                            wanted = Some(want);
                            break;
                        }
                    }
                }
            }
            drop(made.take());
            if let Some(want) = wanted {
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload_memory();
                        break;
                    }
                }
            }
        }
        drop(made);
        if blocks.capacity() > 4096 {
            blocks.clear();
            blocks.shrink_to(1024);
        }
        BLOCKS_SCRATCH.with(|s| *s.borrow_mut() = blocks);
        queued.reserve(cuts.len());
        for (a, b, piece) in cuts {
            let len = b - a;
            take(a, piece.data, len);
            queued.push(Queued {
                buffer: piece.buffer,
                offset: piece.offset,
                arena: piece.arena,
                at: (a - heap_start) as u64,
                len: len as u64,
                pieces: 1,
            });
        }
    }
    if dirty.capacity() > 16_384 {
        dirty.clear();
        dirty.shrink_to(4_096);
    }
    DIRTY_SCRATCH.with(|s| *s.borrow_mut() = dirty);
    if queued.is_empty() {
        return None;
    }
    Some((queued, buffer))
}

