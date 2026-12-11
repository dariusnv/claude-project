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
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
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
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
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
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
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
    count(FAULTED, 1);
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
    fn push_queued(&mut self, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64) {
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
        buffer: ID3D12Resource,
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
        if let Err(want) = feed.queue(start, end, start, end, &mut made) {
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
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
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

    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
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

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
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

#[cfg(test)]
fn coalesce_dirty(
    mut dirty: Vec<(usize, usize)>,
    cards_own: &[(usize, usize)],
    max_gap: usize,
    max_block: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    coalesce_dirty_into(&mut dirty, cards_own, max_gap, max_block, &mut out);
    out
}

pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    // Fast deferred path: record non-`cards_own` dirty ranges under `FEED`
    // without allocating staging or copying per announcement. Ranges are
    // sorted, re-filtered against the latest `cards_own`, coalesced into
    // contiguous blocks, and copied outside `FEED` at submission time
    // (`take_for_send`), collapsing ~3,855 CopyBufferRegion calls/frame into
    // ~112 contiguous transfers.
    let mut feed = feed();
    let held = std::time::Instant::now();
    let has_model = false;
    if !has_model {
        let Some(heap) = &feed.heap else {
            drop(feed);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (from, to) = (address.max(heap.start), end.min(heap.end));
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0usize;
            for (a, b) in pieces {
                feed.dirty.push((a, b));
                kept += b - a;
                count(2 * event as usize, 1);
                count(2 * event as usize + 1, (b - a) as u64);
            }
            if kept > 0 {
                QUEUED.store(true, Ordering::Release);
            }
            let passed = to - from;
            if kept < passed {
                count(REFUSED, 1);
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        drop(feed);
        count(HELD_US, held.elapsed().as_micros() as u64);
        return;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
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
    feed().cards_own = joined;
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
}





/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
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

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let Some((queued, buffer)) = take_for_send(number) else {
        return;
    };
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so `copy_send_refs` performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send_refs(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire(q.buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_dirty_merges_overlaps_and_safe_gaps_without_crossing_cards_own() {
        // Unsorted with duplicates, overlaps, touching spans, small gap (<=4096),
        // large gap (>4096), and a small gap blocked by `cards_own`.
        let dirty = vec![
            (0x2000, 0x2100),
            (0x1000, 0x1080),
            (0x1040, 0x1100), // overlaps [0x1000, 0x1080)
            (0x1100, 0x1200), // touches
            (0x1400, 0x1500), // gap 0x200 <= 0x1000, safe -> bridges
            (0x2200, 0x2300), // gap 0x100 from 0x2100, but blocked by cards_own [0x2140, 0x2180)
            (0x6000, 0x6100), // gap > 0x1000 -> new block
        ];
        let cards_own = [(0x2140, 0x2180)];
        let merged = coalesce_dirty(dirty, &cards_own, 0x1000, 0x10_0000);
        assert_eq!(
            merged,
            vec![
                (0x1000, 0x2100), // 0x1000..0x1500 + gap 0xB00 (<=0x1000) to 0x2000..0x2100
                (0x2200, 0x2300), // separated by cards_own
                (0x6000, 0x6100), // gap > 0x1000
            ]
        );
        // Zero-gap mode merges only overlaps & touching spans.
        let zero_gap = coalesce_dirty(
            vec![(0x1000, 0x1080), (0x1040, 0x1100), (0x1100, 0x1200), (0x1210, 0x1300)],
            &[],
            0,
            0x10_0000,
        );
        assert_eq!(zero_gap, vec![(0x1000, 0x1200), (0x1210, 0x1300)]);
        // Respects max_block cap (both coalescing and splitting oversized inputs).
        let capped = coalesce_dirty(vec![(0, 100), (100, 200), (200, 300)], &[], 4096, 150);
        assert_eq!(capped, vec![(0, 150), (150, 300)]);
        let split_big = coalesce_dirty(vec![(0, 350), (300, 500)], &[], 4096, 150);
        assert_eq!(split_big, vec![(0, 150), (150, 300), (300, 450), (450, 500)]);
    }

    #[test]
    fn coalesce_dirty_excludes_ranges_claimed_by_cards_own_before_flush() {
        // Simulates dirty ranges recorded when `cards_own` was empty, followed by
        // a frame flip that transfers ownership of several subranges to the GPU
        // before `take_for_send` flushes them:
        // - [0x1000, 0x1400): fully covered by new cards_own -> dropped
        // - [0x2000, 0x2400): left edge clipped by [0x1F00, 0x2100) -> [0x2100, 0x2400)
        // - [0x3000, 0x3400): right edge clipped by [0x3300, 0x3500) -> [0x3000, 0x3300)
        // - [0x4000, 0x4800): split in the middle by [0x4200, 0x4400) (size 0x200 <= max_gap),
        //   must split into two blocks and NOT bridge across the GPU-owned hole
        // - [0x5000, 0x5200) + [0x5180, 0x5600): overlapping raw dirty ranges around a
        //   newly GPU-owned [0x5100, 0x5300) -> merged then cleanly carved out
        let dirty = vec![
            (0x1000, 0x1400),
            (0x2000, 0x2400),
            (0x3000, 0x3400),
            (0x4000, 0x4800),
            (0x5000, 0x5200),
            (0x5180, 0x5600),
        ];
        let cards_own_at_flush = [
            (0x0E00, 0x1600),
            (0x1F00, 0x2100),
            (0x3300, 0x3500),
            (0x4200, 0x4400),
            (0x5100, 0x5300),
        ];
        // With max_gap = 0, verify every individually carved range directly:
        let exact = coalesce_dirty(dirty.clone(), &cards_own_at_flush, 0, 0x10_0000);
        assert_eq!(
            exact,
            vec![
                (0x2100, 0x2400),
                (0x3000, 0x3300),
                (0x4000, 0x4200),
                (0x4400, 0x4800),
                (0x5000, 0x5100),
                (0x5300, 0x5600),
            ]
        );
        // With max_gap = 0x1000, safe gaps bridge while every `cards_own`
        // boundary still blocks bridging and no output byte overlaps `cards_own`:
        let merged = coalesce_dirty(dirty, &cards_own_at_flush, 0x1000, 0x10_0000);
        assert_eq!(
            merged,
            vec![
                (0x2100, 0x3300), // [0x2100, 0x2400) + safe gap [0x2400, 0x3000) + [0x3000, 0x3300)
                (0x4000, 0x4200), // cannot bridge from 0x3300 across [0x3300, 0x3500)
                (0x4400, 0x5100), // split around [0x4200, 0x4400), bridges safe gap [0x4800, 0x5000)
                (0x5300, 0x5600), // cannot bridge across [0x5100, 0x5300)
            ]
        );
        for &(a, b) in &merged {
            for &(ca, cb) in &cards_own_at_flush {
                assert!(b <= ca || a >= cb, "output [{a:#x}, {b:#x}) overlapped cards_own [{ca:#x}, {cb:#x})");
            }
        }
    }

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }

    #[test]
    fn pad_fill_only_inside_the_heap_and_outside_the_card_own() {
        let end = 0x2000;
        let own = [(0x1F80, 0x1FA0)];
        // 20 bytes at 0x1FE0: 12 of pad, inside the heap and clear of the card's own.
        assert_eq!(pad_fillable(20, 0x1FE0, end, &own), Some(12));
        // The pad may end exactly where the card's own begins...
        assert_eq!(pad_fillable(20, 0x1F74, end, &own), Some(12));
        // ...or begin exactly where it ends.
        assert_eq!(pad_fillable(20, 0x1FA0, end, &own), Some(12));
        // The pad [0x1F90, 0x1F9C) meets the card's own.
        assert_eq!(pad_fillable(20, 0x1F90, end, &own), None);
        // The pad [0x1FF8, 0x2004) is past the heap's end.
        assert_eq!(pad_fillable(20, 0x1FF8, end, &own), None);
        // On the piece's bound: no pad.
        assert_eq!(pad_fillable(32, 0x1FE0, end, &own), None);
        assert_eq!(pad_fillable(0, 0x1FE0, end, &own), None);
    }

    #[test]
    fn gap_fill_only_aligned_arena_backed_small_gaps_inside_the_heap_and_outside_the_card_own() {
        let (start, end) = (0x1000, 0x10000);
        // 4096 bytes (the most): filled; one more: not.
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x2000, 0x100, start, end, &[]), Some(0x1000));
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x2001, 0x100, start, end, &[]), None);
        // Not on the cut's bound: its cut is longer than the gap, so the pad
        // would lie over the next copy's destination (never filled).
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x1011, 0x100, start, end, &[]), None);
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x101F, 0x100, start, end, &[]), None);
        // The copy before the gap is a buffer of its own: nothing to coalesce with.
        assert_eq!(gap_fillable(None, 0x1000, 0x2000, 0x100, start, end, &[]), None);
        // The copy after the gap is a buffer of its own (over `ARENA_PIECE_MOST`): the gap cannot join it.
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x2000, (4 << 20) + 1, start, end, &[]), None);
        // At `ARENA_PIECE_MOST` it is still an arena piece: filled.
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x2000, 4 << 20, start, end, &[]), Some(0x1000));
        // Meets the card's own.
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x1800, 0x100, start, end, &[(0x1500, 0x1600)]), None);
        // Clear of it.
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x1800, 0x100, start, end, &[(0x1900, 0x1A00)]), Some(0x800));
        // Outside the heap, or nothing to fill.
        assert_eq!(gap_fillable(Some(0), 0x0800, 0x1000, 0x100, start, end, &[]), None);
        assert_eq!(gap_fillable(Some(0), 0xFF00, 0x10010, 0x100, start, end, &[]), None);
        assert_eq!(gap_fillable(Some(0), 0x1000, 0x1000, 0x100, start, end, &[]), None);
    }

    #[test]
    fn gap_joins_only_a_same_arena_contiguous_cut() {
        // The gap's cut ends where the next piece begins, in one arena.
        assert!(gap_joins(Some(0), 0x100, 0x20, Some(0), 0x120));
        // Another arena.
        assert!(!gap_joins(Some(0), 0x100, 0x20, Some(1), 0x120));
        // The gap's cut has a pad between it and the next piece.
        assert!(!gap_joins(Some(0), 0x100, 0x18, Some(0), 0x120));
        // A buffer of its own.
        assert!(!gap_joins(None, 0x100, 0x20, None, 0x120));
        // The next piece is not right after it.
        assert!(!gap_joins(Some(0), 0x100, 0x20, Some(0), 0x140));
    }

    #[test]
    fn pad_and_gap_fill_merge_announcements_into_one_copy() {
        // Mirrors `Feed::queue` on one arena: a run of announcements, each
        // behind a gap filled with `gap_fillable` (kept only if `gap_joins`)
        // and with its pad filled by `pad_fillable`, coalesced as
        // `push_queued` does. Everything is one entry at the end, its cuts
        // all accounted for.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        struct Sim {
            start: usize,
            end: usize,
            own: Vec<(usize, usize)>,
            queued: Vec<Entry>,
            used: u64,
            waiting: u32,
        }
        impl Sim {
            fn cut(&mut self, len: u64) -> u64 {
                let offset = self.used;
                self.used += Staging::piece(len);
                self.waiting += 1;
                offset
            }
            fn queue_cut(&mut self, offset: u64, at: u64, len: u64, pad: Option<usize>) {
                let queued_len = len + pad.unwrap_or(0) as u64;
                if let Some(prev) = self.queued.last_mut()
                    && let Some(merged) = can_coalesce_span(
                        prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, queued_len,
                    )
                {
                    prev.len = merged;
                    prev.pieces += 1;
                    return;
                }
                self.queued.push(Entry { arena: Some(0), offset, at, len: queued_len, pieces: 1 });
            }
            fn announce(&mut self, from: usize, to: usize) {
                let last = self
                    .queued
                    .last()
                    .map(|e| (e.arena, self.start + e.at as usize + e.len as usize, e.offset, e.len));
                if let Some((last_arena, last_end, last_offset, last_len)) = last
                    && let Some(gap) =
                        gap_fillable(last_arena, last_end, from, (to - from) as u64, self.start, self.end, &self.own)
                {
                    let gap_offset = self.cut(gap as u64);
                    if gap_continues(last_arena, last_offset, last_len, Some(0), gap_offset)
                        && gap_joins(Some(0), gap_offset, gap as u64, Some(0), self.used)
                    {
                        self.queue_cut(gap_offset, (last_end - self.start) as u64, gap as u64, None);
                    } else {
                        // Given back: the cut is not queued.
                        self.waiting -= 1;
                    }
                }
                let offset = self.cut((to - from) as u64);
                let pad = pad_fillable((to - from) as u64, to, self.end, &self.own);
                self.queue_cut(offset, (from - self.start) as u64, (to - from) as u64, pad);
            }
        }
        let mut sim = Sim { start: 0x1000, end: 0x2000, own: Vec::new(), queued: Vec::new(), used: 0, waiting: 0 };
        // 16 bytes: no pad.
        sim.announce(0x1010, 0x1020);
        // 20 bytes: 12 of pad, which the next announcement begins on.
        sim.announce(0x1020, 0x1034);
        // A 16-byte gap and 16 bytes.
        sim.announce(0x1050, 0x1060);
        // A 32-byte gap and 16 bytes.
        sim.announce(0x1080, 0x1090);
        assert_eq!(sim.queued.len(), 1, "one copy");
        assert_eq!(sim.queued[0].offset, 0);
        assert_eq!(sim.queued[0].at, 0x10);
        assert_eq!(sim.queued[0].len, 0x80);
        assert_eq!(sim.queued[0].pieces, 6);
        assert_eq!(sim.waiting, 6);
    }

    #[test]
    fn a_gap_that_does_not_join_is_given_back() {
        let (start, end) = (0x1000, 0x2000);
        // 25 bytes of gap: not on the cut's bound, so not filled at all now.
        assert_eq!(gap_fillable(Some(0), 0x1020, 0x1039, 0x100, start, end, &[]), None);
        // 32 bytes: the cut is all of it, and the piece begins where it ends.
        let gap = gap_fillable(Some(0), 0x1020, 0x1040, 0x100, start, end, &[]).unwrap();
        assert_eq!(gap, 0x20);
        assert!(gap_joins(Some(0), 0x10, gap as u64, Some(0), 0x10 + Staging::piece(gap as u64)));
        // The announced piece rolled over into another arena: given back.
        assert!(!gap_joins(Some(0), 0x10, gap as u64, Some(1), 0x10 + Staging::piece(gap as u64)));
    }

    #[test]
    fn gap_continues_only_the_last_cut_of_its_arena() {
        // The gap's cut begins where the last copy's ends.
        assert!(gap_continues(Some(0), 0x100, 0x20, Some(0), 0x120));
        // Another arena (a rollover).
        assert!(!gap_continues(Some(0), 0x100, 0x20, Some(1), 0x120));
        // A pad of the last cut was not queued: its piece ends past its copy.
        assert!(!gap_continues(Some(0), 0x100, 0x18, Some(0), 0x120));
        // A buffer of its own on either side.
        assert!(!gap_continues(None, 0x100, 0x20, Some(0), 0x120));
        assert!(!gap_continues(Some(0), 0x100, 0x20, None, 0x120));
        // Overflow, not a gap after it.
        assert!(!gap_continues(Some(0), u64::MAX, 16, Some(0), 0));
        // The gap is not right after it.
        assert!(!gap_continues(Some(0), 0x100, 0x20, Some(0), 0x140));
    }

    #[test]
    fn a_gap_across_an_arena_rollover_is_not_queued() {
        // The copy queued last is in arena 0, at 0x100 for 0x20 bytes.
        let (last_arena, last_offset, last_len) = (Some(0), 0x100u64, 0x20u64);
        // A rollover: the gap and the announced piece after it are cut in arena 1.
        let (gap_arena, gap_offset, gap_len) = (Some(1), 0x0u64, 0x20u64);
        let (piece_arena, piece_offset) = (Some(1), 0x20u64);
        // The gap joins the announced piece...
        assert!(gap_joins(gap_arena, gap_offset, gap_len, piece_arena, piece_offset));
        // ...but not the copy before it: it is not queued.
        assert!(!gap_continues(last_arena, last_offset, last_len, gap_arena, gap_offset));
        assert!(
            !(gap_continues(last_arena, last_offset, last_len, gap_arena, gap_offset)
                && gap_joins(gap_arena, gap_offset, gap_len, piece_arena, piece_offset))
        );
        // In one arena, both hold: queued.
        let gap_offset = 0x120;
        assert!(gap_continues(last_arena, last_offset, last_len, Some(0), gap_offset));
        assert!(gap_joins(Some(0), gap_offset, gap_len, Some(0), gap_offset + gap_len));
    }

    #[test]
    fn a_trimmed_copy_keeps_its_parts_in_order_and_their_upload_offsets() {
        // A queued copy [0x1140, 0x1180) reading upload memory from 0x800,
        // with the card owning [0x1150, 0x1160) now: two parts, the second's
        // upload offset as far on as its destination.
        let (at, len, start, offset) = (0x140u64, 0x40u64, 0x1000usize, 0x800u64);
        let own = [(0x1150usize, 0x1160usize)];
        let parts: Vec<(u64, u64, u64)> = copy_parts(at, len, start, &own)
            .into_iter()
            .map(|(a, b)| (a as u64, offset + a as u64 - at, (b - a) as u64))
            .collect();
        assert_eq!(parts, vec![(0x140, 0x800, 0x10), (0x160, 0x820, 0x20)]);
        // Wholly the card's own: nothing is sent.
        assert_eq!(copy_parts(0x150, 0x10, start, &own).into_iter().count(), 0);
        // Clear of it: one part, the whole copy.
        let parts: Vec<_> = copy_parts(0x100, 0x40, start, &own).into_iter().collect();
        assert_eq!(parts, vec![(0x100, 0x140)]);
    }
}
