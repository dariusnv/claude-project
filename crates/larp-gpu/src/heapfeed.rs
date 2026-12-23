//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). The card buffer
//! lies in card memory the CPU maps (`Shadow::fed_mapped`: a GPU upload
//! heap, which the owner's card has with Resizable BAR). After the fill the
//! title-side hooks call [`written`] with each range the title announces:
//! the range is copied from title memory straight into the card buffer, on
//! the caller's thread, behind a store fence, with no lock taken
//! ([`MAPPED`]). The card sees the bytes from the announcement on, as the
//! console's does from the title's write-back on. Nothing comes back from
//! the card and nothing is compared: the card's own writes live in the card
//! buffer alone, and the ranges the card alone writes (the title's frame
//! heaps 4 and 5, [`cards_own`]) are never written. Where no such heap can
//! be made the heap is not fed (`crate::shadow`).
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects the heap and the card's own ranges.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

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

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
}

/// What the feed holds, under one lock.
struct Feed {
    heap: Option<Heap>,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
}

static FEED: Mutex<Feed> = Mutex::new(Feed { heap: None, cards_own: Vec::new() });

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The card buffer's first byte as the CPU maps it (the place of the heap's
/// first byte), where the fed heap lies in card memory the CPU maps
/// (`Shadow::fed_mapped`); 0 before. Set once, in [`fill`],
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

/// Copies `len` bytes of title memory at `src` into `dst` (the mapped card
/// buffer). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    // SAFETY: `dst` is `len` bytes of the mapped card buffer.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory into its mapped card buffer, under
/// the feed's lock (an announcement is then either before it, and inside
/// it, or after it, and written through). False if the heap's buffer is not
/// mapped (the heap is then not fed), or if another fill came first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let Some(mapped) = shadow.fed_mapped() else {
        return false;
    };
    let mut feed = feed();
    if feed.heap.is_some() {
        return false;
    }
    take(start, mapped, end - start);
    // SAFETY: a plain store fence.
    unsafe { core::arch::x86_64::_mm_sfence() };
    MAPPED.store(mapped as usize, Ordering::Release);
    feed.heap = Some(Heap { start, end });
    // (Before the range: a caller that finds the range finds the copy.)
    let _ = FED.set(shadow.clone());
    RANGE[0].store(start as u64, Ordering::Release);
    RANGE[1].store(end as u64, Ordering::Release);
    true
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

/// The card buffer's GPU address and the bytes of title memory it shows, once it is made.
pub(crate) fn card_place() -> Option<(u64, u64)> {
    static PLACE: OnceLock<(u64, u64)> = OnceLock::new();
    if let Some(&place) = PLACE.get() {
        return Some(place);
    }
    let (buffer, _, len) = card_buffer()?;
    // SAFETY: a live buffer.
    Some(*PLACE.get_or_init(|| (unsafe { buffer.GetGPUVirtualAddress() }, len)))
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

/// These bytes of title memory, `[address, address + len)`, are final now.
/// Cut to the heap's range, they are written into the card buffer at once;
/// what lies in the card's own ranges ([`cards_own`]) is refused. Before
/// the card buffer is made they are dropped: its first fill carries them.
/// Called from any title thread.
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
        // The bytes go there now, from this thread, with no lock (the
        // heap's range and the card's own ranges are read as they stand; an
        // announcement at the moment of a flip is as one just before it: the
        // card writes a range it was given only in lists recorded after the
        // flip).
        let mapped = MAPPED.load(Ordering::Acquire);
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
    // The range not known yet: under the feed's lock, the heap made (and
    // mapped, [`fill`]) while this waited for it, or not made yet.
    let feed = feed();
    let Some(heap) = &feed.heap else {
        return;
    };
    let (from, to) = (address.max(heap.start), end.min(heap.end));
    if from < to {
        let pieces = outside(from, to, &feed.cards_own);
        let start = heap.start;
        drop(feed);
        write_through(MAPPED.load(Ordering::Acquire), start, pieces);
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
