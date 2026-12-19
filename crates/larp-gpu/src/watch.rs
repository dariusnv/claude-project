//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`larp-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The guards' sets of blocks are tables of bits ([`blocks`]): each is
//! asked under one lock by the recording threads and by the handler.
//!
//! A system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, RwLock};

mod blocks;
use blocks::BlockBits;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Numbers the changes of `written`: moved before each set of pages
    /// noted there.
    changes: u64,
    /// By chunk of title memory ([`CHUNK`] pages): the change that last
    /// noted a page of it. A chunk not noted since a change holds in
    /// `written` what it held then ([`unchanged`]).
    chunks: BTreeMap<usize, u64>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    changes: 0,
    chunks: BTreeMap::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// The pages of a chunk of [`Journal::chunks`]: 2 MiB.
pub(crate) const CHUNK: usize = 32;

/// Held by a kernel asking (which clears the written pages it reports)
/// from before its call until what it found is in the journal, so that no
/// other asking finds those pages not written while the journal does not
/// have them yet. Taken before [`JOURNAL`]; it holds the room for the
/// kernel's answer.
static ASK: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn ask() -> std::sync::MutexGuard<'static, Vec<usize>> {
    ASK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Mirrors `Journal::kept` so callers can skip redundant `ask_ahead` /
/// `ask_ahead_done` work without acquiring `GUARDS` or `JOURNAL`.
static KEPT: AtomicBool = AtomicBool::new(false);

/// Whether a submission-wide `ask_once` is currently active.
pub(crate) fn kept() -> bool {
    KEPT.load(Ordering::Acquire)
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies. Ranges that are not
/// write-watched, or lie alone, are left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    if kept() {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    // Known views would fail the asking of every run they are in: left to
    // `writes`, which guards them.
    {
        let g = guards();
        pieces.retain(|p| !known_view(&g, p.0));
    }
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut found = ask();
    let mut j = journal_write();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    let j = &mut *j;
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &mut found, &pieces[i..k]);
        i = k;
    }
    normalize_ahead(&mut j.ahead);
}

/// Sorts and merges overlapping or adjacent `[first, last)` page runs in
/// `ahead` so `ahead_covers` can answer queries in O(log K) via binary search.
/// Merging is sound because every run in `ahead` was queried under the same
/// `Journal::ahead_asked` timestamp, so the union of `ahead` is the exact set
/// of pages whose `Journal::written` entries are current for `ahead_asked`.
fn normalize_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() <= 1 {
        return;
    }
    ahead.sort_unstable();
    let mut write = 0usize;
    for read in 1..ahead.len() {
        let (start, end) = ahead[read];
        if start <= ahead[write].1 {
            ahead[write].1 = ahead[write].1.max(end);
        } else {
            write += 1;
            ahead[write] = (start, end);
        }
    }
    ahead.truncate(write + 1);
}

/// Inserts `[first, last)` into an already-normalized (sorted, disjoint,
/// non-adjacent) `ahead` vector, merging any overlapping or adjacent runs in
/// place so `ahead_covers` remains valid immediately after every insert.
fn insert_ahead_run(ahead: &mut Vec<(usize, usize)>, mut first: usize, mut last: usize) {
    if first >= last {
        return;
    }
    // First index whose end >= first (could overlap or touch on the left).
    let lo = ahead.partition_point(|&(_, b)| b < first);
    let mut hi = lo;
    while hi < ahead.len() && ahead[hi].0 <= last {
        first = first.min(ahead[hi].0);
        last = last.max(ahead[hi].1);
        hi += 1;
    }
    if lo == hi {
        ahead.insert(lo, (first, last));
    } else {
        ahead[lo] = (first, last);
        if hi > lo + 1 {
            ahead.drain(lo + 1..hi);
        }
    }
}

/// Whether the normalized (sorted, disjoint) page runs in `ahead` cover
/// `[first, last)`.
#[inline]
fn ahead_covers(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = ahead.partition_point(|&(a, _)| a <= first);
    i > 0 && first <= last && last <= ahead[i - 1].1
}

/// Asks about any non-view byte ranges in `ranges` not yet covered by `ahead`
/// (already normalized), merging each successful ask into `ahead` immediately
/// so later ranges covered by the union of earlier asks in the same batch do
/// not trigger redundant kernel calls. Returns the `(first, last)` page
/// pairs passed to `ask`.
fn ask_once_uncovered(
    ahead: &mut Vec<(usize, usize)>,
    ranges: &[(usize, usize)],
    mut is_known_view: impl FnMut(usize) -> bool,
    mut ask: impl FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut added = Vec::new();
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if ahead_covers(ahead, first, last) {
            continue;
        }
        if is_known_view(first) {
            continue;
        }
        if ask(first, last) {
            added.push((first, last));
            insert_ahead_run(ahead, first, last);
        }
    }
    added
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if kept() {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        j.ahead.clear();
    }
}

/// A submission asks the kernel once, before its first refresh, about
/// every range its lists refresh: asks about `ranges` as [`ask_ahead`]
/// does, and lets that asking stand until [`ask_once_end`].
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again, thousands of askings a frame. The
/// journal answers all of them from one asking made when the submission
/// starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    ask_once_end();
    ask_ahead(ranges);
    let mut found = ask();
    let mut j = journal_write();
    let j = &mut *j;
    if j.ahead.is_empty() || j.ahead_asked != j.asked {
        // `ask_ahead` asked nothing (fewer than two ranges), or another
        // asking came between ([`written_since`], [`writes`]): what is
        // asked here is noted under a number newer than that one's, or a
        // page it reset and its asker then compared by number would look
        // written before it.
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its flushes, thousands of askings
    // a frame. They are asked here, once; what is not write-watched stays
    // with `writes`.
    let mut ahead = std::mem::take(&mut j.ahead);
    ask_once_uncovered(
        &mut ahead,
        ranges,
        |first| known_view(&guards(), first),
        |first, last| ask_kernel(j, &mut found, first, last),
    );
    j.ahead = ahead;
    j.kept = !j.ahead.is_empty();
    KEPT.store(j.kept, Ordering::Release);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !kept() {
        return;
    }
    let mut j = journal_write();
    if j.kept {
        j.kept = false;
        KEPT.store(false, Ordering::Release);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if !kept() || len == 0 {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    j.ahead_asked = now;
    j.changes += 1;
    let change = j.changes;
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    for chunk in first / CHUNK..=(last - 1) / CHUNK {
        j.chunks.insert(chunk, change);
    }
    // Nothing leaves the journal, so most pages have an entry already: one
    // walk over them, and a second pass only for pages new to it.
    let mut n = 0;
    for (_, w) in j.written.range_mut(first..last) {
        *w = now;
        n += 1;
    }
    if n != last - first {
        for page in first..last {
            j.written.entry(page).or_insert(now);
        }
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, found: &mut Vec<usize>, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, found, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, found, a);
    ask_run(j, found, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation. `found` is
/// the room [`ASK`] holds, taken by the caller.
fn ask_kernel(j: &mut Journal, found: &mut Vec<usize>, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    found.resize(count.max(found.len()), 0);
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return false;
    }
    let now = j.ahead_asked;
    j.changes += 1;
    let mut last_page = usize::MAX;
    for &at in &found[..count] {
        let page = at / PAGE;
        if page != last_page {
            // (Noted with the first of a chunk's pages that follow each other.)
            if page / CHUNK != last_page / CHUNK {
                j.chunks.insert(page / CHUNK, j.changes);
            }
            last_page = page;
            j.written.insert(page, now);
        }
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Written)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    ahead_covers(&j.ahead, first, last)
        .then(|| (j.ahead_asked, Written::of(&j, first, last)))
}

/// Whether the journal alone answers for `[start, end)` (it lies in a range
/// asked ahead, as for [`asked`]) and no page of a chunk the range meets was
/// noted written since the change the caller last saw the chunk at:
/// `seen(chunk)` is that change plus one ([`Written::change`]), 0 if it saw
/// none. [`writes`] of the range would then give for those chunks the pages
/// and askings it gave then (`crate::shadow`'s `update_free`, which leaves
/// out the walk over the range's pages, here and there).
pub(crate) fn unchanged(start: usize, end: usize, seen: impl Fn(usize) -> u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if first >= last {
        return false;
    }
    let j = journal_read();
    if !ahead_covers(&j.ahead, first, last) {
        return false;
    }
    let chunks = first / CHUNK..=(last - 1) / CHUNK;
    let mut noted = j.chunks.range(chunks.clone()).peekable();
    chunks.into_iter().all(|chunk| {
        let change = match noted.peek() {
            Some(&(&c, &change)) if c == chunk => {
                noted.next();
                change
            }
            _ => 0,
        };
        change < seen(chunk)
    })
}

/// Pages and the askings that last found them written, in page order, as
/// [`writes`] and [`asked`] answer. The room it holds is the thread's: the
/// thread's next answer takes it again once this one is dropped.
pub(crate) struct Written(Vec<(usize, u64)>, u64);

thread_local! {
    /// The room of the thread's answers ([`Written`]).
    static WRITTEN_ROOM: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
}

impl Written {
    /// The entries of pages `[first, last)`.
    fn of(j: &Journal, first: usize, last: usize) -> Self {
        let mut room = WRITTEN_ROOM.take();
        room.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
        Written(room, j.changes)
    }

    /// The journal's change these entries were read at ([`unchanged`]).
    pub(crate) fn change(&self) -> u64 {
        self.1
    }
}

impl std::ops::Deref for Written {
    type Target = [(usize, u64)];

    fn deref(&self) -> &[(usize, u64)] {
        &self.0
    }
}

impl Drop for Written {
    fn drop(&mut self) {
        let mut room = std::mem::take(&mut self.0);
        room.clear();
        WRITTEN_ROOM.set(room);
    }
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is neither write-watched nor
/// view memory, which is guarded.
pub(crate) fn writes(start: usize, end: usize) -> Option<(u64, Written)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Fast read-only path: when asked ahead for the submission, parallel
    // refresh threads share the journal without serializing on a mutex.
    {
        let j = journal_read();
        if ahead_covers(&j.ahead, first, last) {
            return Some((j.ahead_asked, Written::of(&j, first, last)));
        }
    }
    // Check `known_view` safely before acquiring `ASK` so view-memory
    // refreshes never hold it across `guard()`.
    let view = known_view(&guards(), first);
    if !view {
        // The kernel's call outside the journal's lock (readers of the
        // journal go on meanwhile), under `ASK` until what it found is in
        // the journal.
        let mut found = ask();
        // Re-check once no other asking is under way.
        {
            let j = journal_read();
            if ahead_covers(&j.ahead, first, last) {
                return Some((j.ahead_asked, Written::of(&j, first, last)));
            }
        }
        let view_locked = known_view(&guards(), first);
        if view_locked {
            // Drop `ASK` before calling `guard(...)`.
        } else {
            let mut count = (last - first) * PAGE / KERNEL_PAGE;
            let room = count.max(found.len());
            found.resize(room, 0);
            let mut granularity = 0;
            // SAFETY: the answer buffer holds `count` entries.
            let failed = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    (first * PAGE) as *const _,
                    (last - first) * PAGE,
                    found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            } != 0;
            if !failed {
                let mut j = journal_write();
                let j = &mut *j;
                j.asked += 1;
                let now = j.asked;
                j.changes += 1;
                let mut last_page = usize::MAX;
                for &at in &found[..count] {
                    let page = at / PAGE;
                    if page != last_page {
                        if page / CHUNK != last_page / CHUNK {
                            j.chunks.insert(page / CHUNK, j.changes);
                        }
                        last_page = page;
                        j.written.insert(page, now);
                    }
                }
                return Some((now, Written::of(j, first, last)));
            }
        }
    }
    // The pages it found written are pending ([`PENDING_GUARD_PAGES`]),
    // published below or by another thread's drain before it.
    guard(first * PAGE, last * PAGE)?;
    // Re-acquire `JOURNAL.write()` briefly to publish newly guarded dirty pages.
    let mut j = journal_write();
    let j = &mut *j;
    j.asked += 1;
    let now = j.asked;
    if HAS_PENDING_GUARD_PAGES.load(Ordering::Acquire) {
        let mut pending = PENDING_GUARD_PAGES.lock().unwrap_or_else(|e| e.into_inner());
        j.changes += 1;
        for page in pending.drain(..) {
            j.written.insert(page, now);
            j.chunks.insert(page / CHUNK, j.changes);
        }
        HAS_PENDING_GUARD_PAGES.store(false, Ordering::Release);
    }
    Some((now, Written::of(j, first, last)))
}

/// The parts of `[start, end)` written since asking `since` (a number
/// [`written_since`] gave for this range before; 0: none) into `spans`, in
/// order, apart, within the range: the kernel's 4 KiB pages written since
/// its last reset, and the journal's pages that other askings found
/// written after `since` (they reset the kernel's). Then this asking's
/// number, newer than all of them; `None` if the range is not
/// write-watched. With `since` 0 nothing is put in `spans`: it starts the
/// watch, and the caller reads the whole range after it.
///
/// Always a kernel asking, never the submission's one ([`ask_once`]),
/// which does not see writes made since. A write after the asking, while
/// the caller reads, is named by the next one. It costs a microsecond or
/// two for up to a few MiB (most of it the reset), where reading 1 MiB to
/// compare costs about 40 (`crate::shadow`'s `changed`).
pub(crate) fn written_since(start: usize, end: usize, since: u64, spans: &mut Vec<(usize, usize)>) -> Option<u64> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    spans.clear();
    let (a, b) = (start / KERNEL_PAGE * KERNEL_PAGE, end.next_multiple_of(KERNEL_PAGE));
    let mut found = ask();
    let mut count = (b - a) / KERNEL_PAGE;
    let room = count.max(found.len());
    found.resize(room, 0);
    let mut granularity = 0;
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            a as *const _,
            b - a,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return None;
    }
    let found = &found[..count];
    let mut j = journal_write();
    let j = &mut *j;
    if since != 0 {
        let pages = j.written.range(start / PAGE..end.div_ceil(PAGE)).filter(|&(_, &w)| w > since);
        spans.extend(pages.map(|(&p, _)| ((p * PAGE).max(start), ((p + 1) * PAGE).min(end))));
        spans.extend(found.iter().map(|&at| (at.max(start), (at + KERNEL_PAGE).min(end))));
    }
    j.asked += 1;
    let now = j.asked;
    if !found.is_empty() {
        j.changes += 1;
        let mut last_page = usize::MAX;
        for &at in found {
            let page = at / PAGE;
            if page != last_page {
                if page / CHUNK != last_page / CHUNK {
                    j.chunks.insert(page / CHUNK, j.changes);
                }
                last_page = page;
                j.written.insert(page, now);
            }
        }
    }
    spans.sort_unstable();
    let mut n = 0;
    for i in 0..spans.len() {
        let (from, to) = spans[i];
        if from >= to {
            continue;
        }
        if n > 0 && from <= spans[n - 1].1 {
            spans[n - 1].1 = spans[n - 1].1.max(to);
        } else {
            spans[n] = (from, to);
            n += 1;
        }
    }
    spans.truncate(n);
    Some(now)
}

/// Dirty pages detected by `guard(...)` while `JOURNAL.write()` is released,
/// flushed under `JOURNAL.write()` so concurrent view queries never miss them.
static PENDING_GUARD_PAGES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static HAS_PENDING_GUARD_PAGES: AtomicBool = AtomicBool::new(false);

/// Active `our_write` and `writing` block ranges `[first, last)` currently executing outside
/// [`GUARDS`], so `guard`/`protect` only wait when guarding an overlapping
/// block range while unrelated faults, opens, and guards never stall.
struct ActiveWrites {
    next: u64,
    spans: Vec<(u64, usize, usize)>,
    waiting: usize,
}

impl ActiveWrites {
    const fn new() -> Self {
        Self { next: 0, spans: Vec::new(), waiting: 0 }
    }

    fn insert(&mut self, first: usize, last: usize) -> u64 {
        self.next += 1;
        self.spans.push((self.next, first, last));
        self.next
    }

    fn remove(&mut self, id: u64) -> bool {
        if let Some(i) = self.spans.iter().position(|&(s, ..)| s == id) {
            self.spans.swap_remove(i);
        }
        self.waiting > 0
    }

    fn overlaps(&self, first: usize, last: usize) -> bool {
        first < last && self.spans.iter().any(|&(_, a, b)| a < last && first < b)
    }

    fn contains_block(&self, block: usize) -> bool {
        self.spans.iter().any(|&(_, a, b)| a <= block && block < b)
    }
}

static ACTIVE_WRITES_DONE: Condvar = Condvar::new();

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

struct Guards {
    /// Blocks we made read-only.
    protected: BlockBits,
    /// Of those, the ones not written since a copy took them.
    clean: BlockBits,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BlockBits,
    /// Other addresses of guarded blocks' bytes, made read-only with them:
    /// alias block → the guarded blocks whose bytes it shows. The title
    /// maps some physical pages twice and writes them through the other
    /// address (Bink decodes its video planes 0x600000000 below the
    /// textures the GPU samples); guarding only the texture's address saw
    /// none of those writes, and the planes changed only at the hash every
    /// eighth frame (three decode slots shown in turn, two of them stale).
    alias: BTreeMap<usize, BTreeSet<usize>>,
    /// Guarded block → its alias blocks (the reverse of `alias`).
    alias_of: BTreeMap<usize, BTreeSet<usize>>,
    /// Blocks found to be view memory by a guarding,
    /// kept until the runtime maps or unmaps them ([`title_memory_remapped`]).
    views: BlockBits,
    /// Block ranges `[first, last)` currently being written inside `our_write`
    /// or under a [`Writing`].
    active_writes: ActiveWrites,
    /// Room for the blocks [`unguarded`] takes off the guards.
    room: Vec<usize>,
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BlockBits::new(),
    clean: BlockBits::new(),
    absent: BlockBits::new(),
    alias: BTreeMap::new(),
    alias_of: BTreeMap::new(),
    views: BlockBits::new(),
    active_writes: ActiveWrites::new(),
    room: Vec::new(),
});

// The other addresses of a guarded block's bytes. The title shows some
// physical pages at more than one address and writes them through one the
// copy did not take (see [`Guards::alias`]); the runtime's own writes into
// physical pages are told at every address they show at (`larp-hle`
// xmem `written`), so only the title's threads' writes are in question.
// Every other address of a guarded block is made read-only too, and a
// write through one faults and marks the block written
// ([`protect_aliases`]): one more protection change per alias when the
// block is guarded, and per alias when it is written.

/// A page shown at more addresses than this is guarded at the address a
/// copy took alone (the fork larp-amd's bound, c6dc4d8c:
/// the title shows one page wherever it has nothing, at thousands of
/// addresses, and guarding all of them would be thousands of protection
/// changes for a page nothing writes).
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether block `block` is known view memory: memory found to be a view
/// stays known as one until the runtime changes its mapping.
///
/// Physical-page views cannot be write-watched, so every asking of the
/// kernel about one fails, and a failing asking costs as much as one that
/// answers. A texture in view memory was asked about
/// twice before its guards were looked at (`texture.rs`: `writes(.., false)`
/// then `writes(.., true)`), at every submission that samples it; a
/// submission's one asking split runs holding a view in halves until they
/// failed alone. So a range whose first block is a known view
/// goes straight to the guards (or is answered "not write-watched"), and is
/// left out of the askings ahead; nothing else changes: the guards decide
/// what was written, as they did after the failing askings.
///
/// What is known: blocks a guarding took as a view (by the guards' own
/// notes, or `is_view`), and blocks the guards hold read-only or absent.
/// What forgets: [`title_memory_remapped`] over the block. If a block known
/// as a view became write-watched memory without the runtime telling us, it
/// is guarded instead of watched: writes by the title's threads still fault
/// and are noted, and the kernel's are opened by [`kernel_write_begins`].
fn known_view(g: &Guards, block: usize) -> bool {
    g.views.contains(block) || g.protected.contains(block) || g.absent.contains(block)
}

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The write-watch journal, shared read lock taken.
fn journal_read() -> std::sync::RwLockReadGuard<'static, Journal> {
    JOURNAL.read().unwrap_or_else(|e| e.into_inner())
}

/// The write-watch journal, exclusive write lock taken.
fn journal_write() -> std::sync::RwLockWriteGuard<'static, Journal> {
    JOURNAL.write().unwrap_or_else(|e| e.into_inner())
}

fn wait_for_active_writes(
    mut g: std::sync::MutexGuard<'static, Guards>,
    first: usize,
    last: usize,
) -> std::sync::MutexGuard<'static, Guards> {
    while g.active_writes.overlaps(first, last) {
        g.active_writes.waiting += 1;
        g = ACTIVE_WRITES_DONE.wait(g).unwrap_or_else(|e| e.into_inner());
        g.active_writes.waiting -= 1;
    }
    g
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards".
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut g = guards();
    let mut in_views = g.views.contains(first);
    if !in_views && !g.protected.contains(first) && !g.absent.contains(first) {
        drop(g);
        if !is_view(start, end) {
            return None;
        }
        install();
        g = guards();
        in_views = g.views.contains(first);
    } else if !HANDLER_INSTALLED.load(Ordering::Acquire) {
        // Never invoke AddVectoredExceptionHandler while holding GUARDS
        // (on_write acquires GUARDS inside RtlDispatchException).
        drop(g);
        install();
        g = guards();
        in_views = g.views.contains(first);
    }
    if !in_views {
        g.views.insert_span(first, last);
    }
    g = wait_for_active_writes(g, first, last);
    let written = guard_view_locked(&mut g, first, last);
    if !written.is_empty() {
        let mut pending = PENDING_GUARD_PAGES.lock().unwrap_or_else(|e| e.into_inner());
        pending.extend_from_slice(&written);
        HAS_PENDING_GUARD_PAGES.store(true, Ordering::Release);
    }
    Some(written)
}

/// [`guard`] for memory known to be a view, with `GUARDS` already held.
fn guard_view_locked(g: &mut Guards, first: usize, last: usize) -> Vec<usize> {
    let mut written = Vec::new();
    // Nearly all blocks queried per frame (~150,000) are clean: extract only
    // the missing (dirty) runs in one sequential BTree leaf scan — zero heap
    // allocation when all blocks are clean, and O(dirty runs) space & work
    // instead of cloning every clean block when a few blocks are dirty.
    let dirty_runs = g.clean.missing_runs(first, last);
    if dirty_runs.is_empty() {
        // Nothing written, mapped or new since the range was last taken.
        return written;
    }
    let mut uncommitted_until = first;
    for (d_start, d_end) in dirty_runs {
        let mut run: Option<usize> = None;
        for block in d_start..d_end {
            let mut open = true;
            if g.absent.contains(block) {
                // Ordinary commits need no runtime mapping notification. Reuse
                // this asking's query for the following blocks in the same region.
                if block >= uncommitted_until {
                    uncommitted_until = uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    g.absent.remove(block);
                }
            }
            if open {
                written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
                if g.protected.contains(block) {
                    // Written through the runtime, still read-only.
                    g.clean.insert(block);
                    // A view of its bytes mapped since ([`views_mapped`]) is
                    // guarded now (none changes if all are read-only already).
                    protect_aliases(g, block, block + 1);
                } else {
                    run.get_or_insert(block);
                    continue;
                }
            }
            if let Some(from) = run.take() {
                protect(g, from, block);
            }
        }
        if let Some(from) = run.take() {
            protect(g, from, d_end);
        }
    }
    written
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours).
        if info.State == MEM_COMMIT {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent.
fn protect(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 }
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_span(from, to);
        g.clean.insert_span(from, to);
    };
    if set(from, to) {
        note(g, from, to);
    } else {
        let mut block = from;
        while block < to {
            if set(block, block + 1) {
                note(g, block, block + 1);
                block += 1;
                continue;
            }
            // A region the query finds reserved or free is so all along:
            // each of its blocks would fail and be noted absent.
            let end = uncommitted_end(block).min(to);
            if block < end {
                g.absent.insert_span(block, end);
                block = end;
            } else {
                block += 1;
            }
        }
    }
    protect_aliases(g, from, to);
}

/// The runtime mapped a view at `[at, at + len)` of bytes that other views
/// show (`crate::titleviews::title_memory_view`): it is read-write, so a guarded
/// block at another address of the same bytes can be written through it
/// unseen. Such blocks are noted written (no protection changes: they stay
/// read-only, and their next check reports them and guards the new view).
pub(crate) fn views_mapped(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    // The guards' lock, then the views' (the order `protect_aliases`
    // takes them in). With no block noted clean there is none to note
    // written: a frame reset maps some 28,000 views, of 5 to 33 or more
    // blocks each, whose aliases are not looked up then.
    let mut g = guards();
    if g.clean.is_empty() {
        return;
    }
    let g = &mut *g;
    crate::titleviews::aliases_of_range(at, len, MANY_VIEWS, |a| {
        let block = a / BLOCK;
        if g.protected.contains(block) {
            g.clean.remove(block);
        }
    });
}

/// Whether every block of `[at, at + len)` is one we made read-only
/// ourselves ([`protect`]: a `VirtualProtect` to `PAGE_READONLY` that
/// succeeded, so all its pages were committed, and no guard page or other
/// protection of the title's is left on them) and that has not been
/// remapped since: [`title_memory_remapped`] takes a block off before the
/// runtime changes its mapping, under a [`title_memory_remapping`] that a
/// caller holding [`title_memory_reading_now`] over the range excludes.
/// Opening a block ([`open_into`]) takes it off before making it
/// read-write. So while the caller holds that reading, the bytes can be
/// read in place with no fault and no side effect (`crate::safecopy`).
///
/// What it assumes, as the guards do: the title changes the protection of
/// view memory only through the runtime (no protection call of the title's
/// on a guarded block: one would already break the guards).
///
/// Not if the guards' lock is held (by this thread, or another): the
/// caller reads through the kernel.
///
/// 0 if it is; else why not: 1 the guards' lock is held, 3 some block is
/// not read-only by us now (view memory open for writing, absent or an
/// alias; memory the guards do not keep: write-watched heaps, windows
/// outside title memory, anything else).
pub(crate) fn read_only_why(at: usize, len: usize) -> u8 {
    if len == 0 {
        return 3;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let g = match GUARDS.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return 1,
    };
    if g.protected.first_missing(first, last) == last { 0 } else { 3 }
}

/// Sets one block's protection; true if it was set.
fn set_block(block: usize, protection: u32) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, protection, &mut old) != 0 }
}

/// Makes the other addresses of the guarded blocks among `[from, to)`
/// read-only too (see [`Guards::alias`]), so that a write through any of
/// them faults and marks the block written.
fn protect_aliases(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    for block in from..to {
        if !g.protected.contains(block) {
            continue;
        }
        let aliases = crate::titleviews::aliases_of_block(block * BLOCK);
        if aliases.len() >= MANY_VIEWS {
            continue;
        }
        for alias in aliases {
            let a = alias / BLOCK;
            if g.active_writes.contains_block(a) {
                // An active `our_write` is writing `a`: leave it writable and
                // keep `block` dirty until the write completes.
                g.clean.remove(block);
                continue;
            }
            // Read-only already: guarded itself, or an alias of another.
            let read_only = g.protected.contains(a) || g.alias.contains_key(&a);
            if !read_only && !set_block(a, PAGE_READONLY) {
                continue;
            }
            g.alias.entry(a).or_default().insert(block);
            g.alias_of.entry(block).or_default().insert(a);
        }
    }
}

/// Forgets the alias links of guarded block `block`, giving write access
/// back to aliases that guard nothing else (and are not guarded blocks).
/// The number of aliases whose protection changed.
fn release_aliases(g: &mut Guards, block: usize) -> usize {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let mut opened = 0;
    for a in g.alias_of.remove(&block).unwrap_or_default() {
        let Some(shown) = g.alias.get_mut(&a) else { continue };
        shown.remove(&block);
        if shown.is_empty() {
            g.alias.remove(&a);
            if !g.protected.contains(a) {
                opened += usize::from(set_block(a, PAGE_READWRITE));
            }
        }
    }
    opened
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    if start >= end || (g.protected.is_empty() && g.alias.is_empty()) {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Zero-allocation fast path for single-block writes (every VEH fault in
    // `on_write` and single-piece `writing`/`our_write`) when no aliases exist.
    if first + 1 == last && g.alias.is_empty() {
        if g.protected.remove(first) {
            g.clean.remove(first);
            set_block(first, windows_sys::Win32::System::Memory::PAGE_READWRITE);
            return true;
        }
        return false;
    }
    let mut to_open = Vec::new();
    let opened = open_into(g, start, end, &mut to_open);
    open_blocks(to_open);
    opened
}

/// Before our writes into title memory at `ranges` (address, length), all
/// their guarded blocks are given write access back together, one
/// protection change per run of adjoining blocks across all of them; the
/// `writing` of each that follows then finds nothing to open.
///
/// What shaders wrote goes back by 64 KiB piece, hundreds a frame, and
/// opened piece by piece each was a protection change of its own. What it
/// costs: a piece opened ahead whose
/// bytes turn out to need no write counts as written at its copy's next
/// refresh, which then copies it once more.
pub(crate) fn opening(ranges: impl Iterator<Item = (usize, usize)>) {
    // What shaders wrote goes back there: not final any longer
    // (`crate::finals`). The byte ranges whose guarded blocks are opened.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for (at, len) in ranges {
        crate::finals::written(at, len);
        spans.push((at, at.saturating_add(len)));
    }
    let mut g = guards();
    // Every opening under one hold (a block taken off the guards here is
    // read-only until `open_blocks` below, and a write to it meanwhile must
    // find the lock held).
    let mut to_open = Vec::new();
    for (a, b) in spans {
        open_into(&mut g, a, b, &mut to_open);
    }
    open_blocks(to_open);
}

/// [`open`]'s notes; the blocks to give write access back to are put in
/// `to_open`.
fn open_into(g: &mut Guards, start: usize, end: usize, to_open: &mut Vec<usize>) -> bool {
    if start >= end || (g.protected.is_empty() && g.alias.is_empty()) {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Single-block fast path (e.g. 64 KiB pieces in `opening`) when `first` is
    // not itself an alias: avoids allocating `blocks` and `shown` `Vec`s.
    if first + 1 == last && (g.alias.is_empty() || !g.alias.contains_key(&first)) {
        if g.protected.remove(first) {
            g.clean.remove(first);
            to_open.push(first);
            let _ = release_aliases(g, first);
            return true;
        }
        return false;
    }
    let range = first..last;
    let mut blocks = Vec::new();
    g.protected.walk(first, last, |block| blocks.push(block));
    // Aliases in the range: the guarded blocks whose bytes they show are
    // written as well.
    let shown: Vec<usize> = if g.alias.is_empty() {
        Vec::new()
    } else {
        g.alias.range(range).flat_map(|(_, s)| s.iter().copied()).collect()
    };
    let mut opened = false;
    for block in blocks.into_iter().chain(shown) {
        if g.protected.remove(block) {
            g.clean.remove(block);
            // A block we made read-only.
            to_open.push(block);
            opened = true;
        }
        // Written: its aliases need no guard until it is guarded again.
        // Leaving them guarded for a write of ours at the block's own
        // address made the relay's protection changes fewer but their time
        // did not fall: the calls it saved were the cheap ones.
        opened |= release_aliases(g, block) > 0;
    }
    opened
}

/// Gives write access back to `to_open` (blocks [`open_into`] took off the
/// guards), one protection change per run of adjoining blocks.
fn open_blocks(mut to_open: Vec<usize>) {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    if !to_open.is_empty() {
        to_open.sort_unstable();
        to_open.dedup();
        let mut i = 0;
        while i < to_open.len() {
            let mut k = i + 1;
            while k < to_open.len() && to_open[k] == to_open[k - 1] + 1 {
                k += 1;
            }
            // One call for the run; block by block if it spans views and
            // fails (as `protect` does when it guards).
            if !set_blocks(to_open[i], to_open[k - 1] + 1, PAGE_READWRITE) {
                for &block in &to_open[i..k] {
                    set_block(block, PAGE_READWRITE);
                }
            }
            i = k;
        }
    }
}

/// Sets blocks `[from, to)`'s protection in one call; true if it was set.
fn set_blocks(from: usize, to: usize, protection: u32) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, protection, &mut old) != 0 }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks
/// ([`write_begins`]). The consumers are told ([`write_told`]) when what it
/// returns is dropped, so it is held until the bytes are in, whole or in
/// part. Until then a guarding of those blocks ([`guard`]) waits, as for
/// [`our_write`]: the kernel's write into a block guarded again under it
/// would fail.
#[must_use]
pub(crate) fn writing(at: usize, len: usize) -> Writing {
    let mut g = write_begins(at, len);
    let end = at.saturating_add(len);
    let active = (at < end).then(|| ActiveWriteGuard(g.active_writes.insert(at / BLOCK, end.div_ceil(BLOCK))));
    drop(g);
    Writing(at, len, active)
}

/// Our write into title memory that [`writing`] opened: dropped once the
/// bytes are in.
pub(crate) struct Writing(usize, usize, #[allow(dead_code)] Option<ActiveWriteGuard>);

impl Drop for Writing {
    fn drop(&mut self) {
        write_told(self.0, self.1);
    }
}

/// What has to come before a write of ours into title memory `[at, at +
/// len)`: what is final there stops being so, and its guarded blocks are
/// opened; the guards' lock is still held. It tells no consumer of the
/// bytes: [`write_told`] does, once they are in.
fn write_begins(at: usize, len: usize) -> std::sync::MutexGuard<'static, Guards> {
    // Not final any longer (`crate::finals`): the guards see this write.
    crate::finals::written(at, len);
    // The length is the title's (`fread`'s size times count, saturated).
    let end = at.saturating_add(len);
    let mut g = guards();
    open(&mut g, at, end);
    g
}

/// A write of ours into title memory `[at, at + len)` is done (after
/// [`write_begins`]): the consumers that take the bytes at their own pace
/// are told. Each reads title memory when it acts, so told before the bytes
/// are in, one that acts meanwhile takes them half written and nothing
/// tells it again.
fn write_told(at: usize, len: usize) {
    // Textures of the title's events (`crate::texevents`) there: counted, and
    // uploaded again.
    crate::texevents::ours(at, len);
    // In the heap fed in the card's memory: the bytes go up to it too. The
    // write went through opened pages, so no guard announced it.
    crate::heapfeed::layer_wrote(at, len);
}

/// [`writing`] and then our own write `write` into title memory `[at, at +
/// len)` (`crate::host::write_mapped` of what shaders wrote), with the
/// guards' lock held from the opening until the bytes are in. `write` may
/// store only runs of the range (`crate::shadow`'s merge of what the card
/// changed): the range is what is told and opened, once.
///
/// Between the two another thread's guarding ([`guard`]: a refresh, the
/// submission's asking) could find the blocks just opened, report them
/// written, and make them read-only again, before our bytes went in. The
/// kernel's write goes through a read-only page and no guard sees it, so
/// the copies that took the block before it keep the old bytes, for good:
/// the block stays clean.
struct ActiveWriteGuard(u64);

impl Drop for ActiveWriteGuard {
    fn drop(&mut self) {
        let notify = {
            let mut g = guards();
            g.active_writes.remove(self.0)
        };
        if notify {
            ACTIVE_WRITES_DONE.notify_all();
        }
    }
}

pub(crate) fn our_write<R>(at: usize, len: usize, write: impl FnOnce() -> R) -> R {
    // What shaders wrote, put back: not final any longer
    // (`crate::finals`; a title copy done here was told so already).
    crate::finals::written(at, len);
    // Buffer objects of `crate::bufobj`'s class there leave it.
    crate::bufobj::layer_writes(at, len);
    let end = at.saturating_add(len);
    let active = if at < end {
        let first = at / BLOCK;
        let last = end.div_ceil(BLOCK);
        let mut g = guards();
        open(&mut g, at, end);
        Some(ActiveWriteGuard(g.active_writes.insert(first, last)))
    } else {
        None
    };
    let r = write();
    drop(active);
    // Textures of the title's events (`crate::texevents`) there: what the
    // card wrote through a view of the memory is in title memory only now,
    // so they are counted and uploaded again, as for [`writing`]. Told after
    // the write, not before: an upload taken between read half-written
    // memory and nothing told it again.
    crate::texevents::ours(at, len);
    // In the heap fed in the card's memory: the bytes go up to it too.
    crate::heapfeed::layer_wrote(at, len);
    r
}

/// Before the runtime writes title memory `[at, at + len)` (a file read into
/// it, a storage read and its decode into the destination): the guarded
/// blocks are opened and nothing is told yet. [`kernel_wrote`] follows when
/// the bytes are in.
pub fn kernel_write_begins(at: usize, len: usize) {
    crate::bufobj::kernel_writes(at, len);
    drop(write_begins(at, len));
}

/// After [`kernel_write_begins`]: the runtime's write into title memory
/// `[at, at + len)` is done, whole or in part.
pub fn kernel_wrote(at: usize, len: usize) {
    write_told(at, len);
}

// Reads of title memory in place and changes of its mapping keep apart
// where their bytes meet.
//
// The runtime does not change a mapping in one step. To unmap one page of
// a view it unmaps the whole view and maps what stays again
// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
// call commits it (`map`, then `commit`). For that moment pages the title
// never gave up are "reserved, never committed", and a thread reading
// them in place takes an access violation, even a read of a texture's
// memory that had asked whether it was all mapped and been told yes.
// Asking cannot help; not changing the mapping while such a read is
// under way does.
//
// Only where their bytes meet, not whatever memory each touches: with one
// lock over all of title memory each read in place waited for every
// change of mapping anywhere, and each change for the read under way.
// While the world streams in the title changes mappings about a thousand
// times a frame, many a page at a time (`XMemMapPhysicalPagesScatter` maps
// each page on its own). With the one lock the refreshes waited a quarter
// of the frame for title memory to hold still; holding only the bytes
// touched, not at all.

/// Reads of title memory in place under way, and changes of its mapping,
/// by the bytes they touch.
struct Spans {
    /// To tell them apart.
    next: u64,
    /// Reads under way that are not in a thread's slot ([`READ_SLOTS`]):
    /// number, start and end.
    reads: Vec<(u64, usize, usize)>,
    /// Changes: number, start, end, and whether under way (else waiting for
    /// the reads over its bytes to end; no read begins over them meanwhile,
    /// so that one read after another cannot keep a change waiting).
    changes: Vec<(u64, usize, usize, bool)>,
    /// Threads waiting on [`SPANS_LEFT`].
    waiting: usize,
}

static SPANS: Mutex<Spans> = Mutex::new(Spans {
    next: 0,
    reads: Vec::new(),
    changes: Vec::new(),
    waiting: 0,
});

/// Told when a read or a change ends while a thread waits.
static SPANS_LEFT: std::sync::Condvar = std::sync::Condvar::new();

fn spans() -> std::sync::MutexGuard<'static, Spans> {
    SPANS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until a read or a change ends.
fn spans_wait(mut s: std::sync::MutexGuard<'static, Spans>) -> std::sync::MutexGuard<'static, Spans> {
    s.waiting += 1;
    let mut s = SPANS_LEFT.wait(s).unwrap_or_else(|e| e.into_inner());
    s.waiting -= 1;
    s
}

/// Whether `[a, b)` and `[c, d)` share a byte.
fn meet(a: usize, b: usize, c: usize, d: usize) -> bool {
    a < d && c < b
}

impl Spans {
    fn read(&mut self, at: usize, end: usize) -> Span {
        self.next += 1;
        self.reads.push((self.next, at, end));
        Span(self.next, false)
    }
}

/// A read's or a change's place in [`SPANS`] (its number, and whether a
/// change), given up when dropped.
struct Span(u64, bool);

impl Drop for Span {
    fn drop(&mut self) {
        let mut s = spans();
        if self.1 {
            s.changes.retain(|c| c.0 != self.0);
            CHANGES_HELD.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        } else if let Some(i) = s.reads.iter().position(|r| r.0 == self.0) {
            s.reads.swap_remove(i);
        }
        if s.waiting > 0 {
            SPANS_LEFT.notify_all();
        }
    }
}

// A read in place is noted in its thread's slot, with no lock, while no
// change of mapping is in [`SPANS`]; with one there, it is noted there, as
// above. A change scans the slots after it is in [`SPANS`].
//
// Why the two never miss each other: a read stores its slot (`seq` made
// odd) and then loads [`CHANGES_HELD`]; a change stores [`CHANGES_HELD`]
// (raised, under the spans' lock) and then loads the slots' `seq`. All
// four are `SeqCst`, so in their one total order one of the stores comes
// first: either the read finds the count raised (it gives its slot back and
// goes by the spans' lock, where the change is), or the change finds the
// slot odd (and waits for it). Giving a slot back is the same pair the
// other way: the read makes `seq` even and then loads the count; a change
// that found the slot odd raised the count before, so the read finds it
// raised and tells the waiters under the spans' lock, which the change
// holds from its scan until it waits.

/// A thread's read in place: `[at, end)` while `seq` is odd. Taken by one
/// thread at a time (`taken`). A line of memory to itself: each read writes
/// its slot three times, and two slots on one line would send it back and
/// forth between the two threads that read at once.
#[repr(align(64))]
struct ReadSlot {
    seq: std::sync::atomic::AtomicUsize,
    at: std::sync::atomic::AtomicUsize,
    end: std::sync::atomic::AtomicUsize,
    taken: AtomicBool,
}

/// The threads' slots; a thread finding none free goes by the spans' lock.
static READ_SLOTS: [ReadSlot; 256] = [const {
    ReadSlot {
        seq: std::sync::atomic::AtomicUsize::new(0),
        at: std::sync::atomic::AtomicUsize::new(0),
        end: std::sync::atomic::AtomicUsize::new(0),
        taken: AtomicBool::new(false),
    }
}; 256];

/// How many of [`READ_SLOTS`] were ever taken (the ones a change scans).
static READ_SLOTS_USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many changes of mapping are in [`SPANS`] (waiting or under way).
static CHANGES_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The thread's slot, given back when the thread ends.
struct OwnSlot(Option<&'static ReadSlot>);

impl OwnSlot {
    fn take() -> OwnSlot {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, SeqCst};
        for (i, slot) in READ_SLOTS.iter().enumerate() {
            if !slot.taken.load(Relaxed) && slot.taken.compare_exchange(false, true, Acquire, Relaxed).is_ok() {
                READ_SLOTS_USED.fetch_max(i + 1, SeqCst);
                return OwnSlot(Some(slot));
            }
        }
        OwnSlot(None)
    }
}

impl Drop for OwnSlot {
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            slot.taken.store(false, Ordering::Release);
        }
    }
}

thread_local! {
    static OWN_SLOT: OwnSlot = OwnSlot::take();
}

/// A read in place noted in the thread's slot.
struct SlotRead(&'static ReadSlot);

impl Drop for SlotRead {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::SeqCst;
        self.0.seq.fetch_add(1, SeqCst);
        if CHANGES_HELD.load(SeqCst) != 0 {
            let s = spans();
            if s.waiting > 0 {
                SPANS_LEFT.notify_all();
            }
        }
    }
}

/// `[at, end)` noted in the thread's slot, if no change of mapping is in
/// [`SPANS`]; `None` (and nothing noted) if one is, if the thread has no
/// slot, or if its slot holds a read already.
fn slot_read(at: usize, end: usize) -> Option<SlotRead> {
    use std::sync::atomic::Ordering::{Relaxed, Release, SeqCst};
    let slot = OWN_SLOT.try_with(|o| o.0).ok().flatten()?;
    if slot.seq.load(Relaxed) & 1 != 0 {
        return None;
    }
    // The range is stored after the slot's last giving back, as a change's
    // scan reading it expects (`slot_reads_meet`).
    std::sync::atomic::fence(Release);
    slot.at.store(at, Relaxed);
    slot.end.store(end, Relaxed);
    slot.seq.fetch_add(1, SeqCst);
    let read = SlotRead(slot);
    (CHANGES_HELD.load(SeqCst) == 0).then_some(read)
}

/// Whether a read in a thread's slot meets `[at, end)`. A slot whose read
/// changes while it is looked at is looked at again.
fn slot_reads_meet(at: usize, end: usize) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, SeqCst};
    let used = READ_SLOTS_USED.load(SeqCst);
    READ_SLOTS[..used].iter().any(|slot| loop {
        let seq = slot.seq.load(SeqCst);
        if seq & 1 == 0 {
            break false;
        }
        let (a, b) = (slot.at.load(Relaxed), slot.end.load(Relaxed));
        std::sync::atomic::fence(Acquire);
        if slot.seq.load(Relaxed) == seq {
            break meet(a, b, at, end);
        }
    })
}

/// The lowest and the end of the highest address a change of mapping ever
/// held: a fault outside is not a gap's.
static CHANGED: [std::sync::atomic::AtomicUsize; 2] =
    [std::sync::atomic::AtomicUsize::new(usize::MAX), std::sync::atomic::AtomicUsize::new(0)];

thread_local! {
    /// The changes of mapping this thread has under way or waits to make.
    static CHANGING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Windows cannot cut a mapped view: to change one page of a view of
/// several, the runtime takes the whole view away and maps the rest again
/// where it was, and for that moment the rest is not mapped either. On
/// the console those pages never stop being mapped. A thread that touches
/// one of them in the gap faults; this handler waits until the change over
/// the address has ended and has the instruction run again. The change may
/// have ended before the handler looks (the fault takes its time to get
/// here, and by then the page may be mapped again):
/// an address inside what changes ever held that can be read, or written,
/// now is run again too. Anything else is not ours and goes on to the
/// next handler.
fn install_gap() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_gap(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // (The thread that makes a change touches none of its bytes.)
        if CHANGING.get() != 0 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        use std::sync::atomic::Ordering::Relaxed;
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        const READ: usize = 0;
        const WRITE: usize = 1;
        if (what != READ && what != WRITE) || at < CHANGED[0].load(Relaxed) || at >= CHANGED[1].load(Relaxed) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let held = |s: &Spans| s.changes.iter().any(|c| c.1 <= at && at < c.2);
        let mut s = spans();
        if held(&s) {
            while held(&s) {
                s = spans_wait(s);
            }
            drop(s);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Looked at under the spans' lock: no change begins meanwhile.
        let again = accessible(at, what == WRITE);
        drop(s);
        if again {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only reads the spans and waits on them.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_gap));
    });
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping {
    _held: Span,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        CHANGING.set(CHANGING.get().saturating_sub(1));
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory `[at, at + len)`: until what it returns is dropped, no read of
/// those bytes in place is under way and none begins
/// ([`title_memory_reading`]). Taken around the whole change, the unmapping
/// and the mapping again, over all the bytes whose mapping it changes.
///
/// The caller (`larp_hle` `XMemMapPhysicalPages`) holds its mapping table
/// across this wait, so one change waiting for a reader holds up every
/// other mapping call. The comment at the call has the steps that lift it.
pub fn title_memory_remapping(at: usize, len: usize) -> Remapping {
    use std::sync::atomic::Ordering::Relaxed;
    install_gap();
    CHANGED[0].fetch_min(at, Relaxed);
    CHANGED[1].fetch_max(at.saturating_add(len), Relaxed);
    CHANGING.set(CHANGING.get() + 1);
    let held = {
        let end = at.saturating_add(len);
        let mut s = spans();
        s.next += 1;
        let id = s.next;
        s.changes.push((id, at, end, false));
        CHANGES_HELD.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        while s.reads.iter().any(|r| meet(r.1, r.2, at, end))
            || s.changes.iter().any(|c| c.3 && meet(c.1, c.2, at, end))
            || slot_reads_meet(at, end)
        {
            s = spans_wait(s);
        }
        if let Some(c) = s.changes.iter_mut().find(|c| c.0 == id) {
            c.3 = true;
        }
        Span(id, true)
    };
    Remapping {
        _held: held,
    }
}

/// What a read of title memory in place holds ([`title_memory_reading`]):
/// its thread's slot, or its place in [`SPANS`].
#[allow(dead_code)]
pub struct Reading(Result<SlotRead, Span>);

/// For reading title memory `[at, at + len)` in place: until what it
/// returns is dropped, the runtime changes no mapping of those bytes, so
/// memory found mapped stays mapped. Not to be taken twice by one thread,
/// nor held across anything that maps title memory.
pub fn title_memory_reading(at: usize, len: usize) -> Reading {
    let end = at.saturating_add(len);
    if let Some(read) = slot_read(at, end) {
        return Reading(Ok(read));
    }
    let mut s = spans();
    while s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        s = spans_wait(s);
    }
    Reading(Err(s.read(at, end)))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping of those bytes (or waits to), for a caller
/// that has another way to read and would rather not wait.
pub fn title_memory_reading_now(at: usize, len: usize) -> Option<Reading> {
    let end = at.saturating_add(len);
    if let Some(read) = slot_read(at, end) {
        return Some(Reading(Ok(read)));
    }
    let mut s = spans();
    if s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        return None;
    }
    Some(Reading(Err(s.read(at, end))))
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    unguarded(at, len);
}

/// The runtime takes the view over title memory `[at, at + len)` away and
/// maps the same pages again at the same addresses, as a part of another
/// view (Windows cannot cut a mapped view or make one longer: to change a
/// page beside these the runtime takes their view away whole). What the
/// bytes show does not change, for the title or for the card: no placed
/// texture arrives or goes. Only the protection is the new view's, read-write: the
/// guards there are given up, and the views the runtime told us of are
/// forgotten until it tells them again. Called before the view goes.
pub fn title_memory_view_again(at: usize, len: usize) {
    unguarded(at, len);
}

/// [`title_memory_remapped`] and [`title_memory_view_again`]: the views
/// told of `[at, at + len)` are forgotten and its guards given up.
fn unguarded(at: usize, len: usize) {
    // The views the runtime told us of there are no longer what it shows.
    crate::titleviews::views_gone(at, len);
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let range = first..last;
    let mut g = guards();
    // Single-block fast path (common for `XMemMapPhysicalPagesScatter`
    // single-page remaps): zero `Vec` allocations under `GUARDS`.
    if first + 1 == last {
        g.absent.remove(first);
        g.views.remove(first);
        if g.protected.remove(first) {
            g.clean.remove(first);
            let _opened = release_aliases(&mut g, first);
        }
        if !g.alias.is_empty()
            && let Some(shown) = g.alias.remove(&first)
        {
            for block in shown {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&first);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
        return;
    }
    let g = &mut *g;
    // The guarded blocks and the aliases in the range are listed in one
    // room, reused.
    let mut blocks = std::mem::take(&mut g.room);
    g.absent.take_span(first, last, |_| {});
    g.views.take_span(first, last, |_| {});
    if !g.protected.is_empty() {
        g.protected.take_span(first, last, |block| blocks.push(block));
        for block in blocks.drain(..) {
            g.clean.remove(block);
            // Its aliases elsewhere still show the old pages, read-only by us.
            let _opened = release_aliases(g, block);
        }
    }
    // Aliases mapped anew here are read-write and show other bytes now.
    if !g.alias.is_empty() {
        blocks.extend(g.alias.range(range).map(|(&a, _)| a));
        for a in blocks.drain(..) {
            for block in g.alias.remove(&a).unwrap_or_default() {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&a);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
    }
    g.room = blocks;
}

/// Whether [`install`] has registered the write-fault vectored handler.
static HANDLER_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Registers the handler that takes writes to guarded blocks, once, first in
/// the list.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        let mut g = guards();
        if open(&mut g, at, at + 1) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
        HANDLER_INSTALLED.store(true, Ordering::Release);
    });
}

/// Whether `at` is committed memory that can be read now, or written with
/// `write` (read-only memory is another handler's: a guard's).
fn accessible(at: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE,
        VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    let can = match info.Protect {
        PAGE_READWRITE | PAGE_EXECUTE_READWRITE => true,
        PAGE_READONLY | PAGE_EXECUTE_READ => !write,
        _ => false,
    };
    n != 0 && info.State == MEM_COMMIT && can
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

