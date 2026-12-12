//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], [`aliases_of_range`],
//! for the write guards).

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// The unit of [`Views::by_section`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

/// Maximum number of coalesced contiguous spans published in the lock-free
/// [`SHOWN`] cache. Beyond this, [`shown`] falls back to [`VIEWS`]'s read lock.
const SHOWN_INLINE: usize = 64;

#[inline]
fn is_whole_aligned(at: usize, len: usize, offset: u64) -> bool {
    at.is_multiple_of(ALIAS_BLOCK) && offset.is_multiple_of(ALIAS_BLOCK as u64) && len.is_multiple_of(ALIAS_BLOCK)
}

#[inline]
fn aligned_blocks(at: usize, len: usize, offset: u64) -> Option<(u64, usize)> {
    if !at.is_multiple_of(ALIAS_BLOCK) || !offset.is_multiple_of(ALIAS_BLOCK as u64) {
        return None;
    }
    let blocks = len / ALIAS_BLOCK;
    (blocks > 0).then_some((offset / ALIAS_BLOCK as u64, blocks))
}

/// View-level index of one section's block-aligned mappings, bucketed by
/// power-of-two block count (`block_count.ilog2()`).
#[derive(Default)]
struct SectionIndex {
    /// Active size classes sorted by `class = block_count.ilog2()`, each
    /// mapping `(section_block, view_base) -> block_count`.
    classes: Vec<(u8, BTreeMap<(u64, usize), usize>)>,
    count: usize,
    /// Active non-empty views in this section not fully covered by `classes`
    /// (unaligned base/offset or non-block-multiple length). While > 0,
    /// `insert_view` conservatively keeps `watch::views_mapped` enabled.
    unindexed: usize,
    /// True once any two indexed views in this section overlap in section-block
    /// space; cleared whenever `count <= 1`.
    has_overlap: bool,
}

impl SectionIndex {
    fn is_empty(&self) -> bool {
        self.count == 0 && self.unindexed == 0
    }

    /// Whether a block of this section's views can have another address:
    /// two indexed views overlap, or a view is not indexed whole.
    fn may_alias(&self) -> bool {
        self.has_overlap || self.unindexed > 0
    }

    fn each_overlapping(&self, start: u64, end: u64, mut f: impl FnMut(u64, u64, usize) -> bool) {
        for &(class, ref map) in &self.classes {
            let max_len = (1u64 << (u32::from(class) + 1)) - 1;
            let lo = start.saturating_sub(max_len - 1);
            for (&(v_blk, v_at), &v_cnt) in map.range((lo, 0)..(end, 0)) {
                let v_end = v_blk.saturating_add(v_cnt as u64);
                if v_end > start && !f(v_blk, v_end, v_at) {
                    return;
                }
            }
        }
    }

    /// Inserts an aligned view and returns whether it overlapped an existing one.
    fn insert(&mut self, sec_block: u64, view_at: usize, block_count: usize) -> bool {
        let mut overlaps = false;
        if self.count > 0 {
            self.each_overlapping(sec_block, sec_block.saturating_add(block_count as u64), |_, _, _| {
                overlaps = true;
                false
            });
            self.has_overlap |= overlaps;
        }
        let class = block_count.ilog2() as u8;
        let inserted = match self.classes.binary_search_by_key(&class, |&(c, _)| c) {
            Ok(i) => self.classes[i].1.insert((sec_block, view_at), block_count).is_none(),
            Err(i) => {
                self.classes.insert(i, (class, BTreeMap::from([((sec_block, view_at), block_count)])));
                true
            }
        };
        self.count += usize::from(inserted);
        overlaps
    }

    fn remove(&mut self, sec_block: u64, view_at: usize, block_count: usize) {
        let class = block_count.ilog2() as u8;
        if let Ok(i) = self.classes.binary_search_by_key(&class, |&(c, _)| c)
            && self.classes[i].1.remove(&(sec_block, view_at)).is_some()
        {
            self.count -= 1;
            if self.classes[i].1.is_empty() {
                self.classes.remove(i);
            }
            if self.count <= 1 {
                self.has_overlap = false;
            }
        }
    }

    fn views_overlapping(&self, start: u64, end: u64, out: &mut Vec<(u64, u64, usize)>) {
        out.clear();
        self.each_overlapping(start, end, |s, e, a| {
            out.push((s, e, a));
            true
        });
    }

    fn aliases_at_into(&self, sec_block: u64, exclude_at: usize, out: &mut Vec<usize>) {
        out.clear();
        self.each_overlapping(sec_block, sec_block.saturating_add(1), |v_blk, _, v_at| {
            let alias = v_at + ((sec_block - v_blk) as usize) * ALIAS_BLOCK;
            if alias != exclude_at {
                out.push(alias);
            }
            true
        });
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
    }
}

/// Lock-free seqlock cache of coalesced `[start, end)` mapped spans for [`shown`].
///
/// Adjacent views (e.g. hundreds of 4 MiB views across a 6.1 GiB region)
/// coalesce into a handful of contiguous spans. Readers verify an even
/// sequence number with zero locks and zero atomic RMWs, falling back to
/// [`VIEWS`]'s read lock while a writer updates or if `spans.len() > SHOWN_INLINE`.
/// A change of the spans only marks it out of date (an odd number,
/// [`ShownCache::stale`]); the first reader that finds it so publishes it
/// again under the write lock, so a run of mappings publishes it once.
struct ShownCache {
    seq: AtomicUsize,
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); SHOWN_INLINE],
}

impl ShownCache {
    const fn new() -> Self {
        Self {
            seq: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; SHOWN_INLINE],
        }
    }

    /// Publishes `spans` into the lock-free snapshot (caller holds `VIEWS` write lock).
    fn publish(&self, spans: &BTreeMap<usize, usize>) {
        let n = spans.len();
        let s = self.seq.load(Relaxed);
        if n > SHOWN_INLINE && self.count.load(Relaxed) == usize::MAX && s & 1 == 0 {
            return;
        }
        // Odd while it is written (it may be already: [`ShownCache::stale`]).
        let s = s & !1;
        self.seq.store(s.wrapping_add(1), Relaxed);
        std::sync::atomic::fence(Release);
        if n <= SHOWN_INLINE {
            for (i, (&start, &end)) in spans.iter().enumerate() {
                self.slots[i].0.store(start, Relaxed);
                self.slots[i].1.store(end, Relaxed);
            }
            self.count.store(n, Relaxed);
        } else {
            self.count.store(usize::MAX, Relaxed);
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Marks the snapshot out of date (caller holds `VIEWS` write lock):
    /// readers answer from `VIEWS` until it is published again ([`shown`]).
    fn stale(&self) {
        let s = self.seq.load(Relaxed);
        if s & 1 == 0 {
            self.seq.store(s.wrapping_add(1), Relaxed);
        }
    }

    /// Whether it is out of date or being written.
    fn odd(&self) -> bool {
        self.seq.load(Acquire) & 1 != 0
    }

    #[inline]
    fn try_contains(&self, at: usize, end: usize) -> Option<bool> {
        let s1 = self.seq.load(Acquire);
        let count = self.count.load(Relaxed);
        if s1 & 1 != 0 || count > SHOWN_INLINE { return None; }
        let (mut lo, mut hi) = (0usize, count);
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.slots[mid].0.load(Relaxed) <= at { lo = mid + 1; } else { hi = mid; }
        }
        let found = lo > 0 && {
            let (b, e) = (self.slots[lo - 1].0.load(Relaxed), self.slots[lo - 1].1.load(Relaxed));
            b <= at && end <= e
        };
        std::sync::atomic::fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some(found)
    }
}

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// Maximal coalesced contiguous non-empty `[start, end)` spans of `views`.
    spans: BTreeMap<usize, usize>,
    /// By section handle: block-aligned views of that section (e.g. Bink's
    /// video planes mapped at more than one address for [`aliases_of_block`]).
    by_section: BTreeMap<usize, SectionIndex>,
}

static VIEWS: RwLock<Views> = RwLock::new(Views::new());
static SHOWN: ShownCache = ShownCache::new();
static HAS_VIEWS: AtomicBool = AtomicBool::new(false);
/// The sections that may alias ([`SectionIndex::may_alias`]), kept under
/// the `VIEWS` write lock: while 0, no block has another address.
static ALIAS_SECTIONS: AtomicUsize = AtomicUsize::new(0);

/// One section's [`SectionIndex::may_alias`] went from `before` to `after`.
fn note_may_alias(before: bool, after: bool) {
    match (before, after) {
        (false, true) => { ALIAS_SECTIONS.fetch_add(1, Release); }
        (true, false) => { ALIAS_SECTIONS.fetch_sub(1, Release); }
        _ => {}
    }
}

impl Views {
    const fn new() -> Self {
        Self { views: BTreeMap::new(), spans: BTreeMap::new(), by_section: BTreeMap::new() }
    }

    fn add_index(&mut self, at: usize, (len, section, offset): (usize, usize, u64)) -> bool {
        if len == 0 { return false; }
        let index = self.by_section.entry(section).or_default();
        let before = index.may_alias();
        if !is_whole_aligned(at, len, offset) { index.unindexed += 1; }
        let overlaps = aligned_blocks(at, len, offset).is_some_and(|(blk, n)| index.insert(blk, at, n));
        note_may_alias(before, index.may_alias());
        overlaps || index.unindexed > 0
    }

    fn remove_index(&mut self, at: usize, (len, section, offset): (usize, usize, u64)) {
        if len == 0 { return; }
        if let Some(index) = self.by_section.get_mut(&section) {
            let before = index.may_alias();
            if !is_whole_aligned(at, len, offset) { index.unindexed = index.unindexed.saturating_sub(1); }
            if let Some((sec_block, blocks)) = aligned_blocks(at, len, offset) { index.remove(sec_block, at, blocks); }
            note_may_alias(before, index.may_alias());
            if index.is_empty() { self.by_section.remove(&section); }
        }
    }

    fn add_span(&mut self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        if len == 0 || end <= at { return false; }
        let (mut new_start, mut new_end) = (at, end);
        if let Some((&ps, &pe)) = self.spans.range(..=at).next_back() {
            if pe >= end { return false; }
            if pe >= at {
                self.spans.remove(&ps);
                new_start = ps;
            }
        }
        while let Some((&ns, &ne)) = self.spans.range(new_start..=new_end).next() {
            self.spans.remove(&ns);
            new_end = new_end.max(ne);
        }
        self.spans.insert(new_start, new_end);
        true
    }

    fn remove_span(&mut self, r_start: usize, r_len: usize) -> bool {
        let r_end = r_start.saturating_add(r_len);
        if r_len == 0 || r_end <= r_start { return false; }
        let Some((&s, &e)) = self.spans.range(..=r_start).next_back().filter(|&(_, &e)| e > r_start) else { return false };
        self.spans.remove(&s);
        if s < r_start { self.spans.insert(s, r_start); }
        if r_end < e { self.spans.insert(r_end, e); }
        if let Some((&vb, &(vlen, ..))) = self.views.range(..=r_start).next_back() && vb.saturating_add(vlen) > r_start {
            self.add_span(vb, vlen);
        }
        let after = r_start.saturating_add(1);
        if after < r_end && self.views.range(after..r_end).next().is_some() {
            let rest: Vec<(usize, usize)> = self.views.range(after..r_end).map(|(&b, &(n, ..))| (b, n)).collect();
            for (vb, vlen) in rest { self.add_span(vb, vlen); }
        }
        true
    }

    /// Inserts or replaces a view and returns `(spans_changed, needs_notify)`.
    fn insert_view(&mut self, at: usize, len: usize, section: usize, offset: u64) -> (bool, bool) {
        let spans_changed = if let Some(old) = self.views.insert(at, (len, section, offset)) {
            self.remove_index(at, old);
            if old.0 == len { false } else { self.remove_span(at, old.0) | self.add_span(at, len) }
        } else {
            self.add_span(at, len)
        };
        let may_alias = self.add_index(at, (len, section, offset));
        if len == 0 { return (spans_changed, false); }
        let (end, after) = (at.saturating_add(len), at.saturating_add(1));
        (spans_changed, may_alias || (after < end && self.views.range(after..end).next().is_some()))
    }

    /// Removes all views touching `[at, at + len)`. Returns `(views_changed, spans_changed)`.
    fn remove_views(&mut self, at: usize, len: usize) -> (bool, bool) {
        if len == 0 || self.views.is_empty() { return (false, false); }
        let (end, after) = (at.saturating_add(len), at.saturating_add(1));
        let first = self.views.range(..=at).next_back().filter(|(b, w)| (**b).saturating_add(w.0) > at).map(|(&b, _)| b);
        if !(after < end && self.views.range(after..end).next().is_some()) {
            let Some(base) = first else { return (false, false) };
            let Some(view) = self.views.remove(&base) else { return (false, false) };
            self.remove_index(base, view);
            return (true, self.remove_span(base, view.0));
        }
        let gone: Vec<usize> = first.into_iter().chain(self.views.range(after..end).map(|(&b, _)| b)).collect();
        let (mut vc, mut sc) = (false, false);
        for base in gone {
            if let Some(view) = self.views.remove(&base) {
                self.remove_index(base, view);
                sc |= self.remove_span(base, view.0);
                vc = true;
            }
        }
        (vc, sc)
    }

    fn contains_span(&self, at: usize, end: usize) -> bool {
        self.spans.range(..=at).next_back().is_some_and(|(_, &span_end)| end <= span_end)
    }

    fn aliases_of_block(&self, block: usize) -> Vec<usize> {
        let Some((&base, &(len, section, offset))) = self.views.range(..=block).next_back().filter(|(b, w)| (**b).saturating_add(w.0) > block) else { return Vec::new() };
        let sec_off = offset + (block - base) as u64;
        if !sec_off.is_multiple_of(ALIAS_BLOCK as u64) { return Vec::new(); }
        let Some(index) = self.by_section.get(&section) else { return Vec::new() };
        if !index.has_overlap && aligned_blocks(base, len, offset).is_some_and(|(_, blocks)| block - base < blocks * ALIAS_BLOCK) { return Vec::new(); }
        let mut out = Vec::new();
        index.aliases_at_into(sec_off / ALIAS_BLOCK as u64, block, &mut out);
        out
    }

    fn aliases_of_range(&self, at: usize, len: usize, fewer_than: usize, mut each: impl FnMut(usize)) {
        if len == 0 || fewer_than == 0 || self.views.is_empty() {
            return;
        }
        let (first, end) = (at / ALIAS_BLOCK, at.saturating_add(len).div_ceil(ALIAS_BLOCK));
        let (mut buf, mut overlapping) = (Vec::new(), Vec::new());
        let mut b = first;
        while b < end {
            let block = b * ALIAS_BLOCK;
            let Some((&base, &(vlen, section, offset))) =
                self.views.range(..=block).next_back().filter(|(base, w)| (**base).saturating_add(w.0) > block)
            else {
                if let Some((&next_base, _)) = self.views.range(block.saturating_add(1)..).next() {
                    b = (next_base / ALIAS_BLOCK).max(b + 1);
                } else {
                    break;
                }
                continue;
            };
            let Some(index) = self.by_section.get(&section).filter(|idx| idx.count > 0) else {
                b = base.saturating_add(vlen).div_ceil(ALIAS_BLOCK).max(b + 1);
                continue;
            };
            // Aligned view run: one section-index query covers all consecutive blocks in this view.
            if let Some((v_sec_blk, v_blocks)) = aligned_blocks(base, vlen, offset) {
                let aligned_end = base.saturating_add(v_blocks * ALIAS_BLOCK);
                if block < aligned_end {
                    let mut run_end_b = end.min(aligned_end / ALIAS_BLOCK);
                    if let Some((&nb, _)) = self.views.range(block.saturating_add(1)..aligned_end).next() {
                        run_end_b = run_end_b.min((nb / ALIAS_BLOCK).max(b + 1));
                    }
                    if index.has_overlap {
                        let (run_blocks, sec_blk0) = (run_end_b - b, v_sec_blk + ((block - base) / ALIAS_BLOCK) as u64);
                        index.views_overlapping(sec_blk0, sec_blk0 + run_blocks as u64, &mut overlapping);
                        let other = overlapping.len() > 1
                            || overlapping.first().is_some_and(|&(vb, _, va)| vb != v_sec_blk || va != base);
                        if other {
                            for k in 0..run_blocks {
                                let (cur_block, cur_sec) = ((b + k) * ALIAS_BLOCK, sec_blk0 + k as u64);
                                buf.clear();
                                for &(v_blk, v_end, v_at) in &overlapping {
                                    if cur_sec >= v_blk && cur_sec < v_end {
                                        let alias = v_at + ((cur_sec - v_blk) as usize) * ALIAS_BLOCK;
                                        if alias != cur_block { buf.push(alias); }
                                    }
                                }
                                if buf.len() > 1 { buf.sort_unstable(); buf.dedup(); }
                                if buf.len() < fewer_than { buf.iter().copied().for_each(&mut each); }
                            }
                        }
                    }
                    b = run_end_b;
                    continue;
                }
            }
            let sec_off = offset + (block - base) as u64;
            if sec_off.is_multiple_of(ALIAS_BLOCK as u64) {
                index.aliases_at_into(sec_off / ALIAS_BLOCK as u64, block, &mut buf);
                if buf.len() < fewer_than { buf.iter().copied().for_each(&mut each); }
            }
            b += 1;
        }
    }
}

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    if !HAS_VIEWS.load(Acquire) || ALIAS_SECTIONS.load(Acquire) == 0 {
        return Vec::new();
    }
    views_read().aliases_of_block(block)
}

/// For each block of `[at, at + len)` (block starts, from the one `at`
/// lies in): the other addresses that show its bytes, as
/// [`aliases_of_block`] gives them, where they are fewer than `fewer_than`
/// (else none). One look at the views for the whole range.
pub(crate) fn aliases_of_range(at: usize, len: usize, fewer_than: usize, each: impl FnMut(usize)) {
    if !HAS_VIEWS.load(Acquire) {
        return;
    }
    views_read().aliases_of_range(at, len, fewer_than, each);
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    let needs_notify = {
        let mut v = views_write();
        let (spans_changed, notify) = v.insert_view(at, len, section, offset);
        if spans_changed {
            SHOWN.stale();
        }
        HAS_VIEWS.store(!v.views.is_empty(), Release);
        notify
    };
    if needs_notify {
        // Writable from now on: guarded blocks at other addresses of these
        // bytes are noted written (`crate::watch`; not under our lock, which
        // the guards take after their own).
        crate::watch::views_mapped(at, len);
    }
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    if len == 0 || !HAS_VIEWS.load(Acquire) {
        return;
    }
    let mut v = views_write();
    let (views_changed, spans_changed) = v.remove_views(at, len);
    if spans_changed {
        SHOWN.stale();
    }
    if views_changed {
        HAS_VIEWS.store(!v.views.is_empty(), Release);
    }
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Holds only while the caller excludes changes of the mapping
/// over the range (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len.max(1)) else {
        return false;
    };
    SHOWN.try_contains(at, end).unwrap_or_else(|| {
        if SHOWN.odd() {
            // Out of date since a change of the views (a publish is under
            // the write lock, so under it odd is only that): published
            // again here.
            let v = views_write();
            if SHOWN.odd() {
                SHOWN.publish(&v.spans);
            }
            return v.contains_span(at, end);
        }
        views_read().contains_span(at, end)
    })
}

