//! Final ranges of title memory: bytes the title said, through one of its
//! own calls, it will not write until a later call of its own says
//! otherwise. Host copies take them once per generation and then neither
//! ask the write watch or the guards about them nor copy them again.
//!
//! Each class of final range has its own title events (the front end's
//! detours) and its own counts; the mechanism is this one:
//!
//! - [`Class::Streamed`] (`crate::streamed`): a streamed resource's
//!   physical chunks, from their placement to their release.
//! - [`Class::WcHeap`] (`crate::wcheap`): a buffer of the title's
//!   write-combined heap, from the end of a write lock (or
//!   its creation with initial data) to the next lock, its release, or a
//!   fresh allocation over it.
//!
//! A final range has a generation no other range has had. A new event over
//! a final range replaces it; the class's own ends end it. A host copy of
//! title memory (`crate::shadow::Shadow`) takes the bytes of a final range
//! from title memory once per generation, and from then on neither asks the
//! write watch or the guards about them nor copies them again
//! ([`refresh`]). Outside final ranges, and for a range that stopped being
//! final, everything is as before.
//!
//! **The layer's own writes.** The title's statements are about its CPU.
//! The layer writes title memory too: a storage read it performs, a title
//! copy it carries out in title memory, what shaders wrote put back after a
//! submission. A final range such a write touches stops being final before
//! the write ([`written`]), and the write watch and the guards cover it as
//! before.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}, fence};
use std::sync::{Arc, Mutex, RwLock};

/// The classes of final ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Class {
    /// A streamed resource's physical chunk (`crate::streamed`).
    Streamed = 0,
    /// A buffer of the write-combined heap (`crate::wcheap`).
    WcHeap = 1,
}

/// A final range: title addresses `[start, end)` (for a streamed chunk the
/// address the GPU is given).
pub(crate) struct Final {
    pub(crate) start: usize,
    pub(crate) end: usize,
    /// No other range has had it.
    pub(crate) generation: u64,
    pub(crate) class: Class,
    /// Where the class's title calls name it: a streamed chunk's address in
    /// window A; a write-combined buffer's memory (its allocation, which a
    /// release names).
    pub(crate) origin: usize,
}

#[derive(Clone, Copy, Debug)]
struct ClassBounds {
    count: usize,
    min: usize,
    max: usize,
}

impl ClassBounds {
    const EMPTY: Self = Self {
        count: 0,
        min: usize::MAX,
        max: 0,
    };
}

/// Final ranges by start (they never overlap), paired with per-class live
/// `[min, max)` bounds maintained in O(1) amortized.
struct FinalsTable {
    map: BTreeMap<usize, Arc<Final>>,
    classes: [ClassBounds; 2],
}

impl FinalsTable {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            classes: [ClassBounds::EMPTY; 2],
        }
    }

    fn recompute_bounds(&mut self) {
        self.classes = [ClassBounds::EMPTY; 2];
        for f in self.map.values() {
            let c = &mut self.classes[f.class as usize];
            c.count += 1;
            c.min = c.min.min(f.start);
            c.max = c.max.max(f.end);
        }
    }

    /// Incrementally updates per-class bounds after removing `gone` from
    /// `self.map`. Uses range-limited `BTreeMap` searches anchored at the
    /// removed boundary so updating one class never walks past entries of the
    /// other class sitting outside its address span, for both single- and
    /// multi-range removals.
    fn note_removed(&mut self, gone: &[Arc<Final>]) {
        let mut removed_count = [0usize; 2];
        let mut min_removed_start = [None::<usize>; 2];
        let mut max_removed_start = [None::<usize>; 2];

        for f in gone {
            let idx = f.class as usize;
            let c = self.classes[idx];
            removed_count[idx] += 1;
            if f.start == c.min {
                min_removed_start[idx] = Some(f.start);
            }
            if f.end == c.max {
                max_removed_start[idx] = Some(f.start);
            }
        }

        for class in [Class::Streamed, Class::WcHeap] {
            let idx = class as usize;
            let n = removed_count[idx];
            if n == 0 {
                continue;
            }
            let c = &mut self.classes[idx];
            c.count -= n;
            if c.count == 0 {
                *c = ClassBounds::EMPTY;
                continue;
            }
            // Ranges do not overlap, so starts and ends are monotonically
            // non-decreasing in key order: nothing of `class` lies below
            // `old_min` or above `old_max_start`.
            if let Some(old_min) = min_removed_start[idx] {
                c.min = self
                    .map
                    .range(old_min..)
                    .find(|(_, r)| r.class == class)
                    .map_or(usize::MAX, |(_, r)| r.start);
            }
            if let Some(old_max_start) = max_removed_start[idx] {
                c.max = self
                    .map
                    .range(..old_max_start)
                    .rev()
                    .find(|(_, r)| r.class == class)
                    .map_or(0, |(_, r)| r.end);
            }
        }
    }

    /// Removes all final ranges overlapping `[from, to)` and updates bounds.
    fn remove_overlapping(&mut self, from: usize, to: usize) -> Vec<Arc<Final>> {
        let gone = overlapping(&self.map, from, to);
        if gone.is_empty() {
            return gone;
        }
        for f in &gone {
            self.map.remove(&f.start);
        }
        self.note_removed(&gone);
        gone
    }

    /// Inserts `entry`, replacing any overlapping ranges, and updates bounds.
    fn insert_replacing(&mut self, entry: Arc<Final>) -> Vec<Arc<Final>> {
        let gone = self.remove_overlapping(entry.start, entry.end);
        let class = entry.class;
        let (start, end) = (entry.start, entry.end);
        let prev = self.map.insert(start, entry);
        if prev.is_some() {
            self.recompute_bounds();
        } else {
            let c = &mut self.classes[class as usize];
            c.count += 1;
            c.min = c.min.min(start);
            c.max = c.max.max(end);
        }
        gone
    }

    /// Removes all ranges of `class` with `origin` starting at or above `origin`.
    fn remove_origin(&mut self, class: Class, origin: usize) -> Vec<Arc<Final>> {
        let starts: Vec<usize> = self
            .map
            .range(origin..)
            .take_while(|(_, f)| f.class == class && f.origin == origin)
            .map(|(&start, _)| start)
            .collect();
        if starts.is_empty() {
            return Vec::new();
        }
        let gone: Vec<Arc<Final>> = starts.iter().filter_map(|s| self.map.remove(s)).collect();
        if !gone.is_empty() {
            self.note_removed(&gone);
        }
        gone
    }
}

/// Cache-line-aligned seqlock summary of per-class live bounds in [`FinalsTable`].
///
/// `Class::Streamed` (streaming arena) and `Class::WcHeap` (write-combined
/// heap) occupy separate regions of virtual memory; tracking each class's live
/// `[min, max)` separately lets `touches()` reject graphics-heap, coherent-heap,
/// alias-pool, and inter-heap queries without taking `FINALS.read()`.
#[repr(align(64))]
struct FinalsFast {
    seq: AtomicU64,
    streamed_count: AtomicUsize,
    streamed_min: AtomicUsize,
    streamed_max: AtomicUsize,
    wc_count: AtomicUsize,
    wc_min: AtomicUsize,
    wc_max: AtomicUsize,
}

impl FinalsFast {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            streamed_count: AtomicUsize::new(0),
            streamed_min: AtomicUsize::new(usize::MAX),
            streamed_max: AtomicUsize::new(0),
            wc_count: AtomicUsize::new(0),
            wc_min: AtomicUsize::new(usize::MAX),
            wc_max: AtomicUsize::new(0),
        }
    }

    /// Marks a write in progress (odd `seq` + `fence(Release)`) *before* any
    /// `FinalsTable` mutation so lock-free readers cannot accept the stale
    /// pre-mutation bounds snapshot while bounds are expanding or shrinking.
    /// Caller MUST hold `FinalsIndex::table.write()`.
    fn begin_publish(&self) -> u64 {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        s
    }

    /// Publishes the updated bounds and restores an even `seq` (`Release`).
    fn end_publish(&self, s: u64, table: &FinalsTable) {
        let [streamed, wc] = table.classes;
        self.streamed_count.store(streamed.count, Relaxed);
        self.streamed_min.store(streamed.min, Relaxed);
        self.streamed_max.store(streamed.max, Relaxed);
        self.wc_count.store(wc.count, Relaxed);
        self.wc_min.store(wc.min, Relaxed);
        self.wc_max.store(wc.max, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    #[inline]
    fn snapshot(&self) -> Option<[ClassBounds; 2]> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        // Payload loads stay `Relaxed` so hot probes avoid 6 acquire loads on
        // weak architectures; the trailing `fence(Acquire)` pairs with
        // `begin_publish`'s `fence(Release)` (Boehm 2012 §4 / C++11
        // `[atomics.fences]`) before the final `seq.load(Acquire)` re-check.
        let streamed = ClassBounds {
            count: self.streamed_count.load(Relaxed),
            min: self.streamed_min.load(Relaxed),
            max: self.streamed_max.load(Relaxed),
        };
        let wc = ClassBounds {
            count: self.wc_count.load(Relaxed),
            min: self.wc_min.load(Relaxed),
            max: self.wc_max.load(Relaxed),
        };
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some([streamed, wc])
    }
}

struct FinalsIndex {
    table: RwLock<FinalsTable>,
    fast: FinalsFast,
}

impl FinalsIndex {
    const fn new() -> Self {
        Self {
            table: RwLock::new(FinalsTable::new()),
            fast: FinalsFast::new(),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, FinalsTable> {
        self.table.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, FinalsTable> {
        self.table.write().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn may_meet(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        let Some([streamed, wc]) = self.fast.snapshot() else {
            return true;
        };
        (streamed.count > 0 && from < streamed.max && to > streamed.min)
            || (wc.count > 0 && from < wc.max && to > wc.min)
    }

    #[inline]
    fn may_have_origin_at_or_after(&self, class: Class, origin: usize) -> bool {
        let Some(classes) = self.fast.snapshot() else {
            return true;
        };
        let c = classes[class as usize];
        c.count > 0 && origin <= c.max
    }

    fn insert_replacing(&self, entry: Arc<Final>) -> Vec<Arc<Final>> {
        let mut table = self.write();
        let s = self.fast.begin_publish();
        let gone = table.insert_replacing(entry);
        self.fast.end_publish(s, &table);
        gone
    }

    fn remove_overlapping(&self, from: usize, to: usize) -> Vec<Arc<Final>> {
        let mut table = self.write();
        if !has_overlapping(&table.map, from, to) {
            return Vec::new();
        }
        let s = self.fast.begin_publish();
        let gone = table.remove_overlapping(from, to);
        self.fast.end_publish(s, &table);
        gone
    }

    fn remove_origin(&self, class: Class, origin: usize) -> Vec<Arc<Final>> {
        if !self.may_have_origin_at_or_after(class, origin) {
            return Vec::new();
        }
        // Allocator/contiguity invariant (unchanged from original `end_origin`):
        // each `(class, origin)` owns a disjoint chunk `[origin, origin + len)`,
        // and the two classes occupy disjoint address spaces (`Streamed` arena
        // vs `WcHeap`), so all live entries belonging to `(class, origin)` are
        // strictly contiguous in `map` beginning at the first key `>= origin`.
        if !self
            .read()
            .map
            .range(origin..)
            .next()
            .is_some_and(|(_, f)| f.class == class && f.origin == origin)
        {
            return Vec::new();
        }
        let mut table = self.write();
        if !table
            .map
            .range(origin..)
            .next()
            .is_some_and(|(_, f)| f.class == class && f.origin == origin)
        {
            return Vec::new();
        }
        let s = self.fast.begin_publish();
        let gone = table.remove_origin(class, origin);
        self.fast.end_publish(s, &table);
        gone
    }
}

/// Final ranges by start; they never overlap.
static FINALS: FinalsIndex = FinalsIndex::new();
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn finals() -> std::sync::RwLockReadGuard<'static, FinalsTable> {
    FINALS.read()
}

/// Whether `[from, to)` may share a byte with a final range. No lock.
#[inline]
pub(crate) fn touches(from: usize, to: usize) -> bool {
    FINALS.may_meet(from, to)
}

/// Whether `map` contains any final range sharing a byte with `[from, to)`.
#[inline]
fn has_overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> bool {
    map.range(..to).next_back().is_some_and(|(_, f)| f.end > from)
}

/// The final ranges sharing a byte with `[from, to)`, in address order.
fn overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<Arc<Final>> {
    // Ranges do not overlap, so their ends rise with their starts.
    let mut v: Vec<Arc<Final>> =
        map.range(..to).rev().take_while(|(_, f)| f.end > from).map(|(_, f)| f.clone()).collect();
    v.reverse();
    v
}

/// [`overlapping`] as each range's start, end and generation, the fields
/// of a final range, which never change.
fn overlapping_spans(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<(usize, usize, u64)> {
    let mut v: Vec<(usize, usize, u64)> =
        map.range(..to).rev().take_while(|(_, f)| f.end > from).map(|(_, f)| (f.start, f.end, f.generation)).collect();
    v.reverse();
    v
}

/// Ends the final ranges sharing a byte with `[from, to)`; the write lock
/// only if there are any.
pub(crate) fn end(from: usize, to: usize) {
    if !touches(from, to) {
        return;
    }
    if !has_overlapping(&finals().map, from, to) {
        return;
    }
    FINALS.remove_overlapping(from, to);
}

/// Ends the final ranges of `class` whose origin is `origin`, from `origin`
/// on in address order (a buffer's: they lie in its allocation, which
/// starts at its origin and holds no other buffer's).
pub(crate) fn end_origin(class: Class, origin: usize) {
    FINALS.remove_origin(class, origin);
}

/// `[start, end)` is final from now on, of `class`, with a new generation,
/// in place of any final range it overlaps. Returns the range's generation.
pub(crate) fn make(class: Class, start: usize, end: usize, origin: usize) -> u64 {
    let generation = GENERATION.fetch_add(1, Relaxed);
    let entry = Arc::new(Final {
        start,
        end,
        generation,
        class,
        origin,
    });
    FINALS.insert_replacing(entry);
    generation
}

/// A write of ours into title memory `[at, at + len)` is about to be made
/// (`crate::watch`: `writing`, `our_write`, `opening`; `crate::host`'s
/// title copies); `copy_back`: it puts what shaders wrote back. What is
/// final there stops being so: the write watch and the guards see the
/// write, as everywhere else. Addresses in the streaming pager's window A
/// are found at their window-B address too.
pub(crate) fn written(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let to = at.saturating_add(len);
    end(at, to);
    if let Some(bound) = crate::streamed::alias(at) {
        end(bound, bound.saturating_add(len));
    }
}

/// What a host copy holds of final ranges: per range (by start), its
/// generation and the parts of it copied at that generation, in order and
/// apart.
#[derive(Default)]
pub(crate) struct Held(Mutex<BTreeMap<usize, (u64, Vec<(usize, usize)>)>>);

impl Held {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, (u64, Vec<(usize, usize)>)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `[a, b)` of the final range at `start` is in the copy now, at
    /// `generation`, the range's.
    fn mark(&self, start: usize, generation: u64, a: usize, b: usize) {
        let mut held = self.lock();
        let entry = held.entry(start).or_insert_with(|| (generation, Vec::new()));
        if entry.0 != generation {
            // Another generation took the entry meanwhile: what was copied
            // here is not its bytes.
            return;
        }
        merge_interval(&mut entry.1, a, b);
    }
}

/// Inserts `[a, b)` into a sorted, disjoint interval list and coalesces any
/// touching or overlapping runs in place without extra heap allocation.
fn merge_interval(parts: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    if parts.is_empty() {
        parts.push((a, b));
        return;
    }
    // Common sequential fast path: appending at or past the last interval.
    if let Some(last) = parts.last_mut()
        && a >= last.0
    {
        if a <= last.1 {
            last.1 = last.1.max(b);
        } else {
            parts.push((a, b));
        }
        return;
    }
    // The parts `[a, b)` meets or touches are a run, from the first that
    // ends at or past `a`: they become one.
    let at = parts.partition_point(|p| p.1 < a);
    let (mut lo, mut hi) = (a, b);
    let mut end = at;
    while end < parts.len() && parts[end].0 <= hi {
        (lo, hi) = (lo.min(parts[end].0), hi.max(parts[end].1));
        end += 1;
    }
    parts.splice(at..end, [(lo, hi)]);
}

/// `[a, b)` without `parts` (in order, apart), given to `out` in order.
fn missing(parts: &[(usize, usize)], a: usize, b: usize, mut out: impl FnMut(usize, usize)) {
    let mut at = a;
    for &(x, y) in parts {
        if y <= at {
            continue;
        }
        if x >= b {
            break;
        }
        if x > at {
            out(at, x);
        }
        at = at.max(y);
        if at >= b {
            break;
        }
    }
    if at < b {
        out(at, b);
    }
}

/// Brings `[from, to)` of a host copy up to date as far as final ranges
/// go: the parts of final ranges the copy does not hold at their current
/// generation are copied with `copy` (from title memory into the copy,
/// returning the bytes it counts) and noted in `held`; the parts it holds
/// are left alone, nothing asked. Returns the parts outside final ranges,
/// in order, for the caller to bring up to date as before, and what `copy`
/// returned in all. `None` if no final range meets `[from, to)`: nothing
/// was done.
pub(crate) fn refresh(
    held: &Held,
    from: usize,
    to: usize,
    mut copy: impl FnMut(usize, usize) -> usize,
) -> Option<(Vec<(usize, usize)>, usize)> {
    if !touches(from, to) {
        return None;
    }
    let finals = overlapping_spans(&finals().map, from, to);
    if finals.is_empty() {
        return None;
    }
    let mut plain = Vec::new();
    // What to copy: a part, and the start and generation of its range.
    let mut upload: Vec<(usize, usize, usize, u64)> = Vec::new();
    {
        let mut h = held.lock();
        // Entries of ranges no longer final, inside what is asked: gone.
        // (Those outside are left alone.)
        let dead: Vec<usize> = h
            .range(from..to.max(from))
            .filter(|&(&start, &(generation, _))| !finals.iter().any(|&(s, _, g)| s == start && g == generation))
            .map(|(&start, _)| start)
            .collect();
        for start in dead {
            h.remove(&start);
        }
        let mut at = from;
        for &(start, end, generation) in &finals {
            let (a, b) = (start.max(from), end.min(to));
            if at < a {
                plain.push((at, a));
            }
            let entry = h.entry(start).or_insert_with(|| (generation, Vec::new()));
            if entry.0 != generation {
                *entry = (generation, Vec::new());
            }
            missing(&entry.1, a, b, |x, y| upload.push((x, y, start, generation)));
            at = b;
        }
        if at < to {
            plain.push((at, to));
        }
    }
    let mut copied = 0;
    for &(a, b, start, generation) in &upload {
        copied += copy(a, b);
        held.mark(start, generation, a, b);
    }
    Some((plain, copied))
}

