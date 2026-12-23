//! The title's reservations of memory, with the labels the title gave them.
//!
//! On the console every reservation says who may touch the memory:
//! `XMemVirtualAlloc`'s flags name the processors that reach it (CPU, GPU or
//! both) and its protection carries, above the host's bits, the GPU's access
//! (none, read-only, read-write), write-combining and coherence. The host has
//! no such bits and `larp_hle` drops them when it makes the reservation;
//! this table keeps them, by address.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}, fence};

struct Region {
    base: usize,
    len: usize,
    /// The allocation type, XMem flags and protection as the title passed
    /// them.
    kind: u32,
    flags: u64,
    protect: u32,
}

static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());

/// The title's alias pool is owned by the GPU: its host copies are the
/// only holders of its bytes.
///
/// The pool is the reservation `xmem_aliaspool_reserve_va` makes for the
/// render targets and pass-lifetime buffers of the alias groups; the
/// placer maps the same physical pages under resources whose pass ranges
/// do not overlap. No CPU write or read of a pool resource's bytes is in
/// the title's code, and no resource there gets initial data.
/// Mirrored like other title memory, every
/// copy-back into one resource's range marked the pages of every resource
/// sharing them as written, and the next refresh of each read them again,
/// with no write of the title's there.
///
/// A host copy of a range wholly in the pool is a buffer in the card's
/// memory with no CPU side: it is never refreshed from title memory,
/// shader writes to it are not snapshotted, compared or put back, and the
/// title's GPU copies to or from it are done on the card between host
/// copies (`crate::list`).
///
/// How the title reserves its alias pool: `XMemVirtualAlloc(0, size,
/// MEM_RESERVE | 64 KiB pages, 0x23, 0x2404)` (`xmem_aliaspool_reserve_va`
/// 0x145EB1FA0, its only call). Of the title's 23 calls of
/// `XMemVirtualAlloc` no other passes these three: the pager's pool view
/// reserves with 0x23 and 0x2004 (GPU read-write, not write-combined), the
/// write-combined heap and the graphics heap's region 3 commit, and the
/// latter with flags 0x27. Write-combined, GPU read-write memory that only
/// physical pages ever back.
const POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

/// Who made a range of [`OWNED`] the GPU's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Owner {
    /// An alias pool reservation.
    Pool,
    /// A buffer of the write-combined heap taken from its creation to its
    /// release (`crate::wcheap`).
    Taken,
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's), paired
/// with O(1)-maintained per-owner bounds published through a seqlock.
struct OwnedTable {
    map: BTreeMap<usize, (usize, Owner)>,
    pool_count: usize,
    pool_min: usize,
    pool_max: usize,
    taken_count: usize,
    taken_min: usize,
    taken_max: usize,
}

impl OwnedTable {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            pool_count: 0,
            pool_min: usize::MAX,
            pool_max: 0,
            taken_count: 0,
            taken_min: usize::MAX,
            taken_max: 0,
        }
    }

    fn insert_taken(&mut self, start: usize, end: usize) -> bool {
        if meeting(&self.map, start, end).next().is_some() {
            return false;
        }
        self.map.insert(start, (end, Owner::Taken));
        self.taken_count += 1;
        self.taken_min = self.taken_min.min(start);
        self.taken_max = self.taken_max.max(end);
        true
    }

    fn remove_taken(&mut self, start: usize) -> Option<usize> {
        let Some(&(end, Owner::Taken)) = self.map.get(&start) else {
            return None;
        };
        self.map.remove(&start);
        self.taken_count -= 1;
        if self.taken_count == 0 {
            self.taken_min = usize::MAX;
            self.taken_max = 0;
        } else {
            // Ranges in `map` are strictly disjoint (`start < end`), so both
            // starts and ends increase monotonically in key order.
            if start == self.taken_min {
                self.taken_min = self
                    .map
                    .iter()
                    .find(|(_, v)| v.1 == Owner::Taken)
                    .map_or(usize::MAX, |(&s, _)| s);
            }
            if end == self.taken_max {
                self.taken_max = self
                    .map
                    .iter()
                    .rev()
                    .find(|(_, v)| v.1 == Owner::Taken)
                    .map_or(0, |(_, v)| v.0);
            }
        }
        Some(end)
    }

    fn recompute_bounds(&mut self) {
        self.pool_count = 0;
        self.pool_min = usize::MAX;
        self.pool_max = 0;
        self.taken_count = 0;
        self.taken_min = usize::MAX;
        self.taken_max = 0;
        for (&start, &(end, owner)) in &self.map {
            match owner {
                Owner::Pool => {
                    self.pool_count += 1;
                    self.pool_min = self.pool_min.min(start);
                    self.pool_max = self.pool_max.max(end);
                }
                Owner::Taken => {
                    self.taken_count += 1;
                    self.taken_min = self.taken_min.min(start);
                    self.taken_max = self.taken_max.max(end);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct OwnedSnapshot {
    seq: u64,
    pool_count: usize,
    pool_min: usize,
    pool_max: usize,
    taken_count: usize,
    taken_min: usize,
    taken_max: usize,
}

/// Cache-line-isolated seqlock summary of [`OwnedTable`].
///
/// Writers hold `OwnedIndex::table.write()`, so publishers are strictly
/// serialized. Readers take zero locks and zero atomic RMWs for the common
/// cases (single alias pool, zero/single taken buffer, or any query outside
/// the live pool/taken bounding boxes), falling back to `table.read()` only
/// when an address falls inside a multi-entry range or during a concurrent
/// update.
#[repr(align(64))]
struct OwnedFast {
    seq: AtomicU64,
    pool_count: AtomicUsize,
    pool_min: AtomicUsize,
    pool_max: AtomicUsize,
    taken_count: AtomicUsize,
    taken_min: AtomicUsize,
    taken_max: AtomicUsize,
}

impl OwnedFast {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            pool_count: AtomicUsize::new(0),
            pool_min: AtomicUsize::new(usize::MAX),
            pool_max: AtomicUsize::new(0),
            taken_count: AtomicUsize::new(0),
            taken_min: AtomicUsize::new(usize::MAX),
            taken_max: AtomicUsize::new(0),
        }
    }

    fn publish(&self, table: &OwnedTable) {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        self.pool_count.store(table.pool_count, Relaxed);
        self.pool_min.store(table.pool_min, Relaxed);
        self.pool_max.store(table.pool_max, Relaxed);
        self.taken_count.store(table.taken_count, Relaxed);
        self.taken_min.store(table.taken_min, Relaxed);
        self.taken_max.store(table.taken_max, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    #[inline]
    fn snapshot(&self) -> Option<OwnedSnapshot> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let snap = OwnedSnapshot {
            seq: s1,
            pool_count: self.pool_count.load(Relaxed),
            pool_min: self.pool_min.load(Relaxed),
            pool_max: self.pool_max.load(Relaxed),
            taken_count: self.taken_count.load(Relaxed),
            taken_min: self.taken_min.load(Relaxed),
            taken_max: self.taken_max.load(Relaxed),
        };
        // Boehm (2012) §4: `fence(Acquire)` pairs with the writer's `fence(Release)`
        // after the odd `seq` store so relaxed payload loads cannot sink past the
        // re-check; `Acquire` on the final `seq` load strengthens the check cleanly.
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(snap)
    }
}

struct OwnedIndex {
    table: RwLock<OwnedTable>,
    fast: OwnedFast,
}

/// The last owned range starting below a query's end, as a thread found it
/// in the table published as `seq`: `[start, end)`, its owner, and `through`,
/// the highest query end it was found for or its own end, whichever is
/// higher. The ranges do not overlap, so it is the last range starting
/// below any end in `(start, through]`: no other starts in that span. It
/// answers whether a query is in a range, meets one, or meets a taken one.
#[derive(Clone, Copy)]
struct Predecessor {
    seq: u64,
    start: usize,
    end: usize,
    through: usize,
    owner: Owner,
}

thread_local! {
    /// This thread's last [`Predecessor`] in [`OWNED`]: the next query of
    /// the same buffer (the same draw's or copy's addresses, asked again and
    /// again) is answered without the table's lock and search.
    static LAST_OWNED: std::cell::Cell<Option<Predecessor>> = const { std::cell::Cell::new(None) };
}

impl OwnedIndex {
    const fn new() -> Self {
        Self {
            table: RwLock::new(OwnedTable::new()),
            fast: OwnedFast::new(),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, OwnedTable> {
        self.table.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, OwnedTable> {
        self.table.write().unwrap_or_else(|e| e.into_inner())
    }

    /// The last range starting below `end` in the table published as
    /// `seq` ([`Predecessor`]): this thread's last one if it still answers,
    /// else looked up. None: no range starts below `end`, or the table
    /// changed since `seq` (the exact lookup answers then).
    #[inline]
    fn predecessor(&self, seq: u64, end: usize) -> Option<Predecessor> {
        LAST_OWNED.with(|last| {
            if let Some(p) = last.get()
                && p.seq == seq
                && p.start < end
                && end <= p.through
            {
                return Some(p);
            }
            let table = self.read();
            if self.fast.seq.load(Relaxed) != seq {
                return None;
            }
            let (&start, &(range_end, owner)) = table.map.range(..end).next_back()?;
            let p = Predecessor { seq, start, end: range_end, through: end.max(range_end), owner };
            last.set(Some(p));
            Some(p)
        })
    }

    #[inline]
    fn owned(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.pool_count == 1 && snap.pool_min <= at && end <= snap.pool_max {
                return true;
            }
            if snap.taken_count == 1 && snap.taken_min <= at && end <= snap.taken_max {
                return true;
            }
            let maybe_pool = snap.pool_count > 1 && snap.pool_min <= at && end <= snap.pool_max;
            let maybe_taken = snap.taken_count > 1 && snap.taken_min <= at && end <= snap.taken_max;
            if !maybe_pool && !maybe_taken {
                return false;
            }
            if let Some(p) = self.predecessor(snap.seq, end) {
                return p.start <= at && end <= p.end;
            }
        }
        self.read().map.range(..=at).next_back().is_some_and(|(_, v)| end <= v.0)
    }

    #[inline]
    fn touches_owned(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.pool_count == 1 && snap.pool_min < end && at < snap.pool_max {
                return true;
            }
            if snap.taken_count == 1 && snap.taken_min < end && at < snap.taken_max {
                return true;
            }
            let maybe_pool = snap.pool_count > 1 && snap.pool_min < end && at < snap.pool_max;
            let maybe_taken = snap.taken_count > 1 && snap.taken_min < end && at < snap.taken_max;
            if !maybe_pool && !maybe_taken {
                return false;
            }
            if let Some(p) = self.predecessor(snap.seq, end) {
                return at < p.end;
            }
        }
        meeting(&self.read().map, at, end).next().is_some()
    }

    #[inline]
    fn touches_taken(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.taken_count == 0 || !(snap.taken_min < end && at < snap.taken_max) {
                return false;
            }
            if snap.taken_count == 1 {
                return true;
            }
            if let Some(p) = self.predecessor(snap.seq, end) {
                if p.owner == Owner::Taken {
                    return at < p.end;
                }
                // A pool range from at or below `at`: nothing below it
                // reaches `at`. One starting above `at` may have a taken
                // range below it that does.
                if p.start <= at {
                    return false;
                }
            }
        }
        meeting(&self.read().map, at, end).any(|r| r.2 == Owner::Taken)
    }

    #[inline]
    fn in_taken(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some(snap) = self.fast.snapshot() {
            if snap.taken_count == 0 || !(snap.taken_min <= at && end <= snap.taken_max) {
                return false;
            }
            if snap.taken_count == 1 {
                return true;
            }
            if let Some(p) = self.predecessor(snap.seq, end) {
                return p.owner == Owner::Taken && p.start <= at && end <= p.end;
            }
        }
        self.read()
            .map
            .range(..=at)
            .next_back()
            .is_some_and(|(_, v)| end <= v.0 && v.1 == Owner::Taken)
    }
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's). They do
/// not overlap, so the range an address lies in is the last one starting
/// at or below it: a lookup by address, however many buffers are taken.
/// The alias pool's reservation alive: the title gives a pool back with
/// `VirtualFree`, which we do not see; its next pool's reservation, or
/// another reservation over its addresses, is what says it is gone
/// ([`reserved`]). Taken buffers come and
/// go with the title's creation and release ([`take`], [`untake`]).
static OWNED: OwnedIndex = OwnedIndex::new();

/// The ranges of `map` sharing a byte with `[at, end)`, highest first.
fn meeting(map: &BTreeMap<usize, (usize, Owner)>, at: usize, end: usize) -> impl Iterator<Item = (usize, usize, Owner)> + '_ {
    map.range(..end).rev().take_while(move |(_, v)| v.0 > at).map(|(&s, &(e, o))| (s, e, o))
}

/// How the title reserves its write-combined heap: `XMemVirtualAlloc(0,
/// size, MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)` (memtype
/// 2, 0x141E1D4D6, its only call; `xmem_alloc_from_wc_heap` allocates from
/// it). Of the title's 23 calls of `XMemVirtualAlloc` no other passes these
/// three: the coherent heaps pass 0x183 and 0x22004, the nocache arena 64
/// KiB pages and 0x42404, the depth targets' private allocations 0x2004,
/// the alias pool 64 KiB pages and 0x23. CPU write-combined, GPU
/// read-write memory that the title's buffers with cpu_kind 0/1 are
/// allocated from (`crate::wcheap`).
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// Lock-free append-only table of `[base, end)` ranges.
///
/// The title reserves only a handful of heaps (one write-combined, a few
/// coherent and committed) and keeps them for the whole run. Up to `INLINE`
/// ranges live in atomic `(base, end)` slots published by a single `Release`
/// store to `count`, so hot queries (`in_wc_heap`, `meets_wc_heap`,
/// `in_coherent`, `in_committed_heap`) take zero locks and zero atomic RMWs.
/// Any further ranges spill into `overflow`.
struct RangeSet<const INLINE: usize> {
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); INLINE],
    overflow: RwLock<Vec<(usize, usize)>>,
}

impl<const INLINE: usize> RangeSet<INLINE> {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; INLINE],
            overflow: RwLock::new(Vec::new()),
        }
    }

    /// Inserts `[base, base + len)` unless an existing range already covers it.
    /// Returns `true` if a new entry was added.
    fn add(&self, base: usize, len: usize) -> bool {
        let end = base.saturating_add(len);
        let mut overflow = self.overflow.write().unwrap_or_else(|e| e.into_inner());
        let count = self.count.load(Relaxed);
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= base && end <= e {
                return false;
            }
        }
        if overflow.iter().any(|&(b, e)| b <= base && end <= e) {
            return false;
        }
        if count < INLINE {
            self.slots[count].0.store(base, Relaxed);
            self.slots[count].1.store(end, Relaxed);
            self.count.store(count + 1, Release);
        } else {
            overflow.push((base, end));
            self.count.store(count + 1, Release);
        }
        true
    }

    /// Whether all of `[at, at + len)` lies inside one range; `len == 0` asks
    /// about the single byte at `at`.
    #[inline]
    fn contains(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= at && end <= e {
                return true;
            }
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b <= at && end <= e)
    }

    /// Whether any byte of `[at, at + len)` lies inside a range; `len == 0`
    /// asks about the single byte at `at`.
    #[inline]
    fn meets(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < end && at < e {
                return true;
            }
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b < end && at < e)
    }
}

/// Inline capacity for [`WC_HEAPS`], [`COHERENT`], [`COMMITTED`],
/// [`EXEC_READ_FAST`] and [`GRAPHICS_HEAP_FAST`].
const HEAP_INLINE: usize = 8;

/// Lock-free seqlock snapshot of up to `INLINE` `[start, end)` ranges,
/// published under `REGIONS.write()` whenever [`reserved`] mutates the table.
///
/// When `count <= INLINE`, hot readers (`in_execute_read`, `in_graphics_heap`,
/// `graphics_heap`) answer with zero locks, zero atomic RMWs and zero
/// allocations. Any layout that exceeds `INLINE` (or nests a smaller or
/// equal-sized reservation inside an execute-read reservation) sets `count` to
/// `usize::MAX` so readers fall back to `REGIONS.read()`.
#[repr(align(64))]
struct RangeSnapshot<const INLINE: usize> {
    seq: AtomicU64,
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); INLINE],
}

impl<const INLINE: usize> RangeSnapshot<INLINE> {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; INLINE],
        }
    }

    /// Publishes `ranges`, or marks overflow (`None` or `len > INLINE`) so
    /// readers take the slow path. Caller MUST serialize writers (`REGIONS.write()`).
    fn publish(&self, ranges: Option<&[(usize, usize)]>) {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        match ranges {
            Some(slice) if slice.len() <= INLINE => {
                for (i, &(start, end)) in slice.iter().enumerate() {
                    self.slots[i].0.store(start, Relaxed);
                    self.slots[i].1.store(end, Relaxed);
                }
                self.count.store(slice.len(), Relaxed);
            }
            _ => {
                self.count.store(usize::MAX, Relaxed);
            }
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Whether `[at, end)` lies inside one published range, or `None` if a
    /// concurrent publish or overflow requires the `REGIONS.read()` fallback.
    #[inline]
    fn contains_range(&self, at: usize, end: usize, require_at_lt_end: bool) -> Option<bool> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let count = self.count.load(Relaxed);
        if count > INLINE {
            return None;
        }
        let mut hit = false;
        for i in 0..count {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= at && end <= e && (!require_at_lt_end || at < e) {
                hit = true;
                break;
            }
        }
        // Boehm (2012) §4: `fence(Acquire)` pairs with the writer's `fence(Release)`
        // after the odd `seq` store so relaxed payload loads cannot sink past the
        // re-check; `Acquire` on the final `seq` load strengthens the check cleanly.
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(hit)
    }

    /// Copies the published ranges as `(u64, u64)`, or `None` on overflow /
    /// concurrent publish.
    fn copy_u64(&self) -> Option<Vec<(u64, u64)>> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let count = self.count.load(Relaxed);
        if count > INLINE {
            return None;
        }
        let mut out = [(0u64, 0u64); INLINE];
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            *dst = (self.slots[i].0.load(Relaxed) as u64, self.slots[i].1.load(Relaxed) as u64);
        }
        // Boehm (2012) §4: `fence(Acquire)` pairs with the writer's `fence(Release)`
        // after the odd `seq` store so relaxed payload loads cannot sink past the
        // re-check; `Acquire` on the final `seq` load strengthens the check cleanly.
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(out[..count].to_vec())
    }
}

/// Lock-free snapshot of unshadowed [`GPU_EXECUTE_READ`] reservations.
static EXEC_READ_FAST: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();

/// Lock-free snapshot of merged [`GRAPHICS_HEAP`] address runs.
static GRAPHICS_HEAP_FAST: RangeSnapshot<HEAP_INLINE> = RangeSnapshot::new();

/// The write-combined heap's reservations.
static WC_HEAPS: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in the write-combined heap's
/// reservation; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.contains(at, len)
}

/// Whether any of `[at, at + len)` lies in the write-combined heap.
#[inline]
pub(crate) fn meets_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.meets(at, len)
}

/// Whether these arguments of `XMemVirtualAlloc` are the write-combined
/// heap's ([`WC_HEAP`]).
pub(crate) fn is_wc_heap(kind: u32, flags: u64, protect: u32) -> bool {
    (kind, flags, protect) == WC_HEAP
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's.
fn wc_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if (kind, flags, protect) != WC_HEAP {
        return;
    }
    WC_HEAPS.add(base, len);
}

/// The console's "GPU coherent" label in a reservation's protection. The
/// title's coherent heaps (memtypes 0, 4 and 5, its general heap) are made
/// with flags 0x183 and protection 0x22004; buffers with cpu_kind 2 or 3
/// are allocated from them.
const GPU_COHERENT: u32 = 0x2_0000;

/// The reservations whose protection carries [`GPU_COHERENT`].
static COHERENT: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// coherent; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_coherent(at: usize, len: usize) -> bool {
    COHERENT.contains(at, len)
}

/// A reservation of `[base, base + len)` with protection `protect`: noted
/// if it is labelled GPU coherent.
fn coherent(base: usize, len: usize, protect: u32) {
    if protect & GPU_COHERENT == 0 {
        return;
    }
    COHERENT.add(base, len);
}

/// The title's heaps committed at their reservation: the write-combined
/// heap and the coherent heaps, each made by one call that reserves and
/// commits it read-write (memtype 2,
/// and memtypes 0, 4 and 5, "commit 2 MB"). The runtime answers such a call
/// with plain committed memory and maps no view into it, the title has no
/// call that changes a protection, and it frees them only as it ends: their
/// bytes are readable for the run (`crate::safecopy::read`). The
/// write-combined heap committed as it is used (`crate::wcdemand`) stays
/// one of them: a read outside a live allocation commits its page.
static COMMITTED: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one of the title's heaps
/// committed at their reservation; a `len` of 0 asks about the byte at
/// `at`.
#[inline]
pub(crate) fn in_committed_heap(at: usize, len: usize) -> bool {
    COMMITTED.contains(at, len)
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's or one labelled GPU coherent, and the call
/// commits it readable and writable.
fn committed_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READWRITE: u32 = 4;
    let heap = (kind, flags, protect) == WC_HEAP || protect & GPU_COHERENT != 0;
    if !heap || kind & MEM_COMMIT == 0 || protect & 0xff != PAGE_READWRITE {
        return;
    }
    COMMITTED.add(base, len);
}

/// Whether all of `[at, at + len)` is memory the GPU owns;
/// a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn owned(at: usize, len: usize) -> bool {
    OWNED.owned(at, len)
}

/// Whether any of `[at, at + len)` is memory the GPU owns.
#[inline]
pub(crate) fn touches_owned(at: usize, len: usize) -> bool {
    OWNED.touches_owned(at, len)
}

/// Whether any of `[at, at + len)` lies in a taken buffer
/// (`crate::wcheap`): a read of title memory there reads bytes the GPU no
/// longer keeps in it. Lock-free when no buffer is taken or `[at, at + len)`
/// lies outside the live taken-buffer span.
#[inline]
pub(crate) fn touches_taken(at: usize, len: usize) -> bool {
    OWNED.touches_taken(at, len)
}

/// The window `[start, start + len)` of title memory for an ask of `[address, end)` inside it,
/// cut down to the largest part around the ask that holds no byte of a taken buffer, its bounds
/// on 64 KiB (a window's copy is a buffer of whole 64 KiB): (start, bytes). None: the window
/// meets no taken buffer, the ask itself reaches into one, or no such bounds hold the ask (the
/// window stays as it is).
pub(crate) fn clamp_outside_taken(address: usize, end: usize, start: usize, len: usize) -> Option<(usize, usize)> {
    if address >= end || !OWNED.touches_taken(start, len) {
        return None;
    }
    let window_end = start.checked_add(len)?;
    let owned = OWNED.read();
    let (mut low, mut high) = (start, window_end);
    let mut met = false;
    for (s, e, owner) in meeting(&owned.map, start, window_end) {
        if owner != Owner::Taken {
            continue;
        }
        met = true;
        if e <= address {
            low = low.max(e);
        } else if s >= end {
            high = high.min(s);
        } else {
            return None;
        }
    }
    if !met {
        return None;
    }
    const GRID: usize = 64 << 10;
    let from = low.checked_next_multiple_of(GRID)?;
    let to = high & !(GRID - 1);
    (from <= address && to >= end).then_some((from, to - from))
}

/// Whether all of `[at, at + len)` lies in one taken buffer.
#[inline]
pub(crate) fn in_taken(at: usize, len: usize) -> bool {
    OWNED.in_taken(at, len)
}

/// The buffer at `[start, start + len)` of the write-combined heap is the
/// GPU's from now on (`crate::wcheap`). False, and nothing changes, if any
/// of it is the GPU's already.
pub(crate) fn take(start: usize, len: usize) -> bool {
    let Some(end) = start.checked_add(len).filter(|_| len > 0) else { return false };
    let mut owned = OWNED.write();
    if !owned.insert_taken(start, end) {
        return false;
    }
    OWNED.fast.publish(&owned);
    true
}

/// The taken buffer at `start` is no longer the GPU's (its release, or a
/// creation that failed). False if none was taken there.
pub(crate) fn untake(start: usize) -> bool {
    let mut owned = OWNED.write();
    if owned.remove_taken(start).is_none() {
        return false;
    }
    OWNED.fast.publish(&owned);
    true
}

/// The owned ranges as they change with a reservation of `[base, base +
/// len)`: added if it is the pool's, else, where we chose the address (not
/// a part of a reservation the title placed itself), cut out of the pool's
/// ranges: the pool that held those addresses was given back. Taken buffers
/// lie in the write-combined heap, which is never given back.
fn own(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if title_placed && (kind, flags, protect) != POOL {
        return;
    }
    let mut owned = OWNED.write();
    let end = base.saturating_add(len);
    let mut changed = false;
    if (kind, flags, protect) == POOL {
        let held = owned.map.range(..=base).next_back().is_some_and(|(_, v)| end <= v.0);
        if !held {
            // One pool at a time: the title releases the whole pool before
            // it reserves the next (a frame reset, a rebuild), so the
            // ranges of an earlier one are free addresses by now.
            let gone: Vec<(usize, usize)> =
                owned.map.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&b, v)| (b, v.0)).collect();
            for (b, _) in gone {
                owned.map.remove(&b);
            }
            owned.map.insert(base, (end, Owner::Pool));
            changed = true;
        }
    } else if owned.pool_count > 0 {
        let cut: Vec<(usize, usize)> =
            meeting(&owned.map, base, end).filter(|r| r.2 == Owner::Pool).map(|r| (r.0, r.1)).collect();
        for (b, e) in cut {
            owned.map.remove(&b);
            if b < base {
                owned.map.insert(b, (base, Owner::Pool));
            }
            if end < e {
                owned.map.insert(end, (e, Owner::Pool));
            }
            changed = true;
        }
    }
    if changed {
        owned.recompute_bounds();
        OWNED.fast.publish(&owned);
    }
}

/// Rebuilds `snapshot` from `regions` for [`in_execute_read`].
fn publish_exec_read<const INLINE: usize>(snapshot: &RangeSnapshot<INLINE>, regions: &[Region]) {
    let mut out = [(0usize, 0usize); INLINE];
    let mut n = 0usize;
    for (idx, h) in regions.iter().enumerate() {
        if h.protect & GPU_EXECUTE_READ == 0 {
            continue;
        }
        let h_end = h.base.saturating_add(h.len);
        // Fast path is exact when no other reservation of smaller or equal
        // length overlaps `h`; otherwise fall back to the full `REGIONS` scan.
        let shadowed = regions.iter().enumerate().any(|(j, r)| {
            j != idx
                && r.len <= h.len
                && r.base < h_end
                && h.base < r.base.saturating_add(r.len)
        });
        if shadowed || n == INLINE {
            snapshot.publish(None);
            return;
        }
        out[n] = (h.base, h_end);
        n += 1;
    }
    snapshot.publish(Some(&out[..n]));
}

/// Rebuilds `snapshot` from `regions` for [`in_graphics_heap`] and [`graphics_heap`].
fn publish_graphics_heap<const INLINE: usize>(snapshot: &RangeSnapshot<INLINE>, regions: &[Region]) {
    let mut raw: Vec<(usize, usize)> = regions
        .iter()
        .filter(|r| r.flags == GRAPHICS_HEAP)
        .map(|r| (r.base, r.base.saturating_add(r.len)))
        .collect();
    raw.sort_unstable();
    let mut runs = [(0usize, 0usize); INLINE];
    let mut n = 0usize;
    for (start, end) in raw {
        if n > 0 && start <= runs[n - 1].1 {
            runs[n - 1].1 = runs[n - 1].1.max(end);
        } else if n < INLINE {
            runs[n] = (start, end);
            n += 1;
        } else {
            snapshot.publish(None);
            return;
        }
    }
    snapshot.publish(Some(&runs[..n]));
}

/// The title reserved `[base, base + len)` with these arguments of
/// `XMemVirtualAlloc`. A reservation inside an earlier one (the parts of a
/// placeholder the title split, each with its own protection) is kept beside
/// it: an address belongs to the smallest reservation that holds it.
/// `title_placed`: the title gave the address (a part of a reservation of
/// its own), we did not choose it.
pub fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if len == 0 {
        return;
    }
    own(base, len, kind, flags, protect, title_placed);
    wc_heap(base, len, kind, flags, protect);
    coherent(base, len, protect);
    committed_heap(base, len, kind, flags, protect);
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = regions.iter_mut().find(|r| r.base == base && r.len == len) {
        (r.kind, r.flags, r.protect) = (kind, flags, protect);
    } else {
        regions.push(Region {
            base,
            len,
            kind,
            flags,
            protect,
        });
    }
    publish_exec_read(&EXEC_READ_FAST, &regions);
    publish_graphics_heap(&GRAPHICS_HEAP_FAST, &regions);
    // Last: what a reader keeps under the new count is the new table's.
    RESERVED.fetch_add(1, Release);
}

fn smallest(regions: &[Region], at: usize) -> Option<&Region> {
    regions.iter().filter(|r| r.base <= at && at - r.base < r.len).min_by_key(|r| r.len)
}

/// The console's "GPU execute-read" label in a reservation's protection:
/// on the graphics heap only the transient pool carries it (R2;
/// the census line of reservation
/// 0xce90000+0x1b00000, protection 0x8404). The GPU never writes such
/// memory.
const GPU_EXECUTE_READ: u32 = 0x8000;

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// execute-read that is the smallest holding each of its bytes (no
/// reservation with labels of its own inside it meets the range).
#[inline]
pub(crate) fn in_execute_read(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if let Some(hit) = EXEC_READ_FAST.contains_range(at, end, true) {
        return hit;
    }
    in_execute_read_slow(&REGIONS.read().unwrap_or_else(|e| e.into_inner()), at, end)
}

fn in_execute_read_slow(regions: &[Region], at: usize, end: usize) -> bool {
    let Some(holder) = smallest(regions, at) else {
        return false;
    };
    holder.protect & GPU_EXECUTE_READ != 0
        && end <= holder.base.saturating_add(holder.len)
        && !regions.iter().any(|r| r.base > at && r.base < end && r.len < holder.len)
}

/// Reservations told since the start ([`reserved`]): what a list taken
/// from [`with_flags`] is as old as.
static RESERVED: AtomicU64 = AtomicU64::new(0);

/// The count of reservations told so far.
pub(crate) fn told() -> u64 {
    RESERVED.load(Acquire)
}

/// The reservations made with these XMem flags, as (base, bytes).
pub(crate) fn with_flags(flags: u64) -> Vec<(usize, usize)> {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions.iter().filter(|r| r.flags == flags).map(|r| (r.base, r.len)).collect()
}

/// The flags of the title's reservations that make up its graphics heap.
const GRAPHICS_HEAP: u64 = 0x27;

/// Whether `[at, end)` lies in the title's graphics heap.
#[inline]
pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    if at >= end {
        return true;
    }
    if let Some(hit) = GRAPHICS_HEAP_FAST.contains_range(at, end, false) {
        return hit;
    }
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut reached = at;
    for (base, len) in regions {
        let region_end = base.saturating_add(len);
        if base <= reached && region_end > reached {
            reached = region_end;
        }
    }
    reached >= end
}

/// The title's graphics heap as runs of addresses `[start, end)`, in
/// order, reservations that touch joined: its transient pool and its frame
/// heaps, with the pools and record regions beside them.
/// The title hands memory there out anew
/// every frame; the reservations themselves stand for the run.
pub(crate) fn graphics_heap() -> Vec<(u64, u64)> {
    if let Some(runs) = GRAPHICS_HEAP_FAST.copy_u64() {
        return runs;
    }
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (base, len) in regions {
        let (start, end) = (base as u64, base.saturating_add(len) as u64);
        match runs.last_mut() {
            Some(run) if start <= run.1 => run.1 = run.1.max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

