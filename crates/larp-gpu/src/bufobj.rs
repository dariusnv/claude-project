//! Buffer objects of the write-combined and coherent heaps that the CPU
//! writes and the GPU only reads ("uploaded").
//!
//! **The class**, decided at `gbuf_create_resource` 0x14006DC20
//! (`crate::wcheap`): the creation allocated the object's memory, all of it
//! lies in the write-combined heap or in a reservation labelled GPU
//! coherent (`crate::regions`), it has no GPU-write bind (0x80, 0x104,
//! 0x108; a member of a ring made inside `crate::wcheap::object_rings_making`'s
//! functions is judged without its copy-destination bit) and no "the CPU
//! reads this" mark (bit 2 of the GPU's kind).
//! Whether the API makes a resource for it does not enter. A creation on
//! borrowed memory (its memory field set by the caller) starting in one of
//! the two heaps is a candidate by the same rule and two more: the API made
//! no resource for it inside the creation, and no registered buffer or
//! object holds a byte of it (an alias over a live owner); registered at
//! the return, its release is seen at `gbuf_release` 0x144FAFDB0, which
//! names it (`gbuf_release_parts` is passed only memory a buffer owned).
//!
//! **What is done with it.** The object is registered once
//! (`crate::shadow`): by the API's creation inside the title's call when
//! there is one, else at the call's return with count x stride. Its host
//! copy is made at its first use (a bind, view or copy that finds it by
//! address), in the card's memory, shaped as the copy of memory the GPU
//! owns, and title memory's bytes go up to it ahead of the next
//! submission; at each close of a write lock on it (`tex_unlock` at entry,
//! mode other than read), seen opened or not, the parts of it the title
//! changed since its last upload go up again (`crate::shadow::changed`; the
//! whole object at the first close; of a large object only the pages the
//! write watch names are read): written in place into the copy, which
//! lies in card memory the CPU maps, where no queued upload of it is still
//! to run and no submission on the card is the first to see its last such
//! write (`crate::shadow`'s `in_place`), else through the copy queue
//! ahead of the next submission. Nothing refreshes, snapshots or writes back
//! for it. Its range is not the GPU's: title memory stays the
//! truth, for the title and for the layer's own readers of it. A list
//! that reads it while a write lock on it is open is noted
//! (`crate::host::HostList::note_open_use`), and the object's bytes as
//! they are then go up ahead of that list's submission. A table's entry of
//! its copy is asked at the list's first take of it and again after any
//! write lock on an object opens ([`opened`]): a read under an open lock
//! follows an ask made while that lock was open. Its release
//! (`gbuf_release_parts` at entry) takes its entry out however it was
//! registered; lists and waiting uploads keep its copy.
//!
//! **Leaving the class** ([`Leave`]): a read lock on it, a view shaders may
//! write made of it or a root view a shader writes bound at it
//! ([`shader_writable`]), shader writes a list declares on its copy, a copy
//! of the title's into it, a write of the layer's into its title memory. The object is mirrored from then on: its
//! entry gets a mirrored copy at the next lookup (`crate::shadow::lookup`).
//! What the operation that found it wrote into the uploaded copy is in
//! neither title memory nor that mirrored copy.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}, fence};
use std::sync::{Arc, RwLock};

/// The heap an object of the class lies in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum Heap {
    WcHeap = 0,
    Coherent = 1,
}

/// Why an object left the class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Leave {
    /// A read lock on it (the CPU reads GPU output there).
    ReadLock = 1,
    /// A list declares shader writes to its copy.
    ShaderWrites = 2,
    /// A copy of the title's (buffer copy, read back) names it as the
    /// destination, or a bottom-of-pipe write lands in it.
    CopyDest = 3,
    /// A write of the layer's into its title memory (a copy-back of a
    /// mirrored copy over it, a title copy done in title memory).
    LayerWrite = 4,
}

/// A buffer object of the class (or one that left it).
pub(crate) struct Object {
    pub(crate) start: usize,
    pub(crate) len: usize,
    heap: Heap,
    /// 0 while in the class, else the [`Leave`] it left by.
    left: AtomicU8,
    /// Write locks open on it now.
    open: AtomicU32,
    /// The kernel or a storage request wrote into it ([`kernel_writes`]):
    /// the write watch need not see such a write (a device's fill for an
    /// unbuffered read), so its closes read it whole (`crate::shadow`'s
    /// `changed`).
    filled: AtomicBool,
    /// Its memory is the caller's (the creation's memory field), not
    /// allocated by the creation: its release is seen at `gbuf_release`,
    /// which names it, not at `gbuf_release_parts`.
    borrowed: bool,
}

impl Object {
    /// A new object over `[start, start + len)` of `heap`; `borrowed`: its
    /// memory is the caller's.
    pub(crate) fn new(
        start: usize,
        len: usize,
        heap: Heap,
        borrowed: bool,
    ) -> Arc<Object> {
        Arc::new(Object {
            start,
            len,
            heap,
            left: AtomicU8::new(0),
            open: AtomicU32::new(0),
            filled: AtomicBool::new(false),
            borrowed,
        })
    }

    /// Whether it is in the class still.
    pub(crate) fn in_class(&self) -> bool {
        self.left.load(Relaxed) == 0
    }

    /// Whether the write watch sees every write into it: none of the
    /// kernel's or a storage request's ([`kernel_writes`]).
    pub(crate) fn watchable(&self) -> bool {
        !self.filled.load(Acquire)
    }

    /// Whether a write lock on it is open now.
    pub(crate) fn lock_open(&self) -> bool {
        self.open.load(Relaxed) > 0
    }

    /// It leaves the class for `why` (the first reason only): the staged
    /// views over it are made again at their next use
    /// (`crate::descriptor::stage`), whose lookup gives them its mirrored
    /// copy.
    pub(crate) fn leave(&self, why: Leave) {
        if self.left.compare_exchange(0, why as u8, Relaxed, Relaxed).is_err() {
            return;
        }
        crate::descriptor::stage::changed(self.start as u64, (self.start + self.len) as u64);
    }
}

#[derive(Clone, Copy, Debug)]
struct HeapBounds {
    count: usize,
    min: usize,
    max: usize,
}

impl HeapBounds {
    const EMPTY: Self = Self {
        count: 0,
        min: usize::MAX,
        max: 0,
    };
}

/// The objects by start (they do not overlap), paired with per-heap live
/// counts and `[min, max)` bounds maintained in O(1) amortized.
struct ObjectsTable {
    map: BTreeMap<usize, Arc<Object>>,
    heaps: [HeapBounds; 2],
    /// Reused keys from range removals and replacements.
    meeting_scratch: Vec<usize>,
}

impl ObjectsTable {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            heaps: [HeapBounds::EMPTY; 2],
            meeting_scratch: Vec::new(),
        }
    }

    /// Updates per-heap bounds incrementally after removing `removed` from
    /// `self.map`. Only rescans a heap's `min` or `max` when an extreme
    /// boundary object of that heap was actually removed (at most 2/N of
    /// removals).
    fn note_removed(&mut self, removed: &[Arc<Object>]) {
        let mut need_min = [false; 2];
        let mut need_max = [false; 2];
        for gone in removed {
            let hi = gone.heap as usize;
            let h = &mut self.heaps[hi];
            h.count -= 1;
            if h.count == 0 {
                *h = HeapBounds::EMPTY;
                need_min[hi] = false;
                need_max[hi] = false;
            } else {
                if gone.start == h.min {
                    need_min[hi] = true;
                }
                if gone.start.saturating_add(gone.len) == h.max {
                    need_max[hi] = true;
                }
            }
        }
        // Objects do not overlap, so starts and ends are monotonically
        // non-decreasing in `BTreeMap` key order.
        for heap in [Heap::WcHeap, Heap::Coherent] {
            let hi = heap as usize;
            if self.heaps[hi].count == 0 {
                continue;
            }
            if need_min[hi] {
                self.heaps[hi].min = self
                    .map
                    .values()
                    .find(|o| o.heap == heap)
                    .map_or(usize::MAX, |o| o.start);
            }
            if need_max[hi] {
                self.heaps[hi].max = self
                    .map
                    .values()
                    .rev()
                    .find(|o| o.heap == heap)
                    .map_or(0, |o| o.start.saturating_add(o.len));
            }
        }
    }

    fn insert_replacing(&mut self, object: &Arc<Object>) -> (Vec<Arc<Object>>, bool) {
        let end = object.start.saturating_add(object.len);
        let mut over = std::mem::take(&mut self.meeting_scratch);
        over.clear();
        over.extend(
            meeting(&self.map, object.start, end)
                .filter(|o| !Arc::ptr_eq(o, object))
                .map(|o| o.start),
        );
        let stale: Vec<Arc<Object>> = over.drain(..).filter_map(|s| self.map.remove(&s)).collect();
        self.meeting_scratch = over;
        if !stale.is_empty() {
            self.note_removed(&stale);
        }
        let prev = self.map.insert(object.start, object.clone());
        let changed = match prev {
            Some(prev) if Arc::ptr_eq(&prev, object) => !stale.is_empty(),
            Some(prev) => {
                self.note_removed(std::slice::from_ref(&prev));
                let h = &mut self.heaps[object.heap as usize];
                h.count += 1;
                h.min = h.min.min(object.start);
                h.max = h.max.max(end);
                true
            }
            None => {
                let h = &mut self.heaps[object.heap as usize];
                h.count += 1;
                h.min = h.min.min(object.start);
                h.max = h.max.max(end);
                true
            }
        };
        (stale, changed)
    }

    fn insert_if_disjoint(&mut self, object: &Arc<Object>) -> bool {
        let end = object.start.saturating_add(object.len);
        if meeting(&self.map, object.start, end).next().is_some() {
            return false;
        }
        self.map.insert(object.start, object.clone());
        let h = &mut self.heaps[object.heap as usize];
        h.count += 1;
        h.min = h.min.min(object.start);
        h.max = h.max.max(end);
        true
    }

    fn remove_key(&mut self, start: usize, want_borrowed: bool) -> Option<Arc<Object>> {
        if self.map.get(&start).is_none_or(|o| o.borrowed != want_borrowed) {
            return None;
        }
        let gone = self.map.remove(&start)?;
        self.note_removed(std::slice::from_ref(&gone));
        Some(gone)
    }

    fn remove_meeting(&mut self, start: usize, end: usize) -> Vec<Arc<Object>> {
        let mut over = std::mem::take(&mut self.meeting_scratch);
        over.clear();
        over.extend(meeting(&self.map, start, end).map(|o| o.start));
        if over.is_empty() {
            self.meeting_scratch = over;
            return Vec::new();
        }
        let stale: Vec<Arc<Object>> = over.drain(..).filter_map(|s| self.map.remove(&s)).collect();
        self.meeting_scratch = over;
        self.note_removed(&stale);
        stale
    }
}

/// Cache-line-aligned seqlock summary of per-heap live bounds in [`ObjectsTable`].
///
/// Writers serialize under `ObjectIndex::table.write()`. Readers check both
/// heaps' live `[min, max)` spans with zero locks and zero atomic RMWs,
/// rejecting addresses in the graphics heap, alias pool, streaming arena, and
/// inter-heap gaps before ever touching `RwLock::read()`.
#[repr(align(64))]
struct ObjectsFast {
    seq: AtomicU64,
    wc_count: AtomicUsize,
    wc_min: AtomicUsize,
    wc_max: AtomicUsize,
    coh_count: AtomicUsize,
    coh_min: AtomicUsize,
    coh_max: AtomicUsize,
}

impl ObjectsFast {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            wc_count: AtomicUsize::new(0),
            wc_min: AtomicUsize::new(usize::MAX),
            wc_max: AtomicUsize::new(0),
            coh_count: AtomicUsize::new(0),
            coh_min: AtomicUsize::new(usize::MAX),
            coh_max: AtomicUsize::new(0),
        }
    }

    /// Publishes `table.heaps` under the seqlock writer protocol (C++11
    /// `[atomics.fences]` / Boehm 2012 §4). Caller MUST serialize writers
    /// via `ObjectIndex::table.write()`.
    ///
    /// Writer ordering:
    /// 1. Store odd `seq` (`Relaxed`) to mark an in-progress update.
    /// 2. `fence(Release)` so the odd `seq` store cannot sink past the payload
    ///    stores and pairs with both the reader's `Acquire` payload loads and
    ///    the reader's `fence(Acquire)`.
    /// 3. Store the 6 bounds fields (`Relaxed`).
    /// 4. Store even `seq` (`Release`) to publish the completed snapshot.
    fn publish(&self, table: &ObjectsTable) {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        let [wc, coh] = table.heaps;
        self.wc_count.store(wc.count, Relaxed);
        self.wc_min.store(wc.min, Relaxed);
        self.wc_max.store(wc.max, Relaxed);
        self.coh_count.store(coh.count, Relaxed);
        self.coh_min.store(coh.min, Relaxed);
        self.coh_max.store(coh.max, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Reads a consistent bounds snapshot, or returns `None` if a concurrent
    /// publish is observed so the caller falls back to `table.read()`.
    ///
    /// Reader ordering:
    /// 1. `s1 = seq.load(Acquire)` synchronizes with the writer's even
    ///    `seq.store(..., Release)` so all stores from generation `<= s1`
    ///    happen-before step 2. Bail if `s1` is odd.
    /// 2. Load each of the 6 bounds fields with `Acquire`. An `Acquire` load
    ///    orders subsequent accesses (including step 4's `seq` re-check) after
    ///    itself AND synchronizes directly with `publish`'s `fence(Release)`
    ///    (C++11 `[atomics.fences]`), so observing any field from a newer
    ///    generation `> s1` guarantees the writer's odd `seq` store
    ///    happens-before step 4, forcing `s2 != s1`.
    /// 3. `fence(Acquire)` before `seq.load(Acquire)` preserves the matching
    ///    fence-to-fence edge as well. On x86_64 all `Acquire` loads and
    ///    `fence(Acquire)` compile to plain `mov` instructions with no barriers.
    #[inline]
    fn snapshot(&self) -> Option<[HeapBounds; 2]> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let wc = HeapBounds {
            count: self.wc_count.load(Acquire),
            min: self.wc_min.load(Acquire),
            max: self.wc_max.load(Acquire),
        };
        let coh = HeapBounds {
            count: self.coh_count.load(Acquire),
            min: self.coh_min.load(Acquire),
            max: self.coh_max.load(Acquire),
        };
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some([wc, coh])
    }
}

struct ObjectIndex {
    table: RwLock<ObjectsTable>,
    fast: ObjectsFast,
}

impl ObjectIndex {
    const fn new() -> Self {
        Self {
            table: RwLock::new(ObjectsTable::new()),
            fast: ObjectsFast::new(),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, ObjectsTable> {
        self.table.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, ObjectsTable> {
        self.table.write().unwrap_or_else(|e| e.into_inner())
    }

    /// True if a registered object could exist with exact start key `start`
    /// (conservatively true during a concurrent write).
    #[inline]
    fn may_hold_key(&self, start: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min <= start && start <= wc.max)
            || (coh.count > 0 && coh.min <= start && start <= coh.max)
    }

    /// True if a registered object could hold byte `address`.
    #[inline]
    fn may_hold_addr(&self, address: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min <= address && address < wc.max)
            || (coh.count > 0 && coh.min <= address && address < coh.max)
    }

    /// True if a registered object could contain all of `[at, end)`.
    #[inline]
    fn may_contain(&self, at: usize, end: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min <= at && at < wc.max && end <= wc.max)
            || (coh.count > 0 && coh.min <= at && at < coh.max && end <= coh.max)
    }

    /// True if a registered object could share a byte with `[at, end)`.
    #[inline]
    fn may_meet(&self, at: usize, end: usize) -> bool {
        let Some([wc, coh]) = self.fast.snapshot() else {
            return true;
        };
        (wc.count > 0 && wc.min < end && at < wc.max)
            || (coh.count > 0 && coh.min < end && at < coh.max)
    }

    fn filled(&self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        if len == 0 || !self.may_meet(at, end) {
            return;
        }
        for o in meeting(&self.read().map, at, end) {
            o.filled.store(true, Release);
        }
    }

    fn insert_replacing(&self, object: &Arc<Object>) -> Vec<Arc<Object>> {
        let mut table = self.write();
        let (stale, changed) = table.insert_replacing(object);
        if changed {
            self.fast.publish(&table);
        }
        stale
    }

    fn insert_borrowed(&self, object: &Arc<Object>) -> bool {
        let mut table = self.write();
        if !table.insert_if_disjoint(object) {
            return false;
        }
        self.fast.publish(&table);
        true
    }

    fn allocated_over(&self, start: usize, len: usize) -> Vec<Arc<Object>> {
        if len == 0 {
            return Vec::new();
        }
        let end = start.saturating_add(len);
        if !self.may_meet(start, end) {
            return Vec::new();
        }
        if meeting(&self.read().map, start, end).next().is_none() {
            return Vec::new();
        }
        let mut table = self.write();
        let stale = table.remove_meeting(start, end);
        if !stale.is_empty() {
            self.fast.publish(&table);
        }
        stale
    }

    fn remove_key(&self, start: usize, want_borrowed: bool) -> Option<Arc<Object>> {
        if !self.may_hold_key(start) {
            return None;
        }
        if !self.read().map.get(&start).is_some_and(|o| o.borrowed == want_borrowed) {
            return None;
        }
        let mut table = self.write();
        let gone = table.remove_key(start, want_borrowed)?;
        self.fast.publish(&table);
        Some(gone)
    }

    #[inline]
    fn meets(&self, start: usize, len: usize) -> bool {
        let end = start.saturating_add(len.max(1));
        self.may_meet(start, end) && meeting(&self.read().map, start, end).next().is_some()
    }

    #[inline]
    fn at(&self, start: usize) -> Option<Arc<Object>> {
        if !self.may_hold_key(start) {
            return None;
        }
        self.read().map.get(&start).cloned()
    }

    #[inline]
    fn holding(&self, address: usize) -> Option<Arc<Object>> {
        if !self.may_hold_addr(address) {
            return None;
        }
        let table = self.read();
        table
            .map
            .range(..=address)
            .next_back()
            .map(|(_, o)| o)
            .filter(|o| address < o.start.saturating_add(o.len))
            .cloned()
    }

    #[inline]
    fn in_one(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if !self.may_contain(at, end) {
            return false;
        }
        let table = self.read();
        table
            .map
            .range(..=at)
            .next_back()
            .map(|(_, o)| o)
            .is_some_and(|o| {
                let obj_end = o.start.saturating_add(o.len);
                at < obj_end && o.in_class() && end <= obj_end
            })
    }

    fn leave_over(&self, at: usize, len: usize, why: Leave) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if !self.may_meet(at, end) {
            return;
        }
        let mut first: Option<Arc<Object>> = None;
        let mut rest: Vec<Arc<Object>> = Vec::new();
        {
            let table = self.read();
            for o in meeting(&table.map, at, end).filter(|o| o.in_class()) {
                if first.is_none() {
                    first = Some(o.clone());
                } else {
                    rest.push(o.clone());
                }
            }
        }
        if let Some(o) = first {
            o.leave(why);
            for o in rest {
                o.leave(why);
            }
        }
    }
}

/// The objects by start; they do not overlap.
static OBJECTS: ObjectIndex = ObjectIndex::new();

/// The objects of `map` sharing a byte with `[at, end)`.
fn meeting(map: &BTreeMap<usize, Arc<Object>>, at: usize, end: usize) -> impl Iterator<Item = &Arc<Object>> {
    map.range(..end).rev().take_while(move |(_, o)| o.start.saturating_add(o.len) > at).map(|(_, o)| o)
}

/// The class's rule for a creation that allocated `[start, start + len)`
/// with these bind flags and mem_flags: the heap it lies in, if it is of
/// the class.
pub(crate) fn decide(bind: u16, mem_flags: u16, start: usize, len: usize) -> Option<Heap> {
    if bind & 0x80 != 0 || bind == 0x104 || bind == 0x108 {
        return None;
    }
    if (mem_flags >> 3) & 2 != 0 {
        return None;
    }
    if crate::regions::in_wc_heap(start, len) {
        Some(Heap::WcHeap)
    } else if crate::regions::in_coherent(start, len) {
        Some(Heap::Coherent)
    } else {
        None
    }
}

/// The title's creation of `object` returned true: it is in the registry
/// from now on, in place of any other object over its bytes (one whose
/// release was not seen), which are returned for the caller to let their
/// entries go.
pub(crate) fn created(object: &Arc<Object>) -> Vec<Arc<Object>> {
    OBJECTS.insert_replacing(object)
}

/// Another creation that allocated `[start, start + len)` and is not of the
/// class: objects still registered over it (releases not seen) are taken
/// out and returned.
pub(crate) fn allocated_over(start: usize, len: usize) -> Vec<Arc<Object>> {
    OBJECTS.allocated_over(start, len)
}

/// Whether a registered object, in the class or not, shares a byte with
/// `[start, start + len)`.
#[inline]
pub(crate) fn meets(start: usize, len: usize) -> bool {
    OBJECTS.meets(start, len)
}

/// The title's creation of `object` on borrowed memory returned true: it is
/// in the registry from now on, unless another object holds a byte of its
/// memory (false: nothing is let go, the memory has a live owner).
pub(crate) fn created_borrowed(object: &Arc<Object>) -> bool {
    OBJECTS.insert_borrowed(object)
}

/// The release of the object at `start` (`gbuf_release_parts`, memory the
/// buffer owned): out of the registry (returned). An object on borrowed
/// memory there stays (its own release is [`released_borrowed`]).
pub(crate) fn released(start: usize) -> Option<Arc<Object>> {
    OBJECTS.remove_key(start, false)
}

/// The release of a buffer on borrowed memory at `start` (`gbuf_release`):
/// the object on borrowed memory there, if any, out of the registry
/// (returned).
pub(crate) fn released_borrowed(start: usize) -> Option<Arc<Object>> {
    OBJECTS.remove_key(start, true)
}

/// The object at `start`, in the class or not.
#[inline]
pub(crate) fn at(start: usize) -> Option<Arc<Object>> {
    OBJECTS.at(start)
}

/// The object holding `address`, in the class or not.
#[inline]
pub(crate) fn holding(address: usize) -> Option<Arc<Object>> {
    OBJECTS.holding(address)
}

/// Whether all of `[at, at + len)` lies in one object of the class.
#[inline]
pub(crate) fn in_one(at: usize, len: usize) -> bool {
    OBJECTS.in_one(at, len)
}

/// The objects of the class sharing a byte with `[at, at + len)` leave it
/// for `why`.
#[inline]
pub(crate) fn leave_over(at: usize, len: usize, why: Leave) {
    OBJECTS.leave_over(at, len, why);
}

/// The kernel or a storage request is about to write title memory `[at, at
/// + len)` (`crate::watch::kernel_write_begins`): the objects there are read
/// whole at their closes from then on ([`Object::watchable`]).
pub(crate) fn kernel_writes(at: usize, len: usize) {
    OBJECTS.filled(at, len);
}

/// The layer is about to write title memory `[at, at + len)` (a copy-back,
/// a title copy carried out in title memory): the objects of the class
/// there leave it.
#[inline]
pub(crate) fn layer_writes(at: usize, len: usize) {
    leave_over(at, len, Leave::LayerWrite);
}

/// A list of the title's names `[at, at + len)` as a copy's destination,
/// or a bottom-of-pipe write lands there: the objects of the class there
/// leave it before the copy is recorded, so the copy finds their mirrored
/// copies.
#[inline]
pub(crate) fn destination(at: usize, len: usize) {
    leave_over(at, len, Leave::CopyDest);
}

/// A view shaders may write is about to be made of `[at, at + len)`, or a
/// root view a shader writes bound at `at` (`len` 1): the objects of the
/// class there leave it first ([`Leave::ShaderWrites`]), as a copy's
/// destination does ([`destination`]), so the lookup that follows finds
/// their mirrored copies, whose writes are declared and copied back. Left
/// to the list's declaration (`crate::shadow::Shadow::gpu_writes`), the
/// view would show the uploaded copy: the dispatch writes it, the object
/// leaves then, and every later lookup answers with a mirrored copy made
/// from title memory, so what that dispatch wrote reached neither title
/// memory nor any later reader.
#[inline]
pub(crate) fn shader_writable(at: usize, len: usize) {
    leave_over(at, len, Leave::ShaderWrites);
}

/// Write locks opened on objects so far, counted after the object's own
/// count ([`opened`]).
static OPENED: AtomicU64 = AtomicU64::new(0);

/// A write lock (any mode but read) was opened on `object` (`tex_lock`
/// returned true).
pub(crate) fn lock_opened(object: &Object) {
    object.open.fetch_add(1, Relaxed);
    OPENED.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Write locks opened on objects so far. Read before an object's
/// [`Object::lock_open`]: that shows every lock this count includes. While
/// it stands, no lock on any object opened, so one open now was open since
/// the count was read: a list's ask of an object's copy since then saw it
/// open and noted the use (`crate::host::HostList::note_open_use`). This
/// is how a table's entry of an object's copy is asked once per list and
/// again only after a lock opens (`crate::draw`'s `Seen`).
pub(crate) fn opened() -> u64 {
    OPENED.load(std::sync::atomic::Ordering::Acquire)
}

/// A write lock on `object` closes (`tex_unlock` at entry).
pub(crate) fn lock_closing(object: &Object) {
    let _ = object.open.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
}

/// What a close of a write lock did with the object's bytes.
#[derive(Clone, Copy)]
pub(crate) enum Closed {
    /// They went up to its copy.
    Sent,
    /// No copy yet: its first use reads title memory.
    BeforeUse,
}

