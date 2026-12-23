//! The title's statements that a range of its graphics heap is written,
//! heard for the heap as a card buffer (`larp_gpu::heapfeed`):
//! each detour turns its function's
//! arguments into byte ranges of title memory and tells the feed. The table
//! for the build is `larp_game::hooks::HeapEvents`. What the feed does
//! with a range is its own.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use larp_game::hooks::{Function, HeapEvents, ViewItems};
use larp_hle::heapfeed::{self};

/// The build's table and the image's base, set before the first detour is
/// placed.
static TABLE: OnceLock<(HeapEvents, usize)> = OnceLock::new();

/// The functions as they were, one per hook, by the indices below.
static ORIGINALS: [AtomicUsize; 18] = [const { AtomicUsize::new(0) }; 18];
const WRITEBACK: usize = 0;
const FLIP: usize = 1;
const ENQUEUE_LISTS: usize = 2;
const ENQUEUE_BATCH: usize = 3;
const KICK: usize = 4;
const KICK_ASYNC: usize = 5;
const END_PHASE_SUBMIT: usize = 6;
const MATERIAL_CREATE: usize = 7;
const MATERIAL_SET_PARAM: usize = 8;
const MATERIAL_SET_TEXTURE: usize = 9;
const MATERIAL_REBUILD_TEXTURES: usize = 10;
const MATERIAL_BIND: usize = 11;
const RECORD_REBUILD: usize = 12;
const DRAWPACKET_BUILD: usize = 13;
const DISCARD_BATCH: usize = 14;
const VIEW_FINISH: usize = 15;
const MATERIAL_COPY_PARAM: usize = 16;

/// # Safety
/// Slot `row` of [`ORIGINALS`] holds the function as it was, of type `F`
/// (stored by the detour before the hook could be reached).
unsafe fn original<F: Copy>(row: usize) -> F {
    let at = ORIGINALS[row].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// A field of a title structure.
///
/// # Safety
/// `address` is readable for a `T`.
unsafe fn load<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_unaligned() }
}

/// A title global, which other threads may store meanwhile (a single
/// aligned load).
///
/// # Safety
/// `address` is a global of the title's image, aligned for a `T`.
unsafe fn global<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_volatile() }
}


/// A walk's bound where the title gives none (the entries of a batch, and
/// the pages before the pool is known): a guard against a wrong offset on a
/// title thread, far above what a batch holds.
const WALK_GUARD: usize = 1 << 16;

/// The transient pool as `transient_pool_init` made it, and per page the
/// cursor its holder had at its last kick (0: none since its last release;
/// the page's start once its retired bytes went up at an enqueue).
struct Pool {
    base: usize,
    page: usize,
    marks: Box<[AtomicUsize]>,
    /// Per page, what its context's close saw and its last release
    /// ([`closing`], [`unused_below`]).
    closes: Box<[Mutex<Closes>]>,
}

impl Pool {
    /// The mark of the page at `memory`, if it is a page of the pool.
    fn mark(&self, memory: usize) -> Option<&AtomicUsize> {
        let offset = memory.wrapping_sub(self.base);
        if offset % self.page != 0 {
            return None;
        }
        self.marks.get(offset / self.page)
    }

    /// The close notes of the page at `memory`, if it is a page of the pool.
    fn closes(&self, memory: usize) -> Option<std::sync::MutexGuard<'_, Closes>> {
        self.mark(memory)?;
        Some(self.closes[(memory - self.base) / self.page].lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// The detours' own state: how far each frame heap's write-back job went
/// (per heap of `FrameHeapGlobals::written_back`, the base it wrote back
/// from and the end of its range; (0, 0) none since the last flip), and the
/// transient pages' marks. The job writes on its thread and the flip reads
/// on the update thread; a page's mark is set by its context's thread at a
/// kick and taken by the enqueuing or discarding thread at its release,
/// which follows the page's retirement. The enqueues and the discard are
/// the only releases of a page to the free list.
struct Marks {
    heaps: Mutex<[(usize, usize); 3]>,
    pool: OnceLock<Pool>,
}

static MARKS: Marks = Marks { heaps: Mutex::new([(0, 0); 3]), pool: OnceLock::new() };

impl Marks {
    /// The write-back job wrote heap `i` back from its base to `end`.
    fn job_wrote(&self, i: usize, base: usize, end: usize) {
        self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i] = (base, end);
    }

    /// Where the job's range of heap `i` ended, if it was of the buffer at
    /// `base`; forgotten either way (the flip moves the heap on).
    fn job_end(&self, i: usize, base: usize) -> Option<usize> {
        let (of, end) = std::mem::take(&mut self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i]);
        (of == base && base != 0).then_some(end)
    }

    /// The transient pool, once the title has made it.
    fn pool(&self, t: &HeapEvents, image: usize) -> Option<&Pool> {
        if let Some(pool) = self.pool.get() {
            return Some(pool);
        }
        let tp = &t.transient;
        // SAFETY: the title's globals, aligned, in its mapped image; written
        // once by `transient_pool_init` before any page is handed out.
        let (base, page, count) = unsafe {
            (
                global::<usize>(image + tp.pool_base),
                global::<u32>(image + tp.page_size) as usize,
                global::<u32>(image + tp.page_count) as usize,
            )
        };
        if base == 0 || page == 0 || count == 0 {
            return None;
        }
        let marks = (0..count).map(|_| AtomicUsize::new(0)).collect();
        let closes = (0..count).map(|_| Mutex::default()).collect();
        let _ = self.pool.set(Pool { base, page, marks, closes });
        self.pool.get()
    }
}

/// In place of `xmem_cache_writeback_range(address, len)`: the range is
/// final; a range from the current base of a heap the job writes back is
/// the job's (no other writer starts there), and its end is that heap's
/// mark. The fed heap reads coherent host memory. The title's loop
/// only writes back cache lines, with no fence or other store.
extern "system" fn written_back(address: usize, len: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(WRITEBACK) };
    if !heapfeed::on() {
        return original(address, len);
    }
    if let Some((t, image)) = TABLE.get() {
        if len > 0 {
            heapfeed::written(address, len);
        }
        let f = &t.frame_heaps;
        for (i, &heap) in f.written_back.iter().enumerate() {
            // SAFETY: the title's global, eight bytes per heap.
            let base: usize = unsafe { global(image + f.base + size_of::<u64>() * heap) };
            if base != 0 && base == address {
                MARKS.job_wrote(i, base, address + len);
            }
        }
        if heapfeed::on() {
            // The entry's lea sets rax to the last byte. The loop changes only rcx.
            return address.wrapping_add(len).wrapping_sub(1) as u64;
        }
    }
    original(address, len)
}

/// In place of `frameheap_flip()`: before the function, the bottom-up
/// ranges of heaps 1 to 3 that the job did not write back (from its mark,
/// or from the base without one, to the bottom cursor), the buffers of
/// heaps 4 and 5 as the card's own, the transient pool, and the flip.
extern "system" fn flipping() -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn() -> u64 = unsafe { original(FLIP) };
    // The tick has built a frame (`larp_gpu::reflex`).
    larp_hle::reflex::frame_built();
    if !heapfeed::on() {
        return original();
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the table's globals of this image; the flip runs on the
        // update thread with the render thread idle, so each heap's base and
        // cursors are those of the ending frame.
        unsafe { flip_ranges(t, *image) };
    }
    original()
}

/// # Safety
/// `t` is the table of the image at `image`, whose frame heaps and pool are
/// laid out.
unsafe fn flip_ranges(t: &HeapEvents, image: usize) {
    let f = &t.frame_heaps;
    for (i, &heap) in f.written_back.iter().enumerate() {
        // SAFETY: by the contract, eight bytes per heap each; the state's
        // low dword is the bottom cursor.
        let (base, state) = unsafe {
            (
                global::<usize>(image + f.base + size_of::<u64>() * heap),
                global::<u64>(image + f.state + size_of::<u64>() * heap),
            )
        };
        let start = MARKS.job_end(i, base).unwrap_or(base);
        let end = base + (state as u32) as usize;
        if base != 0 && end > start {
            heapfeed::written(start, end - start);
        }
    }
    let mut cards = Vec::with_capacity(f.cards.len() * f.buffer_slots);
    for &heap in &f.cards {
        // SAFETY: by the contract, a u32 per heap each and the heap's
        // buffer slots.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for slot in 0..count {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    cards.push((buffer, buffer + size));
                }
            }
        }
    }
    heapfeed::cards_own(&cards);
}

/// Each page on the freed chains of a batch's entries, the pages the title
/// releases with the batch: `each(pool, record, memory, page size)`.
///
/// # Safety
/// `batch` is a submit batch the title passed to an enqueue or a discard,
/// alive for the call, laid out as the table says; `t` is the table of the
/// image at `image`.
unsafe fn walk_freed(t: &HeapEvents, image: usize, batch: usize, each: impl FnMut(Option<&Pool>, usize, usize, usize)) {
    let tp = &t.transient;
    // SAFETY: by the contract.
    unsafe { walk_pages(t, image, batch, tp.entry_freed_at, tp.page_next_at, each) };
}

/// Each page on one chain of a batch's entries: the chain whose head is at
/// `head_at` of an entry and whose link is at `next_at` of a page record.
///
/// # Safety
/// As [`walk_freed`]; the two offsets are those of one of an entry's page
/// chains.
unsafe fn walk_pages(
    t: &HeapEvents,
    image: usize,
    batch: usize,
    head_at: usize,
    next_at: usize,
    mut each: impl FnMut(Option<&Pool>, usize, usize, usize),
) {
    let tp = &t.transient;
    let pool = MARKS.pool(t, image);
    // SAFETY: by the contract, the title's global.
    let page = pool.map_or_else(|| unsafe { global::<u32>(image + tp.page_size) } as usize, |p| p.page);
    if batch == 0 || page == 0 {
        return;
    }
    // A page is on one chain at a time.
    let most = pool.map_or(WALK_GUARD, |p| p.marks.len());
    let (mut entries, mut pages) = (0, 0);
    // SAFETY: by the contract: the batch's entries and their freed page
    // chains, each ending at 0, every link read only when not 0.
    unsafe {
        let mut entry: usize = load(batch + tp.batch_entries_at);
        while entry != 0 {
            entries += 1;
            if entries > WALK_GUARD {
                return;
            }
            let mut record: usize = load(entry + head_at);
            while record != 0 {
                pages += 1;
                if pages > most {
                    return;
                }
                each(pool, record, load(record + tp.page_memory_at), page);
                record = load(record + next_at);
            }
            entry = load(entry + tp.entry_next_at);
        }
    }
}

/// The pages on the freed chains of a batch's entries are final: each goes
/// up whole, or below its mark if it was kicked (the bytes above went up
/// at the kicks), and its mark is forgotten.
///
/// # Safety
/// As [`walk_freed`].
unsafe fn release_freed(t: &HeapEvents, image: usize, batch: usize) {
    // SAFETY: by the contract.
    unsafe { walk_freed(t, image, batch, |pool, record, memory, page| release_page(t, pool, record, memory, page, 0)) };
}

/// What a keep-enqueue's context holds at its nested enqueue: its kept
/// page's memory (0: none), and the page it kept at its keep-enqueue
/// before with the cursor it had there, if it has left that page since.
#[derive(Clone, Copy, Default)]
struct Held {
    kept: usize,
    left: Option<(usize, usize)>,
}

/// One cache-line-isolated slot of [`LAST_KEPT_FAST`]: keyed by `cmdbuf`
/// (claimed once via CAS), holding its last kept page's memory (0 = none)
/// and cursor. Each graphics context is owned by one recording thread at a
/// time, so per-slot atomics stay lock-free and avoid false sharing even if
/// a context migrates across threads between kicks.
#[repr(align(64))]
struct LastKeptSlot {
    cmdbuf: AtomicUsize,
    memory: AtomicUsize,
    cursor: AtomicUsize,
}

impl LastKeptSlot {
    const fn new() -> Self {
        Self {
            cmdbuf: AtomicUsize::new(0),
            memory: AtomicUsize::new(0),
            cursor: AtomicUsize::new(0),
        }
    }
}

/// 64 cache-line-aligned slots (4 KiB): far more than the title's ~9-12
/// graphics contexts.
const LAST_KEPT_SLOTS: usize = 64;
static LAST_KEPT_FAST: [LastKeptSlot; LAST_KEPT_SLOTS] = [const { LastKeptSlot::new() }; LAST_KEPT_SLOTS];

fn last_kept_slot(cmdbuf: usize) -> Option<&'static LastKeptSlot> {
    if cmdbuf == 0 {
        return None;
    }
    let start = (cmdbuf.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) & (LAST_KEPT_SLOTS - 1);
    for probe in 0..LAST_KEPT_SLOTS {
        let slot = &LAST_KEPT_FAST[(start + probe) & (LAST_KEPT_SLOTS - 1)];
        let owner = slot.cmdbuf.load(Ordering::Acquire);
        if owner == cmdbuf {
            return Some(slot);
        }
        if owner == 0 {
            match slot.cmdbuf.compare_exchange(0, cmdbuf, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(slot),
                Err(actual) if actual == cmdbuf => return Some(slot),
                Err(_) => continue,
            }
        }
    }
    None
}

thread_local! {
    /// The pages [`enqueue_pages`] found freed on this thread, its buffer
    /// kept from one enqueue to the next.
    static FREED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// The pages a batch of the graphics queue names, at its enqueue. Its freed
/// pages are final ([`release_freed`]). So are the pages its context
/// retired and still holds: a context changes page when the current one is
/// full and drops only its own reference to the old one
/// (`transient_alloc_new_page`), while every constants block bound from it
/// keeps one until its slot is bound again or the context closes
/// (`gctx_release_slot_page_refs`, which no kick calls). Such a page is on
/// no freed chain and is not the kept page, and the lists a kick enqueues
/// read it: with the map on screen the post-processing chain's constants
/// lie at the top of a task's first page, the map's draws fill the pages
/// after it, and the kick that follows posts the chain's lists, whose
/// constants the card then read as the page's earlier lifetime had left
/// them, though the title's bytes were right at the bind and at the
/// submission. The title names those pages at the
/// enqueue: every page first taken since the context's enqueue before is
/// on a chain of the batch's entries (`transient_page_take`), and the one
/// other page written since then is the page kept there, which the layer
/// knows by its mark. Each that is neither freed nor kept goes up, whole,
/// or below its mark: nothing but the CPU writes a page of the pool, and
/// below a retired page's last cursor lie bytes no list of this lifetime
/// reads. Its release later sends it again, except the page sent below its
/// mark, whose mark moves to its start.
///
/// # Safety
/// As [`walk_freed`].
unsafe fn enqueue_pages(t: &HeapEvents, image: usize, batch: usize, held: Held) {
    let tp = &t.transient;
    FREED.with_borrow_mut(|freed| {
        freed.clear();
        // SAFETY: by the contract.
        unsafe {
            walk_freed(t, image, batch, |pool, record, memory, page| {
                freed.push(memory);
                release_page(t, pool, record, memory, page, batch);
            });
            walk_pages(t, image, batch, tp.entry_taken_at, tp.page_next_taken_at, |_, _, memory, page| {
                if memory != 0 && memory != held.kept && !freed.contains(&memory) {
                    heapfeed::written(memory, page);
                }
            });
        }
    });
    // The page kept at the keep-enqueue before, left since and not released
    // with this batch (its mark is still that cursor). Its mark moves to the
    // page's start, so that its release sends none of it again: after the
    // bytes are up, so that a release that finds the mark there, on any
    // thread, finds the bytes there too (one that comes before sends them
    // itself, and the mark stays as that release left it).
    if let Some((memory, cursor)) = held.left
        && cursor > memory
        && let Some(mark) = MARKS.pool(t, image).and_then(|p| p.mark(memory))
        && mark.load(Ordering::Acquire) == cursor
    {
        heapfeed::written(memory, cursor - memory);
        let _ = mark.compare_exchange(cursor, memory, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// One released page at `memory`, `page` bytes, its record `record`;
/// `batch` the graphics batch it is released with (0: another release).
/// Below the final cursor its context's close saw nothing goes up
/// ([`unused_below`]).
fn release_page(t: &HeapEvents, pool: Option<&Pool>, record: usize, memory: usize, page: usize, batch: usize) {
    if memory == 0 {
        return;
    }
    let end = memory + page;
    let mark = match pool.and_then(|p| p.mark(memory)) {
        Some(mark) => mark.swap(0, Ordering::AcqRel),
        None => {
            0
        }
    };
    let top = match mark {
        0 => end,
        m if (memory..=end).contains(&m) => m,
        _ => {
            end
        }
    };
    // SAFETY: the record on the freed chain the enqueue walks, before the
    // title puts it back on the free list.
    let unused = pool.map_or(0, |pool| unsafe { unused_below(t, pool, record, memory, top - memory, batch) });
    if top > memory + unused {
        heapfeed::written(memory + unused, top - memory - unused);
    }
}

/// What a page's context's close saw ([`closing`]): the page's record, its
/// generation and the context's batch then, and the bytes below the final
/// cursor on 4 KiB; and the record and generation of the page's last
/// release with a graphics batch, unkicked ([`unused_below`]).
#[derive(Default)]
struct Closes {
    closed: Option<(usize, u32, usize, usize)>,
    previous: Option<(usize, u32)>,
}

/// In place of the close-and-release routine's call of the close proper
/// (`TransientPages::close_call`): the close, which may flush barriers and
/// so allocate or change pages; then, for a close that releases the
/// context's page (`keep` 0), the cursor it leaves, before the routine
/// clears it and drops the context's reference. Allocations descend from
/// the page's end, so nothing of this lifetime lies below that cursor.
extern "system" fn closing(cmdbuf: usize, keep: u8) {
    let Some((t, image)) = TABLE.get() else { unreachable!("the table is set before the hooks are placed") };
    // SAFETY: the function the call site called, which takes the page state.
    let close: extern "system" fn(usize) = unsafe { std::mem::transmute(image + t.transient.close) };
    close(cmdbuf);
    if keep != 0 || !heapfeed::on() {
        return;
    }
    let Some(pool) = MARKS.pool(t, *image) else { return };
    let tp = &t.transient;
    // SAFETY: the closing context's page state and its current page's
    // record, which it still owns, and the context's batch.
    unsafe {
        let p = page_state(t, cmdbuf);
        if p.record == 0 || p.left < 4096 || p.left > pool.page || p.cursor.checked_sub(p.left) != Some(p.memory) {
            return;
        }
        let owner: usize = load(p.record + tp.page_owner_at);
        let refs: u32 = load(p.record + tp.page_refs_at);
        let generation: u32 = load(p.record + tp.page_generation_at);
        let batch: usize = load(cmdbuf - tp.batch_below);
        if owner != cmdbuf - tp.context_cmdbuf_at || refs != 1 || batch == 0 {
            return;
        }
        if let Some(mut closes) = pool.closes(p.memory) {
            closes.closed = Some((p.record, generation, batch, p.left & !4095));
        }
    }
}

/// The bytes at the start of the page at `memory` (record `record`, `len`
/// bytes to go up from its start) that its release need not send: those
/// below the final cursor its context's close saw ([`closing`]), where that
/// close is of this very lifetime (the same record, generation and batch),
/// the page is released with the graphics batch `batch` whole and unkicked,
/// its release before was of the generation before, and nothing else holds
/// it. 0 otherwise. The notes are taken either way: a kick, a release of
/// another kind or a discard breaks the chain.
///
/// # Safety
/// `record` is the page's record on the freed chain an enqueue walks.
unsafe fn unused_below(t: &HeapEvents, pool: &Pool, record: usize, memory: usize, len: usize, batch: usize) -> usize {
    let Some(mut closes) = pool.closes(memory) else { return 0 };
    let closed = closes.closed.take();
    let previous = closes.previous.take();
    if batch == 0 || len != pool.page {
        return 0;
    }
    let tp = &t.transient;
    // SAFETY: by the contract, the page's record at its release.
    let (generation, refs, owner) = unsafe {
        (
            load::<u32>(record + tp.page_generation_at),
            load::<u32>(record + tp.page_refs_at),
            load::<usize>(record + tp.page_owner_at),
        )
    };
    if refs != 0 || owner != 0 {
        return 0;
    }
    closes.previous = Some((record, generation));
    match (previous, closed) {
        (Some((last, n)), Some((r, g, b, below)))
            if last == record
                && n.checked_add(1) == Some(generation)
                && r == record
                && g == generation
                && b == batch
                && below <= len =>
        {
            below
        }
        _ => 0,
    }
}

/// A context's page state as it stands.
#[derive(Clone, Copy)]
struct PageState {
    /// The page record (0: no page), the page's memory and the cursor.
    record: usize,
    memory: usize,
    cursor: usize,
    /// The bytes left below the cursor.
    left: usize,
}

/// # Safety
/// `cmdbuf` is a context's page state, laid out as `t` says.
unsafe fn page_state(t: &HeapEvents, cmdbuf: usize) -> PageState {
    let tp = &t.transient;
    // SAFETY: by the contract; the record's memory read only when there is
    // a record.
    unsafe {
        let record: usize = load(cmdbuf + tp.page_at);
        PageState {
            record,
            memory: if record == 0 { 0 } else { load(record + tp.page_memory_at) },
            cursor: load(cmdbuf + tp.cursor_at),
            left: load::<u32>(cmdbuf + tp.left_at) as usize,
        }
    }
}

/// Where a cursor stands after the trim before a keep-enqueue.
fn trimmed(t: &HeapEvents, state: PageState) -> usize {
    state.cursor - (state.cursor % t.transient.trim).min(state.left)
}

/// The kept page of `cmdbuf` as it stands: from its cursor up to its mark,
/// or to its end without one, is final, and the mark moves to the cursor.
/// The state read, if the context has a page in the pool.
///
/// # Safety
/// As [`page_state`]; `t` is the table of the image at `image`.
unsafe fn kept(t: &HeapEvents, image: usize, cmdbuf: usize) -> Option<PageState> {
    // SAFETY: by the contract.
    let state = unsafe { page_state(t, cmdbuf) };
    if state.record == 0 {
        return None;
    }
    let pool = MARKS.pool(t, image)?;
    let end = state.memory + pool.page;
    if state.memory == 0 || !(state.memory..=end).contains(&state.cursor) {
        return None;
    }
    // A page outside the pool has no mark: its kicks and its release each
    // tell it whole.
    let previous = match pool.mark(state.memory) {
        Some(mark) => mark.swap(state.cursor, Ordering::AcqRel),
        None => {
            0
        }
    };
    let top = match previous {
        0 => end,
        m if (state.cursor..=end).contains(&m) => m,
        _ => {
            end
        }
    };
    if top > state.cursor {
        heapfeed::written(state.cursor, top - state.cursor);
    }
    Some(state)
}

/// A keep-enqueue of the graphics queue running on this thread: its
/// context's command buffer.
#[derive(Clone, Copy)]
struct Keeping {
    cmdbuf: usize,
}

thread_local! {
    /// The keep-enqueue this thread is in, until the nested enqueue takes
    /// it or the outer function returns.
    static KEEPING: Cell<Option<Keeping>> = const { Cell::new(None) };
}

/// The note of a keep-enqueue, cleared when the outer function returns.
struct KeepNote(Option<Keeping>);

impl KeepNote {
    fn new(keeping: Keeping) -> Self {
        KeepNote(KEEPING.replace(Some(keeping)))
    }
}

impl Drop for KeepNote {
    fn drop(&mut self) {
        KEEPING.set(self.0);
    }
}

/// The note for a keep-enqueue of `cmdbuf` at the outer function's entry.
fn keep_note(cmdbuf: usize) -> KeepNote {
    KeepNote::new(Keeping { cmdbuf })
}

/// At the nested enqueue of a keep-enqueue on this thread (after the list
/// close and the trim, before anything is posted): the kept page from the
/// cursor as it stands now, and how far the cursor fell beyond the trim
/// since the outer entry, on the same page. What the context holds, for
/// [`enqueue_pages`].
///
/// # Safety
/// As [`kept`]; the note's page state is the title's, alive while the
/// outer function runs.
unsafe fn kept_at_enqueue(t: &HeapEvents, image: usize, keeping: Keeping) -> Held {
    // SAFETY: by the contract.
    let now = unsafe { kept(t, image, keeping.cmdbuf) };
    let Some(slot) = last_kept_slot(keeping.cmdbuf) else {
        return Held { kept: now.map_or(0, |n| n.memory), left: None };
    };
    let prev_mem = slot.memory.load(Ordering::Acquire);
    let prev_cur = slot.cursor.load(Ordering::Acquire);
    let Some(now) = now else {
        slot.memory.store(0, Ordering::Release);
        slot.cursor.store(0, Ordering::Release);
        return Held::default();
    };
    slot.cursor.store(now.cursor, Ordering::Release);
    slot.memory.store(now.memory, Ordering::Release);
    let before = (prev_mem != 0).then_some((prev_mem, prev_cur));
    Held { kept: now.memory, left: before.filter(|b| b.0 != now.memory) }
}

/// In place of `frame_gpuqueue_enqueue_lists(batch, ...)`: a keep-enqueue
/// this thread is in reports its context's kept page; the batch's freed
/// pages are final, and the pages its context retired and still holds
/// ([`enqueue_pages`]); then the function.
extern "system" fn enqueueing_lists(batch: usize, b: usize, c: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(ENQUEUE_LISTS) };
    if !heapfeed::on() {
        return original(batch, b, c);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the context of the keep-enqueue this call is nested in,
        // on this thread.
        let held = KEEPING.take().map_or_else(Held::default, |keeping| unsafe { kept_at_enqueue(t, *image, keeping) });
        // SAFETY: the batch the title passed, alive for this call.
        unsafe { enqueue_pages(t, *image, batch, held) };
    }
    original(batch, b, c)
}

/// In place of `frame_gpuqueue_enqueue_batch(queue, batch, ...)`: the
/// batch's freed pages are final; then the function.
extern "system" fn enqueueing_batch(queue: usize, batch: usize, c: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(ENQUEUE_BATCH) };
    if !heapfeed::on() {
        return original(queue, batch, c);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the batch the title passed, alive for this call.
        unsafe { release_freed(t, *image, batch) };
    }
    original(queue, batch, c)
}

/// In place of `frame_gpuqueue_discard_batch_items_q(queue, batch)`: the
/// pages on the batch's freed chains go back to the free list unexecuted;
/// nothing goes up (no list reads them), and their marks are forgotten so
/// that none outlives the release. Then the function.
extern "system" fn discarding(queue: usize, batch: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(DISCARD_BATCH) };
    if !heapfeed::on() {
        return original(queue, batch);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the batch the title passed, alive for this call.
        unsafe {
            walk_freed(t, *image, batch, |pool, _, memory, _| {
                if let Some(mark) = pool.and_then(|p| p.mark(memory)) {
                    mark.store(0, Ordering::Release);
                }
                if let Some(mut closes) = pool.and_then(|p| p.closes(memory)) {
                    *closes = Closes::default();
                }
            })
        };
    }
    original(queue, batch)
}

/// In place of `gctx_kick_q(cmdbuf, &token, ctx)`: the kick is noted on
/// this thread for the nested `frame_gpuqueue_enqueue_lists`, which
/// reports the kept page after the close and the trim; then the function.
extern "system" fn kicking(cmdbuf: usize, token: usize, ctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(KICK) };
    if !heapfeed::on() {
        return original(cmdbuf, token, ctx);
    }
    let _note = TABLE.get().map(|_| keep_note(cmdbuf));
    original(cmdbuf, token, ctx)
}

/// In place of `gctx_end_phase_submit(ctx)`: when the context's flag says
/// it enqueues, as [`kicking`] for its page state; then the function.
extern "system" fn phase_submitting(ctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(END_PHASE_SUBMIT) };
    if !heapfeed::on() {
        return original(ctx);
    }
    let _note = TABLE.get().and_then(|(t, _)| {
        let tp = &t.transient;
        // SAFETY: the context the title passed, alive for this call: its
        // flag byte and its page state.
        unsafe {
            (load::<u8>(ctx + tp.submit_flag_at) == tp.submit_flag)
                .then(|| keep_note(ctx + tp.context_cmdbuf_at))
        }
    });
    original(ctx)
}

/// In place of `cctx_kick_async_q(cmdbuf, &token, cctx)`: the kept page
/// from its cursor at entry is final (the batch may be enqueued on another
/// thread before the function returns); then the function, and if the
/// cursor fell beyond the trim meanwhile on the same page, those bytes too,
/// with the mark lowered to the cursor.
extern "system" fn kicking_async(cmdbuf: usize, token: usize, cctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(KICK_ASYNC) };
    if !heapfeed::on() {
        return original(cmdbuf, token, cctx);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(cmdbuf, token, cctx);
    };
    // SAFETY: the context's page state the title passed, alive for this
    // call and after it (its context's).
    let entry = unsafe { kept(t, *image, cmdbuf) };
    let result = original(cmdbuf, token, cctx);
    if let Some(entry) = entry {
        // SAFETY: as above.
        let now = unsafe { page_state(t, cmdbuf) };
        let expected = trimmed(t, entry);
        if now.record == entry.record && now.cursor < expected {
            heapfeed::written(now.cursor, entry.cursor - now.cursor);
            if let Some(mark) = MARKS.pool(t, *image).and_then(|p| p.mark(entry.memory)) {
                mark.store(now.cursor, Ordering::Release);
            }
        }
    }
    result
}

/// A material's instances as its structures hold them now.
struct Instances {
    /// S, the handles H (0: none), the blocks n and the table's slots t.
    shader: usize,
    handles: usize,
    blocks: usize,
    slots: usize,
}

/// # Safety
/// `material` is 0 or a material the title passed, alive for the call, laid
/// out as `t` says.
unsafe fn instances(t: &HeapEvents, material: usize) -> Option<Instances> {
    let m = &t.materials;
    if material == 0 {
        return None;
    }
    // SAFETY: by the contract: P at +0, S at P+0, each read only when not 0.
    unsafe {
        let p: usize = load(material);
        if p == 0 {
            return None;
        }
        let shader: usize = load(p);
        if shader == 0 {
            return None;
        }
        Some(Instances {
            shader,
            handles: load(material + m.handles_at),
            blocks: usize::from(load::<u8>(shader + m.block_count_at)),
            slots: usize::from(load::<u8>(p + m.table_slots_at)),
        })
    }
}

/// Handle `i` of the instances (its pointer at +0).
fn handle(t: &HeapEvents, of: &Instances, i: usize) -> usize {
    of.handles + t.materials.handle * i
}

/// # Safety
/// `of` was read by [`instances`] with handles; handle `i` exists.
unsafe fn stamp(t: &HeapEvents, of: &Instances, i: usize) -> u64 {
    // SAFETY: by the contract.
    unsafe { load(handle(t, of, i) + t.materials.stamp_at) }
}

/// Block `k`'s instance is final.
///
/// # Safety
/// `of` was read by [`instances`] with handles.
unsafe fn block_written(t: &HeapEvents, of: &Instances, k: usize) {
    if k >= of.blocks {
        return;
    }
    // SAFETY: by the contract: handle k of n, and the shader's sizes (u16
    // each), read only when not 0.
    unsafe {
        let sizes: usize = load(of.shader + t.materials.block_sizes_at);
        if sizes == 0 {
            return;
        }
        let size = usize::from(load::<u16>(sizes + size_of::<u16>() * k));
        let ptr: usize = load(handle(t, of, k));
        if ptr != 0 && size != 0 {
            heapfeed::written(ptr, size);
        }
    }
}

/// The texture-index table's instance is final.
///
/// # Safety
/// `of` was read by [`instances`] with handles.
unsafe fn table_written(t: &HeapEvents, of: &Instances) {
    if of.slots == 0 {
        return;
    }
    // SAFETY: by the contract: with slots, the handles are n + 1 and the
    // table's is H[n].
    let ptr: usize = unsafe { load(handle(t, of, of.blocks)) };
    if ptr != 0 {
        heapfeed::written(ptr, t.materials.table_slot * of.slots);
    }
}

/// The setters of a material's instances in flight, which can be inside
/// their function while another thread binds that material
/// (`gbuf_material_set_cb_param_q`, `gbuf_material_set_texture_index_q`,
/// `gbuf_material_rebuild_texture_indices_q`), by the material each was
/// passed, one entry per setter. A setter that replaces a stamped instance
/// stores the new handle before it fills the new instance
/// (set_texture_index: handle @0x144F66A7D, copy of the old table
/// @0x144F66A8E, the slot @0x144F66A2D; rebuild: handle @0x14249A909, the
/// table @0x14249A929; set_cb_param: handle @0x144F969E6, the block
/// @0x144F96A0A), and one that finds the instance unstamped writes it in
/// place; neither holds anything against a bind. A bind in between binds
/// and stamps the handle as it then stands, and the bytes the bind's detour
/// took are of an instance still being written. The card reads them when
/// the list that bound them executes, which can come before the setter's
/// own announcement at its return; on the console the card reads memory at
/// that moment, long after the setter is done. So a bind whose material has
/// a setter in flight ends only when that setter's announcement is queued
/// ([`setters_done`]): what was queued for the bind is then complete, the
/// setter's copy taken after the bind's and applied after it. The setters
/// take only the pool's free-list lock (`xmem_matcb_pool_free_deferred`,
/// held by it and the deferred-free tick for a few stores, never across a
/// wait) and the current thread's allocator, and their detours the feed's
/// lock (never held across a wait); none of them waits for a recording
/// thread, and none calls a bind, so a waiting bind cannot hold up what it
/// waits for. The other two writers of the pool are not among them: every
/// caller found of the instances' creation
/// (`gbuf_material_cb_instances_create_q`) and of the copy of a parameter
/// (`gbuf_material_copy_param_q`, which takes texture slot references
/// before it runs the texture-index setter, itself counted) passes a
/// material placed, cloned or made in the same call.
struct Setters {
    materials: Mutex<Vec<usize>>,
    done: Condvar,
}

static SETTERS: Setters = Setters { materials: Mutex::new(Vec::new()), done: Condvar::new() };

/// How many entries [`SETTERS`] holds: read by every bind with no lock, so
/// that binds take the lock only while some setter is in flight.
static SETTING: AtomicUsize = AtomicUsize::new(0);

/// How many binds wait in [`setters_done`]; changed and read only with
/// [`SETTERS`] locked, so that a setter wakes the waiters only when there
/// are some.
static WAITING: AtomicUsize = AtomicUsize::new(0);

/// A setter of the material's instances in flight on this thread, from
/// before its function to after its announcement.
struct Setting(usize);

impl Setting {
    /// Entered before the title's function: the count's increment is a
    /// locked instruction, so it is visible before any store or load of
    /// the function (the handle's store, the stamp's test).
    fn new(material: usize) -> Self {
        let mut materials = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
        materials.push(material);
        SETTING.fetch_add(1, Ordering::SeqCst);
        Setting(material)
    }
}

impl Drop for Setting {
    /// Left after the setter's announcement is queued.
    fn drop(&mut self) {
        let mut materials = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(i) = materials.iter().position(|&m| m == self.0) {
            materials.swap_remove(i);
        }
        SETTING.fetch_sub(1, Ordering::SeqCst);
        let waiting = WAITING.load(Ordering::Relaxed) != 0;
        drop(materials);
        if waiting {
            SETTERS.done.notify_all();
        }
    }
}

/// At the end of a bind of `material`, with a setter in flight somewhere:
/// waits until no setter of `material` is (its announcement is queued).
fn setters_done(material: usize) {
    let mut materials = SETTERS.materials.lock().unwrap_or_else(PoisonError::into_inner);
    if !materials.contains(&material) {
        return;
    }
    WAITING.fetch_add(1, Ordering::Relaxed);
    while materials.contains(&material) {
        materials = SETTERS.done.wait(materials).unwrap_or_else(PoisonError::into_inner);
    }
    WAITING.fetch_sub(1, Ordering::Relaxed);
}

/// The instances of the material at `material`, as its writer left them.
fn material_written(material: usize, blocks: bool, table: bool) {
    let Some((t, _)) = TABLE.get() else {
        return;
    };
    // SAFETY: the material the title passed to the writer, alive at its
    // return; the handles read only when not 0.
    unsafe {
        let Some(of) = instances(t, material).filter(|of| of.handles != 0) else {
            return;
        };
        if blocks {
            for k in 0..of.blocks {
                block_written(t, &of, k);
            }
        }
        if table {
            table_written(t, &of);
        }
    }
}

/// In place of `gbuf_material_cb_instances_create_q(material)`: the
/// function, then every block and the table.
extern "system" fn material_created(material: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(MATERIAL_CREATE) };
    if !heapfeed::on() {
        return original(material);
    }
    let result = original(material);
    material_written(material, true, true);
    result
}

/// In place of `gbuf_material_set_cb_param_q(material, param, source,
/// size)`: the function, then the parameter's block (its handle read after
/// the function, which may have replaced it); parameter 0 writes nothing.
/// A setter in flight ([`Setting`]) from before the function to after the
/// block.
extern "system" fn material_param_set(material: usize, param: usize, source: usize, size: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { original(MATERIAL_SET_PARAM) };
    if !heapfeed::on() {
        return original(material, param, source, size);
    }
    let _setting = Setting::new(material);
    let result = original(material, param, source, size);
    // A byte, in the low byte of its register.
    let param = param & 0xff;
    if param != 0
        && let Some((t, _)) = TABLE.get()
    {
        let m = &t.materials;
        // SAFETY: the material the title passed, alive at the return: its
        // shader's parameter table (read only when not 0) and the block it
        // names.
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let params: usize = load(of.shader + m.params_at);
                if params != 0 {
                    let k = load::<u16>(params + m.param_stride * (param - 1) + m.param_block_at);
                    block_written(t, &of, usize::from(k));
                }
            }
        }
    }
    result
}

/// In place of `gbuf_material_copy_param_q(material, param, source, source
/// param)`: the function, then, for a constant parameter, its block, which
/// the function wrote whole in place whatever the instance's stamp.
extern "system" fn material_param_copied(material: usize, param: usize, source: usize, source_param: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { original(MATERIAL_COPY_PARAM) };
    if !heapfeed::on() {
        return original(material, param, source, source_param);
    }
    let result = original(material, param, source, source_param);
    // A byte, in the low byte of its register.
    let param = param & 0xff;
    if param != 0
        && let Some((t, _)) = TABLE.get()
    {
        let m = &t.materials;
        // SAFETY: the material the title passed, alive at the return: its
        // shader's parameter table (read only when not 0), the parameter's
        // kind and the block it names.
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let params: usize = load(of.shader + m.params_at);
                if params != 0 {
                    let record = params + m.param_stride * (param - 1);
                    if load::<u8>(record + m.param_kind_at) == m.param_constant {
                        block_written(t, &of, usize::from(load::<u16>(record + m.param_block_at)));
                    }
                }
            }
        }
    }
    result
}

/// In place of `gbuf_material_set_texture_index_q(material, slot)`: the
/// function, then the table; its value passed back. A setter in flight
/// ([`Setting`]) from before the function to after the table.
extern "system" fn material_texture_set(material: usize, slot: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(MATERIAL_SET_TEXTURE) };
    if !heapfeed::on() {
        return original(material, slot);
    }
    let setting = Setting::new(material);
    let result = original(material, slot);
    material_written(material, false, true);
    drop(setting);
    result
}

/// In place of `gbuf_material_rebuild_texture_indices_q(material)`: the
/// function, then the table. A setter in flight ([`Setting`]) from before
/// the function to after the table.
extern "system" fn material_textures_rebuilt(material: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(MATERIAL_REBUILD_TEXTURES) };
    if !heapfeed::on() {
        return original(material);
    }
    let setting = Setting::new(material);
    let result = original(material);
    material_written(material, false, true);
    drop(setting);
    result
}

/// In place of `gbuf_material_bind_instances_q(material, ctx, descriptor)`:
/// each handle the descriptor names whose stamp is 0 (bound for the first
/// time since it was written; a later writer of a stamped handle replaces
/// it) is final; then the function, which reads the handles again, binds
/// and stamps them all; then, while a setter of the material is in flight,
/// the wait for its announcement ([`setters_done`]). The function's stamps
/// and the load of [`SETTING`] are kept in order by a full fence: a setter
/// that the load does not see had not entered when the stamps were stored,
/// so its stamp test finds them and it writes a new instance this bind did
/// not name; one that published a handle this bind read had entered before
/// (the title's stores and loads keep their order on x86-64, and the entry
/// is a locked instruction). Once per draw: a load per named handle when
/// there is nothing to copy, the fence, and a load of the count.
extern "system" fn material_binding(material: usize, ctx: usize, descriptor: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(MATERIAL_BIND) };
    if !heapfeed::on() || descriptor == 0 {
        return original(material, ctx, descriptor);
    }
    if let Some((t, _)) = TABLE.get() {
        let m = &t.materials;
        // SAFETY: the material and the descriptor the title passed, alive
        // for this call: the descriptor's bytes as the table lays them out,
        // the handles it names (which the function stamps).
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let root: u8 = load(descriptor + m.bind_root_at);
                let view: u8 = load(descriptor + m.bind_view_at);
                if (root != m.no_root_constant || view != 0) && of.slots != 0 {
                    if stamp(t, &of, of.blocks) == 0 {
                        table_written(t, &of);
                    }
                }
                let textures = usize::from(load::<u8>(descriptor + m.bind_textures_at));
                let blocks_at = descriptor + m.bind_textures_at + 1 + textures;
                let named = usize::from(load::<u8>(blocks_at));
                for j in 0..named {
                    let k = usize::from(load::<u8>(blocks_at + 1 + j));
                    if k < of.blocks && stamp(t, &of, k) == 0 {
                        block_written(t, &of, k);
                    }
                }
            }
        }
    }
    let result = original(material, ctx, descriptor);
    fence(Ordering::SeqCst);
    if SETTING.load(Ordering::Relaxed) != 0 {
        setters_done(material);
    }
    result
}

/// In place of `gpupool_record48_rebuild_q(set)`: whether it writes a
/// record is read at entry; then the function, and the record it wrote, by
/// the index it returns (passed back).
extern "system" fn record_rebuilt(set: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(RECORD_REBUILD) };
    if !heapfeed::on() {
        return original(set);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(set);
    };
    let r = &t.record_pool;
    // SAFETY: the set the title passed, alive for this call.
    let writes = set != 0 && unsafe { load::<i64>(set + r.rebuild_at) } < 0;
    let result = original(set);
    if writes {
        // SAFETY: the title's global, the pool's descriptor (read only when
        // not 0): its records' base and stride.
        unsafe {
            let pool: usize = global(image + r.pool);
            if pool != 0 {
                let records: usize = load(pool + r.records_at);
                let stride = load::<u32>(pool + r.stride_at) as usize;
                let index = (result & r.index_mask) as usize;
                if records != 0 {
                    heapfeed::written(records + index * stride, r.record);
                }
            }
        }
    }
    result
}

/// In place of `drawpacket_build(item, model, a, b, e)` (the fifth on the
/// stack, passed on there): the function, then the item's 92-byte draw
/// record, which it writes on every path after its write-backs.
extern "system" fn drawpacket_built(item: usize, model: usize, a: u64, b: u64, e: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, u64, u64, u64) -> u64 = unsafe { original(DRAWPACKET_BUILD) };
    if !heapfeed::on() {
        return original(item, model, a, b, e);
    }
    let result = original(item, model, a, b, e);
    if item != 0
        && let Some((t, _)) = TABLE.get()
    {
        // SAFETY: the item the title passed; its caller uses it after the
        // call, so it is alive at the return.
        let record: usize = unsafe { load(item + t.draw_record_at) };
        if record != 0 {
            heapfeed::written(record, t.draw_record);
        }
    }
    result
}

/// The drawpacket item of `entity` for `view` with sub-item 0, as the
/// title's `pass_entity_view_item_find(entity, view, 0)` finds it; 0 if it
/// has none.
///
/// # Safety
/// `entity` is an entity the title's list for the view names, alive while
/// the view's finish job runs, laid out as `t` says.
unsafe fn view_item(t: &HeapEvents, entity: usize, view: u32) -> usize {
    let v = &t.view_items;
    // SAFETY: by the contract: the entity's count of items and their
    // addresses, each item's key read only when the address is not 0.
    unsafe {
        let count = (load::<u32>(entity + v.item_count_at) as usize).min(v.items_most);
        for i in 0..count {
            let item: usize = load(entity + v.items_at + size_of::<u64>() * i);
            if item == 0 {
                continue;
            }
            let key: u32 = load(item + v.item_key_at);
            if key >> v.view_shift == view && (key >> v.sub_shift) & v.sub_mask == 0 {
                return item;
            }
        }
    }
    0
}

/// The key of `object` in the frame's instance map as the finish job forms
/// it, with the pool index `pool` (the object's own, or another for the
/// test below); `None` when the pool has no descriptor (the job would fault
/// there, it does not turn).
///
/// # Safety
/// `object` is 0 or an object the view's list names, laid out as `v` says,
/// in an image at `image`.
unsafe fn instance_key(v: &ViewItems, image: usize, object: usize, pool: usize) -> Option<u32> {
    if object == 0 {
        return Some(0x1FFFF);
    }
    // SAFETY: by the contract: the pools' table is the title's, each
    // descriptor's fields read only when it is not 0.
    unsafe {
        let descriptor: usize = global(image + v.pools + size_of::<u64>() * (pool & 0x1F));
        if descriptor == 0 {
            return None;
        }
        let base: usize = load(descriptor);
        let stride = load::<u32>(descriptor + v.pool_stride_at) as usize;
        let generations: usize = load(descriptor + v.pool_generations_at);
        if stride == 0 || generations == 0 || object < base {
            return None;
        }
        let index = ((object - base) / stride) as u32 & 0x1FFFF;
        let generation: u32 = load(generations + size_of::<u32>() * index as usize);
        Some(index | (pool as u32 & 0x1F) << 17 | (generation << 5) & 0xFFC0_0000)
    }
}

/// Whether the frame's instance map holds `key`, probed as its inserter
/// probes it (a group with an empty control byte ends the search). `map` is
/// its group count and groups, as its globals hold them.
///
/// # Safety
/// `map` is read from the map's globals, as `v` says, while the map stands.
unsafe fn map_holds(v: &ViewItems, map: (u32, usize), key: u32) -> bool {
    let (groups_n, groups) = map;
    // SAFETY: by the contract: each group read only inside the count.
    unsafe {
        if groups_n == 0 || groups == 0 || !groups_n.is_power_of_two() {
            return false;
        }
        let mut h = key ^ key >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        let tag = (h & 0x7F) as u8;
        let mut group = (h >> 7) & (groups_n - 1);
        for _ in 0..groups_n {
            let at = groups + v.map_group * group as usize;
            let mut empty = false;
            for i in 0..16 {
                let control: u8 = load(at + i);
                if control == tag && load::<u32>(at + 16 + 8 * i) == key {
                    return true;
                }
                empty |= control == 0x80;
            }
            if empty {
                return false;
            }
            group = (group + 1) & (groups_n - 1);
        }
        false
    }
}

/// Calls the finish job `original` for `vis`, but first asks the frame's
/// instance map for every object of the view's list as the job will: the
/// job's own probe has no end, so one object the map does not hold keeps it
/// turning and the frame never begins (the stall reporter's "no frame
/// begun", then the title's watchdog). Such entries are left out of the
/// list the job reads (a list of our own, the title's put back at the
/// return), so their objects are not drawn in this view this frame. Costs a hash
/// probe per run of entries naming the same object; the list is untouched
/// when every object is held.
///
/// # Safety
/// `vis` is the view the title passed to its finish job, at the job's entry.
unsafe fn without_unheld(vis: usize, original: extern "system" fn(usize) -> u64) -> u64 {
    let Some(&(ref t, image)) = TABLE.get() else {
        return original(vis);
    };
    let v = &t.view_items;
    if vis == 0 || v.map == 0 {
        return original(vis);
    }
    // SAFETY: the view the title passed and its list, which only its job
    // reads while it runs; each entry, object and entity as the job reads
    // them; the list's globals written back before the return.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return original(vis);
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 || count == 0 || count > WALK_GUARD {
            return original(vis);
        }
        let map = (global::<u32>(image + v.map), global::<usize>(image + v.map + size_of::<u64>()));
        // The verdict of the entry before, by its object and pool: entries in
        // a row often name the same object, and the map does not change
        // before the job runs.
        let mut last: Option<(usize, usize, bool)> = None;
        let mut unheld = |i: usize| -> bool {
            let entry = entries + v.entry * i;
            let entity: usize = load(entry + v.entry_entity_at);
            if entity != 0 && load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                return false;
            }
            let object: usize = load(entry + v.entry_object_at);
            let pool = if object == 0 { 0 } else { load::<u8>(object + v.pool_at) as usize };
            if let Some((o, p, verdict)) = last
                && (o, p) == (object, pool)
            {
                return verdict;
            }
            let verdict = instance_key(v, image, object, pool).is_some_and(|key| !map_holds(v, map, key));
            last = Some((object, pool, verdict));
            verdict
        };
        let Some(first) = (0..count).find(|&i| unheld(i)) else {
            return original(vis);
        };
        // Eight-byte words, as aligned as the title's entries.
        let words = v.entry / size_of::<u64>();
        let mut kept: Vec<u64> = Vec::with_capacity(count * words);
        let mut left = 0;
        for i in 0..count {
            let entry = entries + v.entry * i;
            if i >= first && unheld(i) {
                left += 1;
                continue;
            }
            kept.extend_from_slice(std::slice::from_raw_parts(entry as *const u64, words));
        }
        let entries_at = (list + v.entries_at) as *mut usize;
        let count_at = (list + v.count_at) as *mut u32;
        entries_at.write_volatile(kept.as_ptr() as usize);
        count_at.write_volatile((count - left) as u32);
        let result = original(vis);
        entries_at.write_volatile(entries);
        count_at.write_volatile(count as u32);
        result
    }
}

/// In place of `frameheap_view_finish_fill_items(vis)`: the function, then
/// the per-LOD instance lists of the items it filled, final now: the items
/// of the view's CPU-path entities, each list whole (as many entries as the
/// item's draw record says; the function fills a part).
extern "system" fn view_finished(vis: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(VIEW_FINISH) };
    // SAFETY: the view the title passed, at the entry of its finish job.
    let result = unsafe { without_unheld(vis, original) };
    if !heapfeed::on() {
        return result;
    }
    let Some((t, image)) = TABLE.get() else {
        return result;
    };
    if vis == 0 {
        return result;
    }
    let v = &t.view_items;
    // SAFETY: the view the title passed, alive at the return (its finish
    // job goes on with it); the view's list of CPU-path instances, which the
    // function has just walked and no other thread changes while the view's
    // job runs; each entity and item as the function read them.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return result;
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 {
            return result;
        }
        // Consecutive entries of one entity are the rule: its item is told
        // once.
        let (mut last, mut told) = (0, 0);
        for i in 0..count.min(WALK_GUARD) {
            let entity: usize = load(entries + v.entry * i + v.entry_entity_at);
            if entity == 0 || entity == last || load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                continue;
            }
            last = entity;
            let item = view_item(t, entity, view as u32);
            if item == 0 || item == told {
                continue;
            }
            told = item;
            let record: usize = load(item + t.draw_record_at);
            if record == 0 {
                continue;
            }
            let bytes = load::<u32>(record + v.record_count_at) as usize * v.list_entry;
            for lod in 0..v.lods {
                let lod_list: usize = load(item + v.lod_lists_at + size_of::<u64>() * lod);
                if lod_list != 0 && bytes != 0 {
                    heapfeed::written(lod_list, bytes);
                }
            }
        }
    }
    result
}

/// Detours the title's statements that a range of its graphics heap is
/// written, in the image at `base`, if it is a build we have them for, and
/// tells the feed when all are in (`larp_gpu::heapfeed::hooked`):
/// without all of them the heap is not fed (its buffers have host copies
/// of their own). Call before the title runs.
pub fn heap_events(blake3_hex: &str, base: usize) {
    let Some(events) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.heap_events) else {
        return;
    };
    let _ = TABLE.set((events, base));
    let e = &events;
    // The enqueues and the discard first, which take what the kicks note
    // and mark; the flip before the write-back, whose marks it takes. Until
    // the feed is told the hooks are in, each placed hook only calls the
    // function.
    let detours: [(&str, &Function, usize, usize); 17] = [
        ("frame_gpuqueue_enqueue_lists", &e.enqueue_lists, enqueueing_lists as *const () as usize, ENQUEUE_LISTS),
        ("frame_gpuqueue_enqueue_batch", &e.enqueue_batch, enqueueing_batch as *const () as usize, ENQUEUE_BATCH),
        (
            "frame_gpuqueue_discard_batch_items_q",
            &e.discard_batch,
            discarding as *const () as usize,
            DISCARD_BATCH,
        ),
        ("gctx_kick_q", &e.kick, kicking as *const () as usize, KICK),
        ("gctx_end_phase_submit", &e.end_phase_submit, phase_submitting as *const () as usize, END_PHASE_SUBMIT),
        ("cctx_kick_async_q", &e.kick_async, kicking_async as *const () as usize, KICK_ASYNC),
        ("frameheap_flip", &e.flip, flipping as *const () as usize, FLIP),
        ("xmem_cache_writeback_range", &e.writeback, written_back as *const () as usize, WRITEBACK),
        ("gbuf_material_cb_instances_create_q", &e.material_create, material_created as *const () as usize, MATERIAL_CREATE),
        ("gbuf_material_set_cb_param_q", &e.material_set_param, material_param_set as *const () as usize, MATERIAL_SET_PARAM),
        (
            "gbuf_material_copy_param_q",
            &e.material_copy_param,
            material_param_copied as *const () as usize,
            MATERIAL_COPY_PARAM,
        ),
        (
            "gbuf_material_set_texture_index_q",
            &e.material_set_texture,
            material_texture_set as *const () as usize,
            MATERIAL_SET_TEXTURE,
        ),
        (
            "gbuf_material_rebuild_texture_indices_q",
            &e.material_rebuild_textures,
            material_textures_rebuilt as *const () as usize,
            MATERIAL_REBUILD_TEXTURES,
        ),
        ("gbuf_material_bind_instances_q", &e.material_bind, material_binding as *const () as usize, MATERIAL_BIND),
        ("gpupool_record48_rebuild_q", &e.record_rebuild, record_rebuilt as *const () as usize, RECORD_REBUILD),
        ("drawpacket_build", &e.drawpacket_build, drawpacket_built as *const () as usize, DRAWPACKET_BUILD),
        ("frameheap_view_finish_fill_items", &e.view_finish, view_finished as *const () as usize, VIEW_FINISH),
    ];
    for (name, f, hook, row) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &ORIGINALS[row]) } {
            Ok(()) => (),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; the hooks after it are not placed and the \
                     graphics heap is not fed (heap events)",
                    f.rva
                );
                return;
            }
        }
    }
    let close = &e.transient.close_call;
    // SAFETY: as the detours above; the hook calls the function the call named.
    if let Err(e) = unsafe { larp_loader::call_site(base + close.rva, &close.bytes, closing as *const () as usize) } {
        tracing::warn!("hook: the close of a context at title+{:#x} not placed: {e}; transient pages go up whole", close.rva);
    }
    heapfeed::hooked();
}
