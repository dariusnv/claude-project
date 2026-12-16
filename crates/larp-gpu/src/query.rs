//! Query heaps, and the title's occlusion queries on the host GPU.
//!
//! A title heap keeps one answer per query ([`Answers`]). The title's
//! occlusion queries run as host queries in segments ([`OnList`]): at every
//! title Begin or End the host query open on the host list is ended, and if
//! title queries are still open a new one is begun, so at most one host
//! occlusion query is active at a time although the title nests them
//! (Vulkan forbids two active queries of one type). A segment no title draw
//! has reached the host in is not ended there while queries stay open: it
//! goes on for them. Each segment's count is
//! added to every title query that was open for it when the list has run
//! (a segment no title draw reached the host in counts nothing, and is not);
//! the title's `ResolveQueryData` stores the answers into its buffer when
//! the resolving list has run (`crate::list` `resolve_queries`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x0d9658ae,
        0xed45,
        0x469e,
        [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// D3D12 query types.
pub(crate) const OCCLUSION: u32 = 0;
pub(crate) const BINARY_OCCLUSION: u32 = 1;
pub(crate) const TIMESTAMP: u32 = 2;
pub(crate) const PIPELINE_STATISTICS: u32 = 3;
/// D3D12's occlusion heap type.
const HEAP_OCCLUSION: u32 = 0;

/// The answer of an occlusion query the host did not count: a million
/// samples, visible to every test.
pub(crate) const OLD: u64 = 1 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    kind: u32,
    count: u32,
    nodes: u32,
}

/// A heap's answers, one per query: the answer, then a second word, left
/// at 0. Held by the heap and by every host list whose steps name them,
/// until it is reset.
pub(crate) struct Answers {
    words: Box<[[AtomicU64; 2]]>,
}

impl Answers {
    fn answer(&self, index: u32) -> usize {
        std::ptr::from_ref(&self.words[index as usize][0]) as usize
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: Desc,
    answers: Arc<Answers>,
}

/// Our query heap behind `this`, if it is one.
fn heap<'a>(this: This) -> Option<&'a Heap> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes an object of ours; its table says which.
    let ours = unsafe { &*this }.table() == FUNCTIONS.0.as_ptr();
    // SAFETY: a heap of ours.
    ours.then(|| unsafe { &*this.cast::<Heap>() })
}

/// The occlusion heap behind `this` and query `index` in it, if the layer
/// answers it (an occlusion heap, `index` in it).
fn occlusion<'a>(this: This, index: u32) -> Option<&'a Heap> {
    let heap = heap(this).filter(|h| h.desc.kind == HEAP_OCCLUSION)?;
    if index >= heap.desc.count {
        return None;
    }
    Some(heap)
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let words = (0..desc.count).map(|_| [AtomicU64::new(OLD), AtomicU64::new(0)]).collect();
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        answers: Arc::new(Answers { words }),
    });
    object::hand_out(heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

/// The title's `ResolveQueryData(heap, OCCLUSION, first, n)` with the
/// queries answered: the heap's answers (to be held by the resolving list)
/// and the address of each answer of `first..first + n` that is in the heap
/// (the rest are not resolved). `None`: not one the layer answers.
pub(crate) fn resolved(this: This, kind: u32, first: u32, n: u32) -> Option<(Arc<Answers>, Vec<usize>)> {
    if kind != OCCLUSION {
        return None;
    }
    let heap = heap(this).filter(|h| h.desc.kind == HEAP_OCCLUSION)?;
    let end = first.saturating_add(n);
    let inside = end.min(heap.desc.count);
    let at = (first..inside).map(|i| heap.answers.answer(i)).collect();
    Some((heap.answers.clone(), at))
}

/// The answer at `at` (one of [`Answers`]), as the resolving list's landing
/// stores it into the title's buffer (`crate::queue::Written::Answer`).
pub(crate) fn landed(at: usize) -> u64 {
    // SAFETY: an answer of a heap the resolving list holds.
    let value = unsafe { &*(at as *const AtomicU64) }.load(Ordering::Relaxed);
    value
}

/// Host queries a chunk of a list's slots holds.
const CHUNK: u32 = 512;

/// The most title queries open on one host list at once; a Begin beyond is
/// not counted (the old answer).
const OPEN_MOST: usize = 64;

/// A host list's occlusion queries (`crate::host::HostList::queries`).
#[derive(Default)]
pub(crate) struct OnList {
    state: std::sync::Mutex<Queries>,
    /// A title query is open on the list: its draws are told
    /// ([`drawn`]).
    open: std::sync::atomic::AtomicBool,
    /// True once any occlusion query segment/open query was recorded on the
    /// list since its last reset (even after `EndQuery` / `close` cleared `open`).
    touched: std::sync::atomic::AtomicBool,
    /// The title's draws on the list while a title query was open there, and
    /// those of them that reached the host ([`drawn`]): what an open query
    /// counts is their growth from its baseline ([`Open::from`]).
    draws: std::sync::atomic::AtomicU64,
    recorded: std::sync::atomic::AtomicU64,
}

impl OnList {
    pub(crate) fn open(&self) -> bool {
        self.open.load(Ordering::Relaxed)
    }
    pub(crate) fn has_work(&self) -> bool {
        self.open() || self.touched.load(Ordering::Relaxed)
    }
    /// The list's steps name `answers` (a resolve's): held until its reset.
    pub(crate) fn hold(&self, answers: Arc<Answers>) {
        self.state().hold(&answers);
    }
    fn state(&self) -> std::sync::MutexGuard<'_, Queries> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// The list's draw counts now ([`OnList::draws`]).
    fn counts(&self) -> (u64, u64) {
        (self.draws.load(Ordering::Relaxed), self.recorded.load(Ordering::Relaxed))
    }
}

#[derive(Default)]
struct Queries {
    /// Host query heaps and their mapped read-back buffers, from [`IDLE`]
    /// and back to it at the reset.
    chunks: Vec<Chunk>,
    /// Slots taken since the reset, from the first chunk's first on.
    used: u32,
    /// The title queries open on the list.
    open: Vec<Open>,
    /// The host slot of the segment open now, and the list's count of draws
    /// that reached the host where it began ([`OnList::counts`]).
    segment: Option<u32>,
    segment_from: u64,
    /// The slot lists of queries no longer open, emptied, for the next
    /// ones begun (at most [`OPEN_MOST`]).
    spare: Vec<Vec<u32>>,
    /// Answers the list's steps name, each once.
    held: Vec<Arc<Answers>>,
}

struct Chunk {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12QueryHeap,
    back: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    data: *const u64,
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping
// read once the list has run.
unsafe impl Send for Chunk {}

/// Chunks no list has: a list takes its chunks from here and gives them
/// back at its reset, so whichever lists carry the title's queries share a
/// few chunks, and none is made while a frame is recorded once these are
/// (each is a query heap and a committed buffer of the host's).
///
/// None is released: there are never more than the lists had between them
/// when each kept its own, and a chunk's mapping stays good for whatever
/// still names an address in it.
static IDLE: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
/// Chunks made with the host device, before the title records anything.
const IDLE_FIRST: usize = 8;

fn idle() -> std::sync::MutexGuard<'static, Vec<Chunk>> {
    IDLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The host device is made: the first idle chunks.
pub(crate) fn prewarm(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) {
    let made: Vec<Chunk> = (0..IDLE_FIRST).map_while(|_| chunk_on(device)).collect();
    idle().extend(made);
}

/// A title query open on a host list.
pub(crate) struct Open {
    answers: Arc<Answers>,
    index: u32,
    /// The title's draws while it was open, and those that reached the
    /// host: counted up to `from` ([`Open::count`]).
    draws: u64,
    recorded: u64,
    /// The list's draw counts ([`OnList::counts`]) where `draws` and
    /// `recorded` were last brought up to date.
    from: (u64, u64),
    /// The host slots of its segments on this list whose steps are not
    /// recorded yet ([`Queries::flush`]).
    slots: Vec<u32>,
    /// Begun on this list, its step from zero not recorded yet.
    fresh: bool,
    segments: u32,
    /// It was begun in an earlier part of its title list ([`hand_over`]).
    cut: bool,
    /// A segment could not be had for it (no host slot).
    lost: bool,
}

impl Open {
    /// Adds the draws on `list` since `from` to its counts.
    fn count(&mut self, list: &crate::host::HostList) {
        let now = list.queries().counts();
        self.draws += now.0 - self.from.0;
        self.recorded += now.1 - self.from.1;
        self.from = now;
    }
}

impl Queries {
    fn hold(&mut self, answers: &Arc<Answers>) {
        if !self.held.iter().any(|a| Arc::ptr_eq(a, answers)) {
            self.held.push(answers.clone());
        }
    }

    /// The steps that give query `o` its count on this list, done when the
    /// list has run: from zero if it was begun here, then each segment's
    /// count added. Recorded when it ends or goes on in the next part, not
    /// at each segment: a query the title never ends on the list (the
    /// per-item queries of a context whose +0xC is not 1) gets only the old
    /// answer at the close.
    fn flush(&self, list: &crate::host::HostList, o: &mut Open) {
        let at = o.answers.answer(o.index) as *mut u8;
        if std::mem::take(&mut o.fresh) {
            list.defer_write(at, crate::queue::Written::Own(0), 8);
        }
        for slot in o.slots.drain(..) {
            let chunk = &self.chunks[(slot / CHUNK) as usize];
            // SAFETY: inside the chunk's mapping.
            let from = unsafe { chunk.data.add((slot % CHUNK) as usize) } as usize;
            list.defer_write(at, crate::queue::Written::Add(from), 8);
        }
    }

    /// Ends the open segment, if any: its count goes to every open query.
    /// A segment no title draw reached the host in counts nothing (the
    /// layer's own draws are kept out of segments, [`outside`]): its count
    /// goes to none.
    fn end_segment(&mut self, list: &crate::host::HostList) {
        let Some(slot) = self.segment.take() else { return };
        let chunk = &self.chunks[(slot / CHUNK) as usize];
        // SAFETY: an open list; our heap, the slot begun on it.
        unsafe {
            list.list()
                .EndQuery(&chunk.heap, windows::Win32::Graphics::Direct3D12::D3D12_QUERY_TYPE_OCCLUSION, slot % CHUNK)
        };
        if list.queries().counts().1 == self.segment_from {
            return;
        }
        for q in &mut self.open {
            q.segments += 1;
            q.slots.push(slot);
        }
    }

    /// At a title Begin or End: ends the open segment, unless no title draw
    /// has reached the host in it. Such a segment has counted nothing (every
    /// title draw on the host is counted for its list, and the layer's own
    /// draws run [`outside`]), so it goes on for the queries open after the
    /// boundary ([`Queries::begin_segment`] begins none over it): a host
    /// query ended, another begun and a slot fewer where two boundaries
    /// have no draw between them.
    fn cut_segment(&mut self, list: &crate::host::HostList) {
        if self.segment.is_some() && list.queries().counts().1 == self.segment_from {
            return;
        }
        self.end_segment(list);
    }

    /// Query `o` is no longer open: its slot list, emptied, is kept for the
    /// next one begun.
    fn spare(spare: &mut Vec<Vec<u32>>, o: Open) {
        if spare.len() < OPEN_MOST {
            let mut slots = o.slots;
            slots.clear();
            spare.push(slots);
        }
    }

    /// Begins a segment for the open queries, if there are any and none is
    /// open for them; with no query open, a segment left open at the
    /// boundary ([`Queries::cut_segment`]) ends.
    fn begin_segment(&mut self, list: &crate::host::HostList) {
        if self.open.is_empty() {
            self.end_segment(list);
            return;
        }
        if self.segment.is_some() {
            return;
        }
        let slot = self.used;
        if (slot / CHUNK) as usize >= self.chunks.len() {
            // The lock is let go before a chunk is made: the driver's
            // calls keep no other list's reset waiting.
            let kept = idle().pop();
            match kept.or_else(chunk) {
                Some(c) => self.chunks.push(c),
                None => {
                    for q in &mut self.open {
                        q.lost = true;
                    }
                    return;
                }
            }
        }
        self.used += 1;
        let chunk = &self.chunks[(slot / CHUNK) as usize];
        // SAFETY: an open list and our heap; no other host occlusion query
        // is active on it.
        unsafe {
            list.list()
                .BeginQuery(&chunk.heap, windows::Win32::Graphics::Direct3D12::D3D12_QUERY_TYPE_OCCLUSION, slot % CHUNK)
        };
        self.segment = Some(slot);
        self.segment_from = list.queries().counts().1;
    }
}

/// Query `q`, no longer open on `list`, is answered: the old answer if the
/// host could not count it.
fn finish(list: &crate::host::HostList, q: &Open) {
    let why = if q.lost {
        Some(C_NO_SLOT)
    } else if q.draws > 0 && q.recorded == 0 {
        Some(C_NONE_DRAWN)
    } else {
        None
    };
    if why.is_some() {
        list.defer_write(q.answers.answer(q.index) as *mut u8, crate::queue::Written::Own(OLD), 8);
    }
}

/// A chunk of host slots: an occlusion heap and a mapped read-back buffer.
fn chunk() -> Option<Chunk> {
    chunk_on(&crate::host::host()?.device)
}

fn chunk_on(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Option<Chunk> {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = crate::host::buffer_desc(u64::from(CHUNK) * 8, D3D12_RESOURCE_FLAG_NONE);
    // SAFETY: plain object creation; a read-back buffer stays mapped (it
    // is read only after the lists that resolve into it have run).
    let made = unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: CHUNK, NodeMask: 0 },
                &mut heap,
            )
            .and_then(|()| {
                device.CreateCommittedResource(
                    &readback,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
            })
            .and_then(|()| back.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
    };
    if let Err(e) = made {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(error = %e, "occlusion queries: no host query heap, the title's queries answer a million samples"));
        return None;
    }
    Some(Chunk { heap: heap?, back: back?, data: data.cast() })
}

/// The title's `BeginQuery(heap, kind, index)` on host list `list`.
pub(crate) fn begin(list: &crate::host::HostList, heap: This, kind: u32, index: u32) {
    if kind != OCCLUSION {
        return;
    }
    let Some(heap) = occlusion(heap, index) else { return };
    let mut q = list.queries().state();
    list.queries().touched.store(true, Ordering::Relaxed);
    q.hold(&heap.answers);
    q.cut_segment(list);
    // Begun again while open: what it counted so far is not its answer.
    if let Some(at) = q.open.iter().position(|o| Arc::ptr_eq(&o.answers, &heap.answers) && o.index == index) {
        let o = q.open.remove(at);
        Queries::spare(&mut q.spare, o);
    }
    if q.open.len() >= OPEN_MOST {
        list.defer_write(heap.answers.answer(index) as *mut u8, crate::queue::Written::Own(OLD), 8);
        q.begin_segment(list);
        return;
    }
    let slots = q.spare.pop().unwrap_or_default();
    q.open.push(Open {
        answers: heap.answers.clone(),
        index,
        draws: 0,
        recorded: 0,
        from: list.queries().counts(),
        slots,
        fresh: true,
        segments: 0,
        cut: false,
        lost: false,
    });
    q.begin_segment(list);
    list.queries().open.store(true, Ordering::Relaxed);
}

/// The title's `EndQuery(heap, kind, index)` on host list `list`.
pub(crate) fn end(list: &crate::host::HostList, heap: This, kind: u32, index: u32) {
    if kind != OCCLUSION {
        return;
    }
    let Some(heap) = occlusion(heap, index) else { return };
    let mut q = list.queries().state();
    list.queries().touched.store(true, Ordering::Relaxed);
    q.hold(&heap.answers);
    match q.open.iter().position(|o| Arc::ptr_eq(&o.answers, &heap.answers) && o.index == index) {
        None => {
            list.defer_write(heap.answers.answer(index) as *mut u8, crate::queue::Written::Own(OLD), 8);
        }
        Some(at) => {
            q.cut_segment(list);
            let mut o = q.open.remove(at);
            o.count(list);
            q.flush(list, &mut o);
            finish(list, &o);
            Queries::spare(&mut q.spare, o);
            q.begin_segment(list);
        }
    }
    list.queries().open.store(!q.open.is_empty(), Ordering::Relaxed);
}

/// A title draw on `list` (`ran`: recorded on the host), with title
/// queries open there: counted for them on the list ([`OnList::draws`]).
pub(crate) fn drawn(list: &crate::host::HostList, ran: bool) {
    let on = list.queries();
    if !on.open() {
        return;
    }
    on.draws.fetch_add(1, Ordering::Relaxed);
    if ran {
        on.recorded.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records `work`, a draw of the layer's own, into `list` outside the
/// title's queries: the open segment ends before it and another begins
/// after, so no query counts its samples.
pub(crate) fn outside(list: &crate::host::HostList, work: impl FnOnce()) {
    if !list.queries().open() {
        return work();
    }
    list.queries().state().end_segment(list);
    work();
    list.queries().state().begin_segment(list);
}

/// `list` is closed where its title list waits for a memory value
/// (`crate::list` `cut`): the open segment ends there, and the open
/// queries go on in the next part ([`take_over`]).
pub(crate) fn hand_over(list: &crate::host::HostList) -> Vec<Open> {
    let mut q = list.queries().state();
    q.end_segment(list);
    list.queries().open.store(false, Ordering::Relaxed);
    let mut open = std::mem::take(&mut q.open);
    for o in &mut open {
        o.count(list);
        q.flush(list, o);
        o.cut = true;
    }
    open
}

/// The queries `open` of the part before `list` go on in it.
pub(crate) fn take_over(list: &crate::host::HostList, mut open: Vec<Open>) {
    if open.is_empty() {
        return;
    }
    let mut q = list.queries().state();
    let now = list.queries().counts();
    for o in &mut open {
        q.hold(&o.answers);
        o.from = now;
    }
    q.open = open;
    q.begin_segment(list);
    list.queries().touched.store(true, Ordering::Relaxed);
    list.queries().open.store(true, Ordering::Relaxed);
}

/// Consume open query records while retaining the per-list vector allocation.
fn drain_open<T>(open: &mut Vec<T>, mut finish: impl FnMut(T)) {
    for item in open.drain(..) {
        finish(item);
    }
}

/// Before `list` closes: its open segment ends, queries still open get the
/// old answer, and the counts are resolved into the chunks' buffers.
pub(crate) fn close(list: &crate::host::HostList) {
    use windows::Win32::Graphics::Direct3D12::D3D12_QUERY_TYPE_OCCLUSION;
    let mut q = list.queries().state();
    if q.used == 0 && q.open.is_empty() {
        return;
    }
    q.end_segment(list);
    list.queries().open.store(false, Ordering::Relaxed);
    let Queries { open, spare, .. } = &mut *q;
    drain_open(open, |o| {
        list.defer_write(
            o.answers.answer(o.index) as *mut u8,
            crate::queue::Written::Own(OLD),
            8,
        );
        Queries::spare(spare, o);
    });
    let used = q.used;
    for (i, chunk) in q.chunks.iter().enumerate() {
        let from = i as u32 * CHUNK;
        if from >= used {
            break;
        }
        // SAFETY: an open list; our heap and read-back buffer, the slots
        // begun and ended on this list.
        unsafe {
            list.list()
                .ResolveQueryData(&chunk.heap, D3D12_QUERY_TYPE_OCCLUSION, 0, (used - from).min(CHUNK), &chunk.back, 0)
        };
    }
}

/// `list` is reset: its slots are free, the answers it held let go.
pub(crate) fn reset(list: &crate::host::HostList) {
    let mut q = list.queries().state();
    q.used = 0;
    q.segment = None;
    let Queries { open, spare, .. } = &mut *q;
    for o in open.drain(..) {
        Queries::spare(spare, o);
    }
    q.held.clear();
    // The list's last submission has finished (`HostList::clear`), as
    // before the list itself took its slots again: its chunks are any
    // list's now.
    if !q.chunks.is_empty() {
        idle().append(&mut q.chunks);
    }
    list.queries().touched.store(false, Ordering::Relaxed);
    list.queries().open.store(false, Ordering::Relaxed);
}

const C_NONE_DRAWN: usize = 28;
const C_NO_SLOT: usize = 29;


