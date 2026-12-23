//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::Arc;

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::tablefill::Described;

/// A root argument's constants: up to sixteen dwords in place, more in a
/// `Vec`. A list's roots are emptied when it is reset, so a `Vec` for each
/// was an allocation per constants argument of every list recorded.
#[derive(Debug, Clone)]
enum RootWords {
    Few { len: u8, data: [u32; 16] },
    Many(Vec<u32>),
}

impl RootWords {
    const fn new() -> Self {
        RootWords::Few { len: 0, data: [0; 16] }
    }

    /// Writes `values` from dword `offset` on; dwords before it that were
    /// never written read 0.
    fn write(&mut self, offset: usize, values: &[u32]) {
        let end = offset + values.len();
        match self {
            RootWords::Few { len, data } if end <= data.len() => {
                data[offset..end].copy_from_slice(values);
                *len = (*len).max(end as u8);
            }
            RootWords::Few { len, data } => {
                let mut many = Vec::with_capacity(end);
                many.extend_from_slice(&data[..usize::from(*len)]);
                many.resize(end, 0);
                many[offset..end].copy_from_slice(values);
                *self = RootWords::Many(many);
            }
            RootWords::Many(many) => {
                if many.len() < end {
                    many.resize(end, 0);
                }
                many[offset..end].copy_from_slice(values);
            }
        }
    }
}

impl std::ops::Deref for RootWords {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        match self {
            RootWords::Few { len, data } => &data[..usize::from(*len)],
            RootWords::Many(many) => many,
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(RootWords),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
        })
    };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Whether a draw with `p` that the quad sample mask does this to is not to
/// show until its variant is made. The title fades characters and distant
/// models in and out by this mask, and without the variant every pixel is
/// drawn: at one pixel of the quad or none, nothing is nearer to the mask
/// than that. Not where the pixel stage stores for the pixels there are.
fn faint(class: Quad, p: &HostPipeline) -> bool {
    match class {
        Quad::Whole => false,
        Quad::Pixels(0, _) => true,
        Quad::Pixels(pixels, _) => {
            pixels.count_ones() == 1 && !p.stages.iter().any(|s| s.shader.stage == "pixel" && stores(s))
        }
    }
}

/// Whether the stage's code can store to memory or textures.
fn stores(s: &crate::pipeline::host::Stage) -> bool {
    let t = s.translated();
    t.stores || t.stores_by_address || t.stores_images
}

/// The render targets last set on a host list (`State::targets_viewed`):
/// setting the same again makes a host view per target and the depth
/// view, and calls `OMSetRenderTargets`, for nothing. Forgotten where
/// something else may have set the list's targets (`State::set_again`)
/// and when the state is cleared.
#[derive(Default)]
struct SentTargets {
    /// The host list's number (`HostList::id`); None: nothing known.
    list: Option<u64>,
    /// Each target as set: its host texture (0 for a typed null view) and
    /// its record, which gives its view; and the depth view's.
    views: Vec<(usize, crate::descriptor::RtvRecord)>,
    depth: Option<(usize, crate::descriptor::RtvRecord)>,
    /// The same of the targets being set now, to compare.
    next: Vec<(usize, crate::descriptor::RtvRecord)>,
}

impl SentTargets {
    fn forget(&mut self) {
        self.list = None;
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    cached_pipeline: Option<(usize, Arc<crate::pipeline::host::HostPipeline>)>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, whether targets were, the viewports, the
    /// scissors, the blend factor and the stencil reference.
    topology_set: bool,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    /// The targets last set on the host list ([`SentTargets`]).
    targets_sent: SentTargets,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The host list has empty scissor rectangles in place of the title's, for
    /// a draw that is not to show ([`State::hide`]).
    quad_hidden: bool,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, [usize; 2], u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The views of constants made once for every list that the list's
    /// tables name (`HostHeap::constants_once`): title heap, buffer, byte
    /// offset, bytes; let go with its dynamic slots.
    constants_held: Vec<(usize, usize, u64, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The buffers of the raw views [`State::raw_view`] put in `held` lately
    /// (by pointer, four of them in turn), so a buffer most raw views of a
    /// list show is held once.
    held_raw: ([usize; 4], usize),
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, by the table's index in
    /// its array (`crate::tablefill`): a persistent table is bound again
    /// at whatever slot with no fill, and its list stands while nothing
    /// wrote into it.
    persistent: crate::host::FastMap<u32, Box<Built>>,
    /// Recycled [`Built`] allocations for [`State::persistent`], capped so
    /// idle lists do not retain per-table scratch buffers indefinitely.
    built_pool: Vec<Box<Built>>,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of, for the last two heaps asked (the one asked
    /// last first).
    singles: [(usize, Vec<u32>); 2],
    /// Inline 4-byte-aligned bump-pointer scratch slab for `SLOT_TABLES`
    /// descriptor-slot lists, avoiding `HostList::scratch` Mutex locks and
    /// 256-byte padding on every table bind.
    table_slab: TableSlab,
    /// The raw view of each scratch chunk that holds lists, by the title
    /// heap and the chunk's buffer: its dynamic slot; under chunk 0, the
    /// slot that reads zeros for null constant views
    /// ([`State::null_constants`]). With the chunk's GPU address.
    list_views: crate::host::FastMap<(usize, usize), (u32, u64)>,
    /// Per-list deduplication of `Constants::At` raw SRVs keyed by
    /// `(heap_key, buffer_raw, offset, aligned_size) -> slot`.
    const_at_cache: crate::host::FastMap<(usize, usize, u64, u64), u32>,
    /// Where the constants shown at each of those slots are, by the title heap and the slot:
    /// what a program reads by address (`larp_shader::emit::PromoCbv`).
    const_places: crate::host::FastMap<(usize, u32), ConstPlace>,
    /// The programs' own descriptor tables the list has ([`State::static_table`]): the first
    /// slot of each, by all that it is made of.
    static_tables: crate::host::FastMap<Box<[u32]>, u32>,
    /// The single slots made to show a buffer view (a twin, a view taken
    /// as a slot alone: [`State::shown_slot`]), by the title heap, the view
    /// and the count of changes (`crate::descriptor::stage::seq`) the slot
    /// was made under.
    shown_slots: crate::host::FastMap<(usize, View, u64), u32>,
    /// Texture object SRVs by heap, held host texture and description.
    texture_slots: crate::host::FastMap<(usize, usize, Option<[u32; 10]>), u32>,
    /// Root constant buffer views filled into the list's scratch memory
    /// ([`root_view`]), by (address, bytes): the host address of the fill
    /// and the list's refresh key (`HostList::refresh_key`) it was made
    /// under.
    root_fills: crate::host::FastMap<(u64, u64), (u64, (u64, u64))>,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: UploadBlocks,
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// The entries its lists found, by record ([`EntryCache`]).
    entry_cache: EntryCache,
    /// The transient tables' lists its builds finished, by their records
    /// ([`KeptLists`]).
    kept_lists: KeptLists,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>)>,
    /// Host-side vertex/index buffer views last emitted onto the active host
    /// command list, used to avoid redundant `IASetVertexBuffers` /
    /// `IASetIndexBuffer` calls when `input_vertex`/`input_index` invalidate
    /// (e.g. `stage::seq` or `frame` ticks) while the host GPU views did not change.
    host_input: HostInputViews,
    /// True only right after [`State::clear_for_recycle`], so [`State::reset`]
    /// on an untouched spare state can skip a redundant [`State::clear`].
    recycled_clean: bool,
    /// Per-`State` cache for [`crate::memory::ready_cached`].
    memory_ready_cache: Option<crate::memory::ReadyCache>,
    /// Incremented whenever bound heaps, root tables, root bindings, or list
    /// parts change on this `State`.
    tables_epoch: u64,
    /// Per-`State` cache for [`State::table_lists`] across consecutive draws
    /// with unchanged pipeline, list, part, live serial, heap, epoch and counts.
    table_lists_cache: Vec<TableListsCache>,
    /// The stages' own lists last put ([`OwnPut`], [`OWN_PUTS`] of them, and
    /// the next slot to replace): a bind whose own lists' words match one under
    /// the same stamp reuses where they lie in scratch memory.
    own_puts: ([OwnPut; OWN_PUTS], usize),
}

/// Stamp under which scratch placements stand: `(part, list_id, live_serial, heap_key)`.
type ListStamp = (u64, u64, u64, usize);

const OWN_PUTS: usize = 4;

/// Each list begins on this many words: 256 bytes, where a constant buffer can begin.
const LIST_ALIGN: usize = 64;

#[derive(Default)]
struct OwnPut {
    stamp: ListStamp,
    chunk: usize,
    offset: u64,
    words: Vec<u32>,
}

fn forget_own_puts((puts, next): &mut ([OwnPut; OWN_PUTS], usize)) {
    use crate::host::Reuse;
    for p in puts.iter_mut() {
        p.stamp = Default::default();
        p.words.reuse();
    }
    *next = 0;
}

/// Cached [`State::table_lists`] output for a `(compute, pso, plan_ptr)` stage.
struct TableListsCache {
    compute: bool,
    pso: usize,
    plan_ptr: usize,
    list_id: u64,
    part: u64,
    live_serial: u64,
    heap: usize,
    tables_epoch: u64,
    counts: Counts,
    handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    starts: Vec<Placed>,
    direct: DirectArgs,
}

/// Where constants a list's word names by a slot are: the buffer, held by the list, the byte
/// in it and its GPU address, the bytes of the view (whole 256s), and whether the buffer is a
/// host copy's ([`Constants::At`]).
#[derive(Clone, Copy)]
struct ConstPlace {
    buffer: usize,
    offset: u64,
    gpu: u64,
    room: u64,
    lasting: bool,
}

impl ConstPlace {
    fn of(buffer: &ID3D12Resource, offset: u64, room: u64, lasting: bool) -> Self {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
        Self { buffer: buffer.as_raw() as usize, offset, gpu, room, lasting }
    }

    /// The buffer, counted: the state that has this place holds it.
    fn buffer(&self) -> ID3D12Resource {
        // SAFETY: a live buffer's interface pointer (above), which is not null.
        unsafe {
            windows::core::InterfaceRef::<ID3D12Resource>::from_raw(std::ptr::NonNull::new_unchecked(self.buffer as *mut _)).to_owned()
        }
    }
}

/// The root arguments a bind finds in a stage's lists for the views its program does not read
/// through the view heap ([`State::direct_args`]).
#[derive(Clone, Default)]
struct DirectArgs {
    /// The lists and the constants bound by address: our root parameter and the GPU address.
    constants: Vec<(u32, u64)>,
    /// The program's own descriptor table: our root parameter and the handle.
    table: Option<(u32, u64)>,
    /// The user data's `USER_PROMO_DELTAS` and `USER_VIEW_SHIFTS`.
    deltas: [u32; 4],
    shifts: [u32; 3],
}

// TEMP
fn promo_note(kind: usize, at: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    N[kind * 4 + if at % 256 == 0 { 0 } else if at % 16 == 0 { 1 } else { 2 }].fetch_add(1, Relaxed);
    static T: AtomicU64 = AtomicU64::new(0);
    if T.fetch_add(1, Relaxed) % 4_000_000 == 0 {
        tracing::warn!("promo places [heap 256,16,4 | copy 256,16,4 | short 256,16,4] {:?}", N.each_ref().map(|n| n.load(Relaxed)));
    }
}

// TEMP
fn copy_note(hash: &dyn std::fmt::Debug, site: u32, max: u32, len: u64, at: u64) {
    use std::collections::HashMap;
    static M: std::sync::Mutex<Option<(u64, HashMap<(String, u32, u32, u64, u64), u64>)>> = std::sync::Mutex::new(None);
    let mut m = M.lock().unwrap();
    let (n, map) = m.get_or_insert_with(Default::default);
    *map.entry((format!("{hash:?}"), site, max, len, at % 16)).or_default() += 1;
    *n += 1;
    if *n % 20_000 == 0 {
        let mut v: Vec<_> = map.iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(*x.1));
        tracing::warn!("copy places {n} {:?}", &v[..v.len().min(40)]);
    }
}

/// The most a root constant buffer view shows.
const CONSTANTS_WINDOW: u64 = 64 << 10;

/// Where to bind, as a root constant buffer view, the `reach` bytes at `offset` of a buffer of
/// `width` bytes at GPU address `base`, `offset` on 16 bytes: the address, on 256 bytes, and
/// the rows of 16 bytes from it to `offset`. The address `current` that is bound already
/// serves if its 64 KiB hold the bytes; else a window of 64 KiB that many draws' constants
/// lie in, so that few binds change the address. (After LMB.)
fn constants_window(base: u64, offset: u64, reach: u64, width: u64, current: Option<u64>) -> (u64, u32) {
    let holds = |at: u64| {
        at.is_multiple_of(256)
            && at <= offset
            && offset - at + reach <= CONSTANTS_WINDOW
            && at + CONSTANTS_WINDOW <= width
    };
    let windows = [
        current.and_then(|c| c.checked_sub(base)),
        Some(offset & !(CONSTANTS_WINDOW - 1)),
        Some(offset & !(CONSTANTS_WINDOW / 2 - 1)),
        width.checked_sub(CONSTANTS_WINDOW).map(|at| at & !255),
    ];
    let at = windows.into_iter().flatten().find(|&at| holds(at)).unwrap_or(offset & !255);
    (base + at, ((offset - at) / 16) as u32)
}

impl TableListsCache {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        compute: bool,
        pso: usize,
        plan_ptr: usize,
        list_id: u64,
        part: u64,
        live_serial: u64,
        heap: usize,
        tables_epoch: u64,
        counts: Counts,
    ) -> bool {
        self.compute == compute
            && self.pso == pso
            && self.plan_ptr == plan_ptr
            && self.list_id == list_id
            && self.part == part
            && self.live_serial == live_serial
            && self.heap == heap
            && self.tables_epoch == tables_epoch
            && self.counts == counts
    }
}

#[derive(Clone, Copy)]
struct HostInputViews {
    vertex: [D3D12_VERTEX_BUFFER_VIEW; 32],
    vertex_count: u8,
    index: Option<D3D12_INDEX_BUFFER_VIEW>,
}

impl Default for HostInputViews {
    fn default() -> Self {
        Self {
            vertex: [D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: 0,
                SizeInBytes: 0,
                StrideInBytes: 0,
            }; 32],
            vertex_count: 0,
            index: None,
        }
    }
}

impl HostInputViews {
    /// Drops the cached views outright: the array's addresses name buffers of
    /// the list they were recorded on, which a pooled state must never read
    /// as its own (a copy keeps them: `vertex_count` masks a compare but the
    /// bytes stay live).
    /// the list they were recorded on, which a pooled state must never read
    /// as its own (a copy keeps them: `vertex_count` masks a compare but the
    /// bytes stay live).
    fn clear(&mut self) {
        self.vertex_count = 0;
        self.index = None;
        self.vertex = [D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0,
            SizeInBytes: 0,
            StrideInBytes: 0,
        }; 32];
    }
}

#[inline]
fn vertex_views_match(
    bound: &[D3D12_VERTEX_BUFFER_VIEW],
    bound_count: u8,
    next: &[D3D12_VERTEX_BUFFER_VIEW],
) -> bool {
    if next.len() > usize::from(bound_count) || next.len() > bound.len() {
        return false;
    }
    bound[..next.len()].iter().zip(next).all(|(a, b)| {
        a.BufferLocation == b.BufferLocation
            && a.SizeInBytes == b.SizeInBytes
            && a.StrideInBytes == b.StrideInBytes
    })
}

#[inline]
fn index_view_match(bound: Option<D3D12_INDEX_BUFFER_VIEW>, next: D3D12_INDEX_BUFFER_VIEW) -> bool {
    bound.is_some_and(|a| {
        a.BufferLocation == next.BufferLocation
            && a.SizeInBytes == next.SizeInBytes
            && a.Format == next.Format
    })
}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note where
/// they change a slot: the title sets the same buffers again between
/// draws): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
struct HeldResource(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// Slots of a [`Memo`].
const MEMO_SLOTS: usize = 256;

/// A host copy [`Memo::find_held`] gave, kept by the caller.
enum Held {
    /// The fed heap's, never let go (`crate::heapfeed::copy_holding`).
    Fed(&'static std::sync::Arc<crate::shadow::Shadow>),
    Counted(std::sync::Arc<crate::shadow::Shadow>),
}

impl std::ops::Deref for Held {
    type Target = std::sync::Arc<crate::shadow::Shadow>;

    fn deref(&self) -> &std::sync::Arc<crate::shadow::Shadow> {
        match self {
            Held::Fed(s) => s,
            Held::Counted(s) => s,
        }
    }
}

/// The host copies `crate::shadow::find` gave a list's draws, by (address,
/// length), in pairs of slots by a hash of the two (a later answer takes the
/// pair's first slot and moves the one there to the second); bytes of the fed heap are answered ahead of it ([`Memo::find`]). An answer stands while no change was told
/// (`crate::descriptor::stage::seq`: every change of what `find` answers
/// for an address is told, `crate::shadow`), in the frame it was given in.
/// Emptied when the count moves or the frame changes (at the next ask), and
/// when the list's tables are done or its state cleared: it holds copies no
/// longer than the list's own refreshes do, and never keeps a window of
/// memory outside buffers from being let go once its list has run
/// (`crate::shadow::let_go_idle` lets one go only when nothing else holds
/// it).
#[derive(Default)]
struct Memo {
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// Slots that hold an answer.
    filled: usize,
    /// The count of changes and the frame the answers were given at, and
    /// the count of changes of memory ([`crate::descriptor::stage::memory_seq`]).
    seq: u64,
    frame: u64,
    memory: u64,
}

impl Memo {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
    }

    /// The count of changes of memory moved from `self.memory` to `memory`
    /// in the same frame: drops only the answers whose
    /// `[address, address + len.max(1))` a change told in `(self.seq, seq]`
    /// met (a mip handle's meets none); drops all when there are many or
    /// the log no longer holds every change since.
    fn forget(&mut self, seq: u64, memory: u64) {
        const MOST: u64 = 16;
        if self.filled == 0 {
            return;
        }
        if memory.wrapping_sub(self.memory) > MOST {
            self.clear();
            return;
        }
        match crate::descriptor::stage::changes_in(self.seq, seq) {
            Some(changes) => {
                let mut dropped = 0;
                for slot in &mut self.slots {
                    if slot.as_ref().is_some_and(|&(a, l, _)| {
                        let end = a.saturating_add(l.max(1));
                        changes.iter().any(|&(start, stop)| start < end && a < stop)
                    }) {
                        *slot = None;
                        dropped += 1;
                    }
                }
                self.filled -= dropped;
            }
            None => self.clear(),
        }
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept. Lent, not counted: the binds ask for every root view
    /// and table constant of every draw, and a count taken and given back
    /// for each is a write to the copy's line of memory from every
    /// recording thread. A caller that keeps the copy counts it.
    fn find(&mut self, address: u64, len: u64) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        // Bytes of the fed heap: its one copy, which every title buffer in
        // the heap answers with and no change replaces
        // (`crate::descriptor::host::fed_bytes`): no lookup, nothing kept.
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            return Some(fed);
        }
        self.kept(address, len)
    }

    /// [`Memo::find`] for a caller that keeps the copy over a later ask:
    /// the fed heap's copy lent (it is held for the run), another counted.
    fn find_held(&mut self, address: u64, len: u64) -> Option<Held> {
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            return Some(Held::Fed(fed));
        }
        self.kept(address, len).cloned().map(Held::Counted)
    }

    /// [`Memo::find`] of bytes outside the fed heap.
    fn kept(&mut self, address: u64, len: u64) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        // Before the find: a change it does not see moves the count after.
        // The count of memory first: every change it shows, `seq` shows. While
        // it stands (only mip handles changed), `self.seq` stays where it was,
        // so the changes `forget` reads later begin there.
        let memory = crate::descriptor::stage::memory_seq();
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        if frame != self.frame {
            self.clear();
            (self.seq, self.memory, self.frame) = (seq, memory, frame);
        } else if memory != self.memory {
            self.forget(seq, memory);
            (self.seq, self.memory) = (seq, memory);
        }
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = (h >> 57) as usize * 2;
        let holds = |s: &Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>| {
            matches!(s, Some((a, l, _)) if *a == address && *l == len)
        };
        let at = if holds(&self.slots[i]) {
            i
        } else if holds(&self.slots[i + 1]) {
            i + 1
        } else {
            let found = crate::shadow::find(address, len)?;
            match self.slots[i].replace((address, len, found)) {
                Some(older) => {
                    if self.slots[i + 1].replace(older).is_none() {
                        self.filled += 1;
                    }
                }
                None => self.filled += 1,
            }
            return self.slots[i].as_ref().map(|(_, _, shadow)| shadow);
        };
        let shadow = self.slots[at].as_ref().map(|(_, _, shadow)| shadow);
        if let Some(shadow) = shadow {
            shadow.used_again();
        }
        shadow
    }
}

/// The temporaries of a bind, kept with the list's state so that a bind
/// allocates none. Each is emptied where it is filled; what one holds
/// between binds is never read.
#[derive(Default)]
struct Scratch {
    /// A stage's user-data dwords ([`State::bind`]).
    values: Vec<u32>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the targets' views, which the thread that
    /// issues the call makes.
    rtvs: Vec<crate::record::Rtv>,
    /// [`State::table_lists`]'s, made at the first bind with tables: a bind
    /// moves the box out and back, not its five vectors.
    tables: Option<Box<TableScratch>>,
}

/// The temporaries of [`State::table_lists`]: the words of the stage's own
/// lists, where the stage reads each table's list, and the entries one
/// table selects.
#[derive(Default)]
struct TableScratch {
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
    viewed: Vec<(u32, ResourceType)>,
    kinds: Vec<Option<ResourceType>>,
    /// [`State::stage_lists`]: a table's unsigned twins ([`half_twins`]),
    /// emptied after each bind so no view is held past it.
    twins: Vec<(u32, View, View)>,
    /// The bind's arguments beside the lists.
    direct: DirectArgs,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, addresses, constants, rtvs, tables } = self;
        values.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        if let Some(tables) = tables {
            let TableScratch { words, starts, selected, viewed, kinds, twins, direct } = &mut **tables;
            direct.constants.reuse();
            words.reuse();
            starts.reuse();
            selected.reuse();
            viewed.reuse();
            kinds.reuse();
            twins.reuse();
        }
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The block's bytes in the host list's upload memory: the buffer, the
    /// offset there and the host GPU address. Made at the first bind, and
    /// again after a cut (the part before keeps its own memory).
    copy: Option<(ID3D12Resource, u64, u64)>,
}

/// The blocks a list handed out ([`UploadBlock`]), and the lowest start
/// and the highest end among them (`u64::MAX` and 0 with none): an address
/// outside those lies in none.
struct UploadBlocks {
    blocks: Vec<UploadBlock>,
    span: (u64, u64),
}

impl Default for UploadBlocks {
    fn default() -> Self {
        UploadBlocks { blocks: Vec::new(), span: (u64::MAX, 0) }
    }
}

impl UploadBlocks {
    fn push(&mut self, block: UploadBlock) {
        self.span = (self.span.0.min(block.start), self.span.1.max(block.start + block.len));
        self.blocks.push(block);
    }

    fn reuse(&mut self) {
        use crate::host::Reuse;
        self.blocks.reuse();
        self.span = (u64::MAX, 0);
    }

    /// The block `address` lies in.
    fn index(&self, address: u64) -> Option<usize> {
        if address < self.span.0 || address >= self.span.1 {
            return None;
        }
        self.blocks.iter().position(|b| b.start <= address && address - b.start < b.len)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic(&self.dynamic);
        crate::descriptor::constants_done(&self.constants_held);
    }
}

fn retained_vec_payload_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity().saturating_mul(std::mem::size_of::<T>())
}

fn retained_map_payload_bytes<K, V>(values: &crate::host::FastMap<K, V>) -> usize {
    values
        .capacity()
        .saturating_mul(std::mem::size_of::<(K, V)>())
}

/// Size of each scratch slab carved from [`HostList::scratch_view`] for
/// `SLOT_TABLES` descriptor-slot lists (64 KiB = 16,384 `u32` words per slab).
const TABLE_SLAB_BYTES: usize = 64 << 10;

/// Inline 4-byte-aligned bump-pointer scratch slab for [`State::place`].
/// Consecutive lists are packed at 256 bytes, where each can be bound as a constant
/// buffer (`larp_shader::emit::HostShader::flat_tables`), with no `HostList::scratch`
/// mutex taken per table.
#[derive(Default)]
struct TableSlab {
    list_id: u64,
    heap_key: usize,
    chunk: usize,
    base_offset: u64,
    base_ptr: Option<std::ptr::NonNull<u8>>,
    used: usize,
    cap: usize,
    view: u32,
}

// SAFETY: `base_ptr` points into persistently mapped host upload scratch memory
// kept alive by the owning `HostList` until `State::reset` / `State::drop_tables`,
// which clear `TableSlab` before or when the list's scratch chunks can be reused.
unsafe impl Send for TableSlab {}

impl TableSlab {
    fn clear(&mut self) {
        self.list_id = 0;
        self.heap_key = 0;
        self.chunk = 0;
        self.base_offset = 0;
        self.base_ptr = None;
        self.used = 0;
        self.cap = 0;
        self.view = 0;
    }

    /// Bumps `bytes` (non-zero multiple of 4) from the active slab if
    /// `(list_id, heap_key)` matches and enough space remains.
    #[inline]
    fn alloc(&mut self, list_id: u64, heap_key: usize, bytes: usize) -> Option<(usize, u64, *mut u32)> {
        if bytes == 0 || self.list_id != list_id || self.heap_key != heap_key || self.chunk == 0 {
            return None;
        }
        let base = self.base_ptr?;
        let next = self.used.checked_add(bytes.next_multiple_of(256))?;
        if next > self.cap {
            return None;
        }
        let at = self.used;
        self.used = next;
        // SAFETY: `at + bytes <= self.cap` and `base` covers `self.cap` mapped
        // bytes inside the active scratch chunk, on 256 bytes.
        let ptr = unsafe { base.as_ptr().add(at) }.cast::<u32>();
        Some((self.chunk, self.base_offset + at as u64, ptr))
    }
}

/// A table slot index. `tablefill::INDEX` is the complete index field in
/// an entry, so the byte-slot lists need no wider integer.
type TableSlot = u16;
const _: () = assert!(crate::tablefill::INDEX <= TableSlot::MAX as u32);

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too. Where the
/// list before is of other records, a list a build finished for these
/// records under the same stamp is the list before ([`KeptLists`]).
#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    owing: Vec<u64>,
    /// Which counts' moves leave an entry owed that is not owed now
    /// ([`Counts::moves`]' bits): [`LASTS_COUNTS`] if the work of one lasts
    /// until the list's bits are emptied, [`LASTS_OPENING`] if until a
    /// write lock opens. Set with `owed` ([`Built::owe`]) and where owed
    /// work is done. A move of the other counts leaves the list as it is.
    lasts: u8,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there).
    at: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (none past the heap's end).
    prior: bool,
    layout: u64,
    records: Vec<Option<[u64; 4]>>,
    /// The entries and the bytes' slots of the list before, while a build
    /// reads them (kept for their room).
    before: Vec<u32>,
    before_bytes: Vec<TableSlot>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
}

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: u64,
    buffers: u64,
    textures: u64,
    objects: u64,
}

/// In [`Built::lasts`] and [`Counts::moves`]: the list's bits of buffer
/// views or of texture views were emptied; a write lock on a buffer object
/// opened.
const LASTS_COUNTS: u8 = 1;
const LASTS_OPENING: u8 = 2;

impl Counts {
    /// Which of the counts work lasts until ([`Lasts`]) are others in
    /// `now` than in these.
    #[inline]
    fn moves(&self, now: Counts) -> u8 {
        (if (self.buffers, self.textures) != (now.buffers, now.textures) { LASTS_COUNTS } else { 0 })
            | if self.objects != now.objects { LASTS_OPENING } else { 0 }
    }
}

/// The bit of [`Built::lasts`] for `entry`: none if its work is owed
/// already or lasts while the list stands.
#[inline]
fn lasts_bit(entry: u32) -> u8 {
    if entry & OWED != 0 {
        return 0;
    }
    match Lasts::of(entry) {
        Lasts::Counts => LASTS_COUNTS,
        Lasts::Opening => LASTS_OPENING,
        Lasts::List => 0,
    }
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    named: &'a [Option<ResourceType>],
    bits: &'a [u64],
    picks: &'a [u32],
}

impl Reads<'_> {
    fn names(&self, k: u32) -> bool {
        self.named.get(k as usize).is_some_and(Option::is_some)
    }

    fn has(&self, k: u32) -> bool {
        self.names(k) || self.picks.binary_search(&k).is_ok()
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
#[derive(Default)]
struct SlotTable {
    table: u64,
    described: Described,
    built: Box<Built>,
    /// Set or its list asked for since it was last forgotten
    /// ([`SlotTable::forget`]): a list reset passes over the slots no bind
    /// of the list touched, which are as that left them.
    used: bool,
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled [`Built`] boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 8;

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

impl Built {
    /// Empties the built list and drops oversized per-vector capacities so
    /// idle command lists do not retain megabytes of descriptor-table scratch.
    fn reuse(&mut self) {
        self.made = false;
        self.prior = false;
        self.owed = 0;
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.at);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.before);
        reuse_built_vec(&mut self.before_bytes);
        reuse_built_vec(&mut self.found);
    }

    fn estimated_payload_bytes(&self) -> usize {
        retained_vec_payload_bytes(&self.entries)
            + retained_vec_payload_bytes(&self.owing)
            + retained_vec_payload_bytes(&self.at)
            + retained_vec_payload_bytes(&self.words)
            + retained_vec_payload_bytes(&self.bytes)
            + retained_vec_payload_bytes(&self.records)
            + retained_vec_payload_bytes(&self.before)
            + retained_vec_payload_bytes(&self.before_bytes)
            + retained_vec_payload_bytes(&self.found)
    }
}

impl SlotTable {
    fn forget(&mut self) {
        if !std::mem::take(&mut self.used) {
            return;
        }
        self.table = 0;
        self.described = Described::None;
        self.built.reuse();
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
}

const OWN_SHIFT: u32 = 30;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 29;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 27;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Lasts {
    Counts = 0,
    Opening = 1,
    List = 2,
}

impl Lasts {
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
}

/// A hash of a record's 32 bytes and a class ([`EntryCache`],
/// [`FrameSlots`]).
#[inline]
fn record_hash(record: &[u64; 4], class: u8) -> usize {
    use std::arch::x86_64::{_mm_aesenc_si128, _mm_cvtsi128_si64, _mm_loadu_si128, _mm_set_epi64x};
    const _: () = assert!(cfg!(target_feature = "aes"));
    // SAFETY: `record` is 32 bytes (`[u64; 4]`), so two 16-byte unaligned loads stay in bounds.
    unsafe {
        let r0 = _mm_loadu_si128(record.as_ptr().cast());
        let r1 = _mm_loadu_si128(record.as_ptr().add(2).cast());
        let c = _mm_set_epi64x(0x9E37_79B9_7F4A_7C15u64 as i64, u64::from(class) as i64);
        let k = _mm_set_epi64x(0xBF58_476D_1CE4_E5B9u64 as i64, 0x94D0_49BB_1331_11EBu64 as i64);
        // Mix both 16-byte halves in parallel so every byte of `record[0..4]`
        // and `class` undergoes >= 2 full AES rounds before extracting byte 0.
        let s0 = _mm_aesenc_si128(r0, c);
        let s1 = _mm_aesenc_si128(r1, k);
        let m = _mm_aesenc_si128(s0, s1);
        _mm_cvtsi128_si64(_mm_aesenc_si128(m, c)) as usize
    }
}

/// Sets of an [`EntryCache`], two entries each.
const ENTRY_SETS: usize = 256;

/// An entry of an [`EntryCache`]: the record it was found from and the
/// class its layout gave it, what was found ([`Entry`], and whether its word
/// names bytes by their place, [`bytes_word`]), and the counts of [`Seen`]
/// its work stood under. `epoch` 0: empty.
#[derive(Clone, Copy, Default)]
struct CachedEntry {
    record: [u64; 4],
    epoch: u32,
    word: u32,
    buffers: u64,
    textures: u64,
    objects: u64,
    class: u8,
    place: bool,
    lasts: u8,
    bytes: bool,
    owed: bool,
}

/// The entries a state's lists found anew ([`State::stand`]), by the 32
/// bytes of their record and their class: a record names one view, and the
/// title fills the same records into many tables of a list (other root
/// slots, later fills), each of which found the same word by the same
/// lookups. Kept are the entries a list built from the list before carries
/// too ([`Built`]): a staged view's slot or the null slot, bytes' place, the
/// place of constants the card reads in place; a single slot of a list's
/// own is not. An entry stands where a list would: in the same part of the
/// title's list, host list, live serial and view heap, with no staged slot
/// moved since ([`EntryCache::begin`]; anything else empties it, by a new
/// epoch). Its work stands as [`Lasts`] says, told by [`Seen`]'s counts as
/// they are when it is asked for.
#[derive(Default)]
struct EntryCache {
    at: (u64, u64, u64, usize, u64),
    epoch: u32,
    /// Which entry of a full set the next one takes.
    turn: bool,
    slots: Vec<CachedEntry>,
}

impl EntryCache {
    fn empty(&mut self) {
        self.at = Default::default();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            self.slots.iter_mut().for_each(|s| s.epoch = 0);
        }
    }

    /// Before a build's entries: what the cache holds stands at `at` (the
    /// part, the host list, the live serial, the view heap, `stage::moved`).
    fn begin(&mut self, at: (u64, u64, u64, usize, u64)) {
        if self.at != at || self.epoch == 0 {
            self.empty();
            self.at = at;
        }
    }

    #[inline]
    fn set(record: &[u64; 4], class: u8) -> usize {
        const _: () = assert!(ENTRY_SETS.is_power_of_two());
        (record_hash(record, class) & (ENTRY_SETS - 1)) * 2
    }

    fn get(&self, record: &[u64; 4], class: u8) -> Option<CachedEntry> {
        let i = Self::set(record, class);
        let holds = |s: &CachedEntry| s.epoch == self.epoch && s.class == class && s.record == *record;
        self.slots.get(i..i + 2)?.iter().find(|s| holds(s)).copied()
    }

    fn put(&mut self, entry: CachedEntry) {
        if self.slots.is_empty() {
            self.slots.resize(ENTRY_SETS * 2, CachedEntry::default());
        }
        let i = Self::set(&entry.record, entry.class);
        let epoch = self.epoch;
        let set = &mut self.slots[i..i + 2];
        let way = match set.iter().position(|s| s.epoch == epoch && s.class == entry.class && s.record == entry.record) {
            Some(way) => way,
            None => match set.iter().position(|s| s.epoch != epoch) {
                Some(way) => way,
                None => {
                    self.turn = !self.turn;
                    usize::from(self.turn)
                }
            },
        };
        set[way] = CachedEntry { epoch, ..entry };
    }
}

/// Sets of a thread's [`FrameSlots`], two records each.
const FRAME_SETS: usize = 1024;

/// A record of [`FrameSlots`]: its words ([`record_words`]), the heap slot
/// of its kept view and whether that views a texture, as
/// `crate::descriptor::stage::quick` gave them. `epoch` 0: empty.
#[derive(Clone, Copy, Default)]
struct FrameSlot {
    record: [u64; 4],
    epoch: u32,
    index: u32,
    texture: bool,
}

/// The staged slots the lists a thread records found for their records
/// (bandaid@c42c70b `persistent_placed`, a table's words kept from list to
/// list, in our form: by the record, for the tables of every kind). A list's
/// [`EntryCache`] begins empty, so every list paid a look for each record
/// of each table it built (the slot's entry, its kept view, the mark of
/// its use), read by a stage or not, and a frame's lists build the same
/// tables. A list that finds a record here names the slot with no look: the
/// work of making the view's memory readable is owed until a stage of the
/// list reads the entry ([`State::list_entry`]).
///
/// Only the slot of an entry's kept view is kept (`stage::Quick::of_entry`),
/// and it stands under `at`: the view heap, `stage::moved` and the frame,
/// each read by a live state before the look that put the slot here and
/// before a slot is taken from here. Such a view ends only after `moved`
/// counted it, so a state that was live when it read the same count may
/// name its slot (`stage::MOVED`); the slot of a set of views of per-frame
/// memory and a view kept by address end uncounted and are found by each
/// list's own look. The frame: a look marks the view used, and one never
/// looked at again would go as idle while lists name it.
struct FrameSlots {
    at: (usize, u64, u64),
    epoch: u32,
    /// Which record of a full set the next one takes.
    turn: bool,
    slots: Vec<FrameSlot>,
}

thread_local! {
    static FRAME_SLOTS: std::cell::RefCell<FrameSlots> = const {
        std::cell::RefCell::new(FrameSlots { at: (0, 0, 0), epoch: 0, turn: false, slots: Vec::new() })
    };
}

impl FrameSlots {
    /// What it holds stands at `at`: under anything else it is emptied.
    fn begin(&mut self, at: (usize, u64, u64)) {
        if self.at != at || self.epoch == 0 {
            self.at = at;
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.epoch = 1;
                self.slots.iter_mut().for_each(|s| s.epoch = 0);
            }
        }
    }

    #[inline]
    fn set(record: &[u64; 4]) -> usize {
        const _: () = assert!(FRAME_SETS.is_power_of_two());
        (record_hash(record, 0) & (FRAME_SETS - 1)) * 2
    }

    /// The slot kept for `record` under `at`, and whether its view is of a
    /// texture.
    fn get(&mut self, at: (usize, u64, u64), record: &[u64; 4]) -> Option<(u32, bool)> {
        self.begin(at);
        let i = Self::set(record);
        let epoch = self.epoch;
        let found = self.slots.get(i..i + 2)?.iter().find(|s| s.epoch == epoch && s.record == *record)?;
        Some((found.index, found.texture))
    }

    /// `record`'s slot is `index` under `at`.
    fn put(&mut self, at: (usize, u64, u64), record: [u64; 4], index: u32, texture: bool) {
        self.begin(at);
        if self.slots.is_empty() {
            self.slots.resize(FRAME_SETS * 2, FrameSlot::default());
        }
        let i = Self::set(&record);
        let epoch = self.epoch;
        let set = &mut self.slots[i..i + 2];
        let way = match set.iter().position(|s| s.epoch == epoch && s.record == record) {
            Some(way) => way,
            None => match set.iter().position(|s| s.epoch != epoch) {
                Some(way) => way,
                None => {
                    self.turn = !self.turn;
                    usize::from(self.turn)
                }
            },
        };
        set[way] = FrameSlot { record, epoch, index, texture };
    }
}

/// A staged record's words as one key ([`FrameSlots`]).
fn record_words(r: &crate::descriptor::Record) -> [u64; 4] {
    let [a, b, c, d, e] = r.carried;
    [
        u64::from(r.i) | u64::from(r.generation) << 32,
        u64::from(a) | u64::from(b) << 32,
        u64::from(c) | u64::from(d) << 32,
        u64::from(e),
    ]
}

/// Sets of [`KeptLists`], two lists each.
const KEPT_SETS: usize = 128;

/// A transient table's list as a build finished it ([`KeptLists`]): the
/// layout, the table's size, the counts it stood under, its entries, words
/// and bytes' slots, the records its entries were found from, and where its
/// words lie in the host list's scratch memory. `epoch` 0: empty.
#[derive(Default)]
struct KeptList {
    epoch: u32,
    layout: u64,
    count: u32,
    counts: Counts,
    entries: Vec<u32>,
    words: Vec<u32>,
    bytes: Vec<TableSlot>,
    records: Vec<Option<[u64; 4]>>,
    chunk: usize,
    offset: u64,
}

/// The transient tables' lists a state's builds finished, by the layout and
/// the records at its entries: the title fills a root slot with a few sets
/// of records in turn (A, B, A), so a fill's list before at the slot is of
/// another set, where a list built a few fills ago is of this one. A kept
/// list is the list before of such a fill ([`State::stand`]): its entries
/// are carried by the rule that carries the list before's, which holds them
/// under the same part of the title's list, host list, live serial and view
/// heap ([`KeptLists::begin`]; anything else empties it) with no staged
/// slot moved since. A list with a single slot of its own ([`Own::View`],
/// [`Own::Refused`]) is not kept.
#[derive(Default)]
struct KeptLists {
    at: (u64, u64, u64, usize),
    epoch: u32,
    /// Which list of a full set the next one takes.
    turn: bool,
    lists: Vec<KeptList>,
}

impl KeptLists {
    fn empty(&mut self) {
        self.at = Default::default();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            self.lists.iter_mut().for_each(|l| l.epoch = 0);
        }
    }

    /// Before a build: what is kept stands at `at` (the part, the host
    /// list, the live serial, the view heap).
    fn begin(&mut self, at: (u64, u64, u64, usize)) {
        if self.at != at || self.epoch == 0 {
            self.empty();
            self.at = at;
        }
    }

    /// The set of the lists of `layout` with these records.
    fn set(layout: u64, records: &[Option<[u64; 4]>]) -> usize {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut h = layout.wrapping_mul(K);
        for r in records {
            match r {
                Some(r) => {
                    for &w in r {
                        h = (h ^ w).wrapping_mul(K).rotate_left(29);
                    }
                }
                None => h = (h ^ 1).wrapping_mul(K).rotate_left(29),
            }
        }
        (h >> 40) as usize % KEPT_SETS * 2
    }

    /// The kept list of `layout`'s fill with `count` slots, the entries
    /// `entries` and the records `records`, walked with no staged slot
    /// moved since `moved`.
    fn find(&self, set: usize, layout: u64, count: u32, moved: u64, entries: &[u32], records: &[Option<[u64; 4]>]) -> Option<&KeptList> {
        self.lists.get(set..set + 2)?.iter().find(|l| {
            l.epoch == self.epoch
                && l.layout == layout
                && l.count == count
                && l.counts.moved == moved
                && entries_shape_match(&l.entries, entries)
                && l.records[..] == *records
        })
    }

    /// Keeps `built`, a transient table's list a build just finished.
    fn keep(&mut self, set: usize, built: &Built) {
        if self.lists.is_empty() {
            self.lists.resize_with(KEPT_SETS * 2, KeptList::default);
        }
        let epoch = self.epoch;
        let ways = &mut self.lists[set..set + 2];
        let way = match ways.iter().position(|l| l.epoch == epoch && l.layout == built.layout && l.records == built.records) {
            Some(way) => way,
            None => match ways.iter().position(|l| l.epoch != epoch) {
                Some(way) => way,
                None => {
                    self.turn = !self.turn;
                    usize::from(self.turn)
                }
            },
        };
        let l = &mut ways[way];
        (l.epoch, l.layout, l.count, l.counts, l.chunk, l.offset) =
            (epoch, built.layout, built.count, built.counts, built.chunk, built.offset);
        l.entries.clone_from(&built.entries);
        l.words.clone_from(&built.words);
        l.bytes.clone_from(&built.bytes);
        l.records.clone_from(&built.records);
    }

    /// Empties it, the room of oversized lists given back.
    fn reuse(&mut self) {
        self.empty();
        for l in &mut self.lists {
            reuse_built_vec(&mut l.entries);
            reuse_built_vec(&mut l.words);
            reuse_built_vec(&mut l.bytes);
            reuse_built_vec(&mut l.records);
        }
    }

    fn estimated_payload_bytes(&self) -> usize {
        retained_vec_payload_bytes(&self.lists)
            + self
                .lists
                .iter()
                .map(|l| {
                    retained_vec_payload_bytes(&l.entries)
                        + retained_vec_payload_bytes(&l.words)
                        + retained_vec_payload_bytes(&l.bytes)
                        + retained_vec_payload_bytes(&l.records)
                })
                .sum::<usize>()
    }
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
#[derive(Clone, Copy)]
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// The staged slots (`crate::descriptor::stage::numbered_in`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
struct Seen {
    /// The state's serial in the order of lists the bits stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read.
    read: Bits,
    write: Bits,
    texture: Bits,
    /// Texture views with nothing to make readable at any read in the list
    /// ([`Steady::Kept`]).
    kept_texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    owned_read: Bits,
    owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    buffers_emptied: u64,
    textures_emptied: u64,
    objects_emptied: u64,
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]); nothing while the list stands,
/// for a read of a placed texture view whose staged view settled what there
/// is to it ([`Steady::Kept`]: no copy of the list's to use or bring up to
/// date).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
    Kept,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any | Steady::Texture => Lasts::Counts,
            Steady::Held { .. } | Steady::Kept => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    fn clear(&mut self) {
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.kept_texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if texture {
            if kind == ResourceType::Srv && self.kept_texture.test(n) {
                return Some(Lasts::List);
            }
            (kind == ResourceType::Srv && {
                self.textures_now(list);
                self.texture.test(n)
            })
            .then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            self.refreshes_now(list);
            self.write.test(n).then_some(Lasts::Counts)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if self.object_read.test(n) {
                return Some(Lasts::Opening);
            }
            self.refreshes_now(list);
            self.read.test(n).then_some(Lasts::Counts)
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Kept => self.kept_texture.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
        }
    }

    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

impl Bits {
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    fn clear(&mut self) {
        for at in self.set.drain(..) {
            self.words[at as usize] = 0;
        }
    }
}

/// Single dynamic slots a list takes at a time (`State::single`): whole
/// pairs, a single and the constant buffer view's slot behind it.
const SINGLES_AT_ONCE: u32 = 32;
const _: () = assert!(SINGLES_AT_ONCE.is_multiple_of(2));

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's), with no live piece there, with no scratch memory,
/// or where the bytes cannot be read now as that piece's ([`piece_bytes`]):
/// the copy on the card is kept.
fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let (buffer, offset) = piece_bytes(address, size as usize, || {
        let (buffer, offset, to) = list.constants_scratch(size as usize)?;
        Some(((buffer, offset), to))
    })?;
    Some(Constants::At(lent(&buffer), offset, false))
}

/// The `len` bytes at piece address `address` (`crate::pieces`), read now
/// from the piece's system copy into the `len` bytes of the list's scratch
/// memory that `scratch` cuts, whose place it gives with their pointer:
/// that place. The bytes past the system copy's end (a view may reach past
/// the piece) are no bytes of the piece's: zeros. None with no live piece
/// there, where a program was declared to write the piece, with no scratch
/// memory, or where the bytes cannot be read now.
///
/// The piece is found, then the scratch memory is cut, then the bytes are
/// read. Cutting scratch memory may make a buffer (a call into D3D12), so
/// the pieces' lock is not held over it, and meanwhile the piece may be
/// released and its system memory handed out again, another piece made at
/// its address, or a program declared to write it: the piece is asked
/// again and its bytes are read under the pieces' lock
/// (`PieceRead::with_source`; larpcity@bca9a3d1f). The mapping is held
/// still before that lock is taken, never the other way, and not waited
/// for: while the runtime changes it there are no bytes.
fn piece_bytes<T>(address: u64, len: usize, scratch: impl FnOnce() -> Option<(T, *mut u8)>) -> Option<T> {
    let (from, n, piece) = crate::pieces::readable_piece(address, len)?;
    let (place, to) = scratch()?;
    let mapped = crate::watch::title_memory_reading_now(from, n)?;
    piece.with_source(from, n, || crate::safecopy::copy_known(from as *const u8, to, n).then_some(()))?;
    drop(mapped);
    // SAFETY: `to` is `len` bytes of the list's scratch memory, which it
    // holds until its reset, and `n` is at most `len`.
    unsafe { std::ptr::write_bytes(to.add(n), 0, len - n) };
    Some(place)
}

/// The interface pointer of `buffer`, not counted ([`Constants::At`]).
fn lent(buffer: &ID3D12Resource) -> std::ptr::NonNull<std::ffi::c_void> {
    // SAFETY: a live interface's pointer is not null.
    unsafe { std::ptr::NonNull::new_unchecked(buffer.as_raw()) }
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// At this byte of a buffer of the host's, on 256 bytes with room for
    /// the view: a raw view is made of them at a slot of the list's own.
    /// The buffer is lent, not counted: the memo's copy, the fed heap's, or
    /// the list's scratch or constants buffer, each alive until the list's
    /// entry has its slot. True: the buffer is a host copy's, which
    /// outlives the list (its view is made once for every list,
    /// `HostHeap::constants_once`).
    At(std::ptr::NonNull<std::ffi::c_void>, u64, bool),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    address: u64,
    size: u32,
) -> Option<Constants> {
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find(address, u64::from(size))
        && shadow.fed()
    {
        // (Rows at fixed offsets are read through the heap view's constant
        // buffer views: their window must show all its 64 KiB,
        // `HostHeap::window_whole`.)
        if let Some(units) = host.heap_view(address, size).filter(|&units| host.window_whole(units)) {
            shadow.refresh(list, address, u64::from(size));
            return Some(Constants::InHeap(units));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            shadow.refresh(list, address, u64::from(size));
            return Some(Constants::At(lent(&shadow.buffer), offset, true));
        }
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, _: usize| {
        shadow.refresh(list, address, u64::from(size));
        let gpu = shadow.gpu(address);
        if !gpu.is_multiple_of(256) {
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer()
                && let Some(at) = piece_constants(list, address, size)
            {
                return Some(at);
            }
        } else if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            return Some(Constants::At(lent(&shadow.buffer), offset, true));
        }
        list.card_constants_at(shadow, address, u64::from(size)).map(|(buffer, at)| Constants::At(lent(&buffer), at, false))
    };
    if crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find(address, u64::from(size))
        && !shadow.writes_stay()
        && crate::host::flights_write_only(shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(shadow, 0)
    {
        return Some(at);
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address))
        && let Some(shadow) = memo.find(address, u64::from(size))
        && shadow.owned()
        && let Some(at) = on_card(shadow, 3)
    {
        return Some(at);
    }
    // A piece's address with no copy on the card to be had: a fill at
    // submission would keep only the system address behind it, with
    // nothing to say then that the piece still lives there unwritten
    // (released, its memory is another's). Its system copy's bytes are
    // read now as the piece's ([`piece_constants`]), or the view reads
    // zeros (larpcity@bca9a3d1f).
    if crate::pieces::holds(address) {
        return piece_constants(list, address, size);
    }
    let (buffer, offset) = list.table_fill(address as *const u8, size as usize)?;
    Some(Constants::At(lent(&buffer), offset, false))
}


/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);


/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

impl Picked {
    fn same(&self, other: &Self) -> bool {
        self.watch == other.watch
            && self.entry == other.entry
            && match (&self.copy, &other.copy) {
                (None, None) => true,
                (Some((sa, af, at)), Some((sb, bf, bt))) => {
                    std::sync::Arc::ptr_eq(sa, sb) && af == bf && at == bt
                }
                _ => false,
            }
    }
}

/// The slots of one watched range ([`Picks::by_watch`]), in ascending order.
/// Up to six live in the map's value itself; more go in a tree, which goes
/// back inline when one slot is left.
enum WatchSlots {
    Inline { slots: [u32; 6], len: u8 },
    Tree(std::collections::BTreeSet<u32>),
}

impl WatchSlots {
    fn new(slot: u32) -> Self {
        Self::Inline { slots: [slot; 6], len: 1 }
    }

    fn insert(&mut self, slot: u32) {
        match self {
            Self::Inline { slots, len } => {
                let n = usize::from(*len);
                let Err(i) = slots[..n].binary_search(&slot) else {
                    return;
                };
                if n < slots.len() {
                    slots.copy_within(i..n, i + 1);
                    slots[i] = slot;
                    *len += 1;
                } else {
                    let mut tree = std::collections::BTreeSet::new();
                    tree.extend(*slots);
                    tree.insert(slot);
                    *self = Self::Tree(tree);
                }
            }
            Self::Tree(tree) => {
                tree.insert(slot);
            }
        }
    }

    /// Takes `slot` out; true when no slot is left.
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::Inline { slots, len } => {
                let n = usize::from(*len);
                if let Ok(i) = slots[..n].binary_search(&slot) {
                    slots.copy_within(i + 1..n, i);
                    *len -= 1;
                }
                *len == 0
            }
            Self::Tree(tree) => {
                tree.remove(&slot);
                // Back inline only at one slot, so a range that moves around
                // the inline limit does not make a tree at every move.
                if tree.len() == 1 {
                    *self = Self::new(*tree.first().unwrap());
                    return false;
                }
                tree.is_empty()
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = &u32> {
        let (inline, tree) = match self {
            Self::Inline { slots, len } => (slots[..usize::from(*len)].iter(), Default::default()),
            Self::Tree(tree) => ([].iter(), tree.iter()),
        };
        inline.chain(tree)
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
#[derive(Default)]
struct Picks {
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    slots: crate::host::FastMap<u32, Picked>,
    /// (entry, slot) of the slots whose record names a table entry.
    by_entry: std::collections::BTreeSet<(u32, u32)>,
    /// The slots of each watched range.
    by_watch: crate::host::FastMap<(u64, u64), WatchSlots>,
    /// Spatial bucket index (1 MiB buckets) of active keys in `by_watch` with
    /// `end - start <= WATCH_LARGE`, so per-frame `heap_buffers` change checks
    /// visit only buckets overlapping `changes` instead of scanning all tens of
    /// thousands of watched ranges.
    by_bucket: std::collections::BTreeMap<u64, crate::host::FastSet<(u64, u64)>>,
    /// Active keys in `by_watch` with `end - start > WATCH_LARGE` (typically a
    /// tiny handful such as the graphics heap).
    large_watches: crate::host::FastSet<(u64, u64)>,
    /// Reusable scratch set for deduplicating watched ranges visited across
    /// multiple buckets or disjoint `changes` intervals in [`Picks::slots_meeting`],
    /// avoiding fresh per-pass heap allocations.
    seen_watches: crate::host::FastSet<(u64, u64)>,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put: a pass
    /// refreshes each copy over the span its views cover, and working the
    /// spans out from every slot at every pass was most of the pass (some
    /// 80,000 slots for 6,400 copies, each hashed into a map made anew).
    spans: crate::host::FastMap<usize, Span>,
    /// The spans as a pass gives them to its list
    /// (`HostList::defer_heap_refreshes`): each copy, where its span begins
    /// and how long it is. Made again only when a span came, went or moved
    /// an outer end (`spans_moved`): a pass in play changes few slots, and
    /// making the list anew at every pass counted every copy and looked up
    /// both ends of every span, some 6,000 of each a frame.
    published: std::sync::Arc<[(std::sync::Arc<crate::shadow::Shadow>, u64, u64)]>,
    spans_moved: bool,
    /// Slots left out of a pass because they were not written since the last
    /// one and their watched range now lies over a buffer the GPU owns with
    /// no registered buffer covering it (upstream `larp-gpu` `draw.rs`,
    /// #5071, for #3064): mirroring them would make a stale window of title
    /// memory over memory the card holds. Outside `slots`, so the skip
    /// outlives the entry a full pass drops.
    stale_taken_skipped: crate::host::FastSet<u32>,
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    from: std::collections::BTreeMap<u64, u32>,
    to: std::collections::BTreeMap<u64, u32>,
}

/// Whether a heap-pass slot was not written since the last pass, its watched
/// range `[watch.0, watch.1)` now lies over a buffer the GPU owns - a newly
/// sized UAV buffer after a renderer reset, say (#3064) - and no registered
/// buffer covers that range. Such a slot is left out of the pass: mirroring it
/// would make a stale 4 MiB window of title memory over memory the card holds,
/// which is what the `regions` errors report (upstream `larp-gpu` `draw.rs`,
/// #5071). A slot the title writes again mirrors normally.
fn should_skip_stale_taken_slot(
    was_written: bool,
    watch: (u64, u64),
    touches_taken: impl FnOnce() -> bool,
    has_registered: impl FnOnce() -> bool,
) -> bool {
    if was_written || watch.1 <= watch.0 {
        return false;
    }
    touches_taken() && !has_registered()
}

/// Evaluates the stale-taken skip of the slot `index` and remembers it in
/// `skipped`, so a slot the pass drops from `picks.slots` stays skipped until
/// the title writes it again.
fn resolve_stale_taken_skip(
    skipped: &mut crate::host::FastSet<u32>,
    index: u32,
    was_written: bool,
    prev_watch: Option<(u64, u64)>,
    touches_taken: impl FnOnce(u64, u64) -> bool,
    has_registered: impl FnOnce(u64, u64) -> bool,
) -> bool {
    if was_written {
        skipped.remove(&index);
        return false;
    }
    if skipped.contains(&index) {
        return true;
    }
    let Some(watch) = prev_watch else {
        return false;
    };
    if should_skip_stale_taken_slot(
        false,
        watch,
        || touches_taken(watch.0, watch.1),
        || has_registered(watch.0, watch.1),
    ) {
        skipped.insert(index);
        true
    } else {
        false
    }
}

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies — the stale state is the worse half of the bug.
static HEAP_PICKS: std::sync::Mutex<Option<crate::host::FastMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    forget_heap_at(std::ptr::from_ref(host) as usize);
}

/// [`forget_heap`] by the address `heap_buffers` keys `Picks` by.
fn forget_heap_at(host_ptr: usize) {
    // Take the entry out under the lock and drop it after: a large view
    // heap's `Picks` holds tens of thousands of entries and `Arc<Shadow>`s,
    // and every recording thread passes through this mutex.
    let gone = HEAP_PICKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
}

/// Bucket granularity (1 MiB) and large-range threshold (4 MiB) for `Picks::by_bucket`.
const WATCH_BUCKET_SHIFT: u32 = 20;
const WATCH_LARGE: u64 = 4 << WATCH_BUCKET_SHIFT;

impl Picks {
    fn index_watch(&mut self, watch: (u64, u64)) {
        let (start, end) = watch;
        if end <= start {
            return;
        }
        if end - start > WATCH_LARGE {
            self.large_watches.insert(watch);
        } else {
            let b0 = start >> WATCH_BUCKET_SHIFT;
            let b1 = (end - 1) >> WATCH_BUCKET_SHIFT;
            for b in b0..=b1 {
                self.by_bucket.entry(b).or_default().insert(watch);
            }
        }
    }

    fn unindex_watch(&mut self, watch: (u64, u64)) {
        let (start, end) = watch;
        if end <= start {
            return;
        }
        if end - start > WATCH_LARGE {
            self.large_watches.remove(&watch);
        } else {
            let b0 = start >> WATCH_BUCKET_SHIFT;
            let b1 = (end - 1) >> WATCH_BUCKET_SHIFT;
            for b in b0..=b1 {
                let empty = if let Some(set) = self.by_bucket.get_mut(&b) {
                    set.remove(&watch);
                    set.is_empty()
                } else {
                    false
                };
                if empty {
                    self.by_bucket.remove(&b);
                }
            }
        }
    }

    /// Appends every slot whose watched range meets any range in `changes`
    /// (which must be sorted and disjoint, as returned by [`joined`]),
    /// visiting each matching watched range at most once (matching the prior
    /// linear scan so `out` is never inflated by multi-bucket or
    /// multi-change duplicates).
    fn slots_meeting(&mut self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        if changes.is_empty() || self.by_watch.is_empty() {
            return;
        }
        for &watch in &self.large_watches {
            if meets(changes, watch)
                && let Some(at) = self.by_watch.get(&watch)
            {
                out.extend(at.iter().copied());
            }
        }
        if self.by_bucket.is_empty() {
            return;
        }
        // Single-range, single-bucket fast path: `by_bucket[b0]` is a set and
        // is disjoint from `large_watches`, so every matching watch is already
        // visited at most once without touching `seen_watches`.
        if let &[(c_start, c_end)] = changes {
            if c_end <= c_start {
                return;
            }
            let b0 = c_start >> WATCH_BUCKET_SHIFT;
            let b1 = (c_end - 1) >> WATCH_BUCKET_SHIFT;
            if b0 == b1 {
                if let Some(set) = self.by_bucket.get(&b0) {
                    for &watch in set {
                        if watch.0 < c_end
                            && watch.1 > c_start
                            && let Some(at) = self.by_watch.get(&watch)
                        {
                            out.extend(at.iter().copied());
                        }
                    }
                }
                return;
            }
        }
        self.seen_watches.clear();
        for &(c_start, c_end) in changes {
            if c_end <= c_start {
                continue;
            }
            let b0 = c_start >> WATCH_BUCKET_SHIFT;
            let b1 = (c_end - 1) >> WATCH_BUCKET_SHIFT;
            if b0 == b1 {
                if let Some(set) = self.by_bucket.get(&b0) {
                    for &watch in set {
                        if watch.0 < c_end
                            && watch.1 > c_start
                            && self.seen_watches.insert(watch)
                            && let Some(at) = self.by_watch.get(&watch)
                        {
                            out.extend(at.iter().copied());
                        }
                    }
                }
            } else {
                for (_, set) in self.by_bucket.range(b0..=b1) {
                    for &watch in set {
                        if watch.0 < c_end
                            && watch.1 > c_start
                            && self.seen_watches.insert(watch)
                            && let Some(at) = self.by_watch.get(&watch)
                        {
                            out.extend(at.iter().copied());
                        }
                    }
                }
            }
        }
    }

    fn take(&mut self, slot: u32) -> Option<Picked> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.by_entry.remove(&(entry, slot));
        }
        if let Some((shadow, from, to)) = &was.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if let Some(span) = self.spans.get_mut(&key) {
                for (ends, at, low) in [(&mut span.from, from, true), (&mut span.to, to, false)] {
                    if let Some(n) = ends.get_mut(at) {
                        *n -= 1;
                        if *n == 0 {
                            ends.remove(at);
                            // The span's outer end, if no view is left at or
                            // beyond it (and the span itself, if none is left).
                            self.spans_moved |= if low {
                                ends.keys().next().is_none_or(|k| k > at)
                            } else {
                                ends.keys().next_back().is_none_or(|k| k < at)
                            };
                        }
                    }
                }
                if span.from.is_empty() {
                    self.spans.remove(&key);
                }
            }
        }
        if let std::collections::hash_map::Entry::Occupied(mut at) = self.by_watch.entry(was.watch)
            && at.get_mut().remove(slot)
        {
            at.remove();
            self.unindex_watch(was.watch);
        }
        Some(was)
    }

    fn put(&mut self, slot: u32, picked: Picked) {
        if let Some(entry) = picked.entry {
            self.by_entry.insert((entry, slot));
        }
        if let Some((shadow, from, to)) = &picked.copy {
            let span = self.spans.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert_with(|| Span {
                shadow: shadow.clone(),
                from: Default::default(),
                to: Default::default(),
            });
            // A new span, or a view beyond one of its ends.
            if span.from.keys().next().is_none_or(|k| from < k) || span.to.keys().next_back().is_none_or(|k| to > k) {
                self.spans_moved = true;
            }
            *span.from.entry(*from).or_default() += 1;
            *span.to.entry(*to).or_default() += 1;
        }
        let watch = picked.watch;
        match self.by_watch.entry(watch) {
            std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().insert(slot),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(WatchSlots::new(slot));
                self.index_watch(watch);
            }
        }
        self.slots.insert(slot, picked);
    }

    /// What a pass found at `slot` (`now`) takes the place of what was kept
    /// for it, unless it is the same. What was kept goes to `gone`, for the
    /// pass to let go of once it has looked at its last slot: it may hold
    /// the last name of a host copy, whose buffer goes with it.
    fn settle(&mut self, slot: u32, now: Option<Picked>, gone: &mut Vec<Picked>) {
        let unchanged = match (self.slots.get(&slot), &now) {
            (Some(before), Some(now)) => before.same(now),
            (None, None) => true,
            _ => false,
        };
        if !unchanged {
            gone.extend(self.take(slot));
            if let Some(now) = now {
                self.put(slot, now);
            }
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut write = 0;
    for read in 0..ranges.len() {
        let (start, end) = ranges[read];
        if write > 0 && start <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(end);
        } else {
            ranges[write] = (start, end);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
///
/// `fills`: the list's fills of such copies ([`State`]'s `root_fills`): a
/// view of the same bytes under the same refresh key reads the earlier
/// fill. With the key unchanged no step that writes title memory lies
/// between the two fills, so at submission both would read the same bytes.
///
/// With the address, whether an ask again under the same refresh key gives
/// the same one: not for a copy on the card, which each ask makes anew.
fn root_view(
    list: &HostList,
    memo: &mut Memo,
    fills: &mut crate::host::FastMap<(u64, u64), (u64, (u64, u64))>,
    address: u64,
) -> Option<(u64, bool)> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return crate::shadow::zeros().map(|gpu| (gpu, true));
    }
    let shadow = memo.find(address, 1)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        return Some((gpu, true));
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len);
        if let Some(gpu) = list.card_constants(shadow, address, len) {
            return Some((gpu, false));
        }
    }
    let key = list.refresh_key();
    if let Some(&(gpu, made)) = fills.get(&(address, len))
        && made == key
    {
        return Some((gpu, true));
    }
    // A piece's address with no copy on the card: a fill at submission
    // would keep only the system address behind it, with nothing to say
    // then that the piece still lives there unwritten (released, its
    // memory is another's). Its bytes are read now as the piece's
    // ([`piece_bytes`]: final while it lives), or the view reads zeros
    // (larpcity@bca9a3d1f).
    if crate::pieces::holds(address) {
        let gpu = piece_bytes(address, len as usize, || list.scratch(len))?;
        fills.insert((address, len), (gpu, key));
        return Some((gpu, true));
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, false);
    fills.insert((address, len), (gpu, key));
    Some((gpu, true))
}

/// The title root views the stages of one bind looked at so far
/// ([`State::bind`]): by kind (constants, a raw view, a raw view the shader
/// biases) and slot, the address bound or none, all under refresh key
/// `key` (`HostList::refresh_key`). Under the same key no step that writes
/// title memory lies between two looks, so a second look would ask for
/// refreshes the list already has and find the same address.
#[derive(Default)]
struct StageViews {
    key: (u64, u64),
    len: usize,
    views: [(u8, u8, Option<u64>); 16],
}

impl StageViews {
    /// What a look at `(kind, slot)` under refresh key `key` found, if an
    /// earlier one under it did.
    fn find(&mut self, key: (u64, u64), kind: u8, slot: u8) -> Option<Option<u64>> {
        if self.key != key {
            (self.key, self.len) = (key, 0);
            return None;
        }
        self.views[..self.len].iter().find(|v| (v.0, v.1) == (kind, slot)).map(|v| v.2)
    }

    /// A look at `(kind, slot)` under refresh key `key` found `gpu`.
    fn note(&mut self, key: (u64, u64), kind: u8, slot: u8, gpu: Option<u64>) {
        if self.key != key {
            (self.key, self.len) = (key, 0);
        }
        if self.len < self.views.len() {
            self.views[self.len] = (kind, slot, gpu);
            self.len += 1;
        }
    }
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `find` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
fn view_bias(
    roots: &[Root],
    blocks: &UploadBlocks,
    slot: u8,
    offset: impl FnOnce(u64) -> Option<u64>,
) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks.index(address).is_some() {
        return (address & 15) as u32;
    }
    offset(address).map_or(0, |at| (at & 15) as u32)
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were.
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        shadow.refresh_exact(list, address, len);
        return;
    }
    shadow.refresh(list, address, len);
}

/// Binds host address `gpu` as the root view of `kind` (`Arg::Srv` or
/// `Arg::Cbv`) at `param`, or with none the buffer of zeros
/// (`crate::shadow::zeros`, 64 KiB: the most a constant buffer view reads):
/// what a null view reads. False if there is nothing to bind.
fn root_at(sent: &mut Sent, list: &HostList, kind: Arg, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, kind, gpu) };
    true
}

/// The size a vertex or index buffer view of `size` bytes is bound with:
/// no more than the `left` bytes its host copy has from the view's address
/// (larpcity@c0c3d19b, #6324).
fn backed_view_size(size: u32, left: u64) -> u32 {
    u32::try_from(left).map_or(size, |left| size.min(left))
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// The number of user-data dwords a bind keeps on the stack: every stage in
/// this title reads fewer (upstream `larp-gpu` `draw.rs`, #3043), and the ones
/// above it fall back to the scratch vector, so the common bind allocates
/// nothing and clears nothing.
const USER_DATA_STACK_DWORDS: usize = 64;

/// Backing storage for [`State::bind`]'s user-data dwords: stack-allocated up
/// to [`USER_DATA_STACK_DWORDS`], falling back to [`Scratch::values`] above
/// that threshold to avoid heap traffic on the common path.
enum UserDataValues {
    Stack { buf: [u32; USER_DATA_STACK_DWORDS], len: usize },
    Heap(Vec<u32>),
}

impl UserDataValues {
    #[inline]
    fn take(dwords: usize, scratch: &mut Vec<u32>) -> Self {
        if dwords <= USER_DATA_STACK_DWORDS {
            Self::Stack { buf: [0; USER_DATA_STACK_DWORDS], len: dwords }
        } else {
            let mut v = std::mem::take(scratch);
            v.clear();
            v.resize(dwords, 0);
            Self::Heap(v)
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn put_back(self, scratch: &mut Vec<u32>) {
        if let Self::Heap(v) = self {
            *scratch = v;
        }
    }
}

/// One root parameter's argument as the host list has it, while its bit
/// in [`Sent::known`] is set.
#[derive(Default)]
struct Had {
    /// The [`Arg`].
    kind: u8,
    /// A view's address or a table's handle.
    value: u64,
    /// A block of constants.
    words: Vec<u32>,
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
struct Sent {
    had: [Vec<Had>; 2],
    /// By bind point, a bit for each root parameter whose [`Had`] is known
    /// (a root signature has at most 64 parameters).
    known: [u64; 2],
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    fn begin(&mut self, compute: bool) {
        self.known[usize::from(compute)] = 0;
    }

    fn forget(&mut self, compute: bool, param: u32) {
        self.known[usize::from(compute)] &= !(1u64 << param);
    }

    /// Whether root parameter `param`'s [`Had`] is known, and from here on
    /// it is (the caller sets it).
    fn learn(&mut self, compute: bool, param: u32) -> bool {
        let known = &mut self.known[usize::from(compute)];
        let bit = 1u64 << param;
        let was = *known & bit != 0;
        *known |= bit;
        was
    }

    fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        &mut had[param as usize]
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        let known = self.learn(compute, param);
        let had = self.at(compute, param);
        if known && (had.kind, had.value) == (kind as u8, value) {
            return;
        }
        (had.kind, had.value) = (kind as u8, value);
        use crate::record::View;
        let kind = match kind {
            Arg::Srv => View::Srv,
            Arg::Cbv => View::Cbv,
            Arg::Uav => View::Uav,
            Arg::Table => View::Table,
            Arg::Constants => unreachable!("constants use Sent::constants"),
        };
        // (The caller's: the view fits the parameter.)
        list.root_view(compute, kind, param, value);
    }

    /// The address of the constant buffer view the list has at root parameter `param`.
    fn constants_at(&self, compute: bool, param: u32) -> Option<u64> {
        let which = usize::from(compute);
        let had = self.had[which].get(param as usize)?;
        (self.known[which] & 1u64 << param != 0 && had.kind == Arg::Cbv as u8).then_some(had.value)
    }

    /// Update the same per-list state used by begin and forget, returning
    /// the word range the caller must write at this bind point.
    fn update_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> std::ops::Range<usize> {
        let known = self.known[usize::from(compute)] & 1u64 << param != 0;
        let had = self.at(compute, param);
        let previous = (known && had.kind == Arg::Constants as u8).then_some(had.words.as_slice());
        let range = constant_span(previous, values);
        if range.is_empty() {
            return range;
        }
        self.known[usize::from(compute)] |= 1u64 << param;
        let had = &mut self.had[usize::from(compute)][param as usize];
        had.kind = Arg::Constants as u8;
        let changed = &values[range.clone()];
        if had.words.len() == values.len() {
            had.words[range.clone()].copy_from_slice(changed);
        } else {
            had.words.clear();
            had.words.extend_from_slice(values);
        }
        range
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        let range = self.update_constants(compute, param, values);
        if range.is_empty() {
            return;
        }
        let changed = &values[range.clone()];
        // The caller covers the parameter. Words outside the span are
        // already set on this list for this signature and bind point.
        list.root_constants(compute, param, changed, range.start as u32);
    }
}

/// Writes `views` into `slots` from `start` (those past the end are not
/// kept); whether any slot changed.
fn set_slots<T: Copy + PartialEq>(slots: &mut [T], start: usize, views: impl Iterator<Item = T>) -> bool {
    let mut changed = false;
    for (slot, v) in slots.iter_mut().skip(start).zip(views) {
        if *slot != v {
            *slot = v;
            changed = true;
        }
    }
    changed
}

// D3D12 preserves untouched root constants. Keep one call even when
// unchanged words separate the first and last changed word.
fn constant_span(old: Option<&[u32]>, new: &[u32]) -> std::ops::Range<usize> {
    use std::arch::x86_64::{
        _mm512_cmpneq_epi32_mask, _mm512_loadu_si512, _mm512_mask_cmpneq_epi32_mask,
        _mm512_maskz_loadu_epi32,
    };
    const _: () = assert!(
        cfg!(target_feature = "avx512f")
            && cfg!(target_feature = "bmi1")
            && cfg!(target_feature = "lzcnt")
    );
    let Some(old) = old.filter(|v| v.len() == new.len()) else {
        return 0..new.len();
    };
    let n = new.len();
    if n == 0 {
        return 0..0;
    }
    let op = old.as_ptr();
    let np = new.as_ptr();
    let mut first = usize::MAX;
    let mut last = 0usize;
    let mut i = 0usize;
    // SAFETY: `old.len() == new.len() == n`; masked tail loads suppress faults
    // on inactive lanes for `rem in 1..16`.
    unsafe {
        while i + 16 <= n {
            let a = _mm512_loadu_si512(op.add(i).cast());
            let b = _mm512_loadu_si512(np.add(i).cast());
            let m = _mm512_cmpneq_epi32_mask(a, b);
            if m != 0 {
                if first == usize::MAX {
                    first = i + m.trailing_zeros() as usize;
                }
                last = i + (15 - m.leading_zeros() as usize);
            }
            i += 16;
        }
        let rem = n - i;
        if rem != 0 {
            let k = ((1u32 << rem) - 1) as u16;
            let a = _mm512_maskz_loadu_epi32(k, op.add(i).cast());
            let b = _mm512_maskz_loadu_epi32(k, np.add(i).cast());
            let m = _mm512_mask_cmpneq_epi32_mask(k, a, b);
            if m != 0 {
                if first == usize::MAX {
                    first = i + m.trailing_zeros() as usize;
                }
                last = i + (15 - m.leading_zeros() as usize);
            }
        }
    }
    if first == usize::MAX { 0..0 } else { first..last + 1 }
}

/// The scratch (or vertex-range) size `rects * factor * stride`, refusing
/// overflow instead of wrapping: a wrapped size would hand the GPU a tiny
/// buffer for a huge draw.
fn rects_scratch_len(rects: u64, factor: u64, stride: u64) -> Option<u64> {
    rects.checked_mul(factor)?.checked_mul(stride)
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    fn bind_root_if_changed(&mut self, compute: bool, root: usize, set: impl FnOnce()) {
        if self.host_roots[usize::from(compute)] != root {
            set();
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
        }
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        if !std::mem::take(&mut self.recycled_clean) {
            self.clear();
        }
        self.pipeline = pipeline as usize;
    }

    /// Marks this draw state dirty so the next [`Self::reset`] runs a full
    /// [`Self::clear`] instead of skipping it.
    #[inline]
    pub(crate) fn mark_used(&mut self) {
        self.recycled_clean = false;
    }

    /// Clears this state for `SPARE_STATES` reuse and marks it clean so an
    /// untouched [`Self::reset`] avoids a duplicate [`Self::clear`].
    pub(crate) fn clear_for_recycle(&mut self) {
        self.clear();
        self.recycled_clean = true;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            pipeline,
            cached_pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            targets_set,
            target_views,
            depth_view,
            targets_sent,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_hidden,
            quad_bits,
            host_pipeline,
            host_roots,
            sent: _,
            host_heaps,
            heap_tables,
            dynamic,
            constants_held,
            held,
            held_raw,
            live,
            seen,
            root_uav_slots,
            table_slots,
            persistent,
            built_pool,
            lent,
            singles,
            table_slab,
            list_views,
            const_at_cache,
            const_places,
            static_tables,
            shown_slots,
            texture_slots,
            root_fills,
            upload_blocks,
            part,
            scratch,
            memo,
            entry_cache,
            kept_lists,
            input_vertex,
            input_index,
            input_copies,
            host_input,
            recycled_clean: _,
            memory_ready_cache,
            tables_epoch,
            table_lists_cache,
            own_puts,
        } = self;
        // A list cleared without its submission having run (a reset
        // before `tables_done`) still holds its dynamic slots: give
        // them back here. `tables_done` drains the vec first, so a
        // submitted list's slots are already gone and this is a no-op.
        crate::descriptor::release_dynamic(dynamic.as_slice());
        crate::descriptor::constants_done(constants_held.as_slice());
        constants_held.clear();
        *pipeline = 0;
        *cached_pipeline = None;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        targets_sent.forget();
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_hidden = false;
        *quad_bits = 0;
        *host_pipeline = 0;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *heap_tables = [(0, [0; 2], 0); 2];
        dynamic.reuse();
        held.reuse();
        *held_raw = Default::default();
        live.end();
        seen.clear();
        root_uav_slots.reuse();
        // (Kept with bounded vectors' room: a list reset forgets them.)
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        for (_, mut b) in persistent.drain() {
            b.reuse();
            if built_pool.len() < BUILT_POOL_MOST {
                built_pool.push(b);
            }
        }
        persistent.reuse();
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        for (key, free) in singles.iter_mut() {
            *key = 0;
            free.reuse();
        }
        table_slab.clear();
        list_views.reuse();
        const_at_cache.reuse();
        const_places.reuse();
        static_tables.reuse();
        shown_slots.reuse();
        texture_slots.reuse();
        root_fills.reuse();
        upload_blocks.reuse();
        *part = 0;
        scratch.clear();
        memo.clear();
        entry_cache.empty();
        kept_lists.reuse();
        *input_vertex = None;
        *input_index = None;
        input_copies.reuse();
        host_input.clear();
        *memory_ready_cache = None;
        *tables_epoch = tables_epoch.wrapping_add(1);
        table_lists_cache.reuse();
        forget_own_puts(own_puts);
    }

    /// Estimated retained element-capacity payload bytes after `clear`,
    /// including nested descriptor-table scratch. This is a heuristic for
    /// spare-state pool bounding, not an exact process-RAM accounting (`HashMap`
    /// control tables and allocator metadata are not included).
    pub(crate) fn estimated_payload_bytes(&self) -> usize {
        // Destructure `State` exhaustively so any newly added allocating field
        // must be accounted for or explicitly ignored at compile time.
        let State {
            pipeline: _,
            cached_pipeline: _,
            heaps: _,
            graphics: _,
            compute,
            vertex: _,
            index: _,
            targets,
            depth: _,
            depth_state: _,
            targets_noted: _,
            topology: _,
            topology_set: _,
            targets_set: _,
            target_views,
            depth_view: _,
            targets_sent,
            viewports,
            scissors,
            blend: _,
            stencil: _,
            depth_bounds: _,
            quad_mask: _,
            quad_classed: _,
            quad_hidden: _,
            quad_bits: _,
            host_pipeline: _,
            host_roots: _,
            sent,
            host_heaps: _,
            heap_tables: _,
            dynamic,
            constants_held,
            held,
            held_raw: _,
            live: _,
            seen,
            root_uav_slots,
            table_slots,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            upload_blocks,
            part: _,
            scratch,
            memo,
            entry_cache,
            kept_lists,
            input_vertex: _,
            input_index: _,
            input_copies,
            host_input: _,
            recycled_clean: _,
            const_at_cache: _,
            const_places,
            static_tables,
            shown_slots: _,
            texture_slots: _,
            root_fills: _,
            table_slab: _,
            memory_ready_cache,
            tables_epoch: _,
            table_lists_cache,
            own_puts,
        } = self;
        let mut bytes = std::mem::size_of::<Self>()
            + retained_vec_payload_bytes(compute)
            + retained_vec_payload_bytes(targets)
            + retained_vec_payload_bytes(target_views)
            + retained_vec_payload_bytes(&targets_sent.views)
            + retained_vec_payload_bytes(&targets_sent.next)
            + retained_vec_payload_bytes(viewports)
            + retained_vec_payload_bytes(scissors)
            + retained_vec_payload_bytes(dynamic)
            + retained_vec_payload_bytes(constants_held)
            + retained_vec_payload_bytes(held)
            + retained_vec_payload_bytes(&sent.had[0])
            + retained_vec_payload_bytes(&sent.had[1])
            + retained_map_payload_bytes(root_uav_slots)
            + retained_vec_payload_bytes(&table_slots[0])
            + retained_vec_payload_bytes(&table_slots[1])
            + retained_map_payload_bytes(persistent)
            + retained_vec_payload_bytes(built_pool)
            + retained_vec_payload_bytes(&singles[0].1)
            + retained_vec_payload_bytes(&singles[1].1)
            + retained_map_payload_bytes(list_views)
            + retained_map_payload_bytes(const_places)
            + retained_map_payload_bytes(static_tables)
            + retained_vec_payload_bytes(&upload_blocks.blocks)
            + retained_vec_payload_bytes(&entry_cache.slots)
            + kept_lists.estimated_payload_bytes()
            + retained_vec_payload_bytes(&scratch.values)
            + retained_vec_payload_bytes(&scratch.addresses)
            + retained_vec_payload_bytes(&scratch.constants)
            + retained_vec_payload_bytes(&scratch.rtvs)
            + scratch.tables.as_deref().map_or(0, |t| {
                std::mem::size_of::<TableScratch>()
                    + retained_vec_payload_bytes(&t.words)
                    + retained_vec_payload_bytes(&t.starts)
                    + retained_vec_payload_bytes(&t.selected)
                    + retained_vec_payload_bytes(&t.twins)
            })
            + retained_vec_payload_bytes(&memo.slots)
            + retained_vec_payload_bytes(input_copies)
            + memory_ready_cache.as_ref().map_or(0, crate::memory::ReadyCache::estimated_payload_bytes)
            + retained_vec_payload_bytes(table_lists_cache)
            + table_lists_cache.iter().map(|c| retained_vec_payload_bytes(&c.starts)).sum::<usize>()
            + own_puts.0.iter().map(|p| retained_vec_payload_bytes(&p.words)).sum::<usize>();
        for bits in [
            &seen.named,
            &seen.read,
            &seen.write,
            &seen.texture,
            &seen.owned_read,
            &seen.owned_write,
            &seen.object_read,
        ] {
            bytes += retained_vec_payload_bytes(&bits.words)
                + retained_vec_payload_bytes(&bits.set);
        }
        for slot in table_slots.iter().flatten() {
            bytes += std::mem::size_of::<Built>() + slot.built.estimated_payload_bytes();
        }
        for built in persistent.values() {
            bytes += std::mem::size_of::<Built>() + built.estimated_payload_bytes();
        }
        for built in built_pool {
            bytes += std::mem::size_of::<Built>() + built.estimated_payload_bytes();
        }
        if let Some(built) = lent {
            bytes += std::mem::size_of::<Built>() + built.estimated_payload_bytes();
        }
        bytes
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
        }
    }

    /// For a root view at `address` inside block `i` the list handed out
    /// ([`UploadBlocks::index`]): the offset of `address` in the buffer of
    /// `list`'s upload memory that holds the block's bytes, and its host
    /// GPU address. The bytes are filled when the list is submitted, once
    /// per block and host list.
    fn upload_view(&mut self, list: &HostList, i: usize, address: u64) -> Option<(u64, u64)> {
        let block = &mut self.upload_blocks.blocks[i];
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, false);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (_, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        Some((offset + into, gpu + into))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    fn cache_topology(&mut self, topology: u32) -> bool {
        if self.topology_set && self.topology == topology {
            return false;
        }
        self.topology = topology;
        self.topology_set = true;
        true
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.cache_topology(topology) {
            emit_topology(list, topology);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.cached_pipeline = None;
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The bound pipeline's host pipeline, taken out of the state for the
    /// draw or dispatch that asks: the one found since the title set the
    /// pipeline, else looked up (`crate::pipeline::host_pipeline`; `None`
    /// while it has none). The caller puts it back when it is done
    /// ([`State::pipeline_back`]), so a draw or dispatch after the first
    /// costs no lookup and no count on the pipeline, a line of memory every
    /// thread that records with it would write.
    fn pipeline_taken(&mut self) -> Option<Arc<HostPipeline>> {
        match self.cached_pipeline.take() {
            Some((id, p)) if id == self.pipeline && id != 0 => Some(p),
            _ => crate::pipeline::host_pipeline(self.pipeline as This),
        }
    }

    /// [`State::pipeline_taken`]'s pipeline, back for the next draw.
    fn pipeline_back(&mut self, p: Arc<HostPipeline>) {
        self.cached_pipeline = Some((self.pipeline, p));
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
    }

    /// What the quad sample mask does to a draw with `p`.
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with `p`, the bound pipeline's, that shows nothing and whose
    /// first stage stores nothing: it is not recorded (its vertices leave
    /// nothing behind). Its quad sample mask enables no pixel, or so few that
    /// it does not show while its variant is being made ([`faint`]).
    fn masked_out(&mut self, p: &HostPipeline) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let class = self.quad_class(p);
        faint(class, p)
            && !p.stages.first().is_some_and(stores)
            && (matches!(class, Quad::Pixels(0, _)) || self.quad_variant(p).1)
    }

    /// The quad mask variant (`crate::pipeline::quad_pipeline`) a draw with
    /// `p`, the bound pipeline's, runs with when the quad sample mask leaves
    /// out pixels of the quad, with their bits for its pixel stage; `None`
    /// where `p` itself runs it: otherwise, and while the variant is being
    /// made or when it cannot be (drawn whole, as without the mask). And
    /// whether the draw is not to show: a [`faint`] one whose variant is being
    /// made. One whose variant cannot be made shows whole.
    fn quad_variant(&mut self, p: &HostPipeline) -> (Option<Arc<HostPipeline>>, bool) {
        let class = self.quad_class(p);
        let Quad::Pixels(pixels, _partial) = class else {
            return (None, false);
        };
        let this = self.pipeline as This;
        match crate::pipeline::quad_pipeline(this) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                self.quad_bits = pixels;
                (Some(v), false)
            }
            Some(_) => (None, false),
            None => (None, faint(class, p) && !crate::pipeline::quad_refused(this)),
        }
    }

    /// Before a draw that is not to show (`hidden`), or that is: as many empty
    /// scissor rectangles as the title set in place of its own, so that the
    /// draw runs for what its first stage stores alone, or the title's again.
    fn hide(&mut self, list: &HostList, hidden: bool) {
        if self.quad_hidden == hidden || self.scissors.is_empty() {
            return;
        }
        self.quad_hidden = hidden;
        if hidden {
            crate::draw::scissors(list, &[RECT::default(); 16][..self.scissors.len().min(16)]);
        } else {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut bound = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                bound[usize::from(samplers)] = h as usize;
            }
        }
        // The same heaps bound again (titles do after a reset or a replay):
        // the table lists stand as they were.
        if bound != self.heaps {
            self.tables_epoch = self.tables_epoch.wrapping_add(1);
        }
        self.heaps = bound;
        self.heap_tables = Default::default();
    }

    fn sync_heaps(&mut self, list: &HostList) {
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n = 0usize;
            for &h in &self.heaps {
                if h != 0
                    && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host_heap.heap);
                    if n < heaps.len() {
                        heaps[n] = Some(host_heap.heap.clone());
                        n += 1;
                    }
                }
            }
            // (An open list and shader-visible heaps, which it keeps.)
            list.set_heaps(&heaps[..n]);
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
    }

    /// Stages a matching shader-visible UAV descriptor for `ClearUnorderedAccessView*`
    /// in the bound view heap (or the heap owning `hint_gpu` when none is bound yet)
    /// and ensures its heap is bound on `list`.
    pub(crate) fn stage_clear_uav(
        &mut self,
        list: &HostList,
        hint_gpu: u64,
        host_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &ID3D12Resource,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let device = &crate::host::host()?.device;
        let (heap_key, host_heap) = if self.heaps[0] != 0 {
            let h = self.heaps[0];
            self.sync_heaps(list);
            (h, crate::descriptor::heap(h as This).host()?)
        } else {
            let (heap, _) = crate::descriptor::shader_slot(hint_gpu)?;
            if heap.samplers() {
                return None;
            }
            let h = std::ptr::from_ref(heap) as usize;
            let host_heap = heap.host()?;
            list.keep(&host_heap.heap);
            // (An open list and a live shader-visible view heap, kept.)
            list.set_heaps(&[Some(host_heap.heap.clone())]);
            // Mark bound heaps dirty so the next draw/dispatch restores `self.heaps`.
            self.host_heaps = [usize::MAX; 2];
            self.host_roots = [0; 2];
            (h, host_heap)
        };
        let index = self.single(heap_key, host_heap)?;
        let gpu_cpu = host_heap.cpu(index);
        // SAFETY: `host_cpu` holds a freshly created non-shader-visible UAV and `gpu_cpu`
        // is a dynamic slot of `host_heap`.
        unsafe {
            device.CopyDescriptorsSimple(
                1,
                gpu_cpu,
                host_cpu,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        host_heap.set_shift(index, 0);
        self.held.push(HeldResource(resource.clone()));
        Some(host_heap.gpu_handle(index))
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        // The table lists move only when the slot's table does.
        let mut moved = !matches!(self.roots_ref(compute).get(slot as usize), Some(&Root::Table(t)) if t == handle);
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        at.used = true;
        if let Some(layout) = crate::tablefill::noted(handle) {
            // (Whether the list of the fill before stands: a build from it.)
            at.built.prior = at.built.made;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
            moved = true;
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
            moved = true;
        }
        set(self.roots(compute), slot, Root::Table(handle));
        if moved {
            self.tables_epoch = self.tables_epoch.wrapping_add(1);
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        // The table cache reads only the table slots: it goes stale only when
        // one stops being a table.
        let was_table = matches!(self.roots(compute).get(slot as usize), Some(Root::Table(_)));
        set(self.roots(compute), slot, Root::View(address, size));
        if was_table {
            self.tables_epoch = self.tables_epoch.wrapping_add(1);
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let was_table = matches!(roots.get(s), Some(Root::Table(_)));
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(RootWords::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            c.write(offset as usize, values);
        }
        if was_table {
            self.tables_epoch = self.tables_epoch.wrapping_add(1);
        }
    }

    // The recorded input ([`State::input_buffers`]) is dropped only where a
    // slot changes: the title sets the same buffers again between draws.
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        if set_slots(&mut self.vertex, start as usize, views.iter().copied()) {
            self.input_vertex = None;
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        if set_slots(&mut self.vertex, start as usize, std::iter::repeat_n(VertexView::default(), count as usize)) {
            self.input_vertex = None;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.input_index = None;
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            if let Some(record) = crate::descriptor::rtv_record(h) {
                self.target_views.push(record);
            }
        }
        self.depth_view = crate::descriptor::dsv_record(depth);
        // Its G-buffer and its scene's colour before the transparents, for DLSS Ray
        // Reconstruction's guides.
        crate::rr::targets_set(list, &self.target_views, self.depth_view.as_ref());
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        self.targets_noted = None;
        self.targets.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        let sent = &mut self.targets_sent;
        sent.next.clear();
        for record in &self.target_views {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(crate::record::Rtv { resource: 0, desc: Some(desc) });
                    sent.next.push((0, *record));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            rtvs.push(crate::record::Rtv { resource: texture.as_raw() as usize, desc: record.desc() });
            sent.next.push((texture.as_raw() as usize, *record));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let mut depth = None;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            let desc = record.depth_desc();
            self.depth_state = depth_state(texture, desc.as_ref());
            depth = Some((texture.as_raw() as usize, record));
            Some(crate::record::Dsv { resource: texture.as_raw() as usize, desc })
        });
        // The same targets on the same list again: nothing to make or set.
        let id = list.id();
        if sent.list != Some(id) || sent.next != sent.views || sent.depth != depth {
            // (The views are made by the thread that issues the call.)
            list.targets(&rtvs, dsv);
            sent.list = Some(id);
            std::mem::swap(&mut sent.next, &mut sent.views);
            sent.depth = depth;
        }
        self.scratch.rtvs = rtvs;
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    fn cache_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) -> bool {
        if !self.viewports.is_empty() && viewports_eq(&self.viewports, viewports) {
            return false;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        true
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if self.cache_viewports(viewports) {
            crate::draw::viewports(list, viewports);
        }
    }

    fn cache_scissors(&mut self, rects: &[RECT]) -> bool {
        if !self.quad_hidden && !self.scissors.is_empty() && rects_eq(&self.scissors, rects) {
            return false;
        }
        self.quad_hidden = false;
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        true
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if self.cache_scissors(rects) {
            crate::draw::scissors(list, rects);
        }
    }

    fn cache_blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        if let (Some(prev), Some(next)) = (self.blend, factor)
            && f32_array_eq(&prev, next)
        {
            return false;
        }
        self.blend = factor.copied();
        true
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.cache_blend_factor(factor) {
            crate::draw::blend_factor(list, factor);
        }
    }

    fn cache_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil == Some(reference) {
            return false;
        }
        self.stencil = Some(reference);
        true
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.cache_stencil_ref(reference) {
            crate::draw::stencil_ref(list, reference);
        }
    }

    fn cache_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        if let Some(prev) = self.depth_bounds
            && f32_array_eq(&prev, &[min, max])
        {
            return false;
        }
        self.depth_bounds = Some([min, max]);
        true
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if self.cache_depth_bounds(min, max) {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.mark_used();
        self.part += 1;
        self.tables_epoch = self.tables_epoch.wrapping_add(1);
        for block in &mut self.upload_blocks.blocks {
            block.copy = None;
        }
        self.set_again(list);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and the fixed-function state the title set is set again.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.set_again(list);
    }

    fn set_again(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        // A new list, or one whose targets something else set.
        self.targets_sent.forget();
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.input_vertex = None;
        self.input_index = None;
        self.host_input.clear();
        if list.compute {
            // What follows is the graphics pipeline's: a compute list that
            // recorded any of it would not close.
            return;
        }
        if self.targets_set {
            self.targets_viewed(list);
        } else {
            // The title set none: none of ours stays set (the depth target
            // of the pass that draws a twin into its depth plane).
            list.targets(&[], None);
        }
        if self.topology_set {
            emit_topology(list, self.topology);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        self.quad_hidden = false;
        if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => {
                    let user = (handle - heap.start) as u32;
                    // As for a table read through a list: room for a fixed
                    // entry of up to 2^24 bytes without a wrap.
                    debug_assert!(user <= u32::MAX - (1 << 24), "table offset {user:#x}");
                    user
                }
                None => 0,
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => 0,
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_ZERO,
        };
        // Set between the parts of a large dispatch (`HostPipeline::group`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                crate::shadow::find(a, 1).map(|s| s.offset(a))
            });
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready_cached(
            list,
            heap,
            &addresses,
            &constants,
            writes,
            &mut self.memory_ready_cache,
        );
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The hair resolve is dispatched: the two colour textures its table
    /// names (`crate::hairtables`).
    fn note_hair_tables(&self) {
        if let Some(&Root::Table(first)) = self.compute.first() {
            crate::hairtables::note(crate::hairtables::VIEWS_AT.map(|at| {
                let handle = first.checked_add(at)?;
                self.heap_of(handle)?;
                crate::descriptor::view(handle)
            }));
        }
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw (`mesh` false) or a mesh
    /// dispatch with `p`, the bound pipeline's ([`State::pipeline_taken`]);
    /// false if it cannot run on the host: the pipeline's kind and the
    /// rectangles check, then the bind and the buffers.
    fn prepare(&mut self, list: &HostList, p: &HostPipeline, indexed: bool, mesh: bool) -> bool {
        if p.compute || p.mesh != mesh {
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            return false;
        }
        let (variant, hidden) = self.quad_variant(p);
        let p = variant.as_deref().unwrap_or(p);
        if !self.bind(list, p, false) {
            return false;
        }
        self.hide(list, hidden);
        if !self.input_buffers(list, p.slots, indexed) {
            return false;
        }
        self.targets_used(list);
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        // A draw that reads no vertex buffer and no indices (a full-screen
        // triangle, a mesh dispatch): what is bound stays as it is, for the
        // next draw that does.
        if slots == 0 && !indexed {
            return true;
        }
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::memory_seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // The copies of what does not stand are let go, in one pass (a
        // draw without indices keeps the index buffer's for the next with).
        match (vertex_stands, index_stands) {
            (true, true) => {}
            (true, false) => self.input_copies.retain(|c| !c.0),
            (false, true) => self.input_copies.retain(|c| c.0),
            (false, false) => self.input_copies.clear(),
        }
        // What stands: its copies' use noted.
        for (index, shadow) in &self.input_copies {
            if indexed || !*index {
                shadow.used_by(list);
            }
        }
        if !vertex_stands {
            self.input_vertex = None;
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            // Up to the highest slot the layout reads (the bind holds the
            // slots below it too, null where the layout reads none or
            // the buffer is missing): the walk ends there.
            let count = (u32::BITS - slots.leading_zeros()) as usize;
            for (slot, (view, &v)) in views[..count].iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size)) else {
                    whole = false;
                    continue;
                };
                // Cut to the bytes the copy has from the address: a view
                // longer than its buffer is invalid on the host. None
                // there: left unbound, asked again by the next draw.
                let size = backed_view_size(v.size, shadow.left(v.address));
                if size == 0 {
                    whole = false;
                    continue;
                }
                shadow.refresh(list, v.address, u64::from(size));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow.clone()));
            }
            let emit_vb = count > 0
                && !vertex_views_match(
                    &self.host_input.vertex,
                    self.host_input.vertex_count,
                    &views[..count],
                );
            if emit_vb {
                // (An open list; the views name live host buffers.)
                list.vertex_buffers(0, &views[..count]);
                self.host_input.vertex[..count].copy_from_slice(&views[..count]);
                self.host_input.vertex_count = count as u8;
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size)) else {
                return false;
            };
            // Cut as a vertex view is; an address past the copy's end has
            // no bytes any indexed draw can read: the draw is dropped.
            let left = shadow.left(v.address);
            if left == 0 {
                return false;
            }
            let size = backed_view_size(v.size, left);
            shadow.refresh(list, v.address, u64::from(size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            if !index_view_match(self.host_input.index, view) {
                // (An open list; the view names a live host buffer.)
                list.index_buffer(&view);
                self.host_input.index = Some(view);
            }
            self.input_copies.push((true, shadow.clone()));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    fn targets_used(&mut self, list: &HostList) {
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.set_again(list);
        }
        CAST_USE.with_borrow_mut(CastUse::clear);
        list.pass(p.pass);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        self.sync_heaps(list);
        let root = p.root.as_raw() as usize;
        // (An open list and a live root signature, kept with the pipeline.)
        self.bind_root_if_changed(compute, root, || list.set_root(compute, &p.root));
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            if p.first_bound() {
                list.set_pipeline(&p.pso);
            } else {
                // The first bind is made here, one thread at a time
                // (`HostPipeline::first_bind`), not by a thread that issues.
                // SAFETY: an open list and a live pipeline.
                p.first_bind(|| unsafe { list.list().SetPipelineState(&p.pso) });
            }
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.keep_pipeline(&p.pso, &p.root);
        }
        // Title root views a later stage reads too, looked at once a draw.
        let shares = p.stages.len() > 1;
        let mut looked = StageViews::default();
        for stage in &p.stages {
            let plan = &stage.plan;
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            STORES.set(plan.stores);
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let list_view = if plan.lists {
                self.table_lists(list, stage, compute)
            } else {
                self.sampler_tables(list, &plan.table_used, compute);
                None
            };
            STORES.set(true);
            if plan.lists && list_view.is_none() {
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = plan.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && plan.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // Buffers the title gives by address, bound as constants: on 256 bytes, the rows
            // from there to the buffer's first in the user data.
            let mut root_deltas = [0u32; 4];
            for &(cbv, param) in stage.promo_cbvs.iter().filter(|c| c.0.entry_idx == larp_shader::emit::ROOT_ENTRY) {
                let gpu = match self.roots_ref(compute).get(usize::from(cbv.table_slot)) {
                    Some(&Root::View(address, size)) => self.root_srv(list, address, size, false),
                    _ => None,
                };
                let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
                    return false;
                };
                promo_note(2, gpu);
                root_deltas[usize::from(cbv.reg / 2)] |= ((gpu & 255) as u32 / 16) << (12 * u32::from(cbv.reg % 2));
                // SAFETY: an open list; the copy is held as a root view's is.
                unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu & !255) };
            }
            if let Some((param, dwords)) = stage.user_data {
                let mut values_buf = UserDataValues::take(dwords as usize, &mut self.scratch.values);
                let values = values_buf.as_mut_slice();
                for u in &plan.user_data {
                    if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                        let roots = if compute { &self.compute } else { &self.graphics };
                        values[u.index as usize] = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                            self.memo.find(a, 1).map(|s| s.offset(a))
                        });
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        // (Found with the lists.)
                        let direct = self.scratch.tables.as_deref().filter(|_| plan.lists).map(|t| &t.direct);
                        let found = match (kind, direct) {
                            (larp_shader::emit::USER_PROMO_DELTAS, d) => {
                                let listed = d.map_or(0, |d| d.deltas[u.dword as usize]);
                                Some(listed | root_deltas[u.dword as usize])
                            }
                            (larp_shader::emit::USER_VIEW_SHIFTS, Some(d)) => Some(d.shifts[u.dword as usize]),
                            _ => None,
                        };
                        if let Some(word) = found {
                            values[u.index as usize] = word;
                            continue;
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    // A table read through a list: the list's byte offset in
                    // the chunk times 8, from where the bind placed it.
                    let listed = if list_view.is_some() && u.root == RootType::Table {
                        self.scratch.tables.as_deref().and_then(|t| t.starts.iter().find(|p| p.slot == u.slot))
                    } else {
                        None
                    };
                    values[u.index as usize] = match listed {
                        Some(p) => {
                            let user = (p.offset * 8) as u32;
                            // The translator adds a fixed entry of up to
                            // 2^24 bytes to a table's offset without a wrap
                            // (`larp_shader` `list_base`).
                            debug_assert!(user <= u32::MAX - (1 << 24), "table offset {user:#x}");
                            user
                        }
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // CS_IrradianceCache_Schedule compares the refresh budget in s7
                // (root 2, constant 1) at 0x128. Cover 32,768 probes in 64 frames
                // with room for the nearer ones that come due more often.
                if compute && stage.shader.hash == "29cb081b31c4db70" && values[7] != 0 {
                    values[7] = values[7].max(640);
                }
                if let Some(program) = p.reflection {
                    program.write(values);
                }
                // SAFETY: an open list; `values_buf` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, values_buf.as_slice()) };
                values_buf.put_back(&mut self.scratch.values);
            }
            if plan.lists
                && let Some(t) = self.scratch.tables.as_deref()
            {
                // SAFETY: an open list; the constants are in memory the list holds or that lives
                // as long as the process, the table in the bound view heap, the list's until it
                // has run.
                unsafe {
                    for &(param, gpu) in &t.direct.constants {
                        self.sent.set(list, compute, param, Arg::Cbv, gpu);
                    }
                    if let Some((param, handle)) = t.direct.table {
                        self.sent.set(list, compute, param, Arg::Table, handle);
                    }
                }
            }
            if let Some(param) = stage.layer_constants {
                let values = crate::hdr::constants();
                let bytes = std::mem::size_of_val(&values);
                let Some((gpu, mapped)) = list.scratch(bytes as u64) else { return false };
                // SAFETY: the list holds this 256-byte aligned allocation until completion.
                unsafe {
                    std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), mapped, bytes);
                    self.sent.set(list, compute, param, Arg::Cbv, gpu);
                }
            }
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == larp_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                        let Some((gpu, array)) = crate::rt::structure(list, title) else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        if let Some(gpu) = self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        if let Some(gpu) = self.view_shifts(list) {
                            // SAFETY: an open list; the list holds the table.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        }
                        continue;
                    }
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        // A root view left unset is undefined: zeros.
                        let kind = if srv { Arg::Srv } else { Arg::Cbv };
                        if !root_at(&mut self.sent, list, kind, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    // A view an earlier stage of the draw looked at (the vertex and the pixel
                    // shader read one slot): bound at what that look found.
                    let kind = if srv { 1 + u8::from(plan.biased(slot)) } else { 0 };
                    let seen = if shares { looked.find(list.refresh_key(), kind, slot) } else { None };
                    if let Some(gpu) = seen {
                        let kind = if srv { Arg::Srv } else { Arg::Cbv };
                        if !root_at(&mut self.sent, list, kind, gpu, param, compute) {
                            return false;
                        }
                        continue;
                    }
                    if srv {
                        // The shader adds the bytes a raw view begins early by.
                        let gpu = self.root_srv(list, address, size, plan.biased(slot));
                        if shares {
                            looked.note(list.refresh_key(), kind, slot, gpu);
                        }
                        if !root_at(&mut self.sent, list, Arg::Srv, gpu, param, compute) {
                            return false;
                        }
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = self
                        .upload_blocks
                        .index(address)
                        .and_then(|i| self.upload_view(list, i, address))
                        .map(|(_, gpu)| (gpu, true))
                        .filter(|&(gpu, _)| gpu % 256 == 0);
                    let found = block.or_else(|| root_view(list, &mut self.memo, &mut self.root_fills, address));
                    if shares && found.is_none_or(|(_, again)| again) {
                        looked.note(list.refresh_key(), kind, slot, found.map(|(gpu, _)| gpu));
                    }
                    // None: no host copy of the address, read as zeros.
                    if !root_at(&mut self.sent, list, Arg::Cbv, found.map(|(gpu, _)| gpu), param, compute) {
                        return false;
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => None,
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            // A buffer object of the uploaded class the shader writes leaves
            // it before the lookup (`crate::bufobj::shader_writable`).
            if writes {
                crate::bufobj::shader_writable(a as usize, 1);
            }
            let s = crate::shadow::find(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            s.refresh(list, a, len);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), 0);
        let index = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => {
                if let (Some(a), Some(s)) = (address, shadow) {
                    ready(a, s);
                }
                *index
            }
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.single(key.0, host) else {
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(*a);
                    host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                if let Some((a, s)) = &shadow {
                    ready(*a, s);
                }
                index
            }
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: most mesh vertex streams of a
    /// cutscene frame reach further, and what lay past the first megabyte
    /// was never brought up to date - meshes without bodies, exploded
    /// triangles.)
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Option<u64> {
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if let Some(i) = self.upload_blocks.index(address) {
            let Some((offset, gpu)) = self.upload_view(list, i, address) else {
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find(address, 1) else {
                return None;
            };
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address))
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => None,
        }
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if self.heap_tables[1].0 == id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
        {
            return Some(self.heap_tables[1].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if self.heap_tables[0].0 == id
            && self.heap_tables[0].1 == self.heaps
            && self.heap_tables[0].2 != 0
        {
            return Some(self.heap_tables[0].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[0] == asked {
            return Some(gpu);
        }
        self.heap_tables[0] = asked;
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        // Per heap (`HostHeap::pass`, asked before the lock the pass holds,
        // so the frame's other lists never wait on it while they record): a
        // list of an older frame that comes late does not run the pass
        // again, and a second heap's lists still get their own pass in the
        // frame. A list that comes while the pass runs is recorded at once
        // and its submission waits for the pass's end; one that leaves the
        // pass to another list is submitted with the pass's refreshes if
        // that list has not gone yet (`crate::heappass`).
        let frame = crate::frame::current();
        let turn = match host.pass.enter(frame) {
            crate::heappass::Entry::Run(turn) => turn,
            crate::heappass::Entry::Passed => {
                list.heap_pass(&host.pass, 0, crate::heappass::stamp_of(frame), 0);
                return Some(gpu);
            }
            crate::heappass::Entry::Due(stamp) => {
                list.heap_pass(&host.pass, stamp, stamp, 0);
                return Some(gpu);
            }
        };
        list.heap_pass(&host.pass, 0, 0, turn.stamp());
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_default();
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        let mut slots = host.buffer_changes();
        // The slots the title wrote (in order, each once), before entries,
        // changes and the sweep add theirs ([`resolve_stale_taken_skip`]).
        let written_slots = slots.clone();
        match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                for entry in entries {
                    slots.extend(picks.by_entry.range((entry, 0)..=(entry, u32::MAX)).map(|&(_, slot)| slot));
                }
                if !changes.is_empty() {
                    let changes = joined(changes);
                    picks.slots_meeting(&changes, &mut slots);
                }
            }
            _ => {
                slots.extend(host.buffer_slots());
                slots.extend(picks.slots.keys().copied());
            }
        }
        slots.sort_unstable();
        slots.dedup();
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // Slots this pass leaves alone (upstream #5071, for #3064): untouched
        // since the last pass, their watched range now over a buffer the GPU
        // owns, no registered buffer covering it. Worked out here, on this
        // thread, because the decision keeps state (`Picks`'s
        // `stale_taken_skipped`) and the lookups it makes read the registry
        // maps; the pass itself below runs in parallel.
        let mut stale_taken = crate::host::FastSet::default();
        for &index in &slots {
            let was_written = written_slots.binary_search(&index).is_ok();
            let prev_watch = picks.slots.get(&index).map(|p| p.watch);
            if resolve_stale_taken_skip(
                &mut picks.stale_taken_skipped,
                index,
                was_written,
                prev_watch,
                |from, to| crate::regions::touches_taken(from as usize, to.saturating_sub(from) as usize),
                |from, to| crate::shadow::has_registered(from, to.saturating_sub(from)),
            ) {
                stale_taken.insert(index);
            }
        }
        let look_one = |heap_ref: &crate::descriptor::Heap,
                        host_ref: &crate::descriptor::host::HostHeap,
                        index: u32,
                        skip_stale_taken: bool|
         -> Option<Picked> {
            // A slot left out (upstream #5071): no mirror, so no stale window
            // of title memory is made over memory the card holds, and nothing
            // is picked for it this pass.
            if skip_stale_taken {
                return None;
            }
            let (view, entry) = host_ref.mirror_pass(index, heap_ref.handle(index)?);
            crate::descriptor::host::buffer_copy_watched(&view?).map(|(found, watch)| {
                let copy = found.map(|((shadow, address, len), _)| (shadow.shared(), address, address + len));
                Picked { copy, watch, entry }
            })
        };
        // On the kept threads only when the slots are many (a heap's first
        // pass, a log overrun): a pass in play looks at a thousand or two,
        // a tenth of a millisecond here, and handing them out had this
        // thread wait for the last job's thread to be given a processor.
        // On this thread each slot is looked at and settled in turn, with no
        // list of what was found.
        let mut gone: Vec<Picked> = Vec::new();
        if slots.len() >= 4096 {
            const CHUNK: usize = 256;
            let parts = slots.len().div_ceil(CHUNK);
            #[allow(clippy::type_complexity)]
            let results: std::sync::Arc<
                Vec<std::sync::Mutex<Vec<Option<Picked>>>>,
            > = std::sync::Arc::new((0..parts).map(|_| std::sync::Mutex::new(Vec::new())).collect());
            let heap_addr = std::ptr::from_ref(heap) as usize;
            let host_addr = std::ptr::from_ref(host) as usize;
            let slots_addr = slots.as_ptr() as usize;
            // The slots this pass leaves out (`stale_taken`), read-only from
            // the jobs, as `slots` is. It outlives `wide_run` below.
            let stale_taken_addr = &stale_taken as *const crate::host::FastSet<u32> as usize;
            let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..parts)
                .map(|part| {
                    let start = part * CHUNK;
                    let len = (slots.len() - start).min(CHUNK);
                    let results = results.clone();
                    Box::new(move || {
                        // SAFETY: `heap`, `host`, `slots` and `stale_taken`
                        // remain valid and shared-readable until `wide_run`
                        // joins every job below; slot mirroring uses striped
                        // synchronization inside `HostHeap`.
                        let (heap_ref, host_ref, slice) = unsafe {
                            (
                                &*(heap_addr as *const crate::descriptor::Heap),
                                &*(host_addr as *const crate::descriptor::host::HostHeap),
                                std::slice::from_raw_parts((slots_addr as *const u32).add(start), len),
                            )
                        };
                        // SAFETY: as above: `stale_taken` is not written while
                        // the jobs run.
                        let stale_taken = unsafe { &*(stale_taken_addr as *const crate::host::FastSet<u32>) };
                        let out: Vec<_> = slice
                            .iter()
                            .map(|&index| {
                                look_one(
                                    heap_ref,
                                    host_ref,
                                    index,
                                    stale_taken.contains(&index),
                                )
                            })
                            .collect();
                        *results[part].lock().unwrap_or_else(|e| e.into_inner()) = out;
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(crate::shadow::Work::UNPRICED, jobs);
            let mut merged = Vec::with_capacity(slots.len());
            for cell in results.iter() {
                merged.append(&mut *cell.lock().unwrap_or_else(|e| e.into_inner()));
            }
            for (&index, now) in slots.iter().zip(merged) {
                picks.settle(index, now, &mut gone);
            }
        } else {
            for &index in &slots {
                let now = look_one(heap, host, index, stale_taken.contains(&index));
                picks.settle(index, now, &mut gone);
            }
        }
        drop(gone);
        // Per host copy, the span its picked views cover ([`Picks`]' own),
        // as the last pass gave them unless one moved since.
        if picks.spans_moved {
            picks.published = picks
                .spans
                .values()
                .filter_map(|span| {
                    let (&from, &to) = (span.from.keys().next()?, span.to.keys().next_back()?);
                    Some((span.shadow.clone(), from, to - from))
                })
                .collect();
            picks.spans_moved = false;
        }
        let spans = picks.published.clone();
        drop(kept);
        list.defer_heap_refreshes(&spans);
        turn.done(&spans);
        Some(gpu)
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            return;
        }
        let Some(p) = self.pipeline_taken() else {
            return;
        };
        self.dispatch_with(list, &p, [x, y, z], threads);
        self.pipeline_back(p);
    }

    /// [`State::dispatch`] with `p`, the bound pipeline's; whether it was
    /// recorded on the host list.
    fn dispatch_with(&mut self, list: &HostList, p: &HostPipeline, asked: [u32; 3], threads: bool) -> bool {
        if !p.compute {
            return false;
        }
        let [x, y, z] = if threads { groups_of(p, asked) } else { asked };
        // The host runs at most `PART` groups in a dimension, and a call with more is not a
        // call it defines. Only x can go on in parts (the program's group base offsets x alone).
        let part = crate::indirect::PART;
        if y > part || z > part || (x > part && p.group.is_none()) {
            return false;
        }
        if p.hair {
            self.note_hair_tables();
        }
        if !self.bind(list, p, true) {
            return false;
        }
        match p.group.map(|(base, _)| base) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // (An open list with everything set; the parameter and
                // dword are the pipeline's.)
                let mut base = 0;
                while base < x {
                    list.compute_constant(param, base, dword);
                    list.dispatch((x - base).min(crate::indirect::PART), y, z);
                    base += crate::indirect::PART;
                }
                list.compute_constant(param, 0, dword);
                self.sent.forget(true, param);
            }
            // (An open list with everything set.)
            _ => list.dispatch(x, y, z),
        }
        if let Some(program) = p.reflection.filter(|p| p.follows()) && x != 0 && y != 0 && z != 0 {
            self.reflection_result(list, program);
        }
        if let Some(wait) = p.wait_after {
            crate::barriers::wait(list, wait);
        }
        true
    }

    /// Runs a mesh dispatch of the title's `x`, `y` and `z` groups on the
    /// host.
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        let Some(p) = self.pipeline_taken() else {
            self.queried(list, false);
            return;
        };
        if self.masked_out(&p) {
            self.pipeline_back(p);
            return;
        }
        let ready = self.prepare(list, &p, false, true);
        self.pipeline_back(p);
        if ready {
            // (The list's `list7`, cast once when it was made: a cast here
            // asked the list for its interface at every mesh dispatch.)
            // (An open list with everything set.)
            list.dispatch_mesh(x, y, z);
        }
        self.queried(list, ready);
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw; with `samplers`, only for a table of a
    /// sampler heap. An entry outside the table's heap, or at or past the
    /// host heap's count, has no host slot of its own: nothing is made.
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool, samplers: bool) {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let Some(heap) = self.heap_of(table) else {
            return;
        };
        if samplers && !heap.samplers() {
            return;
        }
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        // (`mirror` makes nothing at or past the host heap's count.)
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // A sampler slot made from the record there already: a sampler
        // view has no memory to make readable.
        if heap.samplers() && host.sampler_made(index, handle) {
            return;
        }
        if let Some(view) = host.mirror(index, handle, true) {
            if !matches!(view, View::Sampler(..) | View::ConsoleSampler(..)) {
                readable(list, u.kind, &view, None);
            }
        }
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn sampler_tables(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        // (The plan's entries read through tables.)
        for u in used {
            self.table_entry(list, u, compute, true);
        }
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and leaves in `TableScratch::starts`, by root parameter, where each
    /// table's list lies: its user-data dword is the list's byte offset in
    /// the chunk times 8. None if the stage cannot run (no view heap, a
    /// table nothing described, no scratch memory, no single slot). What the
    /// stage reads without the view heap is found in the lists here too, and
    /// left in `TableScratch::direct` ([`State::direct_args`]).
    fn table_lists(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
        compute: bool,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let plan = &*stage.plan;
        let plan_ptr = std::ptr::from_ref(plan) as usize;
        let pso = self.host_pipeline;
        let list_id = list.id();
        let part = self.part;
        let live_serial = self.live.serial();
        let view_heap = self.heaps[0];
        if live_serial != 0
            && view_heap != 0
            && self.seen.live == live_serial
            && self.seen.list == list_id
            && !self.table_lists_cache.is_empty()
        {
            let now_counts = {
                let moved = crate::descriptor::stage::moved();
                self.seen.refreshes_now(list);
                self.seen.textures_now(list);
                self.seen.objects_now();
                Counts {
                    moved,
                    buffers: self.seen.buffers_emptied,
                    textures: self.seen.textures_emptied,
                    objects: self.seen.objects_emptied,
                }
            };
            if let Some(cached) = self.table_lists_cache.iter().find(|c| {
                c.matches(compute, pso, plan_ptr, list_id, part, live_serial, view_heap, self.tables_epoch, now_counts)
            }) {
                let mut t = self.scratch.tables.take().unwrap_or_default();
                t.starts.clear();
                t.starts.extend_from_slice(&cached.starts);
                t.direct.clone_from(&cached.direct);
                let handle = cached.handle;
                self.scratch.tables = Some(t);
                return Some(handle);
            }
        }
        let mut t = self.scratch.tables.take().unwrap_or_default();
        t.words.clear();
        t.starts.clear();
        let TableScratch { words, starts, selected, viewed, kinds, twins, direct } = &mut *t;
        let result = self.stage_lists(list, plan, compute, (words, starts, selected, viewed, kinds, twins));
        let result = result.and_then(|(handle, counts, cacheable)| {
            let lasts = self.direct_args(list, stage, compute, words, starts, direct)?;
            Some((handle, counts, cacheable && lasts))
        });
        // Emptied here (even on early return): no view outlives the bind.
        t.twins.clear();
        let post_live = self.live.serial();
        let handle = match result {
            Some((h, now_counts, cacheable)) => {
                if cacheable && post_live != 0 && view_heap != 0 {
                    if let Some(slot) = self
                        .table_lists_cache
                        .iter_mut()
                        .find(|c| c.compute == compute && c.pso == pso && c.plan_ptr == plan_ptr)
                    {
                        slot.list_id = list_id;
                        slot.part = part;
                        slot.live_serial = post_live;
                        slot.heap = view_heap;
                        slot.tables_epoch = self.tables_epoch;
                        slot.counts = now_counts;
                        slot.handle = h;
                        slot.starts.clear();
                        slot.starts.extend_from_slice(&t.starts);
                        slot.direct.clone_from(&t.direct);
                    } else {
                        // The oldest goes; its list of places is the new
                        // entry's (no list made and freed at each one).
                        let (mut starts, mut direct) = if self.table_lists_cache.len() >= 8 {
                            let oldest = self.table_lists_cache.remove(0);
                            (oldest.starts, oldest.direct)
                        } else {
                            Default::default()
                        };
                        direct.clone_from(&t.direct);
                        starts.clear();
                        starts.extend_from_slice(&t.starts);
                        self.table_lists_cache.push(TableListsCache {
                            compute,
                            pso,
                            plan_ptr,
                            list_id,
                            part,
                            live_serial: post_live,
                            heap: view_heap,
                            tables_epoch: self.tables_epoch,
                            counts: now_counts,
                            handle: h,
                            starts,
                            direct,
                        });
                    }
                }
                Some(h)
            }
            None => None,
        };
        self.scratch.tables = Some(t);
        handle
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), draws the title's dark edges
    /// (`crate::darkedges`), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins, those entries' views and the edges' constants
    /// in place and the null slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    fn stage_lists(
        &mut self,
        list: &HostList,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        (words, starts, selected, viewed, kinds, twins): (
            &mut Vec<u32>,
            &mut Vec<Placed>,
            &mut Vec<u32>,
            &mut Vec<(u32, ResourceType)>,
            &mut Vec<Option<ResourceType>>,
            &mut Vec<(u32, View, View)>,
        ),
    ) -> Option<(D3D12_GPU_DESCRIPTOR_HANDLE, Counts, bool)> {
        let Some(heap) = (match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }) else {
            return None;
        };
        let host = heap.host()?;
        let heap_key = std::ptr::from_ref(heap) as usize;
        let staged_here = crate::descriptor::stage::region_in(&host.heap);
        // Live from here, before any look at a staged view
        // (`crate::descriptor::stage::Live`): what the lists name and made
        // readable stands while the state stays live.
        let live = self.live.begin();
        self.seen.begin(list, live);
        // The counts the lists stand under, before any record's slot is
        // loaded: a count that moves after this is found moved at the next
        // bind.
        let now = {
            let moved = crate::descriptor::stage::moved();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            Counts {
                moved,
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        let mut cacheable = true;
        // A list of the stage's own in `words` from here on, where it can be bound as a constant
        // buffer.
        let own = |words: &mut Vec<u32>| {
            words.resize(words.len().next_multiple_of(LIST_ALIGN), host.title_null());
            words.len()
        };
        // The list of a table that is not there, or not of the view heap.
        let absent = |words: &mut Vec<u32>, starts: &mut Vec<Placed>, plan: &crate::pipeline::host::TablePlan| {
            if plan.direct != 0 {
                let (start, len) = (own(words), plan.direct as usize);
                words.resize(start + len, host.title_null());
                starts.push(Placed { slot: plan.slot, source: Source::Own(start), len, chunk: 0, offset: 0 });
            }
        };
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                absent(words, starts, table_plan);
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                cacheable = false;
                for u in &table_plan.used {
                    self.table_entry(list, u, compute, false);
                }
                absent(words, starts, table_plan);
                continue;
            };
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => {
                    cacheable = false;
                    At::Persistent(i)
                }
            };
            // The entries the stage reads beside those it names: those it
            // moves halves through (a range of several views names only its
            // first), in order, each once.
            let picks: &[u32] = if table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                selected.clear();
                selected.extend(table_plan.halves.iter().copied().filter(|&k| k < LIST_MOST));
                &selected[..]
            };
            let reach =
                (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1)).max(table_plan.direct);
            // The entries named by their bytes' place that the stage reads
            // and whose word its program takes as a slot alone
            // (`slot_views`, below): most stages take none so.
            let takes_slots = table_plan.takes_slots;
            let slot_taken = |k: TableSlot| {
                table_plan.every_slot || table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
            };
            let reads = Reads { named: &table_plan.named, bits: &table_plan.named_bits, picks };
            // A list that stands under these counts with no entry owed that
            // the stage reads, and no entry named by its bytes' place that
            // the stage reads and takes as a slot, read as it lies: what
            // [`State::stand`] and the rest of this turn come to for it,
            // with one look at the list and nothing moved (most binds: a
            // draw's second stage reads the tables of its first, and a
            // persistent table stands from draw to draw).
            //
            // Counts that moved since the list was walked leave it standing
            // so where no entry's work lasted until one of them
            // ([`Built::lasts`]: a write lock any thread opens moves the
            // objects' count, which only a list with a buffer object's copy
            // stands under; a list of constants and held copies stands
            // whatever is emptied): [`State::stand`] would mark no entry
            // and take the counts, as is done here.
            let stands = self.built_made(compute, at).and_then(|built| {
                (built.part == self.part
                    && built.list == list.id()
                    && built.live == self.live.serial()
                    && built.heap == heap_key
                    && built.counts.moved == now.moved
                    && (built.counts == now || built.lasts & built.counts.moves(now) == 0)
                    && (built.owed == 0 || !built.owes_any(&reads))
                    && reach as usize <= built.words.len()
                    && !(takes_slots && built.bytes.iter().any(|&k| slot_taken(k) && reads.has(u32::from(k))))
                    && built.writes
                        == match described {
                            Described::Persistent(i) => crate::tablefill::writes(i),
                            _ => 0,
                        })
                .then_some(built.counts != now)
            });
            if stands == Some(true) {
                self.built_mut(compute, at).counts = now;
            }
            if stands.is_some() && table_plan.as_built {
                let built = self.built_ref(compute, at);
                starts.push(Placed {
                    slot,
                    source: Source::Table(at),
                    len: built.words.len(),
                    chunk: built.chunk,
                    offset: built.offset,
                });
                continue;
            }
            // (A standing list of a table with 16-bit views goes on to its
            // twins below, which are asked at every bind, and one of a
            // table with the dark edges' constants to their copy: `stand`
            // has nothing to do for it, so it is not called and the list
            // not moved out and back.)
            if stands.is_none() {
                let lent = self.lent.take().unwrap_or_default();
                let mut built = std::mem::replace(self.built_mut(compute, at), lent);
                let stood =
                    self.stand(list, host, heap, heap_key, staged_here, (table, first, described), now, reads, &mut built);
                self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
                stood?;
            }
            // The entries at which the shader is shown the unsigned twin of
            // a 16-bit float or signed view (`crate::halves`).
            twins.clear();
            if !table_plan.half_dwords.is_empty() {
                half_twins(heap, table, &table_plan.half_dwords, twins);
            }
            let built = self.built_ref(compute, at);
            if built.owed != 0 && built.owes_any(&reads) {
                cacheable = false;
            }
            let len = built.words.len();
            // The entries the stage takes as slots alone (`takes_slots`):
            // each with the class the layout names it as.
            viewed.clear();
            if takes_slots && !built.bytes.is_empty() {
                viewed.extend(
                    built
                        .bytes
                        .iter()
                        .filter(|&&k| slot_taken(k) && reads.has(u32::from(k)))
                        .filter_map(|&k| {
                            Some((
                                u32::from(k),
                                entry_kind(*built.entries.get(usize::from(*built.at.get(k as usize)?).checked_sub(1)?)?),
                            ))
                        }),
                );
            }
            // (A table with 16-bit views is never reused as built: its twins
            // are asked again at every bind, as the fast path above does.
            // Nor is one with the dark edges' constants, whose copy is of
            // the title's bytes at this bind.)
            if !viewed.is_empty() || !table_plan.as_built {
                cacheable = false;
            }
            if twins.is_empty() && viewed.is_empty() && table_plan.edges.is_none() && reach as usize <= len {
                starts.push(Placed { slot, source: Source::Table(at), len, chunk: built.chunk, offset: built.offset });
            } else {
                let start = own(words);
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                // Each twin made readable as the kind the layout names its
                // entry as. A place the layout does not name has no twin:
                // the title wrote no record there, and it reads the null
                // slot as in the table's list.
                kinds.clear();
                if !twins.is_empty() {
                    kinds.extend(
                        twins
                            .iter()
                            .map(|(k, ..)| built.entries.iter().find(|&&e| e & crate::tablefill::INDEX == *k).map(|&e| entry_kind(e))),
                    );
                }
                for ((k, view, twin), &kind) in twins.iter().zip(kinds.iter()) {
                    let Some(kind) = kind else {
                        continue;
                    };
                    let word = self.twin_entry(list, host, heap_key, view, twin, kind)?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = word;
                    }
                }
                for &(k, kind) in viewed.iter() {
                    let word = self.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind)?;
                    if let Some(w) = words.get_mut(start + k as usize) {
                        *w = word;
                    }
                }
                if let Some(edges) = table_plan.edges
                    && let Some(word) = self.edges_entry(list, host, heap_key, table, edges)
                {
                    words[start + edges.entry as usize] = word;
                }
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 });
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
        }
        // The stage's own lists, together; where the same words were put
        // already under the same stamp, reuse where they lie (no scratch
        // written, and stable offsets) if every table's list lies in that chunk.
        if !words.is_empty() {
            let stamp = (self.part, list.id(), self.live.serial(), heap_key);
            let kept = self
                .own_puts
                .0
                .iter()
                .find(|p| {
                    p.stamp == stamp
                        && p.words[..] == words[..]
                        && starts.iter().all(|s| matches!(s.source, Source::Own(_)) || s.chunk == p.chunk)
                })
                .map(|p| (p.chunk, p.offset));
            let (chunk, offset) = match kept {
                Some(place) => place,
                None => {
                    let place = self.put(list, heap_key, host, words)?;
                    let (puts, next) = &mut self.own_puts;
                    let p = &mut puts[*next];
                    *next = (*next + 1) % OWN_PUTS;
                    p.stamp = stamp;
                    (p.chunk, p.offset) = place;
                    p.words.clear();
                    p.words.extend_from_slice(words);
                    place
                }
            };
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
        }
        // One chunk: that of the stage's own lists, written just now, else
        // that of the first table's list. Lists elsewhere are copied into
        // room taken for them together; if that room is in another chunk
        // (the list's scratch memory has gone on to its next), that chunk
        // is the bind's and the rest follow: three rounds at most, the
        // lists in the first chunk, then those in the second.
        let mut target = starts.iter().find(|p| matches!(p.source, Source::Own(_))).unwrap_or(&starts[0]).chunk;
        for _ in 0..3 {
            let away: usize =
                starts.iter().filter(|p| p.chunk != target).map(|p| p.len.next_multiple_of(LIST_ALIGN)).sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                {
                    let from: &[u32] = match p.source {
                        Source::Table(table) => &self.built_ref(compute, table).words,
                        Source::Own(start) => &words[start..start + p.len],
                    };
                    // SAFETY: room for `away` words at `to`, of the list's
                    // scratch memory, which nothing else writes; `at` and
                    // the list's length are within it.
                    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                if let Source::Table(table) = p.source {
                    let built = self.built_mut(compute, table);
                    (built.chunk, built.offset) = (p.chunk, p.offset);
                }
                at += p.len.next_multiple_of(LIST_ALIGN);
            }
            target = chunk;
        }
        let view = if target != 0
            && self.table_slab.chunk == target
            && self.table_slab.heap_key == heap_key
            && self.table_slab.list_id == list.id()
            && starts.iter().all(|p| p.chunk == target)
        {
            self.table_slab.view
        } else {
            match self.list_views.get(&(heap_key, target)) {
                Some(&(view, _)) if starts.iter().all(|p| p.chunk == target) => view,
                _ => {
                    return None;
                }
            }
        };
        if lone {
            // The one word stands for the view: no table reads it.
            starts.clear();
        }
        Some((host.gpu_handle(view), now, cacheable))
    }

    /// What the stage whose lists are `starts` ([`State::stage_lists`]) reads of its tables
    /// without the view heap, left in `args`: the lists bound as constant buffers, the constants
    /// bound by address, its own descriptor table, and the shifts of its raw views. False: it
    /// holds for this bind alone. None if the stage cannot run.
    ///
    /// It all follows from the lists' words. While the state is live a word names the same view
    /// or the same constants ([`State::live`]), and a list once put is never written again, so
    /// what is found here is right when the list runs, however late, and no other thread's
    /// state has a part in it.
    fn direct_args(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
        compute: bool,
        words: &[u32],
        starts: &[Placed],
        args: &mut DirectArgs,
    ) -> Option<bool> {
        use larp_shader::emit::{BYTES_PLACE, CONSTANTS_IN_HEAP};
        args.constants.clear();
        (args.table, args.deltas, args.shifts) = Default::default();
        let plan = &*stage.plan;
        if stage.flat_tables.is_empty()
            && stage.promo_cbvs.is_empty()
            && plan.static_views.is_empty()
            && plan.view_shifts.is_empty()
        {
            return Some(true);
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let host = heap.host()?;
        let heap_key = std::ptr::from_ref(heap) as usize;
        // The word of entry `entry` of the table at root parameter `slot`.
        let word = |state: &Self, slot: u8, entry: u32| {
            let list = starts.iter().find(|p| p.slot == slot).map_or(&[][..], |p| match p.source {
                Source::Table(at) => &state.built_ref(compute, at).words[..],
                Source::Own(start) => &words[start..start + p.len],
            });
            list.get(entry as usize).copied().unwrap_or(host.title_null())
        };
        for &(slot, param) in &stage.flat_tables {
            let placed = starts.iter().find(|p| p.slot == slot)?;
            let &(_, chunk) = self.list_views.get(&(heap_key, placed.chunk))?;
            args.constants.push((param, chunk + placed.offset));
        }
        let mut lasts = true;
        for &(cbv, param) in stage.promo_cbvs.iter().filter(|c| c.0.entry_idx != larp_shader::emit::ROOT_ENTRY) {
            let word = word(self, cbv.table_slot, u32::from(cbv.entry_idx));
            let reach = u64::from(cbv.max_bytes).next_multiple_of(16);
            let (gpu, rows) = if word & CONSTANTS_IN_HEAP != 0 {
                let (base, width) = crate::heapfeed::card_place()?;
                // (A buffer's bytes may begin on any 4 bytes.)
                let place = if cbv.raw { word & BYTES_PLACE } else { 0 };
                let offset = u64::from(word & !CONSTANTS_IN_HEAP & !place) * 16
                    + 4 * u64::from(place >> BYTES_PLACE.trailing_zeros());
                promo_note(0, offset);
                if offset.is_multiple_of(16) && offset + reach <= width {
                    constants_window(base, offset, reach, width, self.sent.constants_at(compute, param))
                } else {
                    let (buffer, ..) = crate::heapfeed::card_buffer()?;
                    lasts = false;
                    let have = width.saturating_sub(offset).min(reach);
                    copy_note(&stage.shader.hash, 0, cbv.max_bytes, have, offset);
                    (list.zero_tailed(&buffer, offset, have, reach, true)?, 0)
                }
            } else if let Some(view) = Some(cbv.raw)
                .filter(|&raw| raw && !self.const_places.contains_key(&(heap_key, word)))
                .and_then(|_| self.entry_view(compute, cbv.table_slot, u32::from(cbv.entry_idx)))
            {
                // A buffer's view, in a host copy of its own.
                match crate::descriptor::host::buffer_copy(&view) {
                    Some((shadow, address, len)) => {
                        let gpu = shadow.gpu(address);
                        promo_note(1, gpu);
                        // (`reach` is in whole rows; the shader reads only `max_bytes` of them.)
                        if gpu.is_multiple_of(16) && u64::from(cbv.max_bytes) <= len {
                            (gpu & !255, ((gpu & 255) / 16) as u32)
                        } else {
                            lasts = false;
                            let offset = shadow.offset_in(address)?;
                            copy_note(&stage.shader.hash, 1, cbv.max_bytes, len, gpu);
                            (list.zero_tailed(&shadow.buffer, offset, len.min(reach), reach, true)?, 0)
                        }
                    }
                    None => (crate::shadow::zeros()?, 0),
                }
            } else {
                match self.const_places.get(&(heap_key, word)) {
                    Some(at) if reach <= at.room => (at.gpu, 0),
                    // The view ends before what the program may read, as zeros past it.
                    Some(at) => {
                        lasts &= !at.lasting;
                        copy_note(&stage.shader.hash, 2, cbv.max_bytes, at.room, at.gpu);
                        (list.zero_tailed(&at.buffer(), at.offset, at.room, reach, at.lasting)?, 0)
                    }
                    // No constants there: zeros.
                    None => (crate::shadow::zeros()?, 0),
                }
            };
            args.constants.push((param, gpu));
            args.deltas[usize::from(cbv.reg / 2)] |= rows << (12 * u32::from(cbv.reg % 2));
        }
        for (n, &(slot, entry)) in plan.view_shifts.iter().enumerate() {
            let word = word(self, slot, entry);
            let shift = if word & CONSTANTS_IN_HEAP != 0 { 0 } else { host.shift_at(word) };
            args.shifts[n / 16] |= shift / 4 << (2 * (n % 16));
        }
        if let Some(param) = stage.static_views {
            let named: Vec<u32> =
                plan.static_views.iter().map(|v| word(self, v.table_slot, u32::from(v.entry_idx))).collect();
            let first = self.static_table(host, heap_key, plan, compute, &named)?;
            args.table = Some((param, host.gpu_handle(first).ptr));
        }
        Some(lasts)
    }

    /// The view the title put at entry `entry` of the table at root parameter `slot`.
    fn entry_view(&self, compute: bool, slot: u8, entry: u32) -> Option<View> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(entry) * 32)
    }

    /// The first slot of the descriptor table of a program whose own views (`plan`'s
    /// `static_views`) its lists name by `named`: copies of those views, a null view of the
    /// declared kind where an entry shows none or one of another kind. Made once in the list for
    /// the same views; the list's until it has run. None if no slots are free.
    fn static_table(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        named: &[u32],
    ) -> Option<u32> {
        use larp_shader::emit::CONSTANTS_IN_HEAP;
        // Constants the title put at an entry the program reads as a raw buffer: the buffer, the
        // byte in it and the view's bytes.
        let constants = |v: &larp_shader::emit::StaticView, word: u32| {
            if v.uav || v.shape != 11 || word == host.title_null() {
                return None;
            }
            if word & CONSTANTS_IN_HEAP == 0 {
                return self.const_places.get(&(heap_key, word)).map(|at| (at.buffer(), at.offset, at.room));
            }
            let Some(View::Constant(_, size)) = self.entry_view(compute, v.table_slot, u32::from(v.entry_idx)) else {
                return None;
            };
            let (buffer, ..) = crate::heapfeed::card_buffer()?;
            Some((buffer, u64::from(word & !CONSTANTS_IN_HEAP) * 16, u64::from(size).next_multiple_of(256)))
        };
        let halves = |v: u64| [v as u32, (v >> 32) as u32];
        let ids = [heap_key as u64, std::ptr::from_ref(plan) as u64, self.live.serial()];
        let mut key: Vec<u32> = ids.into_iter().flat_map(halves).chain(named.iter().copied()).collect();
        let mut raw = Vec::new();
        for (v, &word) in plan.static_views.iter().zip(named) {
            if host.shown(word, v).is_none()
                && let Some(found) = constants(v, word)
            {
                key.push(found.2 as u32);
                raw.push((v.reg, found));
            }
        }
        if let Some(&first) = self.static_tables.get(&key[..]) {
            return Some(first);
        }
        let n = named.len() as u32;
        let first = host.dynamic(n)?;
        self.dynamic.push((heap_key, first, n));
        let srvs = plan.static_views.iter().filter(|v| !v.uav).count() as u32;
        let (mut to, mut from) = (Vec::with_capacity(named.len()), Vec::with_capacity(named.len()));
        for (v, &word) in plan.static_views.iter().zip(named) {
            let slot = first + u32::from(v.reg) + if v.uav { srvs } else { 0 };
            if let Some(shown) = host.shown(word, v) {
                to.push(host.cpu(slot));
                from.push(shown);
            } else if let Some((_, (buffer, offset, len))) = raw.iter().find(|r| !v.uav && r.0 == v.reg) {
                host.raw_view_at(slot, buffer, *offset, *len);
            } else {
                host.null_static_at(slot, v);
            }
        }
        if !to.is_empty() {
            // SAFETY: slots of the visible heap that are this list's alone, and as many
            // descriptors of a heap shaders do not see, which stand while the state is live.
            unsafe {
                crate::host::host()?.device.CopyDescriptors(
                    to.len() as u32,
                    to.as_ptr(),
                    None,
                    from.len() as u32,
                    from.as_ptr(),
                    None,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
        self.static_tables.insert(key.into(), first);
        Some(first)
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
    ) -> Option<()> {
        use crate::tablefill::{self};
        let writes = match described {
            Described::Persistent(i) => tablefill::writes(i),
            _ => 0,
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        // The entries with a record: those in the heap ([`entries_in`]).
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        if !stands {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let from_before = std::mem::take(&mut built.prior)
                && layout != 0
                && built.layout == layout
                && built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key
                && built.counts.moved == now.moved;
            built.made = false;
            std::mem::swap(&mut built.entries, &mut built.before);
            std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            built.entries.clear();
            built.bytes.clear();
            let count = tablefill::entries(described, &mut built.entries)?;
            let mut from_before = from_before
                && count == built.count
                && entries_shape_match(&built.entries, &built.before);
            // The set of the kept lists of this fill's records ([`KeptLists`]).
            let mut kept_set = None;
            if !from_before {
                built.words.clear();
                built.words.resize(count.max(1) as usize, host.title_null());
                built.at.clear();
                built.at.resize(built.words.len(), 0);
                // Only a fill with a layout is built from the list before
                // (vodka #664): another keeps no records.
                built.records.clear();
                if layout != 0 {
                    // The records as filled now: where a list of them was
                    // kept, it is the list before, which it would have
                    // been had no other fill come between.
                    built.records.extend(built.entries.iter().map(|&e| {
                        let k = e & tablefill::INDEX;
                        // SAFETY: an entry of the table in the view heap, 32 bytes.
                        title(k).map(|_| unsafe { (handle(k) as *const [u64; 4]).read_unaligned() })
                    }));
                    self.kept_lists.begin((self.part, list.id(), self.live.serial(), heap_key));
                    let set = KeptLists::set(layout, &built.records);
                    kept_set = Some(set);
                    if let Some(kept) = self.kept_lists.find(set, layout, count, now.moved, &built.entries, &built.records) {
                        built.before.clone_from(&kept.entries);
                        built.before_bytes.clone_from(&kept.bytes);
                        built.words.clone_from(&kept.words);
                        for (i, &e) in kept.entries.iter().enumerate() {
                            built.at[(e & tablefill::INDEX) as usize] = i as u16 + 1;
                        }
                        (built.counts, built.chunk, built.offset) = (kept.counts, kept.chunk, kept.offset);
                        from_before = true;
                    }
                }
            }
            // What lasted until a count that moved is owed again by a
            // carried entry, as by a standing list's below.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            // Whether a word is another than the list before had there (the
            // draws recorded before read that list where it lies).
            let mut changed = !from_before;
            // Whether an entry was found anew (not carried).
            let mut anew = !from_before;
            let mut next_bytes = 0;
            built.found.clear();
            if from_before {
                built.found.resize(built.words.len().div_ceil(64), 0);
            }
            self.entry_cache.begin((self.part, list.id(), self.live.serial(), heap_key, now.moved));
            for i in 0..built.entries.len() {
                let e = built.entries[i];
                let k = e & tablefill::INDEX;
                let slot = k as TableSlot;
                // SAFETY: an entry of the table in the view heap, 32 bytes.
                let record = (layout != 0)
                    .then(|| title(k).map(|_| unsafe { (handle(k) as *const [u64; 4]).read_unaligned() }))
                    .flatten();
                // The entry of the list before, if its word was found from
                // this very record; and whether its word names bytes by
                // their place (the slots of those are in the entries' order).
                let before = (from_before && record.is_some() && built.records[i] == record).then(|| built.before[i]);
                let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&slot);
                next_bytes += usize::from(was_bytes);
                // Carried: a staged view's slot or the null slot, bytes'
                // place, the place of constants the card reads in place.
                let carries = |old: u32| match Own::of(old) {
                    Own::None => true,
                    Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                    Own::View | Own::Refused => false,
                };
                let kept = match before {
                    Some(old) if carries(old) => {
                        built.entries[i] = match Lasts::of(old) {
                            Lasts::Counts if emptied => old | OWED,
                            Lasts::Opening if opened => old | OWED,
                            _ => old,
                        };
                        if was_bytes {
                            built.bytes.push(slot);
                        }
                        continue;
                    }
                    // A single slot of the list's own with a view of the
                    // record: taken again for the same record, as at a walk
                    // again. (A constant view's bytes are taken anew.)
                    Some(old) if Own::of(old) != Own::Place => Some((Own::of(old), built.words[k as usize])),
                    _ => None,
                };
                if from_before {
                    built.found[k as usize / 64] |= 1 << (k % 64);
                }
                anew = true;
                // Found before in this list from the same record, by this
                // table or another ([`EntryCache`]).
                let class = (e >> tablefill::CLASS_SHIFT & 3) as u8;
                let cached = record.as_ref().and_then(|r| self.cached_entry(list, r, class, reads.has(k)));
                let entry = if let Some((entry, bytes)) = cached {
                    if bytes {
                        built.bytes.push(slot);
                    }
                    entry
                } else {
                    let read = title(k).map(|_| crate::descriptor::read_slot(handle(k)));
                    let (entry, bytes) = match read.and_then(|s| s.staged()).and_then(|r| bytes_word(list, host, &r, entry_kind(e))) {
                        Some(word) => {
                            built.bytes.push(slot);
                            (Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }, true)
                        }
                        None => (
                            self.list_entry(list, host, heap_key, staged_here, read, entry_kind(e), reads.has(k), kept)?,
                            false,
                        ),
                    };
                    if let Some(record) = record {
                        self.cache_entry(record, class, &entry, bytes);
                    }
                    entry
                };
                changed |= entry.word != built.words[k as usize];
                built.words[k as usize] = entry.word;
                built.at[k as usize] = i as u16 + 1;
                if layout != 0 {
                    built.records[i] = record;
                }
                built.entries[i] = walked(e, &entry);
            }
            built.owe();
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
            // Kept for a later fill of these records ([`KeptLists`]): a list
            // all carried is the list before, kept already.
            if layout != 0
                && anew
                && built.entries.iter().all(|&e| !matches!(Own::of(e), Own::View | Own::Refused))
            {
                self.kept_lists.begin((self.part, list.id(), self.live.serial(), heap_key));
                let set = kept_set.unwrap_or_else(|| KeptLists::set(layout, &built.records));
                self.kept_lists.keep(set, built);
            }
            if !from_before {
                return Some(());
            }
            // (The work owed by the carried entries this stage reads: below,
            // as a standing list's; not that of the entries found anew,
            // whose work this build did.)
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            let mut changed = false;
            // (`bytes` is in the entries' order: the next of it is the only
            // one an entry can be.)
            let mut next_bytes = 0;
            for e in &mut built.entries {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run.)
                if built.bytes.get(next_bytes) == Some(&(k as TableSlot)) {
                    next_bytes += 1;
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    own => Some((own, *word)),
                };
                let read = title(k).map(|_| crate::descriptor::read_slot(handle(k)));
                let entry = self.list_entry(list, host, heap_key, staged_here, read, entry_kind(*e), reads.has(k), kept);
                let Some(entry) = entry else {
                    built.made = false;
                    return None;
                };
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
            }
            built.owe();
            if changed {
                let Some(place) = self.put(list, heap_key, host, &built.words) else {
                    built.made = false;
                    return None;
                };
                (built.chunk, built.offset) = place;
            }
            built.counts = now;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            for e in &mut built.entries {
                match Lasts::of(*e) {
                    Lasts::Counts if emptied => *e |= OWED,
                    Lasts::Opening if opened => *e |= OWED,
                    _ => {}
                }
            }
            built.owe();
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            worked += 1;
            if let Some(lasts) = state.read_entry(list, staged_here, title(k), built.words[k as usize], handle(k), entry_kind(e)) {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.lasts |= lasts_bit(built.entries[i]);
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
        };
        for at in 0..built.owing.len().min(reads.bits.len()) {
            let mut both = built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
            while both != 0 {
                work(self, built, at as u32 * 64 + both.trailing_zeros());
                both &= both - 1;
            }
        }
        for &k in reads.picks {
            if !reads.names(k) && built.owes(k) && !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0) {
                work(self, built, k);
            }
        }
        built.found.clear();
        Some(())
    }

    /// The entry found before from `record` for an entry of `class`
    /// ([`EntryCache`]), and whether its word names bytes by their place;
    /// `read`: the binding stage reads the entry. As [`State::list_entry`]
    /// answers for a staged slot the list named already: work that still
    /// stands is not owed; work that does not is owed at the next read by a
    /// stage, and for a stage that reads the entry now there is no answer
    /// here (the entry is found again, its memory made readable).
    fn cached_entry(&mut self, list: &HostList, record: &[u64; 4], class: u8, read: bool) -> Option<(Entry, bool)> {
        let c = self.entry_cache.get(record, class)?;
        let lasts = match c.lasts {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        };
        let stands = match lasts {
            Lasts::List => true,
            Lasts::Counts => {
                !c.owed && {
                    self.seen.refreshes_now(list);
                    self.seen.textures_now(list);
                    (c.buffers, c.textures) == (self.seen.buffers_emptied, self.seen.textures_emptied)
                }
            }
            Lasts::Opening => !c.owed && c.objects == self.seen.objects_emptied,
        };
        if !stands && read {
            return None;
        }
        let own = if c.place { Own::Place } else { Own::None };
        Some((Entry { word: c.word, owed: !stands, lasts, own }, c.bytes))
    }

    /// Keeps `entry`, found from `record` for an entry of `class`
    /// (`bytes`: by [`bytes_word`]), for [`State::cached_entry`], if it is
    /// one a list built from the list before would carry ([`EntryCache`]).
    fn cache_entry(&mut self, record: [u64; 4], class: u8, entry: &Entry, bytes: bool) {
        let place = match entry.own {
            Own::None => false,
            Own::Place if bytes || entry.word & larp_shader::emit::CONSTANTS_IN_HEAP != 0 => true,
            _ => return,
        };
        self.entry_cache.put(CachedEntry {
            record,
            epoch: 0,
            word: entry.word,
            buffers: self.seen.buffers_emptied,
            textures: self.seen.textures_emptied,
            objects: self.seen.objects_emptied,
            class,
            place,
            lasts: entry.lasts as u8,
            bytes,
            owed: entry.owed,
        });
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. `title`: as for [`State::list_entry`].
    fn read_entry(
        &mut self,
        list: &HostList,
        staged_here: Option<(u32, u32)>,
        title: Option<u32>,
        word: u32,
        handle: u64,
        kind: ResourceType,
    ) -> Option<Lasts> {
        use crate::descriptor::stage;
        if title.is_none() {
            return Some(Lasts::List);
        }
        let slot = crate::descriptor::read_slot(handle);
        if let Some(r) = slot.staged()
            && let Some(q) = stage::quick(&r)
            && q.index == word
            && let Some((base, slots)) = staged_here
            && let Some(n) = stage::numbered_in(base, slots, word)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                return Some(lasts);
            }
            if let Some(taken) = stage::find(&r, Some(&q))
                && taken.index() == word
            {
                return match readable(list, kind, taken.view(), Some(&taken)) {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                };
            }
        }
        match slot.view() {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None).map(Steady::lasts),
        }
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => {
                let at = &mut self.table_slots[usize::from(compute)][usize::from(slot)];
                at.used = true;
                &mut at.built
            }
            At::Persistent(i) => {
                let pool = &mut self.built_pool;
                self.persistent.entry(i).or_insert_with(|| pool.pop().unwrap_or_default())
            }
        }
    }

    /// The list at `at`, if it holds one.
    fn built_made(&self, compute: bool, at: At) -> Option<&Built> {
        let built: &Built = match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)].get(usize::from(slot))?.built,
            At::Persistent(i) => self.persistent.get(&i)?,
        };
        built.made.then_some(built)
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => &self.persistent[&i],
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there (on 256
    /// bytes) and their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
    ) -> Option<(usize, u64, *mut u32)> {
        let bytes = n.checked_mul(4)?;
        let list_id = list.id();
        if let Some(hit) = self.table_slab.alloc(list_id, heap_key, bytes) {
            return Some(hit);
        }
        let alloc_bytes = if bytes > 0 && bytes <= TABLE_SLAB_BYTES { TABLE_SLAB_BYTES } else { bytes };
        // (The chunk's buffer is lent for this call, not counted: the list
        // holds the chunk until its reset, `HostList::scratch_view`.)
        let Some((buffer, offset, gpu, to)) = list.scratch_view(alloc_bytes as u64) else {
            return None;
        };
        let chunk = buffer.as_raw() as usize;
        let view = match self.list_views.get(&(heap_key, chunk)) {
            Some(&(view, _)) => view,
            None => {
                let view = self.single(heap_key, host)?;
                // SAFETY: a live buffer.
                let width = unsafe { buffer.GetDesc() }.Width;
                self.raw_view(host, view, &buffer, 0, width);
                self.list_views.insert((heap_key, chunk), (view, gpu - offset));
                view
            }
        };
        if bytes > 0 && bytes <= TABLE_SLAB_BYTES {
            self.table_slab = TableSlab {
                list_id,
                heap_key,
                chunk,
                base_offset: offset,
                base_ptr: std::ptr::NonNull::new(to),
                used: bytes.next_multiple_of(256),
                cap: alloc_bytes,
                view,
            };
        }
        Some((chunk, offset, to.cast()))
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, words.len())?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
        Some((chunk, offset))
    }

    /// The word a table's list holds for the record at `handle`, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    /// `record`: the staged record at `handle`, as the caller read it.
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable. A slot another list of the thread found this frame
    /// ([`FrameSlots`]) is known with no load, and where the stage does not
    /// read the entry it is named with no look, its work owed.
    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        slot: Option<crate::descriptor::Slot>,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Got};
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // The slot read once: its staged record and its view are of that
        // one read (before, each read the slot again).
        let Some(slot) = slot else {
            return Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None });
        };
        let record = slot.staged();
        // The record's words and what the thread's slots stand under
        // ([`FrameSlots`]), read before any look for the record's slot: the
        // state is live (`stage_lists`).
        let under = record
            .as_ref()
            .filter(|_| staged_here.is_some())
            .map(|r| (record_words(r), (heap_key, stage::moved(), crate::frame::current())));
        // The slot a list of the thread found for the record under these
        // counts, else what one load gives.
        let known = under.as_ref().and_then(|(words, at)| FRAME_SLOTS.with_borrow_mut(|s| s.get(*at, words)));
        let quick = match &record {
            Some(r) if known.is_none() && staged_here.is_some() => stage::quick(r),
            _ => None,
        };
        // An entry's slot found by a look of this list's: kept for the
        // thread's later lists.
        let keep = |index: u32, texture: bool| {
            if let Some(q) = &quick
                && q.of_entry()
                && q.index == index
                && let Some((words, at)) = under
            {
                FRAME_SLOTS.with_borrow_mut(|s| s.put(at, words, index, texture));
            }
        };
        if let Some((index, texture)) = known.or(quick.map(|q| (q.index, q.texture)))
            && let Some((base, slots)) = staged_here
            && let Some(n) = stage::numbered_in(base, slots, index)
        {
            if self.seen.named.test(n) {
                // Named by the list already, with nothing left to make
                // readable (or nothing to make readable now: the stage does
                // not read it).
                let ready = self.seen.ready(list, n, kind, texture);
                if ready.is_some() || !read {
                    keep(index, texture);
                    let lasts = ready.unwrap_or(Lasts::Counts);
                    return Some(Entry { word: index, owed: ready.is_none(), lasts, own: Own::None });
                }
            } else if known.is_some() && !read {
                // Named now, with no look: the slot stands for this list as
                // for the one that found it ([`FrameSlots`]), and no bit of
                // the list's says its view is ready (none is set before the
                // slot is named).
                self.seen.named.set(n);
                return Some(Entry { word: index, owed: true, lasts: Lasts::Counts, own: Own::None });
            }
        }
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged) } else { None }
        };
        let view = match (record, staged_here) {
            (Some(r), Some((base, slots))) => match stage::take(&r, quick.as_ref()) {
                Got::Staged(taken) => {
                    let index = taken.index();
                    let n = stage::numbered_in(base, slots, index);
                    match n {
                        Some(n) if self.seen.named.test(n) => {},
                        _ => {
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = taken.is_texture();
                    keep(index, texture);
                    let first = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                    let mut made = false;
                    if first.is_none()
                        && let Some(steady) = after(taken.view(), Some(&taken))
                        && let Some(n) = n
                    {
                        self.seen.made_ready(list, n, steady);
                        made = true;
                    }
                    // Owed at its next read unless the list's bits say the
                    // slot is ready for the kind. (Only `made_ready` sets
                    // bits: with none set since, the first answer stands.)
                    let ready = if made { n.and_then(|n| self.seen.ready(list, n, kind, texture)) } else { first };
                    let lasts = ready.unwrap_or(Lasts::Counts);
                    return Some(Entry { word: index, owed: ready.is_none(), lasts, own: Own::None });
                }
                Got::Direct(view) | Got::Other(view) => Some(view),
                Got::Refused(view) => {
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None);
                    return Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused });
                }
                Got::Gone => None,
            },
            _ => slot.view(),
        };
        let constants = |word: u32| Some(Entry { word, owed: false, lasts: Lasts::List, own: Own::Place });
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`larp_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, address, size) {
                Some(Constants::InHeap(units)) => {
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units)
                }
                Some(Constants::At(buffer, offset, lasting)) => {
                    let index = self.const_at_slot(heap_key, host, buffer, offset, size, lasting)?;
                    constants(index)
                }
                None => {
                    Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
                }
            },
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => self.held_slot(host, heap_key, &view)?,
                };
                let steady = after(&view, None);
                Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View })
            }
            None => Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None }),
        }
    }

    /// A list's entry for the view whose record is at `handle`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        kind: ResourceType,
    ) -> Option<u32> {
        let Some(view) = crate::descriptor::view(handle) else {
            return Some(host.title_null());
        };
        let index = self.shown_slot(host, heap_key, &view)?;
        readable(list, kind, &view, None);
        Some(index)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
    ) -> Option<u32> {
        let index = self.shown_slot(host, heap_key, twin)?;
        readable(list, kind, view, None);
        Some(index)
    }

    /// The entry of the table at `table` that `edges` names, shown as a copy
    /// of its constants in the list's scratch memory with the rows of `edges`
    /// in place of the title's (`crate::darkedges`); the title's own bytes
    /// around them are filled in as a table's constants are
    /// ([`table_constants`]). None, and the entry stays the title's, for a
    /// view that ends before those rows (the null view), one of memory the
    /// GPU owns, whose bytes title memory does not have, or with no scratch
    /// memory or slot to be had.
    fn edges_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        table: u64,
        edges: &crate::darkedges::Edges,
    ) -> Option<u32> {
        let Some(View::Constant(address, size)) = crate::descriptor::view(table + u64::from(edges.entry) * 32) else {
            return None;
        };
        let len = size as usize;
        let end = edges.rows.iter().map(|(at, floats)| at + size_of_val(*floats)).max()?;
        if len < end || crate::regions::touches_owned(address as usize, len) {
            return None;
        }
        let (buffer, offset, _, to) = list.scratch_view(u64::from(size))?;
        let mut done = 0;
        for &(at, floats) in edges.rows {
            // SAFETY: `to` is `len` bytes of the list's scratch memory or
            // more, and the rows, in ascending order, end within them; no
            // fill below or above covers a row.
            unsafe {
                list.defer_fill(to.add(done), (address as usize + done) as *const u8, at - done, true);
                std::ptr::copy_nonoverlapping(floats.as_ptr().cast::<u8>(), to.add(at), size_of_val(floats));
            }
            done = at + size_of_val(floats);
        }
        // SAFETY: as above.
        list.defer_fill(unsafe { to.add(done) }, (address as usize + done) as *const u8, len - done, true);
        self.const_at_slot(heap_key, host, lent(&buffer), offset, size, false)
    }

    /// A single slot of the list's made to show `shown`, the host resource
    /// it shows held by the list. A buffer view's slot is made once while
    /// the count of changes stands and read by every later bind of the
    /// list: what it shows is the view's bytes in the host copies `find`
    /// answers with, which stand while no change is told. None if no single
    /// slot is free.
    fn shown_slot(&mut self, host: &crate::descriptor::host::HostHeap, heap_key: usize, shown: &View) -> Option<u32> {
        // Before the making: a change it does not see moves the count after.
        let key = shown.is_buffer().then(|| (heap_key, shown.clone(), crate::descriptor::stage::memory_seq()));
        if let Some(&index) = key.as_ref().and_then(|k| self.shown_slots.get(k)) {
            return Some(index);
        }
        let index = self.held_slot(host, heap_key, shown)?;
        if let Some(key) = key {
            self.shown_slots.insert(key, index);
        }
        Some(index)
    }

    /// A texture object's host copy is fixed once made. Share its descriptor
    /// across records, leaving each caller to make the view readable again.
    fn held_slot(&mut self, host: &crate::descriptor::host::HostHeap, heap_key: usize, view: &View) -> Option<u32> {
        let key = match view {
            View::Shader(r, desc) => crate::resource::host_resource(*r as This)
                .map(|texture| (heap_key, texture.as_raw() as usize, *desc)),
            _ => None,
        };
        if let Some(&index) = key.as_ref().and_then(|k| self.texture_slots.get(k)) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, view) {
            // Null and substitute views hold no resource. Only a successful
            // make pins the address in the key until the list is released.
            if let Some(key) = key {
                self.texture_slots.insert(key, index);
            }
            self.held.push(HeldResource(resource));
        }
        Some(index)
    }

    /// Makes single slot `index` of the list a raw view of `len` bytes of
    /// `buffer` from `offset` (`HostHeap::raw_view_at`), the buffer held by
    /// the list's state until the list has run, with the slot, in place of
    /// by the slot: no lock of the slot's, and no buffer the slot showed
    /// before let go (`crate::host::retire`, the submit window's lock) on
    /// the recording thread.
    fn raw_view(&mut self, host: &crate::descriptor::host::HostHeap, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let id = buffer.as_raw() as usize;
        let (ids, next) = &mut self.held_raw;
        if !ids.contains(&id) {
            self.held.push(HeldResource(buffer.clone()));
            ids[*next] = id;
            *next = (*next + 1) & 3;
        }
        host.raw_view_at(index, buffer, offset, len);
    }

    /// Returns a dynamic raw SRV slot in `heap_key` for `buffer[offset..+256B-aligned(size)]`,
    /// deduplicating identical bindings across tables within the open command list;
    /// `lasting`: the buffer outlives the list, and the slots are those every list
    /// reads (`HostHeap::constants_once`), held by the state until the list has run.
    fn const_at_slot(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        buffer: std::ptr::NonNull<std::ffi::c_void>,
        offset: u64,
        size: u32,
        lasting: bool,
    ) -> Option<u32> {
        // (With the room a constant buffer view of them had:
        // each source holds them on 256 bytes.)
        let aligned_size = u64::from(size).next_multiple_of(256);
        let key = (heap_key, buffer.as_ptr() as usize, offset, aligned_size);
        if let Some(&cached) = self.const_at_cache.get(&key) {
            return Some(cached);
        }
        // SAFETY: a buffer lent by `Constants::At`, alive for this call.
        let buffer = unsafe { windows::core::InterfaceRef::<ID3D12Resource>::from_raw(buffer) };
        if lasting && let Some(index) = host.constants_once(&buffer, offset, size) {
            self.constants_held.push((heap_key, key.1, offset, size));
            self.const_places.insert((heap_key, index), ConstPlace::of(&buffer, offset, aligned_size, true));
            self.const_at_cache.insert(key, index);
            return Some(index);
        }
        let index = self.single_pair(heap_key, host)?;
        self.raw_view(host, index, &buffer, offset, aligned_size);
        // The same bytes as a constant buffer view, in the slot behind: what
        // rows at fixed offsets are read through.
        host.constants_at(index + 1, &buffer, offset, size);
        self.const_places.insert((heap_key, index), ConstPlace::of(&buffer, offset, aligned_size, lasting));
        self.const_at_cache.insert(key, index);
        Some(index)
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(&(index, _)) = self.list_views.get(&(heap_key, 0)) {
            return Some(index);
        }
        let index = self.single_pair(heap_key, host)?;
        host.null_raw_at(index);
        host.null_constants_at(index + 1);
        self.list_views.insert((heap_key, 0), (index, 0));
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list ([`Self::single_pair`]), the slot behind it made a null
    /// constant buffer view: a shader reads an entry its layout names as
    /// constants through that slot (`larp_shader::emit::SINGLE_SLOTS`),
    /// whatever view the entry's record is, and what an earlier list left
    /// there may be a view of another kind, or of a buffer that is gone.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        let index = self.single_pair(heap_key, host)?;
        host.null_constants_at(index + 1);
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key` for this list and
    /// the slot behind it, which the caller makes a constant buffer view:
    /// taken [`SINGLES_AT_ONCE`] slots at a time and held with the list's
    /// other dynamic slots until its submission has run.
    fn single_pair(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if self.singles[0].0 != heap_key {
            // This heap's pool first: the other one, or a new one in place
            // of it (whose slots stay unused with the list's dynamic ones).
            if self.singles[1].0 != heap_key {
                self.singles[1] = (heap_key, Vec::new());
            }
            self.singles.swap(0, 1);
        }
        if let Some(index) = self.singles[0].1.pop() {
            return Some(index);
        }
        let (first, n) = match host.dynamic(SINGLES_AT_ONCE) {
            Some(first) => (first, SINGLES_AT_ONCE),
            None => (host.dynamic(2)?, 2),
        };
        self.dynamic.push((heap_key, first, n));
        self.singles[0].1.extend((first..first + n).step_by(2).skip(1).rev());
        Some(first)
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let Some(p) = self.pipeline_taken() else {
            self.queried(list, false);
            return;
        };
        if self.masked_out(&p) {
            self.pipeline_back(p);
            return;
        }
        let ready = self.prepare(list, &p, false, false);
        // A pipeline with the rectangle geometry stage (`HostPipeline::rects`)
        // draws the title's vertices as they are; any other gets its
        // rectangles expanded.
        let rects = self.topology == RECTANGLES && !p.rects;
        let ran = ready && (!rects || self.rectangles(list, &p, vertices, first));
        self.pipeline_back(p);
        if rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
            self.host_input.vertex_count = 0;
        }
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            // (An open list with everything set.)
            list.draw(count, instances, from, first_instance);
        }
        self.queried(list, ran);
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list,ran,);
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted, for a draw
    /// with `p`, the bound pipeline's.
    fn rectangles(&self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            // A product that overflows u64 is refused, not wrapped: a
            // wrapped size would hand the GPU a tiny buffer for a huge
            // draw.
            let (Some(vertex_len), Some(scratch_len)) = (
                rects_scratch_len(rects, 3, stride),
                rects_scratch_len(rects, 6, stride),
            ) else {
                return false;
            };
            // The view's `SizeInBytes` is u32: a scratch that does not fit
            // in u32 would truncate there, so the view would not describe
            // the bytes the CPU filled. Refused before any allocation.
            if scratch_len > u64::from(u32::MAX) {
                return false;
            }
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, vertex_len).is_none()
            {
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing.
            if crate::regions::touches_owned(from as usize, vertex_len as usize) {
                return false;
            }
            let Some((gpu, to)) = list.scratch(scratch_len) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`).
            let address = from;
            let from = crate::pieces::readable(from);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from) {
                return false;
            }
            // A piece's system copy lies in the streaming allocator's arena,
            // whose blocks' pages are decommitted at their release
            // (`crate::pager`), which nothing orders with the submission
            // that reads them.
            let system_copy = from != address;
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                if system_copy {
                    // A piece's system copy may be gone by now: copied with
                    // a read that fails instead of faulting. Gone, the
                    // vertices are zeros: every vertex the same, triangles
                    // of no area, nothing drawn (but by a vertex shader
                    // that places vertices by `SV_VertexID`).
                    let len = n * 3 * stride;
                    let mut src: Vec<u8> = Vec::with_capacity(len);
                    if crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), len) {
                        // SAFETY: the copy wrote all `len` bytes.
                        unsafe { src.set_len(len) };
                        crate::primitive::expand_rects(&src, dst, stride, &elements);
                    } else {
                        dst.fill(0);
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: scratch_len as u32,
                StrideInBytes: v.stride,
            };
            // (An open list; the view names live scratch memory.)
            list.vertex_buffers(slot, &[view]);
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let Some(p) = self.pipeline_taken() else {
            self.queried(list, false);
            return;
        };
        if self.masked_out(&p) {
            self.pipeline_back(p);
            return;
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // (`HostPipeline::rects`) alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !p.rects;
        let ran = !lost && self.prepare(list, &p, true, false);
        self.pipeline_back(p);
        if ran {
            // (An open list with everything set.)
            list.draw_indexed(indices, instances, first, base, first_instance);
        }
        self.queried(list, ran);
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch; with
    /// it the records' stride, the host signature made for them and the most
    /// records) with
    /// the title signature's records (`stride` bytes apart) at title address
    /// `arguments` of the title's buffer starting at `start`, and the record
    /// count at `count` if the title gives one:
    /// the GPU reads them from the buffer's host copy, where earlier
    /// dispatches may have written them. If it cannot run on the host, why
    /// (for the caller's one warning a signature).
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        signature: IndirectRecords,
        (arguments, start): (u64, u64),
        count: Option<u64>,
    ) -> Result<(), &'static str> {
        if crate::pipeline::is_builder(self.pipeline as This) {
            return Err("the bound pipeline is a builder's");
        }
        let Some(p) = self.pipeline_taken() else {
            return Err("the bound pipeline has no host pipeline (yet)");
        };
        let ran = self.execute_indirect_with(list, &p, signature, (arguments, start), count);
        self.pipeline_back(p);
        ran
    }

    /// The title's resolve precedes any replacement on the same list.
    fn reflection_result(&mut self, list: &HostList, program: crate::rr::raw::Program) {
        let captured = program == crate::rr::raw::Program::Opaque && self.capture_hit_distance(list, true).is_some();
        let recorded = self.compute_views().and_then(|view| program.resolved(list, &view)).is_some();
        if captured || recorded {
            self.after_foreign(list);
        }
    }

    /// The views in the compute root's tables, by root parameter and dwords into the table.
    fn compute_views(&self) -> Option<impl Fn((usize, u64)) -> Option<crate::descriptor::View> + '_> {
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        Some(move |(slot, dwords): (usize, u64)| {
            let Root::Table(base) = self.roots_ref(true).get(slot)? else { return None };
            let handle = base.checked_add(dwords * 4)?;
            heap.index(*base)?;
            heap.index(handle)?;
            crate::descriptor::view(handle)
        })
    }

    /// Captures what the reflections' resolve has of their hit distance (`crate::rrhit`), while
    /// Ray Reconstruction answers; `mirror`: the program that resolves them at the render size.
    /// Some where `list` is left with a pipeline of ours ([`Self::after_foreign`]).
    fn capture_hit_distance(&self, list: &HostList, mirror: bool) -> Option<()> {
        let render = crate::rr::answering()?;
        let (source, said, camera) = self.resolve_hit_distance(mirror)?;
        crate::rrhit::capture(list, source, said, camera, render, mirror)
    }

    /// The hit-distance texture the reflections' temporal resolve is bound (`crate::rrhit`),
    /// and the reflections' size in its constant buffer where that is read: from the compute
    /// root's tables, each view in the bound view heap; and the camera its reflections were
    /// traced with, where its buffers are read.
    fn resolve_hit_distance(&self, mirror: bool) -> Option<(This, Option<[f32; 2]>, Option<crate::rrhit::Camera>)> {
        use crate::rrhit::{MIRROR_PREVIOUS_CONSTANTS, MIRROR_VIEW, PREVIOUS_CONSTANTS, VIEW};
        let view = self.compute_views()?;
        let (hits, previous) = if mirror { (MIRROR_VIEW, MIRROR_PREVIOUS_CONSTANTS) } else { (VIEW, PREVIOUS_CONSTANTS) };
        let crate::descriptor::View::Shader(source, _) = view(hits)? else { return None };
        let said = match view(crate::rrhit::SIZE_CONSTANTS) {
            Some(crate::descriptor::View::Constant(address, len)) => crate::rrhit::size_constants(address, len),
            _ => None,
        };
        let ray = view(crate::rrhit::RAY_BASIS).and_then(|v| crate::descriptor::host::buffer_range(&v));
        let previous = match view(previous) {
            Some(crate::descriptor::View::Constant(address, len)) => Some((address, u64::from(len))),
            _ => None,
        };
        let camera = ray.zip(previous).and_then(|(ray, previous)| crate::rrhit::camera(ray, previous));
        Some((source as This, said, camera))
    }

    /// For CS_TemporalResolve2_Water (9a33a94e28209a2f) dispatched from one
    /// record at title address `arguments`: where the title's buffer (from
    /// `start`) holds the full-resolution record, 64 bytes before it, and the
    /// host copy (`span`) holds both, that record's address while the traced
    /// reflection it reads (root table 1, the view at dword 104) is as large
    /// as what it writes (dword 128), with whether its groups can pass
    /// `crate::indirect::PART`. That record has four 8x8 groups for each
    /// 16x16 tile, as the shader's full-resolution rules take
    /// (`larp_shader`'s `by_hash/code.rs`); the title passes the
    /// half-resolution one at either resolution, so at full resolution no
    /// group ran and the water kept an earlier frame's reflection.
    /// Source: recompdev/tequila 09c4d972 `draw/water.rs` (VODKA #533 by
    /// aqu1nex, from Nerr f73e22b).
    fn water_record(&self, p: &HostPipeline, arguments: u64, start: u64, span: (u64, u64)) -> Option<(u64, bool)> {
        const RESOLVE: &str = "9a33a94e28209a2f";
        const RECORD_DISTANCE: u64 = 64;
        // (D3D12_{SRV,UAV}_DIMENSION_TEXTURE2D)
        const TEXTURE2D: u32 = 4;
        let stage = p.stages.first()?;
        if stage.shader.hash != RESOLVE {
            return None;
        }
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        let Root::Table(table) = self.roots_ref(true).get(1)? else { return None };
        let extent = |dwords: u32, kind: ResourceType| -> Option<(u64, u32)> {
            let read = stage.translated().used.iter().any(|u| {
                u.root == RootType::Table && u.slot == 1 && u.kind == kind && u.table_offset_dwords == dwords
            });
            let handle = table.checked_add(u64::from(dwords) * 4)?;
            // (a whole slot of the heap)
            if !read || heap.handle(heap.index(handle)?)? != handle {
                return None;
            }
            let view = crate::descriptor::view(handle)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            // (SRV MostDetailedMip and UAV MipSlice)
            let (resource, mip) = match (kind, view) {
                (ResourceType::Srv, View::Shader(r, None)) | (ResourceType::Uav, View::Unordered(r, _, None)) => (r, 0),
                (ResourceType::Srv, View::Shader(r, Some(d))) if d[1] == TEXTURE2D => (r, d[4]),
                (ResourceType::Uav, View::Unordered(r, _, Some(d))) if d[1] == TEXTURE2D => (r, d[2]),
                _ => return None,
            };
            let copy = crate::resource::host_copy(resource as This)?;
            // SAFETY: a live host texture, held by `copy` for the call.
            let desc = unsafe { copy.texture.GetDesc() };
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || mip >= u32::from(desc.MipLevels) {
                return None;
            }
            Some(((desc.Width >> mip).max(1), (desc.Height >> mip).max(1)))
        };
        let written = extent(128, ResourceType::Uav)?;
        if extent(104, ResourceType::Srv)? != written {
            return None;
        }
        // Never into a title buffer before this one, even where one copy
        // holds both.
        let at = arguments.checked_sub(RECORD_DISTANCE).filter(|&at| at >= start && at >= span.0)?;
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!(?written, "water reflections: the temporal resolve runs from its full-resolution record"));
        let tiles = written.0.div_ceil(16) * u64::from(written.1.div_ceil(16));
        Some((at, tiles > u64::from(crate::indirect::PART / 4)))
    }

    /// [`State::execute_indirect`] with `p`, the bound pipeline's.
    fn execute_indirect_with(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        (kind, stride, host_signature_of, max): IndirectRecords,
        (arguments, start): (u64, u64),
        count: Option<u64>,
    ) -> Result<(), &'static str> {
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // (done: nothing of it exists)
        if kind != DISPATCH && self.masked_out(p) {
            return Ok(());
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            return Err("the bound pipeline is of another kind than the signature");
        }
        if p.hair {
            self.note_hair_tables();
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        // (Held over the bind, which asks the memo again.)
        let Some(args) = self.memo.find_held(arguments, len) else {
            return Err("no host copy holds the records");
        };
        let counter = match count {
            Some(at) => match self.memo.find_held(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    return Err("no host copy holds the count");
                }
            },
            None => None,
        };
        let Some(signature) = host_signature_of else {
            return Err("the host made no signature for it");
        };
        // The water reflections' temporal resolve at full resolution runs
        // from the record before the title's ([`State::water_record`]).
        let water = if kind == DISPATCH && max == 1 && count.is_none() {
            self.water_record(p, arguments, start, args.span())
        } else {
            None
        };
        let arguments = water.map_or(arguments, |(at, _)| at);
        let offset = args.offset(arguments);
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no, or says the render size
        // bounds it and the render sizes of this run so far do not), else
        // as the title made it.
        // A redirected water resolve whose grid can pass that is split.
        let (based, exempt) = match p.group {
            Some((base, bound)) if kind == DISPATCH && max == 1 && count.is_none() => {
                (Some(base), bound.filter(|_| !water.is_some_and(|(_, split)| split)))
            }
            _ => (None, None),
        };
        let parts = based
            .filter(|_| match exempt {
                None => true,
                Some(crate::indirect::Bound::Render) => !crate::indirect::render_bounds(),
                Some(_) => false,
            })
            .and_then(|base| Some((base, host_signature(DISPATCH, crate::indirect::PART_BYTES as u32)?)));
        let (split, at) = {
            args.refresh(list, arguments, len);
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4);
            }
            // The title's own record is executed where it is, in its host
            // copy: an indirect execution as the title made it. By the
            // title's ordering a record holds what its writer put there when
            // it is executed (its barrier to execute-indirect after the
            // write, passed through, or its wait for the writer's value: a
            // barrier at the start of the host list after it, `crate::list`
            // `cut`), and the title bounds nothing itself;
            // a clamp pass per such
            // record changed the counts of none. A record executed in parts
            // is split: the split binds a compute pipeline of its own and
            // writes the parts into a place of a scratch buffer.
            if parts.is_some() {
                let Some((scratch, at)) = crate::indirect::bound_split(list, (&args.buffer, offset)) else {
                    return Err("the split of its record could not be made");
                };
                // (The split bound its own compute pipeline and root.)
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                (Some(scratch), at)
            } else {
                (None, offset)
            }
        };
        // Where the record is in what the execution reads: in the scratch
        // buffer, or in the host copy itself.
        let bounded = split.as_ref().unwrap_or(&args.buffer);
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, p, kind == INDEXED, false),
            MESH => self.prepare(list, p, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            return Err("the bind or the draw's buffers failed");
        }
        // (An open list with everything set; the scratch buffer and host
        // copies are kept alive by the list, and the signature is cached.)
        if let Some(((param, dword), signature)) = parts {
            for part in 0..crate::indirect::SPLIT {
                list.compute_constant(param, part * crate::indirect::PART, dword);
                let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                list.execute_indirect(signature, 1, bounded, at, None);
            }
            list.compute_constant(param, 0, dword);
            self.sent.forget(true, param);
        } else {
            list.execute_indirect(signature, max, bounded, at, counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at))));
        }
        // The reflections' temporal resolve while Ray Reconstruction answers: its hit distance
        // is captured here, where the title still has it (`crate::rrhit`).
        if kind == DISPATCH
            && matches!(p.reflection, Some(crate::rr::raw::Program::Distance))
            && self.capture_hit_distance(list, false).is_some()
        {
            self.after_foreign(list);
        }
        if let Some(program) = p.reflection.filter(|p| p.follows()) && count.is_none() && max != 0 {
            self.reflection_result(list, program);
        }
        if let Some(wait) = p.wait_after.filter(|_| kind == DISPATCH) {
            crate::barriers::wait(list, wait);
        }
        Ok(())
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}


/// What an indirect execution runs ([`State::execute_indirect`]): the kind
/// of its one argument, its records' stride, the host signature made for
/// them (none: it cannot run) and the most records.
pub(crate) type IndirectRecords = (u32, u32, Option<&'static ID3D12CommandSignature>, u32);

/// The host command signatures made, by kind and stride.
type Signatures = Vec<((u32, u32), &'static ID3D12CommandSignature)>;

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and kept for the process's life: an execution borrows it, with no
/// count taken on it (two calls into the host for each indirect execution,
/// most of a frame's draws).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    // Each thread keeps the ones it asked for: the lock is taken at a
    // thread's first ask of a kind only.
    thread_local! {
        static MINE: std::cell::RefCell<Signatures> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mine = MINE.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|&(_, s)| s));
    if mine.is_some() {
        return mine;
    }
    let signature = host_signature_made(kind, stride)?;
    MINE.with_borrow_mut(|m| m.push(((kind, stride), signature)));
    Some(signature)
}

/// [`host_signature`], from the signatures every thread shares; also made
/// with a title signature (`crate::signature::create`).
pub(crate) fn host_signature_made(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Signatures> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s);
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if result.is_err() {
        return None;
    }
    // (A few kinds and strides in a run.)
    let signature: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
    made.push(((kind, stride), signature));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is looked at by its format (`crate::halves::looked`).
fn half_twins(
    heap: &crate::descriptor::Heap,
    table: u64,
    halves: &[u32],
    twins: &mut Vec<(u32, View, View)>,
) {
    for &dword in halves {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let view = if heap.index(handle).is_none() {
            None
        } else {
            let slot = crate::descriptor::read_slot(handle);
            match slot.staged().and_then(|r| crate::descriptor::stage::find(&r, None)) {
                Some(taken) => Some(taken.view().clone()),
                None => slot.view(),
            }
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of a table entry if its staged record `r` carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes, or on 4 at an entry made readable
/// (`kind`) as a shader resource view (or with no heap view): that entry
/// is a view like any other. So is one the layout names as constants
/// whose window of the heap view's constant buffer views does not show all
/// its 64 KiB (`HostHeap::window_whole`): its rows at fixed offsets are
/// read through that window.
fn bytes_word(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    r: &crate::descriptor::Record,
    kind: ResourceType,
) -> Option<u32> {
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    // (Translated shaders read the place of a word's bytes,
    // `larp_shader::emit::BYTES_PLACE`, where they read raw bytes through
    // a table: constants are read on 16 bytes, and an unordered access
    // view's word keeps the 16-byte form.)
    let named = if kind == ResourceType::Srv {
        host.heap_bytes(at, len)?
    } else {
        host.heap_view(at, len).filter(|&units| kind != ResourceType::Cbv || host.window_whole(units))?
    };
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    copy.refresh(list, at, u64::from(len));
    Some(larp_shader::emit::BYTES_IN_HEAP | named)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(3 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

/// Whether two descriptor-table entry lists match in slot index and class
/// (`tablefill::INDEX | (3 << tablefill::CLASS_SHIFT)`), 16 entries at a time.
#[inline]
fn entries_shape_match(a: &[u32], b: &[u32]) -> bool {
    use std::arch::x86_64::{
        _mm512_loadu_si512, _mm512_mask_test_epi32_mask, _mm512_maskz_loadu_epi32,
        _mm512_set1_epi32, _mm512_test_epi32_mask, _mm512_xor_si512,
    };
    const _: () = assert!(cfg!(target_feature = "avx512f"));
    const SHAPE: u32 = crate::tablefill::INDEX | 3 << crate::tablefill::CLASS_SHIFT;
    if a.len() != b.len() {
        return false;
    }
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    // SAFETY: `a.len() == b.len() == n`, AVX-512F is asserted above, and
    // masked tail loads suppress faults on inactive lanes for `rem in 1..16`.
    unsafe {
        let shape = _mm512_set1_epi32(SHAPE as i32);
        while i + 16 <= n {
            let x = _mm512_xor_si512(
                _mm512_loadu_si512(ap.add(i).cast()),
                _mm512_loadu_si512(bp.add(i).cast()),
            );
            if _mm512_test_epi32_mask(x, shape) != 0 {
                return false;
            }
            i += 16;
        }
        let rem = n - i;
        if rem != 0 {
            let k = ((1u32 << rem) - 1) as u16;
            let x = _mm512_xor_si512(
                _mm512_maskz_loadu_epi32(k, ap.add(i).cast()),
                _mm512_maskz_loadu_epi32(k, bp.add(i).cast()),
            );
            if _mm512_mask_test_epi32_mask(k, x, shape) != 0 {
                return false;
            }
        }
    }
    true
}

impl Built {
    /// Sets `owed` and `owing` by the entries that are [`OWED`], and `lasts`
    /// by the others.
    fn owe(&mut self) {
        use std::arch::x86_64::{
            _mm512_loadu_si512, _mm512_mask_test_epi32_mask, _mm512_maskz_loadu_epi32,
            _mm512_set1_epi32, _mm512_test_epi32_mask,
        };
        const _: () = assert!(
            cfg!(target_feature = "avx512f")
                && cfg!(target_feature = "bmi1")
                && cfg!(target_feature = "popcnt")
        );
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        self.lasts = self.entries.iter().fold(0, |lasts, &e| lasts | lasts_bit(e));
        let n = self.entries.len();
        let ptr = self.entries.as_ptr();
        let mut i = 0usize;
        // SAFETY: loads stay within `self.entries` (`n` elements), AVX-512F is
        // asserted above, and masked tail loads suppress faults for `rem in 1..16`.
        unsafe {
            let v_owed = _mm512_set1_epi32(OWED as i32);
            while i + 16 <= n {
                let v = _mm512_loadu_si512(ptr.add(i).cast());
                let mut m = _mm512_test_epi32_mask(v, v_owed);
                if m != 0 {
                    self.owed += m.count_ones();
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        let k = (*ptr.add(i + lane) & crate::tablefill::INDEX) as usize;
                        self.owing[k / 64] |= 1 << (k % 64);
                        m &= m - 1;
                    }
                }
                i += 16;
            }
            let rem = n - i;
            if rem != 0 {
                let k_mask = ((1u32 << rem) - 1) as u16;
                let v = _mm512_maskz_loadu_epi32(k_mask, ptr.add(i).cast());
                let mut m = _mm512_mask_test_epi32_mask(k_mask, v, v_owed);
                if m != 0 {
                    self.owed += m.count_ones();
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        let k = (*ptr.add(i + lane) & crate::tablefill::INDEX) as usize;
                        self.owing[k / 64] |= 1 << (k % 64);
                        m &= m - 1;
                    }
                }
            }
        }
    }

    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }

    /// Whether an entry a stage that `reads` the table reads is owed: the
    /// work [`State::stand`] does for the stage on a list that stands.
    fn owes_any(&self, reads: &Reads) -> bool {
        self.owing.iter().zip(reads.bits).any(|(o, b)| o & b != 0)
            || reads.picks.iter().any(|&k| !reads.names(k) && self.owes(k))
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Counts, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
#[inline]
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
) -> Option<Steady> {
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        return Some(Steady::Any);
    }
    let mut steady = None;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_ref(),
        None => {
            fresh_placed = crate::descriptor::host::placed_texture(view);
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // A staged texture view the title placed that stands for no texture
    // object's view: the registry's (`crate::texevents::takes`), or one
    // whose memory holds no texture. Nothing below is for it (no host copy
    // to note a use of, no alias, no cast), at this read or a later one:
    // what it is found to be stands while its staged view answers, and an
    // event that makes it another makes that view again
    // (`crate::descriptor::host::TextureUse`). Answered as a read that
    // stands while the list does (a texture written in the list changes
    // nothing of it), so its entry is not asked again at any later bind.
    const PLACED_BUFFER: u32 = 1;
    if kind == ResourceType::Srv
        && kept.is_some()
        && matches!(view, View::Placed(false, resource, _) if resource[0] != PLACED_BUFFER)
    {
        return Some(Steady::Kept);
    }
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            resolved.0.used_again();
            Some(resolved)
        }
        // A view of a texture has no buffer copy.
        None if kept.is_some() => None,
        None => {
            fresh = crate::descriptor::host::buffer_copy(view);
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        // Shaders' writes through it stay in the buffer, with nothing to
        // declare: the fed heap. Through any other copy they are declared at
        // every use.
        let declared = kind == ResourceType::Uav && !shadow.writes_stay();
        if shadow.only_held() {
            let _first = shadow.owned_use(list);
            steady = match (shadow.uploaded(), declared) {
                (_, true) => None,
                (true, false) => Some(Steady::Object),
                (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
            };
        } else {
            shadow.refresh(list, address, len);
            if !declared {
                steady = Some(Steady::Read);
            }
        }
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() {
                shadow.gpu_writes(list, address, len);
            }
        }
    }
    // A texture view's host side, kept or asked by the uses below that read
    // it (`crate::descriptor::host::TextureSide`), borrowed either way.
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => kept.side.as_ref(),
                None => crate::descriptor::host::TextureSideRef::of(view, placed.is_some()),
            };
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            if let Some(source) = alias {
                crate::texture::alias(list, this, source);
            }
            if let Some(copy) = &side.copy {
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast && CAST_USE.with_borrow_mut(|c| c.read(*resource));
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                // Read again in the list, the note stands until a texture
                // of the list is written: but one read where the command
                // writes it (no read state was asked), a view placed by the
                // title, an alias's copy, and a depth texture (a draw between
                // may write it) are asked at every use.
                const DEPTH_STENCIL: u32 = 0x2;
                if !written_here && placed.is_none() && alias.is_none() && copy.flags() & DEPTH_STENCIL == 0 {
                    steady = Some(Steady::Texture);
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => kept.side.as_ref(),
                None => crate::descriptor::host::TextureSideRef::of(view, placed.is_some()),
            };
            if let Some(copy) = &side.copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => list.holds_twin(twin),
                    None => CAST_USE.with_borrow_mut(|c| c.wrote(*resource)),
                }
            }
        }
        _ => {}
    }
    steady
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
struct CastUse {
    written: Vec<usize>,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
    }
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    list.viewports(viewports);
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    list.scissors(rects);
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    list.blend_factor(factor);
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    list.stencil_ref(reference);
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    // (The card has the depth bounds test.)
    list.depth_bounds(min, max);
}

fn emit_topology(list: &HostList, topology: u32) {
    let host = match topology {
        RECTANGLES => 4,
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => 4,
        t => t,
    };
    list.topology(host as i32);
}

fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_bound_by_address_lie_whole_in_the_window_bound_for_them() {
        const K: u64 = 1024;
        let base = 0x10_0000;
        // The 64 KiB around them, and the address bound already where it serves.
        assert_eq!(constants_window(base, 70 * K + 16, 512, 1024 * K, None), (base + 64 * K, 385));
        assert_eq!(constants_window(base, 70 * K + 16, 512, 1024 * K, Some(base + 60 * K)), (base + 60 * K, 641));
        // Across a multiple of 64 KiB, near the buffer's end, and where no window fits.
        assert_eq!(constants_window(base, 127 * K, 4 * K, 1024 * K, None), (base + 96 * K, 31 * 64));
        assert_eq!(constants_window(base, 99 * K, 512, 100 * K, None), (base + 36 * K, 63 * 64));
        assert_eq!(constants_window(base, K + 32, 512, 8 * K, None), (base + K, 2));
        // An address bound for another buffer, or whose window ends too soon, does not serve.
        assert_eq!(constants_window(base, 200 * K, 512, 1024 * K, Some(base - 256)), (base + 192 * K, 8 * 64));
        assert_eq!(constants_window(base, 200 * K, 512, 1024 * K, Some(base + 100 * K)), (base + 192 * K, 8 * 64));
    }

    #[test]
    fn every_list_lies_where_a_constant_buffer_can_begin() {
        let mut memory = vec![0u8; 1024];
        let mut slab = TableSlab {
            list_id: 1,
            heap_key: 2,
            chunk: 3,
            base_offset: 512,
            base_ptr: std::ptr::NonNull::new(memory.as_mut_ptr()),
            used: 256,
            cap: 1024,
            view: 4,
        };
        assert_eq!(slab.alloc(1, 2, 12).map(|a| a.1), Some(768));
        assert_eq!(slab.alloc(1, 2, 260).map(|a| a.1), Some(1024));
        assert!(slab.alloc(1, 2, 4).is_none());
    }
}
