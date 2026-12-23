//! Host ray-tracing structures, the only ones the title's structures are made as.
//!
//! The title builds its structures through `XboxBvhBuilder.dll` ([`crate::bvh`] hooks the
//! calls). The DLL's prebuild, build, rehydrate and copy are not called: the prebuild is
//! answered with the host device's, and each other call is recorded on the host list of the
//! title's list as host D3D12 work in its place:
//!
//! - **prebuild** ([`prebuild`]): the host's sizes of the same inputs, translated as the build
//!   translates them ([`header`], [`describe`]: levels, counts, formats, flags, which buffers
//!   are present; no buffer is read, as D3D12's prebuild reads none). Every size the title has
//!   for a structure and its scratch comes from this call, so its arena, budget and caps count
//!   the host's bytes. Inputs the layer does not build by their description (procedural, a
//!   format or layout it does not take) are answered 0, the title's own word for no
//!   structure: it allocates and builds nothing for them;
//! - **build**: a bottom level from the call's geometry descriptions (vertex and index
//!   buffers from their host copies, each geometry's 3x4 transform as the title's bytes at the
//!   call ([`Job::transforms`]); the console's packed index format 53, as 16-bit indices, and
//!   its quantised vertex format 16 decoded by passes of ours first), a top level from its
//!   instance descriptions with every prebuilt bottom level's title address replaced by its
//!   host structure's (a pass of ours; an instance naming no host structure gets mask 0 and no
//!   structure, and is counted). An update needs the structure it updates; without one it is
//!   a full build. Its scratch is the range of the title's scratch buffer the call
//!   names ([`title_scratch`]), or, for a bottom level's update made a full build that needs
//!   more, bounded scratch of the layer's own;
//! - **rehydrate**: a full build from the call's geometry descriptions (the build does not
//!   read the dehydrated bytes), with
//!   scratch of the layer's own (the title gives a rehydrate none); a large one whose inputs
//!   are byte for byte those of a structure built before and kept is that structure, not built
//!   again ([`SHARED`]);
//! - **copy**: a clone of the source's host structure, or a compaction of it (below).
//!
//! **The title's structure memory is the layer's buffers.** Every block of it the title asks
//! for (`xmem_alloc_wc_256_or_break`: its arena's block, each top level's, the cube's and the
//! quad's) is a host buffer in the structures' state (reserved, below), and the title is
//! given its card address ([`block`]); the title's own allocator hands out ranges of the
//! arena's block as offsets from that address. So a structure the title allocates is named
//! by its card address: a build's or a copy's destination is used as it is, inside the block
//! it lies in, and an update is in place. A build or copy is refused when the host's size is
//! larger than the range the title gave it (the arena's size entry for a range it handed out,
//! the block's size for a block) or when the address is in no such range ([`range_at`]). The
//! title's free (`xmem_free_bvh`, [`freed`]) of an arena range ends the layer's record of the
//! structure there and lets the arena have it back; of a block, releases the buffer once the
//! submissions in flight have run, and every record in it ends. The title's order (the fills
//! it waits before a free, its barriers) keeps a range from being written while a list that
//! reads what was there may run, as on the console.
//!
//! **Prebuilt structures** (a rehydrate's: the console builder's output inside a drawable's
//! streamed resource) are the one kind named by a title address, an address of streamed
//! memory. Each lies in a range on 256 bytes of a buffer of the layer's that several share
//! ([`Slab`], [`Lease`]); a rehydrate at a mapped address builds into the same range when it
//! is large enough, else into a new one. One ends when the streamed memory its address lies
//! in is taken back ([`released`]), as on the console, where it is bytes of that memory; its
//! range is free again once no top level built while it was alive can name it ([`Lease`]).
//! No buffer of the layer's that holds structures has a card range that meets streamed
//! memory's address range ([`structure_buffer`]), so a name is one kind or the other.
//!
//! The layer's record of a structure ([`Structure`], [`MAP`], by its name) says what it built
//! there: its level and flags (an update and a compaction need them), where the card writes
//! its compacted size, its copy of positions, and the buffer it lies in (held by the lists that
//! use it). Lifetime: a buffer is released only when the title frees it (a block) or its last
//! range goes (a slab), and no top level built from it and no list that used it (until that
//! list is reset) holds it. A top level holds the buffers its bottom levels lie in ([`Holds`]):
//! the arena's block and the slabs.
//!
//! Translated programs that query a structure view (`larp_shader::emit::sites`) are bound
//! the host top level of the view's address ([`structure`]), or an empty top level of ours
//! when none was built there.
//!
//! The title's compacted-size asks are answered from the host structure's own post-build
//! information (emitted into a layer buffer at the build, copied into the title's destination
//! on the same list, which the layer puts back into title memory after the submission), and a
//! compaction copy compacts the host structure to the size in that layer buffer. Without host
//! ray tracing ([`ready`]: no hooks, or its host side not made) the calls make nothing, the
//! prebuild is the console library's own and the title's memory functions run as they were
//! ([`crate::bvh`]).
//!
//! Each host bottom level also has a copy of its triangles' positions in one pool buffer
//! ([`Range`]), written by a pass of ours ([`TRIANGLES`]) from the inputs its build reads, and
//! each host top level an array of one dword an instance: the pool offset of the copy of the
//! bottom level the instance names, or [`NONE`]. A replacement shader that declares them
//! (`shader_replace`, `positions` in its `.views`) reads both through root UAVs
//! ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
//!
//! **Memory where it is used.** The blocks of the title's structure memory and the positions'
//! pool are named by addresses that must not change, and are used in a small part of their size:
//! each is a reserved buffer whose memory is mapped chunk by chunk where it is used
//! (`crate::sparse`), made whole where that cannot be. What names bytes of one holds the span of those bytes for
//! as long as it does, so a chunk is not unmapped under it: a structure's record
//! ([`Structure`]), the top levels built over it ([`Holds`]), every list that builds into it,
//! copies from or into it, or binds a top level (the list's holds, until its reset), and a
//! view-heap slot that shows a top level ([`Shown`]); a range of the pool, which those same
//! holders hold ([`Range`]). A list recorded before a fill's builds and run behind them traces
//! structures it holds no span of ([`structure`] binds the record of the build before): such a
//! list is of the frame of that fill, and the title gives a structure's memory back two fills
//! after its last request at the earliest,
//! so by then it has been submitted, and an unmapping goes behind everything
//! submitted. A chunk mapped again holds anything: every taker writes its bytes before anything
//! reads them (a build, a structure copy, the passes that write a copy of positions or an
//! instance array).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::{HostList, host, transition};
use crate::sparse::{Span, Sparse};

/// The pool's size. Not measured: the triangles alive (a copy is 36 bytes a
/// triangle).
const POOL_MB: u64 = 512;

/// The pool's chunk where it is a reserved buffer ([`Sparse`]): its ranges are taken first fit
/// ([`Runs`]), so what is in use lies low, and a chunk of several tiles is mapped in one go.
const POOL_CHUNK: u64 = 1 << 20;

/// How long a chunk of the pool stands mapped with no range on it: past the coming and going of
/// a scene's structures, so that a queue operation follows a change of scene, not of frame.
const POOL_IDLE_US: u64 = 10_000_000;

/// How long a chunk of a block of structure memory stands mapped with no structure in it.
const BLOCK_IDLE_US: u64 = 2_000_000;

/// A chunk of a block of the title's structure memory where it is a reserved buffer: one tile
/// (where the title's allocators put a structure in a block was not read).
const BLOCK_CHUNK: u64 = 64 << 10;

/// The root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool
/// ([`Range`]), read only.
pub(crate) const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>` (in the pool, read only), beside the structure view `k`.
pub(crate) const SLOT_INSTANCES: u8 = larp_shader::emit::sites::SLOT_RTAS;

/// The structure view whose instance array root UAV `slot` is.
pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < larp_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

/// Whether root UAV `slot` is one of the positions' ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// An instance array's dword for an instance whose bottom level has no copy.
const NONE: u32 = u32::MAX;

/// What the host side needs, made once: the device's ray-tracing interface, our passes
/// and the empty top level.
struct Ready {
    device: ID3D12Device5,
    decode: Pass,
    positions: Pass,
    /// The empty top level (built and run before anything could bind it),
    /// and its cached GPU virtual address.
    empty: ID3D12Resource,
    empty_gpu: u64,
    copies: Copies,
}

/// The positions' pool and passes.
struct Copies {
    /// The pool, held for the process's life (the passes and binds use `gpu`): a reserved
    /// buffer mapped where its ranges lie ([`Range`]), or one made whole.
    _pool: ID3D12Resource,
    gpu: u64,
    /// Our pass that writes a bottom level's copy ([`TRIANGLES`]).
    triangles: Pass,
    triangles_f32_i16: ID3D12PipelineState,
    /// Our pass that copies a range of the pool to another ([`COPY`]).
    copy: Pass,
    /// [`INSTANCES`], which also writes the instance array.
    instances: Pass,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

static READY: OnceLock<Option<Ready>> = OnceLock::new();

/// The frame of the title's last build of an acceleration structure; 0: none yet.
static LAST_BUILT: AtomicU64 = AtomicU64::new(0);

/// Whether the title traces rays now: it built an acceleration structure
/// within the last two seconds' frames (it builds its scene's every frame
/// while any of its ray-traced effects is on).
pub(crate) fn lately() -> bool {
    let last = LAST_BUILT.load(Ordering::Relaxed);
    last != 0 && crate::frame::current().saturating_sub(last) <= 120
}

/// [`Ready`], made at the first ask (from a builder hook, the prebuild's or the structure
/// memory's detour: no lock of the layer is held there, and making it runs a list of ours);
/// `None` without the builder's hooks, or where it could not be made.
fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() {
                tracing::warn!(
                    "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the \
                     dispatches of the programs translated with host queries are dropped"
                );
            }
            r
        })
        .as_ref()
}

/// [`Ready`] if it is made, without making it.
fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

fn make_ready() -> Option<Ready> {
    let host = host()?;
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let decode = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT)?;
    let positions = pass(&host.device, "quantised positions", POSITIONS, &DECODE_ROOT)?;
    let size = POOL_MB << 20;
    let Some(copies) = make_copies(&host.device, size) else {
        tracing::warn!(
            mb = size >> 20,
            "host ray tracing: the positions' pool or passes could not be made"
        );
        return None;
    };
    let empty = make_empty(host, &device)?;
    // SAFETY: a live buffer owned by `Ready` for the process lifetime.
    let empty_gpu = unsafe { empty.GetGPUVirtualAddress() };
    Some(Ready {
        device,
        decode,
        positions,
        empty,
        empty_gpu,
        copies,
    })
}

/// The pool (in unordered access for good: it is written on some lists and read on others,
/// on both queues, and no list knows at its recording what state another left it in; a buffer
/// is promoted to it from the common state at its first use in a list) and its passes. The
/// pool is a reserved buffer ([`Sparse`], chunks of [`POOL_CHUNK`]): the card holds what its
/// ranges need of it, and its offsets stay where they are. Where one cannot be made it is made
/// whole.
fn make_copies(device: &ID3D12Device, size: u64) -> Option<Copies> {
    let triangles = pass(device, "triangle positions", TRIANGLES, &TRIANGLES_ROOT)?;
    let fast = format!("#define F32_I16\n{TRIANGLES}");
    let triangles_f32_i16 = crate::host::compute_pipeline(device, &fast, &triangles.root).ok()?;
    let copy = pass(device, "copies of positions", COPY, &COPY_ROOT)?;
    let instances = pass(device, "instances with their copies", INSTANCES, &INSTANCES_ROOT)?;
    let sparse = Sparse::new(size, POOL_CHUNK, POOL_IDLE_US, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false);
    let pool = match &sparse {
        Some(s) => s.resource().clone(),
        None => buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?,
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.GetGPUVirtualAddress() };
    *ranges() = Some(Pool { sparse, free: Runs::new(size) });
    Some(Copies { _pool: pool, gpu, triangles, triangles_f32_i16, copy, instances })
}

// ---- the pool ----

/// A range of the pool: a bottom level's copy of its triangles' positions, or a top level's
/// instance array. Its bytes go back to the pool when the last holder lets it go: the host
/// structure it belongs to, the top levels built while it was alive, and each list that wrote
/// or bound it (until that list is reset), as for a structure's buffer. Those are every list
/// that names its bytes (a pass that writes it, a copy from or into it, a bind of the top level
/// whose array it is or whose instances' copies it holds), so the range holds the span of its
/// bytes in a reserved pool ([`Span`]): they are mapped while it lives. A pass writes a copy or
/// an array before anything reads it, so a chunk mapped anew holds nothing that is read.
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of each geometry, dword
/// G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, its three vertices' float3 in
/// the order of its indices, after the geometry's Transform3x4 (the bottom level's space). An
/// array: one dword an instance, in the top level's instance order: the pool offset of the
/// copy of the bottom level the instance names, or [`NONE`].
pub(crate) struct Range {
    at: u64,
    len: u64,
    /// Its bytes' memory in a reserved pool ([`allocate`]); `None` in a whole one.
    _span: Option<Span>,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            p.give(self);
        }
    }
}

/// Free runs of a range of bytes, taken first fit: offset to length, none touching another. The
/// positions' pool ([`Pool`]) and each buffer of the prebuilt structures ([`Slab`]) are one.
struct Runs {
    free: BTreeMap<u64, u64>,
    /// A length no free run has (none that long or longer), found by a [`take`](Runs::take)
    /// that had none; `u64::MAX` when none is known. A take only shortens the runs; a give
    /// forgets it.
    none_from: u64,
    /// Every free run before `resume` is at most `prefix_max` bytes: a take of more starts
    /// its search there, past the short runs a long-fragmented range has at its front, and
    /// finds the run a search from the start would.
    resume: u64,
    prefix_max: u64,
}

impl Runs {
    /// `len` bytes, all free.
    fn new(len: u64) -> Runs {
        Runs { free: BTreeMap::from([(0, len)]), none_from: u64::MAX, resume: 0, prefix_max: 0 }
    }

    /// The first free run of `len` bytes.
    fn take(&mut self, len: u64) -> Option<u64> {
        if len >= self.none_from {
            return None;
        }
        if len <= self.prefix_max {
            (self.resume, self.prefix_max) = (0, 0);
        }
        let (resume, prefix_max) = (&mut self.resume, &mut self.prefix_max);
        let found = self.free.range(*resume..).find(|&(&at, &free)| {
            if free >= len {
                return true;
            }
            *resume = at + 1;
            *prefix_max = (*prefix_max).max(free);
            false
        });
        let Some((&at, &free)) = found else {
            self.none_from = len;
            return None;
        };
        self.resume = at;
        self.free.remove(&at);
        if free > len {
            self.free.insert(at + len, free - len);
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    fn give(&mut self, at: u64, len: u64) {
        self.none_from = u64::MAX;
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.free.range(..at).next_back()
            && before + l == at
        {
            self.free.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.free.remove(&(at + len)) {
            n += l;
        }
        if from < self.resume && n > self.prefix_max {
            self.resume = from;
        }
        self.free.insert(from, n);
    }
}

/// The pool's free ranges by offset.
struct Pool {
    /// The pool's buffer where it is reserved.
    sparse: Option<Arc<Sparse>>,
    free: Runs,
}

impl Pool {
    /// The first free range of `len` bytes (a multiple of 16).
    fn take(&mut self, len: u64) -> Option<Range> {
        let at = self.free.take(len)?;
        Some(Range { at, len, _span: None })
    }

    /// `r`'s bytes free again, joined with the free ranges beside them.
    fn give(&mut self, r: &Range) {
        self.free.give(r.at, r.len);
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's ranges (taken inside [`map`]'s lock where both are held, never the reverse; the
/// reserved buffers' lock, `crate::sparse`, is not taken under it).
fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range of `len` bytes (on 16), or `None` when the pool has no room even with the
/// structures kept for reuse let go ([`SHARED`]). In a reserved pool the range takes the span of
/// its bytes, with memory for its chunks that have none; where the card has none it is refused as
/// with no room.
fn allocate(len: u64) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let (mut taken, sparse) = {
        let mut p = ranges();
        let p = p.as_mut()?;
        (p.take(len), p.sparse.clone())
    };
    if taken.is_none() {
        // (dropped with no lock of the pool's held: their ranges go back to it)
        let kept = std::mem::take(&mut *shared());
        if kept.is_empty() {
            return None;
        }
        drop(kept);
        taken = ranges().as_mut()?.take(len);
    }
    // (a range refused here drops, with the pool's lock let go, and gives its bytes back)
    let mut r = taken?;
    if let Some(s) = sparse {
        r._span = Some(s.span(r.at, r.len)?);
    }
    Some(Arc::new(r))
}

/// The triangles of a geometry as the host builds it (D3D12's primitive indices run below it).
fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, with their triangles.
fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (4 * (geometries.len() as u64 + 2) + 36 * triangles, triangles)
}


/// The empty top level, built on a list of ours and run now.
fn make_empty(host: &'static crate::host::Host, device: &ID3D12Device5) -> Option<ID3D12Resource> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs, no descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let structure = buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    )?;
    let scratch =
        buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let list = host.new_list().ok()?;
    let l4 = &list.list7();
    // SAFETY: an open list of ours and live buffers.
    unsafe {
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        l4.BuildRaytracingAccelerationStructure(&desc, None);
    }
    list.keep(&scratch);
    list.close();
    host.execute(&[&list]);
    Some(structure)
}

/// A device-local buffer that shaders may write, starting in `state`.
fn buffer(size: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = host()?;
    // A piece of a heap of ours (`crate::heaps`): a build writes its
    // structure and uses its scratch as it likes, and the decoded inputs and
    // instance arrays are written before the build reads them.
    if let Some(made) = crate::heaps::buffer(
        &host.device,
        crate::heaps::Kind::Card,
        size.max(256).next_multiple_of(256),
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        return Some(made);
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = crate::host::buffer_desc(size.max(256).next_multiple_of(256), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    let r = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    };
    match r {
        Ok(()) => made,
        Err(e) => {
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

/// A build call's buffer that only its list holds (the call's decoded inputs, its top levels'
/// instance arrays, its scratch), from [`TRANSIENT`]: held by the list ([`HostList::hold`]) until
/// its last submission finished, then back to the pool, or released when the pool is full or
/// the buffer too large for it. In steady play a call makes and releases no buffer.
struct Transient {
    resource: Option<ID3D12Resource>,
    /// Its bytes.
    len: u64,
    /// Whether it goes back to the pool.
    pooled: bool,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Transient {}

impl std::ops::Deref for Transient {
    type Target = ID3D12Resource;

    fn deref(&self) -> &ID3D12Resource {
        self.resource.as_ref().expect("a transient buffer is live until dropped")
    }
}

impl Drop for Transient {
    fn drop(&mut self) {
        let Some(resource) = self.resource.take() else { return };
        if !self.pooled {
            return;
        }
        let mut spares = TRANSIENT.lock().unwrap_or_else(|e| e.into_inner());
        if spares.0.len() < TRANSIENT_MOST && spares.1 + self.len <= TRANSIENT_BYTES {
            spares.1 += self.len;
            spares.0.push(Spare(resource, self.len));
            return;
        }
        drop(spares);
        drop(resource);
    }
}

/// Idle [`Transient`] buffers with their bytes, and their bytes together. Each starts its next
/// use in the common state, as a new one does (a buffer decays there after every execution,
/// and one placed in a heap of ours is made there).
static TRANSIENT: Mutex<(Vec<Spare>, u64)> = Mutex::new((Vec::new(), 0));
struct Spare(ID3D12Resource, u64);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Spare {}
const TRANSIENT_MOST: usize = 32;
const TRANSIENT_BYTES: u64 = 64 << 20;
/// The largest buffer the pool keeps (also the largest a heap of ours places).
const TRANSIENT_LARGEST: u64 = 32 << 20;

/// A [`Transient`] buffer of at least `size` bytes: the smallest idle one not over four times
/// that (and at least 256 KiB), or a new one of a power of two of bytes, at least 64 KiB, so
/// that near sizes share buffers.
fn transient(size: u64) -> Option<Transient> {
    let need = size.max(256).next_multiple_of(256);
    {
        let most = need.saturating_mul(4).max(256 << 10);
        let mut spares = TRANSIENT.lock().unwrap_or_else(|e| e.into_inner());
        let found =
            spares.0.iter().enumerate().filter(|(_, s)| (need..=most).contains(&s.1)).min_by_key(|(_, s)| s.1).map(|(i, _)| i);
        if let Some(i) = found {
            let Spare(resource, len) = spares.0.swap_remove(i);
            spares.1 -= len;
            return Some(Transient { resource: Some(resource), len, pooled: true });
        }
    }
    let cap = need.next_power_of_two().max(64 << 10);
    let (len, pooled) = if cap > TRANSIENT_LARGEST { (need, false) } else { (cap, true) };
    Some(Transient { resource: Some(buffer(len, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?), len, pooled })
}

// ---- the map ----

/// The layer's record of a host structure, by its name in [`MAP`].
struct Structure {
    /// The buffer it lies in: the [`Block`] of the title's structure memory its name lies in, or
    /// its [`Slab`]'s ([`lease`](Structure::lease)).
    resource: ID3D12Resource,
    /// Its card address: its name for one the title allocates, its range's for a prebuilt one.
    gpu: u64,
    /// The host's size of it.
    size: u64,
    /// Its range of a [`Slab`]: a prebuilt structure's (made by a rehydrate). `None`: one the
    /// title allocates.
    lease: Option<Arc<Lease>>,
    /// One the title allocates in a reserved [`Block`]: the span of its bytes ([`placed`]), held
    /// by the record, the top levels built over it ([`Holds`]) and every list and heap slot that
    /// names it. `None` in a slab or a block made whole.
    span: Option<Arc<Span>>,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// The title's build flags it was built with (`PERFORM_UPDATE` apart): its updates repeat
    /// them, as D3D12 requires of an update. A copy keeps its source's.
    flags: u32,
    /// A top level: the bottom levels alive when it was built (what its instances may name).
    holds: Option<Arc<Holds>>,
    /// A bottom level's copy of its positions, a top level's instance
    /// array (none for a bottom level whose copy was refused, or with no triangles).
    range: Option<Arc<Range>>,
    /// Built with `ALLOW_COMPACTION` (a clone keeps the flag; a compacted structure is not
    /// compacted again).
    compactable: bool,
    /// Where the card writes the compacted size of the full build it stands on (a [`PostBuild`]
    /// and its qword), kept through its updates: the size the title is given (only a full build
    /// asks) and sizes a compaction copy's destination from.
    compacted: Option<(Arc<PostBuild>, u32)>,
    /// An updated structure: where the card writes its newest update's compacted size.
    updated: Option<(Arc<PostBuild>, u32)>,
    /// A bottom level built with `ALLOW_UPDATE`: its packed index buffers as decoded for it,
    /// which its updates take ([`Kept`]). A copy keeps its source's.
    indices: Option<Arc<Kept>>,
    /// A rehydrate's kept for reuse ([`SHARED`]): its range of a slab and its copy may stand
    /// under other names too, so nothing is built or copied into them in place again.
    shared: bool,
}

/// A bottom level's packed index buffers, decoded once and kept for its updates: an update's
/// indices are its build's (D3D12 lets an update change positions and transforms only), so an
/// update reads these and decodes nothing. 6 bytes a triangle ([`decoded_indices`]), in the
/// buffer of the call that decoded them, alive while a structure of that call (or a copy of
/// one) is.
struct Kept {
    resource: ID3D12Resource,
    /// Each decoded geometry: (geometry, card address of its indices, triangles, corner swap).
    at: Vec<(usize, u64, u32, bool)>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Kept {}
// SAFETY: as above.
unsafe impl Sync for Kept {}

impl Kept {
    /// Whether these are the indices `decodes` would make: the same geometries, triangle
    /// counts and corner swaps (that the index values are the same is the title's promise for
    /// an update; the source's address may differ).
    fn takes(&self, decodes: &[(usize, (u64, u64), u32, bool)]) -> bool {
        self.at.len() == decodes.len() && self.at.iter().zip(decodes).all(|(k, d)| k.0 == d.0 && k.2 == d.2 && k.3 == d.3)
    }
}

impl Structure {
    /// The qword of `slot` as the card wrote it; 0 until then (volatile: written behind the
    /// CPU's back).
    fn qword(slot: &(Arc<PostBuild>, u32)) -> u64 {
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is;
        // the card writes it whole.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// The size a compaction copy recorded now compacts it to, if the card has written it: not
    /// 0 and no more than the structure. The copy reads the structure as its newest update left
    /// it: that update's compacted size once the card has run the update, else its full
    /// build's. The title compacts two fills after the build and updates the structure every
    /// fill in between, so the copy is recorded before the card has run the last update; the
    /// build's size is written whenever the title has read it (its readback is that qword, put
    /// into title memory after the list that wrote it has run, [`size_copied`]). D3D12 keeps an
    /// update's bytes ("the memory requirement for the output acceleration structure is the
    /// same as in the input") and does not say an update keeps the compacted size; the title
    /// takes it to, sizing the copy's destination from the build's. An update's size, written,
    /// that is larger than that range refuses the copy ([`placed`]); one the card
    /// writes after the copy's recording is not seen here, and the card's copy takes that size.
    fn compacted_size(&self) -> Option<u64> {
        let n = [&self.updated, &self.compacted].into_iter().flatten().map(Self::qword).find(|&n| n != 0)?;
        (n <= self.size).then_some(n)
    }
}

/// A layer buffer the host builds of one call write their compacted sizes into
/// (D3D12 post-build information), a qword a structure built with `ALLOW_COMPACTION`: mapped,
/// zero until the card has written it. Held by the structures whose sizes it has (read at a
/// compaction copy) and by the list that writes it.
struct PostBuild {
    resource: ID3D12Resource,
    data: *mut u8,
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping only read.
unsafe impl Send for PostBuild {}
// SAFETY: as above.
unsafe impl Sync for PostBuild {}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Structure {}

/// The host structures by name, in address order: a card address in a [`Block`] for one the
/// title allocates, a title address of streamed memory for a prebuilt one (the two never meet:
/// [`structure_buffer`]). A range of streamed memory taken back finds the prebuilt structures
/// named in it ([`released`]); a block released, the structures in it ([`freed`]).
static MAP: std::sync::RwLock<Option<BTreeMap<u64, Structure>>> = std::sync::RwLock::new(None);

/// The last answer of each post-build slot of the title's staging buffer (its
/// address): the layer buffer holding the compacted size and where in its mapping. The title
/// numbers the slots from 0 in every build call, so at most its per-call limit of them exist.
static SLOTS: Mutex<BTreeMap<u64, (Arc<PostBuild>, usize)>> = Mutex::new(BTreeMap::new());

/// The title copies `len` bytes from `from` to `to` on `l` (its `CopyBufferRegion`). True if
/// `from` is a post-build slot the host answered ([`give_sizes`]): the title's copy of a
/// compacted size into the entry's readback buffer, which its CPU reads through `Map`
/// (`tex_readback_first_qword_q`). The host's size is stored at `to` when this list has run, in
/// place of the copy (the slot's bytes in title memory are not the answer when the copy is
/// recorded).
pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64) -> bool {
    if len != 8 {
        return false;
    }
    let Some((post, at)) = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).get(&(from as u64)).cloned() else {
        return false;
    };
    l.defer_write(to as *mut u8, crate::queue::Written::Mapped(at), 8);
    l.hold(Box::new(post));
    true
}

/// Changes of [`MAP`]: bumped under its write lock by every taker ([`map`]), so what a reader
/// saw under the read lock with the count read beside it stands while the count is unchanged
/// ([`heap_structures`]' memo).
static MAP_EPOCH: AtomicU64 = AtomicU64::new(0);

fn map() -> std::sync::RwLockWriteGuard<'static, Option<BTreeMap<u64, Structure>>> {
    let guard = MAP.write().unwrap_or_else(|e| e.into_inner());
    MAP_EPOCH.fetch_add(1, Ordering::Release);
    guard
}

#[inline]
fn map_read() -> std::sync::RwLockReadGuard<'static, Option<BTreeMap<u64, Structure>>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

/// Changes of what a top level's instance pass reads of the bottom levels in [`MAP`] (their
/// name, card address, size, buffer, copy and lease), counted under the map's lock: [`live`] makes its
/// table again only after one.
static BOTTOMS: AtomicU64 = AtomicU64::new(1);

/// What the instance pass reads of a bottom level, with the chunks of its span (what a top
/// level built over it holds of its memory); `None` for a top level.
#[allow(clippy::type_complexity)]
fn bottom(s: &Structure) -> Option<(u64, u64, usize, usize, usize, Option<(u64, u32, u32)>)> {
    (!s.top).then(|| {
        (
            s.gpu,
            s.size,
            s.resource.as_raw() as usize,
            s.range.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize),
            s.lease.as_ref().map_or(0, |l| Arc::as_ptr(l) as usize),
            s.span.as_ref().map(|p| p.chunks()),
        )
    })
}

/// Maps `s` at `at`; the structure it replaces.
fn put(m: &mut BTreeMap<u64, Structure>, at: u64, s: Structure) -> Option<Structure> {
    let (new, read) = (bottom(&s), part_read(&s));
    let old = m.insert(at, s);
    if read != old.as_ref().and_then(part_read) {
        live_changed(at);
    }
    if new != old.as_ref().and_then(bottom) {
        BOTTOMS.fetch_add(1, Ordering::Relaxed);
    }
    old
}

/// What [`LivePart::read`] reads of a bottom level (its card address, size, buffer, and its
/// copy, lease and span, each by its address); `None` for a top level.
#[allow(clippy::type_complexity)]
fn part_read(s: &Structure) -> Option<(u64, u64, usize, usize, usize, usize)> {
    let at = |a: Option<usize>| a.unwrap_or(0);
    (!s.top).then(|| {
        (
            s.gpu,
            s.size,
            s.resource.as_raw() as usize,
            at(s.range.as_ref().map(|r| Arc::as_ptr(r) as usize)),
            at(s.lease.as_ref().map(|l| Arc::as_ptr(l) as usize)),
            at(s.span.as_ref().map(|p| Arc::as_ptr(p) as usize)),
        )
    })
}

/// Takes the structure mapped at `at` out.
fn gone(m: &mut BTreeMap<u64, Structure>, at: u64) -> Option<Structure> {
    let old = m.remove(&at);
    if old.as_ref().is_some_and(|s| !s.top) {
        live_changed(at);
        BOTTOMS.fetch_add(1, Ordering::Relaxed);
    }
    old
}

/// [`gone`] for a build or copy that is refused.
fn refused(m: &mut BTreeMap<u64, Structure>, at: u64) -> Option<Structure> {
    gone(m, at)
}

/// [`refused`] with the map taken here.
fn refused_at(at: u64) -> Option<Structure> {
    map().as_mut().and_then(|m| gone(m, at))
}

/// [`put`] of a structure whose build or copy is recorded on `l`: what a top level it takes
/// the place of held (its bottom levels, their copies, its bytes' span) is kept until `l` has
/// run ([`keep_until_run`]).
fn put_on(l: &HostList, m: &mut BTreeMap<u64, Structure>, at: u64, s: Structure) -> Option<Structure> {
    if s.top
        && let Some(old) = m.get(&at).filter(|old| old.top)
    {
        let kept = (unless_same(&old.holds, &s.holds), unless_same(&old.span, &s.span));
        if kept.0.is_some() || kept.1.is_some() {
            keep_until_run(l, kept);
        }
    }
    put(m, at, s)
}

/// `old`, unless it is `new` itself.
fn unless_same<T>(old: &Option<Arc<T>>, new: &Option<Arc<T>>) -> Option<Arc<T>> {
    old.clone().filter(|o| !new.as_ref().is_some_and(|n| Arc::ptr_eq(o, n)))
}

/// Keeps `kept`, what a top level held before a build or copy over it recorded on `l`, until
/// `l`'s submission and every submission before it have finished. A list that names the top
/// level after the new record is in place keeps what the new one holds ([`structure`],
/// [`heap_structures`]); run before `l`, it still traces the bytes of before, whose instances
/// name the bottom levels of before. Let go at the record, those could lose their memory under
/// that list (their slab ranges another structure's, their chunks unmapped): a page fault on
/// the card, and the device removed.
fn keep_until_run<T: Clone + Send + 'static>(l: &HostList, kept: T) {
    l.defer_host(move || crate::host::retire(kept.clone()));
}

/// Names of bottom levels in one [`LivePart`]: 4 MiB of them.
const LIVE_SHIFT: u32 = 22;

/// The bottom levels of one stretch of names ([`LIVE_SHIFT`]) as [`Live`] reads them: their
/// (name, card address) entries and copies' offsets in the order of the names, and what a top
/// level built over them holds of them ([`Holds`]).
struct LivePart {
    table: Vec<u64>,
    offsets: Vec<u32>,
    /// The buffers they lie in, each once (the arena's [`Block`], the [`Slab`]s), the prebuilt
    /// ones' ranges ([`Lease`]), the spans of the others' bytes in a reserved block ([`Span`])
    /// and their positions' copies ([`Range`]).
    #[allow(dead_code)]
    buffers: Vec<ID3D12Resource>,
    #[allow(dead_code)]
    leases: Vec<Arc<Lease>>,
    #[allow(dead_code)]
    spans: Vec<Arc<Span>>,
    #[allow(dead_code)]
    ranges: Vec<Arc<Range>>,
    /// Their bytes and their copies' in the pool, as card address ranges, in order and joined.
    under: Vec<(usize, usize)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for LivePart {}
// SAFETY: as above.
unsafe impl Sync for LivePart {}

impl LivePart {
    /// The part of the map's `entries` (one stretch of names, in order), with the pool's card
    /// address `pool`.
    fn read<'a>(entries: impl Iterator<Item = (&'a u64, &'a Structure)>, pool: u64) -> LivePart {
        let mut part = LivePart {
            table: Vec::new(),
            offsets: Vec::new(),
            buffers: Vec::new(),
            leases: Vec::new(),
            spans: Vec::new(),
            ranges: Vec::new(),
            under: Vec::new(),
        };
        // (the last buffer first: neighbours in the names' order mostly share a slab)
        let mut seen = crate::host::FastSet::default();
        let mut last = None;
        for (&address, s) in entries.filter(|(_, s)| !s.top) {
            part.table.extend_from_slice(&[address, s.gpu]);
            part.offsets.push(s.range.as_ref().map_or(NONE, |r| r.at as u32));
            let key = s.resource.as_raw() as usize;
            if last != Some(key) && seen.insert(key) {
                part.buffers.push(s.resource.clone());
            }
            last = Some(key);
            part.leases.extend(s.lease.clone());
            part.spans.extend(s.span.clone());
            part.ranges.extend(s.range.clone());
            for (at, len) in [Some((s.gpu, s.size)), s.range.as_ref().map(|r| (pool + r.at, r.len))].into_iter().flatten() {
                if len > 0 {
                    part.under.push((at as usize, at.saturating_add(len) as usize));
                }
            }
        }
        part.under = crate::shadow::joined(std::mem::take(&mut part.under));
        part
    }
}

/// The bottom levels alive, as a top level's instance pass reads them: the table of (name,
/// card address) in the order of the names (the two equal for a structure the title
/// allocates; the pass puts a prebuilt one's card address in place of its title address),
/// beside each entry the pool offset of its copy, and what a top level built from the table
/// holds ([`Holds`]).
struct Live {
    entries: u32,
    holds: Arc<Holds>,
    upload: OnceLock<Option<LiveUpload>>,
}

/// A mapped buffer, written only while it belongs to no snapshot.
struct LiveBuffer {
    _resource: ID3D12Resource,
    gpu: u64,
    data: *mut u8,
    capacity: u64,
}

// SAFETY: D3D12 resources are free-threaded. Only the unique owner writes.
unsafe impl Send for LiveBuffer {}

static LIVE_SPARES: Mutex<Vec<LiveBuffer>> = Mutex::new(Vec::new());

/// One immutable table for all lists using this snapshot. Only the last
/// reference (including the lists' until reset) returns the buffer.
struct LiveUpload {
    buffer: Option<LiveBuffer>,
    table: u64,
    offsets: u64,
}

// SAFETY: the shared upload publishes only the addresses, never mutable bytes.
unsafe impl Sync for LiveUpload {}

impl Drop for LiveUpload {
    fn drop(&mut self) {
        let mut spares = LIVE_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        if spares.len() < 8 {
            spares.push(self.buffer.take().unwrap());
        }
    }
}

impl Live {
    // Outside both the map and snapshot locks. Write the two streams
    // directly in name order, without flattening either on the CPU.
    fn upload(&self) -> Option<LiveUpload> {
        let entries = u64::from(self.entries);
        let at = (entries * 16).max(16);
        let need = at + (entries * 4).max(16);
        let spare = {
            let mut spares = LIVE_SPARES.lock().unwrap_or_else(|e| e.into_inner());
            let found = spares.iter().enumerate().filter(|(_, s)| s.capacity >= need)
                .min_by_key(|(_, s)| s.capacity).map(|(i, _)| i);
            found.map(|i| spares.swap_remove(i))
        };
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let capacity = need.next_power_of_two().max(64 << 10);
                let (resource, data) = host()?.card_mapped_buffer(capacity)?;
                // SAFETY: a live buffer.
                let gpu = unsafe { resource.GetGPUVirtualAddress() };
                LiveBuffer { _resource: resource, gpu, data, capacity }
            }
        };
        // SAFETY: each entry contributes one pair and one offset. The
        // mapped allocation covers both regions and is exclusively ours.
        // With zero entries the shader reads neither region.
        unsafe {
            let mut table = buffer.data.cast::<u64>();
            for part in &self.holds.parts {
                table.copy_from_nonoverlapping(part.table.as_ptr(), part.table.len());
                table = table.add(part.table.len());
            }
            let mut offsets = buffer.data.add(at as usize).cast::<u32>();
            for part in &self.holds.parts {
                offsets.copy_from_nonoverlapping(part.offsets.as_ptr(), part.offsets.len());
                offsets = offsets.add(part.offsets.len());
            }
        }
        Some(LiveUpload { table: buffer.gpu, offsets: buffer.gpu + at, buffer: Some(buffer) })
    }
}

/// The last [`Live`] made, with the count of [`BOTTOMS`] it was made at, and the parts it was
/// made of.
struct LiveMade {
    last: Option<(u64, Arc<Live>)>,
    /// The parts by stretch of names ([`LIVE_SHIFT`]): the map as it was when `last` was made,
    /// but in the stretches marked since ([`LIVE_CHANGED`]).
    parts: BTreeMap<u64, Arc<LivePart>>,
    /// The pool's card address the parts were read with.
    pool: u64,
}

static LIVE: Mutex<LiveMade> = Mutex::new(LiveMade { last: None, parts: BTreeMap::new(), pool: 0 });

/// The stretches of names where a bottom level was mapped, replaced or taken out since their
/// part was read: marked under [`MAP`]'s write lock ([`put`], [`gone`]), taken under its read
/// lock ([`live`]).
static LIVE_CHANGED: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

fn live_changed(at: u64) {
    LIVE_CHANGED.lock().unwrap_or_else(|e| e.into_inner()).insert(at >> LIVE_SHIFT);
}

/// The bottom levels alive now ([`Live`]): the one made last while no bottom level changed
/// since, else made here from the kept parts, with only the stretches of names that changed
/// read again from the map (locked for that reading only). Parts and tables replaced are
/// dropped with no lock held: they may hold the last references to leases, spans and ranges.
fn live() -> Arc<Live> {
    let mut state = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    // (a change is counted inside the map's write lock: a count equal to the kept one means
    // none was made since that table)
    if let Some((made_at, live)) = state.last.as_ref()
        && *made_at == BOTTOMS.load(Ordering::Relaxed)
    {
        return live.clone();
    }
    let pool = made().map_or(0, |r| r.copies.gpu);
    let mut let_go: Vec<Arc<LivePart>> = Vec::new();
    let at = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Relaxed);
        let changed = std::mem::take(&mut *LIVE_CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
        let empty = BTreeMap::new();
        let m = m.as_ref().unwrap_or(&empty);
        // Every stretch the first time, and when the pool's address is not the one the parts
        // were read with.
        let due: Vec<u64> = if state.last.is_none() || state.pool != pool {
            state.pool = pool;
            let_go.extend(std::mem::take(&mut state.parts).into_values());
            let mut all: Vec<u64> = m.keys().map(|&a| a >> LIVE_SHIFT).collect();
            all.dedup();
            all
        } else {
            changed.into_iter().collect()
        };
        for stretch in due {
            let from = stretch << LIVE_SHIFT;
            let part = match (stretch + 1).checked_mul(1 << LIVE_SHIFT) {
                Some(to) => LivePart::read(m.range(from..to), pool),
                None => LivePart::read(m.range(from..), pool),
            };
            let old = if part.offsets.is_empty() {
                state.parts.remove(&stretch)
            } else {
                state.parts.insert(stretch, Arc::new(part))
            };
            let_go.extend(old);
        }
        at
    };
    let entries: usize = state.parts.values().map(|p| p.offsets.len()).sum();
    let mut under = Vec::new();
    for part in state.parts.values() {
        under.extend_from_slice(&part.under);
    }
    let holds = Holds { parts: state.parts.values().cloned().collect(), under: crate::shadow::joined(under).into() };
    let live = Arc::new(Live { entries: entries as u32, holds: Arc::new(holds), upload: OnceLock::new() });
    let old = state.last.replace((at, live.clone()));
    drop(state);
    drop(old);
    drop(let_go);
    live
}

/// What a top level holds of the bottom levels alive when it was built ([`Live`]): their
/// parts ([`LivePart`]), so that no buffer a top level's instances may name is released, no
/// slab range is another structure's, no chunk of a bottom level's memory is unmapped and no
/// copy of positions is another's, while the top level stands or a list that built or used it
/// is not reset (a top-level build may read its bottom levels). (A range of the arena is the
/// title's to hand out again, by its own order.)
struct Holds {
    parts: Vec<Arc<LivePart>>,
    /// Their bytes and their positions' copies' in the pool, as card address ranges: what a
    /// trace or a build of the top level may read, for the order between the host queues
    /// (`crate::host::HostList::structure_reach`).
    under: crate::host::Under,
}

/// `list` keeps what a top level holds until it is reset: the set once, whatever its
/// length.
fn keep_holds(list: &HostList, holds: &Arc<Holds>) {
    if list.first(Arc::as_ptr(holds) as usize) {
        list.hold(Box::new(holds.clone()));
    }
}

/// `list` keeps the span of a structure's bytes (if it has one) until it is reset: once.
fn keep_span(list: &HostList, span: &Option<Arc<Span>>) {
    if let Some(span) = span
        && list.first(Arc::as_ptr(span) as usize)
    {
        list.hold(Box::new(span.clone()));
    }
}

/// The record at `at` ends, as the title gives the memory there back.
fn end_at(at: u64) {
    let gone = map().as_mut().and_then(|m| gone(m, at));
    ended(at, gone);
}

/// The structure at `at`, taken out of the map, ends: the heap slots that show it stop. Dropped here, with no lock of this module held: its buffer, and
/// its range of a [`Slab`], live on while a top level or a list holds them.
fn ended(at: u64, gone: Option<Structure>) {
    // The heap slots that show it keep it until the title writes them again.
    if let Some(old) = heap_slots_mut().as_mut().and_then(|s| s.built.remove(&at)) {
        crate::host::retire(old);
    }
    drop(gone);
}

/// The streaming allocator takes back `[at, at + len)` of its arena (`crate::pager`, a block or
/// a small page's slots, beside `crate::pieces::released`): the structures named in it end, as
/// [`freed`] ends one. On the console a prebuilt structure is bytes of its resource's memory
/// and goes with it; the title frees none. A structure the title
/// allocates is named by a card address, which never lies in streamed memory's range
/// ([`structure_buffer`]), so only prebuilt ones are found here.
///
/// Called under the title's pager lock and the allocator's, from a title thread: this module's
/// locks are taken one at a time here ([`MAP`], then [`HEAP_SLOTS`], and
/// [`SLABS`] and the positions' pool as the structures drop), and no lock of this module is held
/// where the pager's are taken.
pub(crate) fn released(at: usize, len: usize) {
    if made().is_none() || len == 0 {
        return;
    }
    let (from, to) = (at as u64, at as u64 + len as u64);
    let ended_here: Vec<(u64, Structure)> = {
        let mut m = map();
        let Some(m) = m.as_mut() else { return };
        let names: Vec<u64> = m.range(from..to).map(|(&a, _)| a).collect();
        names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
    };
    for (name, s) in ended_here {
        ended(name, Some(s));
    }
}

/// The host GPU address of the top level a structure view names, for a translated query
/// (`draw.rs`): the host structure mapped at `title`, else our empty one; kept alive with
/// what it holds until `list` is reset. `None` before [`Ready`] is made: the dispatch is
/// dropped.
///
/// Beside it, from the same look-up, the address of that top level's instance array
/// ([`SLOT_INSTANCES`]): for the empty top level, or one with no instances, the pool's start
/// (a top level with no instances has no hit, so it is not read).
pub(crate) fn structure(list: &HostList, title: Option<u64>) -> Option<(u64, u64)> {
    let ready = made();
    let Some(ready) = ready else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries is dispatched before the host side is ready \
                 (no builder call yet, or the builder not hooked): its dispatches are dropped until it is"
            );
        });
        return None;
    };
    let pool = ready.copies.gpu;
    if let Some(title) = title
        && let Some(s) = map_read().as_ref().and_then(|m| m.get(&title)).filter(|s| s.top)
    {
        list.keep(&s.resource);
        keep_span(list, &s.span);
        if let Some(holds) = &s.holds {
            keep_holds(list, holds);
        }
        let array = match &s.range {
            Some(r) => {
                if list.first(Arc::as_ptr(r) as usize) {
                    list.hold(Box::new(r.clone()));
                }
                pool + r.at
            }
            None => pool,
        };
        list.structure_traced(s.gpu, s.size, s.range.as_ref().map(|r| (pool + r.at, r.len)), s.holds.as_ref().map(|h| &h.under));
        return Some((s.gpu, array));
    }
    // No host top level stands at the view's address (the title built none there, or its
    // build was refused): the rays find nothing.
    list.keep(&ready.empty);
    Some((ready.empty_gpu, pool))
}

// ---- the prebuilt structures' buffers ----

/// The size of a [`Slab`]. Structures are ranges of it on 256 bytes, so a structure costs its
/// own bytes and not the 64 KiB a buffer of its own is placed on; one slab is one piece of a heap of
/// `crate::heaps` (made and released without the kernel's allocation). Not measured: the sizes
/// of the prebuilt structures alive.
const SLAB: u64 = 4 << 20;

/// A structure over this many bytes has a slab of its own, of its size: one over half a slab
/// would leave the rest of it to smaller ones only (as `crate::pieces` gives a piece over half
/// a large buffer a buffer of its own).
const SLAB_OWN: u64 = SLAB / 2;

/// A buffer of the layer's in the structures' state that prebuilt structures lie in, several to
/// it, each in a range on 256 bytes (D3D12's alignment of a structure's address) ([`Lease`]).
struct Slab {
    resource: ID3D12Resource,
    gpu: u64,
    free: Runs,
    /// Bytes leased.
    used: u64,
}

/// The slabs by the order they were made in, which is the order a range is looked for in: the
/// oldest fill first, and the newest are the first to empty and go.
struct Slabs {
    by_id: BTreeMap<u64, Slab>,
    next: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slabs {}

static SLABS: Mutex<Slabs> = Mutex::new(Slabs { by_id: BTreeMap::new(), next: 0 });

fn slabs() -> std::sync::MutexGuard<'static, Slabs> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A structure's range of a [`Slab`]: its bytes are free again when its last holder drops it.
/// The holders are the structure and every top level built while the structure was alive
/// ([`Holds`]), with the lists that built or bound such a top level until their reset. So a
/// range is another structure's only once no top level that could name the first stands or is
/// in a list not yet run: when the title takes a resource's memory back relative to the last
/// top level that named its structure was not read in the title, so the layer does not rest on
/// it (the positions' copies are held the same way, [`Range`]).
///
/// A slab whose last range is given back leaves [`SLABS`] and its buffer is let go once the
/// submissions in flight have run (`crate::host::retire`).
struct Lease {
    slab: u64,
    at: u64,
    len: u64,
    resource: ID3D12Resource,
    /// The range's card address.
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Lease {}

impl Lease {
    /// A range for a structure of `size` bytes: in the first slab with room, else in a new one;
    /// over [`SLAB_OWN`] bytes, a slab of its own. `None` when no buffer could be made.
    ///
    /// A new slab's buffer is made with [`SLABS`] let go; where a slab has room by then (another
    /// thread's new one, or a range given back), the range is taken there and the buffer let go.
    fn take(size: u64) -> Option<Lease> {
        let len = size.max(1).next_multiple_of(256);
        let first_fit = |s: &mut Slabs| {
            if len > SLAB_OWN {
                None
            } else {
                s.by_id.iter_mut().find_map(|(&id, b)| b.free.take(len).map(|at| (id, at)))
            }
        };
        let mut s = slabs();
        let mut unused = None;
        let (id, at) = match first_fit(&mut s) {
            Some(f) => f,
            None => {
                drop(s);
                let whole = if len > SLAB_OWN { len } else { SLAB };
                let (resource, _) = structure_buffer(whole, false)?;
                s = slabs();
                match first_fit(&mut s) {
                    Some(f) => {
                        unused = Some(resource);
                        f
                    }
                    None => {
                        // SAFETY: a live buffer.
                        let gpu = unsafe { resource.GetGPUVirtualAddress() };
                        let mut free = Runs::new(whole);
                        let at = free.take(len)?;
                        let id = s.next;
                        s.next += 1;
                        s.by_id.insert(id, Slab { resource, gpu, free, used: 0 });
                        (id, at)
                    }
                }
            }
        };
        let b = s.by_id.get_mut(&id)?;
        b.used += len;
        let (resource, gpu) = (b.resource.clone(), b.gpu + at);
        drop(s);
        if let Some(r) = unused {
            crate::host::retire(r);
        }
        Some(Lease { slab: id, at, len, resource, gpu })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let emptied = {
            let mut s = slabs();
            match s.by_id.get_mut(&self.slab) {
                Some(b) => {
                    b.free.give(self.at, self.len);
                    b.used -= self.len;
                    if b.used == 0 { s.by_id.remove(&self.slab) } else { None }
                }
                None => None,
            }
        };
        if let Some(b) = emptied {
            crate::host::retire(b.resource);
        }
    }
}

// ---- the title's structure memory ----
//
// Lock order: the title's arena lock (taken inside its size and owns entries, `crate::bvh`)
// is never taken while a lock of this module is held; [`BLOCKS`] is taken alone, or before
// [`MAP`]'s ([`range_at`] lets it go first; [`freed`] takes them one after the other); the
// slabs' lock ([`SLABS`]) is let go while a structure buffer is made ([`Lease::take`]). A
// structure dropped under [`MAP`]'s lock gives its range back ([`SLABS`], the
// positions' pool): those are taken after [`MAP`]'s there and never before it. The reserved
// buffers' lock (`crate::sparse`) comes after every lock of this module: a span is taken or
// dropped under any of them or none (a record, a range, what a top level holds or a heap slot
// shows dropped under its lock; [`placed`] takes one with [`BLOCKS`] let go), and that module
// takes none of this one's.

/// A block of structure memory the title asked for (`xmem_alloc_wc_256_or_break`): a host
/// buffer in the structures' state, named by its card address ([`BLOCKS`]). It is a reserved
/// buffer ([`Sparse`], chunks of [`BLOCK_CHUNK`]) mapped where structures lie ([`placed`]):
/// the title sizes the arena's block for all it may hold and a top level's for its capacity,
/// not its instance count, and a structure in it is named by its address there. Where a
/// reserved buffer cannot be made the block is made whole.
struct Block {
    resource: ID3D12Resource,
    /// The reserved buffer it is; `None` for a block made whole.
    sparse: Option<Arc<Sparse>>,
    /// The size the title asked for.
    len: u64,
}

/// The blocks alive by card address, and the addresses of blocks the title's own function made
/// where no buffer could be made (title memory: no structure is built there, and their free is
/// the title's).
struct Blocks {
    by_gpu: BTreeMap<u64, Block>,
    title: BTreeSet<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Blocks {}

static BLOCKS: Mutex<Blocks> = Mutex::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeSet::new() });

fn blocks() -> std::sync::MutexGuard<'static, Blocks> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Buffers made one after another that met streamed memory's range, at most, before the
/// making is given up (a block or slab then has no buffer).
const ASIDE_MOST: usize = 16;

/// A device-local buffer of `size` bytes in the structures' state whose card range does not meet the address range of streamed memory
/// (`crate::pager::meets_window`): one that does is kept aside until another is made, then
/// released (never named by anything, it goes at once), so that the next is not the same
/// range again. A structure in such a buffer is named by its card address, a prebuilt one by
/// its address in streamed memory: so no name is both, and the title's window test on a top
/// level's view address (`xmem_bvh_tlas_srv_init_q`, which rebases an address inside window
/// A) is never true. With `reserved`, a reserved buffer ([`Sparse`], chunks of
/// [`BLOCK_CHUNK`]; its card range is its whole size, and one set aside costs no memory) where
/// one can be made, else a whole one. `None` when no buffer could be made, or every one tried
/// met the range.
fn structure_buffer(size: u64, reserved: bool) -> Option<(ID3D12Resource, Option<Arc<Sparse>>)> {
    const STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    let mut aside = Vec::new();
    loop {
        let sparse = if reserved { Sparse::new(size, BLOCK_CHUNK, BLOCK_IDLE_US, STATE, false) } else { None };
        let made = match sparse {
            Some(s) => (s.resource().clone(), Some(s)),
            None => (buffer(size, STATE)?, None),
        };
        // SAFETY: a live buffer.
        let (gpu, width) = unsafe { (made.0.GetGPUVirtualAddress(), made.0.GetDesc().Width) };
        if !crate::pager::meets_window(gpu, width) {
            return Some(made);
        }
        if aside.len() >= ASIDE_MOST {
            tracing::warn!(
                tries = ASIDE_MOST + 1,
                size,
                "host ray tracing: every structure buffer made met streamed memory's address range; none is made"
            );
            return None;
        }
        aside.push(made);
    }
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer of `size` bytes in the
/// structures' state ([`structure_buffer`]), and its card address, the name the title uses for
/// the block from now on. The title's own function (`title`) makes it without host ray tracing
/// ([`ready`]), and where no buffer could be made: rather than a null the title breaks on,
/// title memory, in which every build is then refused as in no block of ours, and whose free
/// is the title's.
pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    if ready().is_none() {
        return title(size);
    }
    let Some((resource, sparse)) = structure_buffer(size, true) else {
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at);
        }
        return at;
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { resource.GetGPUVirtualAddress() };
    blocks().by_gpu.insert(gpu, Block { resource, sparse, len: size });
    gpu
}

/// In place of `xmem_free_bvh(at)`: what the title gives back. True: the title's own function
/// runs after (it gives the address to the arena or the write-combined heap).
///
/// - A range the title's arena handed out (its owns entry, then its size entry not 0): the
///   record there ends, and the arena has the range back by the title's own free.
/// - A block of ours: the records in it end and its buffer is released once the submissions in
///   flight have run (`crate::host::retire`; a list or top level holding it keeps it until
///   then). The arena's block has the address of the first range the arena can hand out: the
///   arena's size entry tells them apart, 0 for its base when nothing is handed out there,
///   which is so whenever the title frees the block (at a re-creation after everything was
///   evicted, while the old arena is current; at the device's end, with the arena gone).
/// - A block the title's function made (no buffer): the title's.
/// - Anything else (no caller was found to pass one: a prebuilt entry's +0x20 is freed only
///   when the write-combined heap owns it, `xmem_bvh_deferred_free_list_flush_q`):
///   its record (if any) ends, and the title's function does what it does with it.
///
/// Without host ray tracing nothing here was made, and the title's function runs.
pub(crate) fn freed(at: u64) -> bool {
    if at == 0 || made().is_none() {
        return true;
    }
    // The title's arena first: its entries take a lock of the title's.
    let (own, size) = crate::bvh::arena_range(at);
    if own && size != 0 {
        end_at(at);
        arrays_end(at, 1);
        return true;
    }
    let (block, title) = {
        let mut b = blocks();
        match b.by_gpu.remove(&at) {
            Some(block) => (Some(block), false),
            None => (None, b.title.remove(&at)),
        }
    };
    if let Some(block) = block {
        let ended_here: Vec<(u64, Structure)> = {
            let mut m = map();
            m.as_mut().map_or_else(Vec::new, |m| {
                let names: Vec<u64> = m.range(at..at + block.len).map(|(&a, _)| a).collect();
                names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
            })
        };
        for (name, s) in ended_here {
            ended(name, Some(s));
        }
        arrays_end(at, block.len);
        // (a reserved block's memory goes once no span of it is left either)
        crate::host::retire((block.resource, block.sparse));
        return false;
    }
    if !title {
        end_at(at);
        arrays_end(at, 1);
    }
    true
}

/// The block a structure the title allocated at `dest` lies in, and the size of the range the
/// title gave it: the arena's size entry for an address in the arena's block (0 for one it did
/// not hand out), the block's size for a block's own address, else 0; with the block's
/// reserved buffer and `dest`'s offset in it. `None`: in no block of ours. Calls the arena's
/// entries, which take a lock of the title's: with no lock of the layer held.
#[allow(clippy::type_complexity)]
fn range_at(dest: u64) -> Option<(ID3D12Resource, u64, Option<(Arc<Sparse>, u64)>)> {
    let (in_arena, handed) = crate::bvh::arena_range(dest);
    let b = blocks();
    let (&base, block) = b.by_gpu.range(..=dest).next_back()?;
    if dest >= base + block.len {
        return None;
    }
    let range = if in_arena {
        handed
    } else if dest == base {
        block.len
    } else {
        0
    };
    Some((block.resource.clone(), range, block.sparse.clone().map(|s| (s, dest - base))))
}

/// Where a build or copy of the title's at `dest` goes: its block's buffer, when the host's
/// size `need` fits the range the title gave it ([`range_at`]), with the span of its `need`
/// bytes in a reserved block: taken here, so that they are mapped before the list that writes
/// them runs (a chunk is mapped before the first build into it: mapping a tile into an
/// acceleration structure invalidates its contents). Else refused, and the record at
/// `dest` ends (the title's structure there is not built); refused too where no heap memory can
/// be had for the span (said by `crate::sparse`). `what`: the kind of call, for the line.
/// With the block and the span, the range itself: a build is held to it again where it is
/// recorded ([`record_jobs`]), where no lock of the title's may be taken.
///
/// `bottom`: a bottom level's build. One larger on the host than its range is not refused: it
/// is built in a range of a slab under its name ([`Placed::Slab`], [`Lease`]), as a prebuilt
/// structure is. The instance pass names every bottom level by its card address ([`Live`]), so
/// where it lies is the layer's to choose; a top level's address is its name (the heap slots
/// and the title's views show it), so a top level too large is still refused.
fn placed(dest: u64, need: u64, what: &'static str, bottom: bool) -> Option<Placed> {
    let refuse = || {
        let old = refused_at(dest);
        drop(old);
        None
    };
    match range_at(dest) {
        None | Some((_, 0, _)) => refuse(),
        Some((_, range, _)) if need > range && bottom => Some(Placed::Slab),
        Some((_, range, _)) if need > range => {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{dest:#x}"),
                    host = need,
                    range,
                    what,
                    "host ray tracing: a structure's host size is larger than the range the title gave it; refused \
                     (the first 8 are said)"
                );
            }
            refuse()
        }
        Some((block, range, None)) => Some(Placed::Block(block, None, range)),
        Some((block, range, Some((sparse, at)))) => match sparse.span(at, need) {
            Some(span) => Some(Placed::Block(block, Some(Arc::new(span)), range)),
            None => refuse(),
        },
    }
}

/// Where [`placed`] puts a build or copy of the title's.
enum Placed {
    /// At its destination: the block's buffer, the span of its bytes in a reserved block, the
    /// range the title gave it.
    Block(ID3D12Resource, Option<Arc<Span>>, u64),
    /// A bottom level larger than its range: in a range of a slab, taken where it is recorded.
    Slab,
}

// ---- heap slots ----
//
// Title view-heap slots that hold a structure view show, at the same host index, the host top
// level at that view's address: for programs that pick their structure from the heap by an
// index they read from memory. A top level's name is its card address and never changes, so
// a slot shows our empty top level until the first build there has run ([`Remake`], once per
// top level), and that address from then on; a build afterwards is in place and changes only
// what the slot keeps ([`shown_built`]). (Before the first build the address holds no
// structure D3D12 may trace; the title's window test leaves the view's address as it is.)

/// A top level, as a heap slot shows it and keeps it: its buffer, the span of its bytes in a
/// reserved block, and the bottom levels it holds.
#[derive(Clone)]
struct Shown {
    resource: ID3D12Resource,
    gpu: u64,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
}

/// The slots, by the title slot's handle: the title address of the top level its view names,
/// and what it shows (`None`: a null view, made before [`Ready`]).
#[derive(Default)]
struct Slots {
    by_handle: crate::host::FastMap<u64, (u64, Option<Shown>)>,
    /// The handles of [`by_handle`](Slots::by_handle) by the title address their view names.
    by_title: crate::host::FastMap<u64, Vec<u64>>,
    /// By title address, the newest top level whose build has finished: what a slot shows.
    built: crate::host::FastMap<u64, Shown>,
}

impl Slots {
    /// Puts the slot `handle` in [`by_handle`](Slots::by_handle); what it had there.
    fn insert(&mut self, handle: u64, slot: (u64, Option<Shown>)) -> Option<(u64, Option<Shown>)> {
        let title = slot.0;
        let old = self.by_handle.insert(handle, slot);
        match &old {
            Some((t, _)) if *t == title => {}
            other => {
                if let Some((t, _)) = other {
                    self.unlist(handle, *t);
                }
                self.by_title.entry(title).or_default().push(handle);
            }
        }
        old
    }

    /// Takes the slot `handle` out of [`by_handle`](Slots::by_handle).
    fn remove(&mut self, handle: u64) -> Option<(u64, Option<Shown>)> {
        let old = self.by_handle.remove(&handle);
        if let Some((t, _)) = &old {
            self.unlist(handle, *t);
        }
        old
    }

    fn unlist(&mut self, handle: u64, title: u64) {
        if let Some(handles) = self.by_title.get_mut(&title) {
            if let Some(i) = handles.iter().position(|&h| h == handle) {
                handles.swap_remove(i);
            }
            if handles.is_empty() {
                self.by_title.remove(&title);
            }
        }
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slots {}

static HEAP_SLOTS: Mutex<Option<Slots>> = Mutex::new(None);
/// Changes of [`HEAP_SLOTS`]: bumped under its lock by every mutator ([`heap_slots_mut`]).
static SLOTS_EPOCH: AtomicU64 = AtomicU64::new(0);

fn heap_slots() -> std::sync::MutexGuard<'static, Option<Slots>> {
    HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner())
}

fn heap_slots_mut() -> std::sync::MutexGuard<'static, Option<Slots>> {
    let guard = HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS_EPOCH.fetch_add(1, Ordering::Release);
    guard
}


/// Makes the host slot at `at` for the title slot `handle`, which holds a structure view of the
/// top level at `title`: a structure view of the newest top level built there, else of our empty
/// one. What the slot keeps; `None` before [`Ready`] is made (the slot is made null, and made
/// again at the first bind of a program that reads it).
pub(crate) fn show(handle: u64, title: u64, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    let mut s = heap_slots_mut();
    let s = s.get_or_insert_with(Slots::default);
    let shown = s.built.get(&title).cloned().or_else(|| {
        made().map(|r| Shown {
            resource: r.empty.clone(),
            gpu: r.empty_gpu,
            span: None,
            holds: None,
        })
    });
    let Some(shown) = shown else {
        s.insert(handle, (title, None));
        return None;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: shown.gpu },
        },
    };
    let host = host()?;
    // SAFETY: a slot of our heap; a structure view names no resource.
    unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) };
    let resource = shown.resource.clone();
    // What it showed before goes once the submissions running now have finished.
    if let Some((_, Some(old))) = s.insert(handle, (title, Some(shown))) {
        crate::host::retire(old);
    }
    Some(resource)
}

/// The top level at `dest` was built on `l` into `gpu` (its name), its bytes' span `span`: if
/// the slots of `dest` do not show it yet (its first build), they show it once `l`'s
/// submission has finished ([`Remake`]), the empty top level until then; else they keep what
/// it holds now.
fn shown_built(
    l: &HostList,
    dest: u64,
    resource: &ID3D12Resource,
    gpu: u64,
    span: &Option<Arc<Span>>,
    holds: &Option<Arc<Holds>>,
) {
    let before = {
        let mut s = heap_slots_mut();
        s.as_mut().filter(|s| s.built.get(&dest).is_some_and(|b| b.gpu == gpu)).map(|s| {
            // Built in place: the slots show this buffer already, and keep what it holds now.
            // What they held before stays until this build has run ([`keep_until_run`]): a
            // list that binds the slots from now on keeps only the new bottom levels
            // (`heap_structures`), and may run before the build.
            let mut before = Vec::new();
            let mut keep = |now: &mut Shown| {
                if now.gpu != gpu {
                    return;
                }
                let held = unless_same(&std::mem::replace(&mut now.holds, holds.clone()), holds);
                let spanned = unless_same(&std::mem::replace(&mut now.span, span.clone()), span);
                if held.is_some() || spanned.is_some() {
                    before.push((held, spanned));
                }
            };
            if let Some(now) = s.built.get_mut(&dest) {
                keep(now);
            }
            for h in s.by_title.get(&dest).into_iter().flatten() {
                if let Some((_, Some(now))) = s.by_handle.get_mut(h) {
                    keep(now);
                }
            }
            before
        })
    };
    if let Some(before) = before {
        // (with the slots' lock let go: the list's own is taken here)
        if !before.is_empty() {
            keep_until_run(l, before);
        }
        return;
    }
    let shown = Shown { resource: resource.clone(), gpu, span: span.clone(), holds: holds.clone() };
    l.defer_host(move || {
        crate::host::retire(Remake { dest, shown: Some(shown.clone()) });
    });
}

/// Dropped when the submission that builds a top level has finished: the slots of `dest` show it.
struct Remake {
    dest: u64,
    shown: Option<Shown>,
}

impl Drop for Remake {
    fn drop(&mut self) {
        let Some(shown) = self.shown.take() else { return };
        let handles: Vec<u64> = {
            let mut s = heap_slots_mut();
            let s = s.get_or_insert_with(Slots::default);
            let gpu = shown.gpu;
            if let Some(old) = s.built.insert(self.dest, shown) {
                crate::host::retire(old);
            }
            s.by_handle
                .iter()
                .filter(|(_, (title, now))| *title == self.dest && now.as_ref().is_none_or(|n| n.gpu != gpu))
                .map(|(&h, _)| h)
                .collect()
        };
        // Only a slot that still holds a view of this top level: one the title wrote with
        // another view since leaves the registry.
        let (now, stale): (Vec<u64>, Vec<u64>) =
            handles.into_iter().partition(|&h| crate::descriptor::structure_view_at(h) == Some(self.dest));
        if !stale.is_empty() {
            let mut s = heap_slots_mut();
            if let Some(s) = s.as_mut() {
                for &h in &stale {
                    if let Some((_, Some(old))) = s.remove(h) {
                        crate::host::retire(old);
                    }
                }
            }
        }
        for handle in now {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
        }
    }
}

/// The last full pass of [`heap_structures`] on this thread: the list it kept for (its id, new
/// at every reset), the epochs it stood at ([`SLOTS_EPOCH`], [`MAP_EPOCH`]), the slots it read
/// (handle and title address) and how many showed a structure. While the list and both epochs are
/// unchanged, the list already keeps everything a full pass would keep again.
struct HeapMemo {
    list: u64,
    stands: (u64, u64),
    slots: Vec<(u64, u64)>,
    shown: usize,
}

thread_local! {
    static HEAP_MEMO: std::cell::RefCell<Option<HeapMemo>> = const { std::cell::RefCell::new(None) };
}

fn heap_memo(list: &HostList) -> Option<usize> {
    HEAP_MEMO.with(|cell| {
        let borrow = cell.borrow();
        let m = borrow.as_ref()?;
        let stands = (SLOTS_EPOCH.load(Ordering::Acquire), MAP_EPOCH.load(Ordering::Acquire));
        (m.list == list.id()
            && m.stands == stands
            && m.slots
                .iter()
                .all(|&(handle, title)| crate::descriptor::structure_view_at(handle) == Some(title)))
        .then_some(m.shown)
    })
}

fn warn_no_heap_structures(hash: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            hash,
            "host ray tracing: a program that picks structures from the view heap is dispatched while no heap slot \
             shows a structure: a slot its records name holds no structure view of the layer's"
        );
    });
}

/// At a bind of a program that picks structures from the view heap (`shader_replace`, a
/// `.views` file's `heap` line) on `list`: the slots made before the host side was ready are
/// made, and the list keeps what every slot shows and the structure at its title address now
/// (an in-place rebuild changes what a top level holds). False before [`Ready`] is made: the
/// dispatch is dropped.
pub(crate) fn heap_structures(list: &HostList, hash: &str) -> bool {
    if made().is_none() {
        return false;
    }
    // Nothing changed since this list's last pass on this thread: it keeps all it would keep.
    if let Some(shown) = heap_memo(list) {
        if shown == 0 {
            warn_no_heap_structures(hash);
        }
        return true;
    }
    // Snapshot the slot handles and titles without doing descriptor reads or list keeps
    // under `HEAP_SLOTS`.
    let (mut snapshot, mut slots_epoch): (Vec<(u64, u64, Option<Shown>)>, u64) = {
        let s = heap_slots();
        let epoch = SLOTS_EPOCH.load(Ordering::Acquire);
        let items = s.as_ref().map_or_else(Vec::new, |s| {
            s.by_handle.iter().map(|(&h, (t, now))| (h, *t, now.clone())).collect()
        });
        (items, epoch)
    };
    // A slot the title wrote with another view since is let go of here (checked outside locks).
    let mut stale = Vec::new();
    let mut unmade = Vec::new();
    for &(h, t, ref now) in &snapshot {
        if crate::descriptor::structure_view_at(h) != Some(t) {
            stale.push((h, t));
        } else if now.is_none() {
            unmade.push(h);
        }
    }
    if !stale.is_empty() {
        let mut retired = Vec::new();
        {
            let mut s = heap_slots_mut();
            if let Some(s) = s.as_mut() {
                for &(h, t) in &stale {
                    // Still the slot that was seen stale: one the title wrote with a
                    // structure view since the look ([`show`]) is the new one's, and stays.
                    if s.by_handle.get(&h).is_some_and(|&(now, _)| now == t)
                        && crate::descriptor::structure_view_at(h) != Some(t)
                        && let Some((_, Some(old))) = s.remove(h)
                    {
                        retired.push(old);
                    }
                }
            }
        }
        for old in retired {
            crate::host::retire(old);
        }
    }
    let had_unmade = !unmade.is_empty();
    for handle in unmade {
        crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
    }
    // Consistent snapshot of `MAP` and (if changed) `HEAP_SLOTS`, in lock order `MAP` -> `HEAP_SLOTS`.
    // Keep all list holds outside both locks so recording threads do not serialize on `HEAP_SLOTS`.
    let mut extra_keeps: Vec<(ID3D12Resource, Option<Arc<Span>>, Option<Arc<Holds>>)> = Vec::new();
    // What the program may trace: the top levels the slots' views name (card address, size,
    // instance array), noted for the order between the host queues.
    let mut traced: Vec<(u64, u64, Option<Arc<Range>>)> = Vec::new();
    let stands = {
        let m = map_read();
        let map_epoch = MAP_EPOCH.load(Ordering::Acquire);
        let need_resnapshot = had_unmade || !stale.is_empty() || SLOTS_EPOCH.load(Ordering::Acquire) != slots_epoch;
        if need_resnapshot {
            let s = heap_slots();
            slots_epoch = SLOTS_EPOCH.load(Ordering::Acquire);
            snapshot.clear();
            if let Some(s) = s.as_ref() {
                snapshot.extend(s.by_handle.iter().map(|(&h, (t, now))| (h, *t, now.clone())));
            }
        }
        if let Some(m) = m.as_ref() {
            let mut titles: Vec<u64> = Vec::new();
            for &(_, title, _) in &snapshot {
                if !titles.contains(&title) {
                    titles.push(title);
                    if let Some(s) = m.get(&title).filter(|s| s.top) {
                        extra_keeps.push((s.resource.clone(), s.span.clone(), s.holds.clone()));
                        traced.push((s.gpu, s.size, s.range.clone()));
                    }
                }
            }
        }
        (slots_epoch, map_epoch)
    };
    let shown = snapshot.iter().filter(|(_, _, now)| now.is_some()).count();
    let memo = (shown == snapshot.len()).then(|| HeapMemo {
        list: list.id(),
        stands,
        slots: snapshot.iter().map(|&(h, t, _)| (h, t)).collect(),
        shown,
    });
    HEAP_MEMO.with(|cell| *cell.borrow_mut() = memo);
    for (_, _, now) in snapshot {
        if let Some(now) = now {
            list.keep(&now.resource);
            keep_span(list, &now.span);
            if let Some(holds) = &now.holds {
                keep_holds(list, holds);
            }
        }
    }
    let pool = made().map_or(0, |r| r.copies.gpu);
    for ((resource, span, holds), (gpu, size, range)) in extra_keeps.into_iter().zip(traced) {
        list.keep(&resource);
        keep_span(list, &span);
        if let Some(holds) = &holds {
            keep_holds(list, holds);
        }
        list.structure_read(gpu, size);
        if let Some(r) = &range {
            list.structure_read(pool + r.at, r.len);
        }
        if let Some(holds) = &holds {
            list.structure_reach(&holds.under);
        }
    }
    if shown == 0 {
        warn_no_heap_structures(hash);
    }
    true
}

/// The pool's address ([`SLOT_POOL`]); `None` before [`Ready`] is made.
pub(crate) fn pool() -> Option<u64> {
    Some(made()?.copies.gpu)
}

// ---- the hooks ----

/// Reads a `T` of title memory.
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title(at as *const u8, bytes).then_some(v)
}

/// One structure of a call, as the host builds it.
struct Job {
    dest: u64,
    top: bool,
    flags: u32,
    count: u32,
    /// Bottom level: the geometry descriptions (host addresses).
    geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// Bottom level: packed index buffers to decode (geometry, source, triangles, corner swap).
    decodes: Vec<(usize, (u64, u64), u32, bool)>,
    /// Bottom level: its decoded indices kept for its updates ([`Kept`]): an update's are taken
    /// from the structure it updates, in place of [`decodes`](Job::decodes); else made by it
    /// where it takes updates ([`keeps`]).
    kept: Option<Arc<Kept>>,
    /// Bottom level: quantised positions (vertex format 16) to decode (geometry, source of the
    /// header and vertices, vertices, stride).
    positions: Vec<(usize, (u64, u64), u32, u32)>,
    /// Bottom level: each geometry's 3x4 transform (geometry, title address, its 48 bytes as
    /// read at the call), put in the list's upload memory where the build reads it
    /// ([`place_transforms`]). The title writes a transform only where it makes the record
    /// that holds it (`rt_MakeBvhRecord_Prebuild`, `rt_make_blob_bvh_record`,
    /// `rt_bvh_record_copy`), before it hands the record to the call, in memory of the
    /// coherent heap no object holds; nothing on the GPU but the builder reads it.
    transforms: Vec<(usize, u64, [u32; 12])>,
    /// Top level: the title's instance array (host address, its bias from 16 bytes).
    instances: Option<(u64, u32)>,
    /// Top level: its instance array's range ([`instance_array`]).
    array: Option<Arc<Range>>,
    /// The host's sizes of the structure, built in full ([`size_job`]).
    info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    /// A build's: the [`Block`] its destination lies in ([`placed`]). `None` for a rehydrate's
    /// (a prebuilt structure, in a [`Slab`]) and for a bottom level larger than the range the
    /// title gave it, built in a slab too.
    block: Option<ID3D12Resource>,
    /// A build's in a reserved block: the span of its destination's bytes, and the bytes it was
    /// taken for ([`placed`]).
    span: Option<(Arc<Span>, u64)>,
    /// A build's: the bytes the title gave its destination, read at the call ([`placed`]); 0 for
    /// a rehydrate's (no block).
    range: u64,
    /// A build's: its range of the title's scratch buffer, the host address and the bytes
    /// ([`title_scratch`]). `None` for a rehydrate's: the title gives a rehydrate no scratch,
    /// and the layer's own is used.
    scratch: Option<(u64, u64)>,
    /// Where the title asks for the structure's compacted size (its post-build
    /// descriptions' destinations).
    posts: Vec<u64>,
    /// A rehydrate's that may be reused: the key of its inputs ([`shared_key`]).
    key: Option<blake3::Hash>,
}

/// In place of the DLL's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`:
/// the title's asks for compacted sizes (the descriptions' post-build information) are
/// answered from the host structures.
///
/// Each structure is built at its destination, in the block of the title's structure memory
/// it lies in, when its host size fits the range the title gave it ([`placed`], decided here,
/// where no lock of the layer is held: the arena's entries take a lock of the title's), with
/// the scratch the title gave it ([`title_scratch`]).
pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    LAST_BUILT.store(crate::frame::current().max(1), Ordering::Relaxed);
    let Some(ready) = ready() else {
        return;
    };
    let count = u64::from(count);
    // Every description's scratch address (+0x28): each build's range ends where the next of
    // the call begins.
    // (Up to 16 of them in place, as most calls have.)
    let scratch = |i: u64| read::<u64>(descs as u64 + i * 80 + 0x28).unwrap_or(0);
    let (mut few, mut many) = ([0u64; 16], Vec::new());
    let scratches: &[u64] = match few.get_mut(..count as usize) {
        Some(few) => {
            few.iter_mut().zip(0..).for_each(|(s, i)| *s = scratch(i));
            few
        }
        None => {
            many.extend((0..count).map(scratch));
            &many
        }
    };
    // In address order, for each build's search of the next (the title hands them out upwards:
    // most calls' are in order as they stand).
    let mut sorted = Vec::new();
    let ordered: &[u64] = if scratches.is_sorted() {
        scratches
    } else {
        sorted.extend_from_slice(scratches);
        sorted.sort_unstable();
        &sorted
    };
    let mut jobs = Vec::new();
    for i in 0..count {
        let d = descs as u64 + i * 80;
        let Some(dest) = read::<u64>(d).filter(|&a| a != 0) else { continue };
        let posts = post_asks(d);
        if let Some(mut job) = job(dest, d + 8) {
            job.posts = posts;
            size_job(ready, &mut job);
            // An update writes where its source stands and needs the source's bytes (D3D12: "the
            // memory requirement for the output acceleration structure is the same as in the
            // input"), not a full build's: the title updates a compacted structure in the range
            // it allocated at the compacted size. An update with no structure to update is made
            // a full build ([`record_jobs`]) and needs a full build's.
            let standing = (job.flags & 0x20 != 0)
                .then(|| map_read().as_ref().and_then(|m| m.get(&dest)).filter(|s| s.top == job.top && s.updatable).map(|s| s.size))
                .flatten();
            let (need, what) = match standing {
                Some(size) => (size, "an update"),
                None if job.flags & 0x20 != 0 => (job.info.ResultDataMaxSizeInBytes, "an update with no structure, a full build"),
                None => (job.info.ResultDataMaxSizeInBytes, "a build"),
            };
            let Some(place) = placed(dest, need, what, !job.top) else { continue };
            let Some(scratch) = title_scratch(dest, scratches[i as usize], ordered) else { continue };
            // (in a slab: no block, as a rehydrate's; the scratch is still the title's)
            if let Placed::Block(block, span, range) = place {
                job.block = Some(block);
                job.span = span.map(|s| (s, need));
                job.range = range;
            }
            job.scratch = Some(scratch);
            jobs.push(job);
        }
    }
    record(list, jobs);
}

/// The scratch the title gave the build of the structure at `dest`: its address `at` in the
/// title's scratch buffer (`rt_BuildBvhBatch_dup` hands each build of a batch the next range
/// of it, on 256 bytes, of the size its prebuild returned, the host's), as the host address
/// of the buffer's copy, and the bytes to the next build's range in the same call (`all`, the
/// call's scratch addresses in address order) or to the buffer's end. The title's buffer is memory the card
/// owns (`gbuf_new_rw_transient`: the alias pool or the write-combined heap), whose copy is a
/// buffer in the card's memory with unordered access that nothing copies in or out
/// (`crate::shadow`, `owned_copy`), kept by the list it is used on; between batches that
/// reuse the buffer the title puts an unordered access barrier, as on the console. Refused
/// (the record at `dest` ends) when the description names no scratch, the address
/// is in no memory the card owns, or its host address is not on 256 bytes.
fn title_scratch(dest: u64, at: u64, all: &[u64]) -> Option<(u64, u64)> {
    let refuse = || {
        let old = refused_at(dest);
        drop(old);
        None
    };
    if at == 0 {
        return refuse();
    }
    let Some(copy) = crate::shadow::find(at, 1).filter(|c| c.owned()) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: a build's scratch is not in memory the card owns; refused"
            );
        });
        return refuse();
    };
    let left = copy.left(at);
    let range = all.get(all.partition_point(|&s| s <= at)).map_or(left, |&next| (next - at).min(left));
    let gpu = copy.gpu(at);
    // D3D12 wants a build's scratch on 256 bytes; the title's are (its cursor steps by 256 from
    // its buffer's start), so the host's are when the copy begins where the title's buffer does.
    if !gpu.is_multiple_of(256) {
        return refuse();
    }
    COPIES.with(|c| c.borrow_mut().push((copy, at, range)));
    Some((gpu, range))
}

/// The compacted-size asks of the 80-byte build description at `d`: its post-build
/// descriptions (count at +0x30, pointer at +0x38; each D3D12's 16 bytes, the destination
/// then the info type). Asks of another type are not answered (the first of each
/// type said once).
fn post_asks(d: u64) -> Vec<u64> {
    // (+0x34 is padding, between the two)
    let Some([n, _, low, high]) = read::<[u32; 4]>(d + 0x30) else { return Vec::new() };
    let at = u64::from(low) | u64::from(high) << 32;
    let mut asks = Vec::new();
    for p in 0..u64::from(n.min(16)) {
        let Some([low, high, kind]) = read::<[u32; 3]>(at + p * 16) else { continue };
        let dest = u64::from(low) | u64::from(high) << 32;
        if dest == 0 {
            continue;
        }
        if kind == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE.0 as u32 {
            asks.push(dest);
            continue;
        }
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&kind) {
            said.push(kind);
            tracing::warn!(
                kind,
                dest = format_args!("{dest:#x}"),
                "host ray tracing: the title asks for post-build information of a type other \
                 than the compacted size; not answered"
            );
        }
    }
    asks
}

/// In place of the DLL's `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: full builds from the descriptions' inputs.
pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8) {
    let Some(ready) = ready() else {
        return;
    };
    let mut jobs = Vec::new();
    // (the description's index, its address, its destination)
    let dests: Vec<(u64, u64, u64)> = (0..u64::from(count))
        .filter_map(|i| {
            let d = descs as u64 + i * 48;
            read::<u64>(d).filter(|&a| a != 0).map(|dest| (i, d, dest))
        })
        .collect();
    for (_, d, dest) in dests {
        let start = COPIES.with_borrow(Vec::len);
        let Some(mut job) = job(dest, d + 8) else { continue };
        job.flags &= !0x20;
        // A large structure built before from the same inputs, and run: mapped here too, and
        // not built again.
        if job.decodes.iter().map(|d| u64::from(d.2)).sum::<u64>() >= SHARED_TRIANGLES {
            job.key = COPIES.with_borrow(|copies| shared_key(&job, &copies[start..]));
            if let Some(hit) = job.key.and_then(reused) {
                COPIES.with_borrow_mut(|copies| copies.truncate(start));
                let old = put(map().get_or_insert_with(BTreeMap::new), dest, hit);
                drop(old);
                continue;
            }
        }
        size_job(ready, &mut job);
        jobs.push(job);
    }
    record(list, jobs);
}

/// The triangles from which a rehydrate's structure is kept for reuse ([`SHARED`]): smaller
/// ones build quickly.
const SHARED_TRIANGLES: u64 = 12_000;

/// The bytes of the structures kept for reuse at most (their ranges of a slab and their
/// copies), past which the oldest go, those under [`SHARED_SMALL`] triangles first.
const SHARED_MOST: u64 = 216 << 20;

/// Structures kept for reuse of fewer triangles than this go first when [`SHARED_MOST`] is
/// passed.
const SHARED_SMALL: u64 = 60_000;

/// A rehydrate's structure kept for reuse ([`SHARED`]): what a structure mapped under another
/// name from it takes, its triangles, and whether the list that built it has run.
struct Shared {
    resource: ID3D12Resource,
    gpu: u64,
    size: u64,
    lease: Arc<Lease>,
    range: Arc<Range>,
    flags: u32,
    triangles: u64,
    ran: Arc<std::sync::atomic::AtomicBool>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}

/// The streamed drawables' structures the title rehydrates are the console builder's output
/// for the same meshes each time one streams in again: a large one built from inputs that
/// are byte for byte the same as a structure kept here ([`shared_key`]) is that structure,
/// mapped under its new name too ([`Structure::shared`]), instead of being built again.
/// Least recently used last. Locked after [`MAP`]'s where both are, never the reverse; what
/// it lets go is dropped with its lock let go.
static SHARED: Mutex<Vec<(blake3::Hash, Shared)>> = Mutex::new(Vec::new());

fn shared() -> std::sync::MutexGuard<'static, Vec<(blake3::Hash, Shared)>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets its flag when dropped: [`crate::host::retire`]d at a list's submission, once that
/// submission has run.
struct Ran(Arc<std::sync::atomic::AtomicBool>);

impl Drop for Ran {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// The key of a rehydrate's inputs that a structure kept for reuse is found by: its flags,
/// counts, formats, strides and transforms, and the bytes of every geometry's vertices and
/// packed indices. `None` (not kept) for one that takes updates or compaction, and for one
/// whose inputs are not all in pieces no program was declared to write (`copies`: the job's
/// host copies, two a geometry, its vertices then its indices, as [`geometry`] takes them):
/// those are the bytes the card reads, the same as long as the piece stands.
fn shared_key(job: &Job, copies: &[(Arc<crate::shadow::Shadow>, u64, u64)]) -> Option<blake3::Hash> {
    if job.top
        || job.flags & (0x1 | ALLOW_COMPACTION) != 0
        || job.decodes.len() != job.geometries.len()
        || copies.len() != job.geometries.len() * 2
    {
        return None;
    }
    let mut hash = blake3::Hasher::new();
    hash.update(&job.flags.to_le_bytes()).update(&job.count.to_le_bytes());
    let mut bytes = Vec::new();
    for ((g, &(_, _, triangles, swap)), pair) in job.geometries.iter().zip(&job.decodes).zip(copies.chunks_exact(2)) {
        // SAFETY: triangle descriptions (`geometry` makes only those).
        let t = unsafe { g.Anonymous.Triangles };
        for n in [g.Flags.0 as u32, t.VertexFormat.0 as u32, t.VertexCount, t.IndexCount, u32::from(swap)] {
            hash.update(&n.to_le_bytes());
        }
        hash.update(&t.VertexBuffer.StrideInBytes.to_le_bytes());
        for (j, (_, at, len)) in pair.iter().enumerate() {
            let (from, n, piece) = crate::pieces::readable_piece(*at, *len as usize)?;
            // (the vertices whole; packed indices are sized for the furthest corner the format
            // can place, and every corner their triangles name must be in the bytes there are)
            if n > 16 << 20 || (j == 0 && n < *len as usize) {
                return None;
            }
            bytes.resize(n, 0);
            piece.with_source(from, n, || crate::host::read_title(from as *const u8, &mut bytes).then_some(()))?;
            if j == 1 && !packed_fits(&bytes, triangles as usize) {
                return None;
            }
            hash.update(&(n as u64).to_le_bytes()).update(&bytes);
        }
    }
    hash.update(&(job.positions.len() as u64).to_le_bytes());
    for &(g, _, vertices, stride) in &job.positions {
        hash.update(&(g as u64).to_le_bytes()).update(&vertices.to_le_bytes()).update(&stride.to_le_bytes());
    }
    hash.update(&(job.transforms.len() as u64).to_le_bytes());
    for (g, _, matrix) in &job.transforms {
        hash.update(&(*g as u64).to_le_bytes());
        for v in matrix {
            hash.update(&v.to_le_bytes());
        }
    }
    Some(hash.finalize())
}

/// Whether every corner the first `triangles` triangles of the packed index buffer `data`
/// name lies in `data` ([`crate::bvh::packed_indices`]: its length is the furthest the format
/// can place, which may run past the bytes a piece holds).
fn packed_fits(data: &[u8], triangles: usize) -> bool {
    let word = |i: usize| data.get(i..i + 4).map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as usize);
    if data.len() < 12 {
        return false;
    }
    let blocks = word(0) & 0x1FFFF;
    let first = 12 + 16 * blocks;
    let indices = first + 4 * word(4);
    if word(4) < triangles || indices > data.len() {
        return false;
    }
    (0..triangles).all(|i| {
        let t = word(first + 4 * i);
        if t >> 21 >= blocks {
            return false;
        }
        let r = 12 + 16 * (t >> 21);
        let base = ((word(r) << 2) & 0x1_0000) | (word(r + 4) & 0xFFFF);
        let corner = (t & 127).max((t >> 7) & 127).max((t >> 14) & 127);
        indices + 2 * (base + corner + 1) <= data.len()
    })
}

/// The structure kept for reuse under `key` ([`SHARED`]), as a record of its own to map under a
/// new name, if the list that built it has run (until then the card may not have built it
/// when a list sent before that one reads it under the new name).
fn reused(key: blake3::Hash) -> Option<Structure> {
    let mut kept = shared();
    let i = kept.iter().position(|(k, s)| *k == key && s.ran.load(Ordering::Acquire))?;
    let entry = kept.remove(i);
    let s = &entry.1;
    let hit = Structure {
        resource: s.resource.clone(),
        gpu: s.gpu,
        size: s.size,
        lease: Some(s.lease.clone()),
        span: None,
        top: false,
        updatable: false,
        flags: s.flags,
        holds: None,
        range: Some(s.range.clone()),
        compactable: false,
        compacted: None,
        updated: None,
        indices: None,
        shared: true,
    };
    kept.push(entry);
    Some(hit)
}

/// Keeps `new` (structures built on `l` from inputs of these keys) for reuse once `l` has run,
/// the oldest let go past [`SHARED_MOST`] bytes.
fn remember(l: &HostList, new: Vec<(blake3::Hash, Shared)>) {
    if new.is_empty() {
        return;
    }
    let ran = new[0].1.ran.clone();
    l.defer_host(move || crate::host::retire(Ran(ran.clone())));
    let bytes = |s: &Shared| s.lease.len + s.range.len;
    let mut gone = Vec::new();
    let mut kept = shared();
    for (key, s) in new {
        if !kept.iter().any(|(k, _)| *k == key) {
            kept.push((key, s));
        }
    }
    let mut used: u64 = kept.iter().map(|(_, s)| bytes(s)).sum();
    while used > SHARED_MOST {
        let i = kept.iter().position(|(_, s)| s.triangles < SHARED_SMALL).unwrap_or(0);
        let (_, s) = kept.remove(i);
        used -= bytes(&s);
        gone.push(s);
    }
    drop(kept);
    drop(gone);
}


/// In place of the DLL's `CopyRaytracingAccelerationStructure(list, dest, source, mode)`: a
/// copy in the compacting mode (D3D12's, 1) of a source built with `ALLOW_COMPACTION` whose
/// compacted size the card has written compacts the host structure to that size; any other
/// copy is a clone. The copy is made at its destination, in its block, when
/// its size fits the range the title gave it ([`placed`]).
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    let Some(ready) = ready() else {
        return;
    };
    const COMPACT: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    // The compacted size when this copy compacts, read once (the card writes it), and the
    // bytes the copy needs: the map is not held over the title's arena entries ([`placed`]).
    // Also the bytes of a new range for the copy's positions, where the destination holds none
    // that fits them (as chosen under the lock below).
    let sized = map_read().as_ref().and_then(|m| {
        let from = m.get(&source)?;
        let compact = (mode == COMPACT && from.compactable).then(|| from.compacted_size()).flatten();
        let new = from.range.as_ref().map(|f| f.len).filter(|&len| {
            !m.get(&dest).is_some_and(|s| !s.shared && s.top == from.top && s.range.as_ref().is_some_and(|d| d.len >= len))
        });
        Some((compact, compact.unwrap_or(from.size), new))
    });
    let Some((compact, size, new)) = sized else {
        let old = refused_at(dest);
        drop(old);
        return;
    };
    // At the destination, in its block, when it fits the range the title gave it.
    let what = if compact.is_some() { "a compaction copy" } else { "a copy" };
    let Some(Placed::Block(block, span, _)) = placed(dest, size, what, false) else {
        return;
    };
    crate::list::with_recording(list as crate::object::This, |l, state| {
        let l4 = &l.list7();
        // (the source may be one of the builds the list still owes a wait, [`Owed`])
        settle(l);
        // What the copy takes of the map, under its lock; the copy is recorded with the lock let
        // go and mapped under it again (as in [`record_jobs`]: the title orders a free of `dest`
        // or `source` after its own use of them). A structure taken out drops with no lock held.
        // A new range for the copy's positions is taken here, before the lock ([`allocate`] may
        // map memory, as in [`record_jobs`]), used under it only if the destination still holds
        // none that fits, and dropped after it if not.
        let mut early = new.and_then(allocate);
        let taken = {
            let mut m = map();
            let m = m.get_or_insert_with(BTreeMap::new);
            match m.get(&source) {
                None => Err(refused(m, dest)),
                Some(from) => {
                    let (from_gpu, top, holds) = ((from.gpu, from.size), from.top, from.holds.clone());
                    // A compacted structure takes updates as its source did (D3D12 keeps in it
                    // what an update needs while ALLOW_UPDATE is set, and an update's output
                    // needs its input's bytes: the title updates it in place, in the range of
                    // the compacted size) and is not compacted again; a clone keeps the
                    // source's flags and compacted size.
                    let (updatable, compactable, compacted, updated) = match compact {
                        Some(_) => (from.updatable, false, None, None),
                        None => (from.updatable, from.compactable, from.compacted.clone(), from.updated.clone()),
                    };
                    let (from_resource, from_span) = (from.resource.clone(), from.span.clone());
                    let (indices, flags) = (from.indices.clone(), from.flags);
                    let from_range = from.range.clone();
                    // The copy's positions: the destination's own range again where it holds
                    // them, else a new one.
                    let fits = |s: &Structure| {
                        !s.shared && s.range.as_ref().zip(from_range.as_ref()).is_some_and(|(d, f)| d.len >= f.len)
                    };
                    let range = from_range.as_ref().and_then(|f| {
                        let own = m.get(&dest).filter(|s| s.top == top && fits(s)).and_then(|s| s.range.clone());
                        own.or_else(|| early.take_if(|r| r.len >= f.len)).or_else(|| allocate(f.len))
                    });
                    if top && from_range.is_some() && range.is_none() {
                        // No room for the instance array: no host structure.
                        Err(refused(m, dest))
                    } else {
                        Ok((
                            (from_gpu, top, holds, indices, flags),
                            (updatable, compactable, compacted, updated),
                            (from_resource, from_span, from_range, range),
                        ))
                    }
                }
            }
        };
        let Ok((
            ((from_gpu, from_size), top, holds, indices, flags),
            (updatable, compactable, compacted, updated),
            (from_resource, from_span, from_range, range),
        )) = taken
        else {
            return;
        };
        drop(early);
        let (resource, gpu) = (block, dest);
        let how = if compact.is_some() {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        };
        let _pass = l.pass_own(crate::gpuprof::STRUCTURES);
        l.noted_barrier();
        l.structure_read(from_gpu, from_size);
        l.structure_write(gpu, size);
        // SAFETY: an open list; both structures live while the list holds them.
        unsafe {
            l4.ResourceBarrier(&[uav_barrier_for(&from_resource)]);
            l4.CopyRaytracingAccelerationStructure(gpu, from_gpu, how);
        }
        if let (Some(f), Some(r)) = (&from_range, &range) {
            let copies = &ready.copies;
            copies.copy.bind(l);
            let quads = (f.len / 16) as u32;
            let groups = quads.div_ceil(64).clamp(1, MOST_GROUPS);
            // SAFETY: an open list; the pool lives as long as the process, both ranges while
            // the list holds them.
            unsafe {
                let constants = [f.at as u32, r.at as u32, quads, groups * 64];
                l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                l.list().SetComputeRootUnorderedAccessView(1, copies.gpu);
                l.list().Dispatch(groups, 1, 1);
            }
            l.hold(Box::new([f.clone(), r.clone()]));
            l.structure_read(copies.gpu + f.at, f.len);
            l.structure_write(copies.gpu + r.at, r.len);
            state.host_compute_lost();
        }
        // SAFETY: an open list; targeted UAV barriers on the written AS (and positions pool if copied).
        unsafe {
            if from_range.is_some() && range.is_some() {
                l4.ResourceBarrier(&[uav_barrier_for(&resource), uav_barrier_for(&ready.copies._pool)]);
            } else {
                l4.ResourceBarrier(&[uav_barrier_for(&resource)]);
            }
        }
        l.keep(&from_resource);
        l.keep(&resource);
        keep_span(l, &from_span);
        keep_span(l, &span);
        let old = put_on(
            l,
            map().get_or_insert_with(BTreeMap::new),
            dest,
            Structure {
                resource,
                gpu,
                size,
                lease: None,
                span,
                top,
                updatable,
                flags,
                holds,
                range,
                compactable,
                compacted,
                updated,
                indices,
                shared: false,
            },
        );
        drop(old);
    });
}

/// The host form of the D3D12 inputs at `inputs` (type, flags, count, layout, pointer) for a
/// structure at `dest`; `None` (the structure loses any host structure it had) when refused.
fn job(dest: u64, inputs: u64) -> Option<Job> {
    let refuse = || -> Option<Job> {
        let old = refused_at(dest);
        drop(old);
        None
    };
    let Some(Header { top, flags, count, descs: at }) = header(inputs) else {
        return refuse();
    };
    let mut job = Job {
        dest,
        top,
        flags,
        count,
        geometries: Vec::new(),
        decodes: Vec::new(),
        kept: None,
        positions: Vec::new(),
        transforms: Vec::new(),
        instances: None,
        array: None,
        info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default(),
        block: None,
        span: None,
        range: 0,
        scratch: None,
        posts: Vec::new(),
        key: None,
    };
    if count == 0 {
        return Some(job);
    }
    if top {
        // 64-byte instance descriptions in title memory.
        let len = u64::from(count) * 64;
        let Some(copy) = crate::shadow::find(at, len).filter(|c| c.left(at) >= len) else {
            return refuse();
        };
        let gpu = copy.gpu(at);
        if gpu % 4 != 0 {
            return refuse();
        }
        job.instances = Some((gpu, (gpu & 15) as u32));
        COPIES.with(|c| c.borrow_mut().push((copy, at, len)));
        return Some(job);
    }
    // Into the thread's list of copies itself, not a list of the job's own
    // made and moved over at each job; a refused job takes its own back out.
    let mut copies = COPIES.take();
    let start = copies.len();
    for i in 0..u64::from(count) {
        match geometry(at + i * 56, &mut copies) {
            Some((g, decode, positions, transform)) => {
                if let Some((source, triangles, swap)) = decode {
                    job.decodes.push((job.geometries.len(), source, triangles, swap));
                }
                if let Some((source, stride)) = positions {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let vertices = unsafe { g.Anonymous.Triangles.VertexCount };
                    job.positions.push((job.geometries.len(), source, vertices, stride));
                }
                if let Some((at, bytes)) = transform {
                    job.transforms.push((job.geometries.len(), at, bytes));
                }
                job.geometries.push(g);
            }
            None => {
                copies.truncate(start);
                COPIES.set(copies);
                return refuse();
            }
        }
    }
    COPIES.set(copies);
    Some(job)
}

/// The host's sizes of `job` built in full (an update's scratch beside them), into
/// [`Job::info`]: the prebuild of the inputs the build will take, with the addresses the
/// build sets later (transforms, decoded indices and positions, the instances) present.
fn size_job(ready: &Ready, job: &mut Job) {
    // Those addresses are 0 until the build sets them ([`geometry`]): `stand_in` for the call,
    // then 0 again.
    let set = |job: &mut Job, at: u64| {
        for g in job.transforms.iter().map(|t| t.0) {
            job.geometries[g].Anonymous.Triangles.Transform3x4 = at;
        }
        for g in job.decodes.iter().map(|d| d.0) {
            job.geometries[g].Anonymous.Triangles.IndexBuffer = at;
        }
        for g in job.positions.iter().map(|p| p.0) {
            job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = at;
        }
    };
    let stand_in = ready.empty_gpu;
    set(job, stand_in);
    let instances = if job.top && job.count > 0 { stand_in } else { 0 };
    let inputs = host_inputs(job.top, job.flags & !0x20, job.count, &job.geometries, instances);
    job.info = prebuild_info(&ready.device, &inputs);
    set(job, 0);
}

thread_local! {
    /// Host copies the jobs being made read, with the title range: brought up to date on the
    /// list the jobs are recorded on.
    static COPIES: std::cell::RefCell<Vec<(Arc<crate::shadow::Shadow>, u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The component bytes of a vertex format the host builds from (tier 1.1), `None` for
/// others.
fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer) as the host takes
/// them: the level, the D3D12 build flags (the title's bits above them dropped), the count, the
/// title address of the instance or geometry descriptions. A layout other than an array is
/// refused (with descriptions to read).
struct Header {
    top: bool,
    flags: u32,
    count: u32,
    descs: u64,
}

fn header(at: u64) -> Option<Header> {
    let [kind, flags, count, layout, low, high] = read::<[u32; 6]>(at)?;
    let descs = u64::from(low) | u64::from(high) << 32;
    if count > 0 && layout != 0 {
        return None;
    }
    Some(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

/// A geometry description as the host builds it, from its 56 bytes alone ([`describe`]), and
/// the title's side of it that the build reads buffers by.
struct Described {
    desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    /// The title's index and vertex formats, the description's transform field (an address, or
    /// at a prebuild a marker: 0 none, else one), index and vertex counts, index and vertex
    /// buffers (title addresses), stride (the low 15 bits), corner swap (stride bit 15).
    index_format: u32,
    vertex_format: u32,
    transform: u64,
    indices: u32,
    vertices: u32,
    ib: u64,
    vb: u64,
    stride: u64,
    swap: bool,
}

/// The geometry description (56 bytes: type, flags, transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride) at `g` in host form, reading
/// no buffer: what the build takes ([`geometry`] sets its addresses) and the prebuild sizes
/// ([`prebuild`]), so that the title is told the sizes of what the host builds. The host's
/// formats: format 16 (quantised positions) decoded to R32G32B32_FLOAT with a stride of 12,
/// the packed index format 53 decoded to R16_UINT, three indices a triangle (what the title
/// tells its prebuilds: 57 and that count). D3D12's prebuild may look at whether an address is
/// null and at nothing behind it: each address the build will have (a transform where the
/// field is not 0, an index buffer where there is an index format, a vertex buffer where there
/// are vertices) is `stand_in` here, the others 0.
fn describe(g: u64, stand_in: u64) -> Option<Described> {
    let w = read::<[u32; 14]>(g)?;
    let r64 = |i: usize| u64::from(w[i]) | u64::from(w[i + 1]) << 32;
    if w[0] != 0 {
        return None;
    }
    let flags = w[1];
    let transform = r64(2);
    let (index_format, vertex_format) = (w[4], w[5]);
    let (indices, vertices) = (w[6], w[7]);
    let (ib, vb) = (r64(8), r64(10));
    let stride_word = r64(12);
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed
    // index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format)?;
    if vertices > 0 && stride % comp != 0 {
        return None;
    }
    // What the build reads: the decoded positions of format 16, else the title's vertices.
    let (vertex_host, stride_host) =
        if vertex_format == 16 { (DXGI_FORMAT_R32G32B32_FLOAT, 12) } else { (DXGI_FORMAT(vertex_format as i32), stride) };
    let (index_host, count_host) = match index_format {
        0 => (DXGI_FORMAT_UNKNOWN, indices),
        57 | 42 => (DXGI_FORMAT(index_format as i32), indices),
        53 => (DXGI_FORMAT_R16_UINT, indices / 3 * 3),
        _ => return None,
    };
    let present = |yes: bool| if yes { stand_in } else { 0 };
    let desc = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: present(transform != 0),
                IndexFormat: index_host,
                VertexFormat: vertex_host,
                IndexCount: count_host,
                VertexCount: vertices,
                IndexBuffer: present(index_format != 0),
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: present(vertices > 0),
                    StrideInBytes: stride_host,
                },
            },
        },
    };
    Some(Described { desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap })
}

/// D3D12's `PREFER_FAST_TRACE` and `PREFER_FAST_BUILD` build flags.
const PREFER_FAST_TRACE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
const PREFER_FAST_BUILD: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;

/// The flags the host builds a structure of the title's `flags` with. A top level is built for
/// trace speed whatever the title asked: it is one structure a frame and every ray walks it
/// first, so a better tree shortens every trace for a little more build time. A static bottom
/// level (neither `ALLOW_UPDATE` nor `PERFORM_UPDATE`) that asks `PREFER_FAST_BUILD` is built
/// for trace speed too: it is built once and traced every frame it lives. Other bottom levels
/// keep the title's flags (it refits many of them every frame). The prebuild, the build and
/// every update go through here ([`host_inputs`]), so sizes and builds agree and an update
/// repeats its build's preference.
fn host_flags(top: bool, flags: u32) -> u32 {
    let fixed = !top && flags & (0x1 | 0x20) == 0 && flags & PREFER_FAST_BUILD != 0;
    if top || fixed { (flags & !PREFER_FAST_BUILD) | PREFER_FAST_TRACE } else { flags }
}

/// D3D12 inputs of a structure: `count` instances at `instances` for a top level, `geometries`
/// for a bottom level. The prebuild and the build make theirs here.
fn host_inputs(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: if top {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
        },
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(host_flags(top, flags) as i32),
        NumDescs: if top { count } else { geometries.len() as u32 },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: if top {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
        } else {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() }
        },
    }
}

/// Answers [`prebuild_info`] keeps on a thread at most (past that it forgets them all).
const PREBUILDS_KEPT: usize = 4096;

/// The device's prebuild of `inputs` ([`host_inputs`]). Its answer is a function of the inputs
/// alone (D3D12 reads no address; the build's are present or 0): each thread keeps the answers
/// it was given, by every field of the inputs the call reads.
fn prebuild_info(
    device: &ID3D12Device5,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
    type Known = (Vec<u32>, crate::host::FastMap<Vec<u32>, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO>);
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::new((Vec::new(), crate::host::FastMap::default()));
    }
    KNOWN.with(|k| {
        let (key, known) = &mut *k.borrow_mut();
        key.clear();
        key.extend([inputs.Type.0 as u32, inputs.Flags.0 as u32, inputs.NumDescs, inputs.DescsLayout.0 as u32]);
        if inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
            // SAFETY: a top level's inputs name instances.
            key.push(u32::from(unsafe { inputs.Anonymous.InstanceDescs } != 0));
        } else {
            // SAFETY: a bottom level's inputs name `NumDescs` triangle descriptions
            // ([`host_inputs`] of a slice, `describe` and `geometry` make only those).
            let geometries =
                unsafe { std::slice::from_raw_parts(inputs.Anonymous.pGeometryDescs, inputs.NumDescs as usize) };
            for g in geometries {
                // SAFETY: as above.
                let t = unsafe { g.Anonymous.Triangles };
                let stride = t.VertexBuffer.StrideInBytes;
                let present = u32::from(t.Transform3x4 != 0)
                    | u32::from(t.IndexBuffer != 0) << 1
                    | u32::from(t.VertexBuffer.StartAddress != 0) << 2;
                key.extend([
                    g.Type.0 as u32,
                    g.Flags.0 as u32,
                    t.IndexFormat.0 as u32,
                    t.VertexFormat.0 as u32,
                    t.IndexCount,
                    t.VertexCount,
                    stride as u32,
                    (stride >> 32) as u32,
                    present,
                ]);
            }
        }
        if let Some(info) = known.get(key.as_slice()) {
            return *info;
        }
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
        if known.len() >= PREBUILDS_KEPT {
            known.clear();
        }
        known.insert(key.clone(), info);
        info
    })
}

/// In place of the DLL's `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream,
/// info)`: the sizes (result, scratch, update scratch) the title is told for a structure of the
/// 24-byte D3D12 inputs at `inputs` (descriptions as the build's, [`header`] and [`describe`]),
/// the host device's prebuild of them; 0 for inputs the layer does not build by their
/// description, which the title takes as no structure. `None` without host
/// ray tracing ([`ready`]): the console library answers ([`crate::bvh`]). The stream
/// description (the console's, of a dehydrated structure) is null at every call the title
/// makes, and is not read.
pub(crate) fn prebuild(inputs: u64) -> Option<[u64; 3]> {
    let Some(ready) = ready() else {
        return None;
    };
    let stand_in = ready.empty_gpu;
    let sized = header(inputs).and_then(|h| {
        let mut geometries = Vec::new();
        if !h.top {
            for i in 0..u64::from(h.count) {
                geometries.push(describe(h.descs + i * 56, stand_in)?.desc);
            }
        }
        let instances = if h.top && h.count > 0 { stand_in } else { 0 };
        let inputs = host_inputs(h.top, h.flags, h.count, &geometries, instances);
        Some((h.top.then_some(h.count), prebuild_info(&ready.device, &inputs)))
    });
    match sized {
        Some((top_count, info)) => {
            if let Some(count) = top_count.filter(|_| info.ResultDataMaxSizeInBytes > 0) {
                let mut asked = top_asks();
                let most = asked.entry(info.ResultDataMaxSizeInBytes).or_insert(0);
                *most = (*most).max(count);
            }
            // A scratch of 0 is the title's word for no structure as much as a result of 0;
            // D3D12 may need none for a structure it builds: the title is told 256 bytes (the
            // scratch's alignment) for it.
            let result = info.ResultDataMaxSizeInBytes;
            let scratch = if result > 0 { info.ScratchDataSizeInBytes.max(256) } else { info.ScratchDataSizeInBytes };
            Some([result, scratch, info.UpdateScratchDataSizeInBytes])
        }
        None => {
            // Inputs the layer does not build: the title is told no structure, and builds
            // none for them.
            Some([0; 3])
        }
    }
}

/// The largest magnitude a position or a transform's entry is built with (1e10, as bits):
/// past it, or NaN or infinite, a bottom level's bounds take in everything and every ray
/// walks it, where the card does not hang in the build.
const SOUND_MOST: u32 = 0x5015_02F9;

/// A geometry's 3x4 transform as the build is given it: the title's, or all zeros (its
/// triangles a point at the origin, which no ray hits) where an entry is NaN, infinite or
/// past [`SOUND_MOST`]. Such a transform is memory the title has not written yet or has let
/// go.
fn sound_transform(bytes: [u32; 12]) -> [u32; 12] {
    if bytes.iter().all(|&b| b & 0x7FFF_FFFF <= SOUND_MOST) {
        return bytes;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "host ray tracing: a geometry's transform holds a NaN, infinite or larger than 1e10 entry; its triangles \
             are built as a point (the first of these said)"
        );
    });
    [0; 12]
}

/// A geometry description (56 bytes) at `g` in host form ([`describe`], with the build's
/// addresses), the packed index buffer to decode for it: (host address and bias, triangles,
/// corner swap), the quantised positions to decode for it: (host address and bias of the
/// header, stride), its transform (title address, the 48 bytes there now; the description's
/// `Transform3x4` is set by [`place_transforms`]).
#[allow(clippy::type_complexity)]
fn geometry(
    g: u64,
    copies: &mut Vec<(Arc<crate::shadow::Shadow>, u64, u64)>,
) -> Option<(
    D3D12_RAYTRACING_GEOMETRY_DESC,
    Option<((u64, u64), u32, bool)>,
    Option<((u64, u64), u32)>,
    Option<(u64, [u32; 12])>,
)> {
    let Described { mut desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap } =
        describe(g, 0)?;
    let comp = component(vertex_format)?;
    let mut copy_of = |at: u64, len: u64| -> Option<u64> {
        let c = crate::shadow::find(at, len)?;
        if c.left(at) < len {
            return None;
        }
        let gpu = c.gpu(at);
        copies.push((c, at, len));
        Some(gpu)
    };
    // The title's bytes now: it wrote them before the call and does not again while the
    // record is in use ([`Job::transforms`]).
    let transform_bytes = if transform != 0 {
        Some((transform, sound_transform(read::<[u32; 12]>(transform)?)))
    } else {
        None
    };
    // Vertex format 16, the console's quantised position ([`POSITIONS`]): its header, before
    // the vertex buffer, is read with the vertices from the same host copy.
    let quantised = vertex_format == 16;
    let mut positions = None;
    let vertex_gpu = if vertices > 0 {
        let len = u64::from(vertices - 1) * stride + vertex_bytes(vertex_format);
        let gpu = if quantised {
            let header = vb.checked_sub(HEADER)?;
            // Readable title memory: a page that is not reads as zeros in a
            // copy. A piece's address is not memory: its system copy is
            // read (`crate::pieces`).
            read::<[u32; 8]>(crate::pieces::readable(header))?;
            copy_of(header, HEADER + len)? + HEADER
        } else {
            copy_of(vb, len)?
        };
        if gpu % comp != 0 {
            return None;
        }
        if quantised {
            let header = gpu - HEADER;
            // (the decoded buffer's address is set when it is made)
            positions = Some(((header & !15, header & 15), stride as u32));
            0
        } else {
            gpu
        }
    } else {
        0
    };
    let (index_gpu, decode) = match index_format {
        0 => (0, None),
        57 | 42 => {
            let size = if index_format == 57 { 2 } else { 4 };
            let gpu = copy_of(ib, u64::from(indices) * size)?;
            if gpu % size != 0 {
                return None;
            }
            (gpu, None)
        }
        // 53 ([`describe`] takes no other)
        _ => {
            let len = crate::bvh::packed_indices(ib);
            if len == 0 {
                return None;
            }
            let gpu = copy_of(ib, len)?;
            if gpu % 4 != 0 {
                return None;
            }
            // (the decoded buffer's address is set when it is made)
            (0, Some(((gpu & !15, gpu & 15), indices / 3, swap)))
        }
    };
    // SAFETY: triangle descriptions (`describe` makes only those).
    unsafe {
        let t = &mut desc.Anonymous.Triangles;
        t.Transform3x4 = 0;
        t.IndexBuffer = index_gpu;
        t.VertexBuffer.StartAddress = vertex_gpu;
    }
    Some((desc, decode, positions, transform_bytes))
}

/// Puts the jobs' transforms ([`Job::transforms`]) in `l`'s upload memory, 48 bytes each (on
/// 16 bytes, as D3D12 asks), and points their geometries' `Transform3x4` there. Without
/// upload memory the jobs that have transforms are taken out and their
/// structures lose any host structure.
fn place_transforms(l: &HostList, jobs: &mut Vec<Job>) {
    let n: usize = jobs.iter().map(|j| j.transforms.len()).sum();
    if n == 0 {
        return;
    }
    let Some((gpu, data)) = l.scratch(48 * n as u64) else {
        // (dropped after the map's lock)
        let mut ended = Vec::new();
        let mut m = map();
        jobs.retain(|j| {
            if j.transforms.is_empty() {
                return true;
            }
            ended.extend(m.as_mut().and_then(|m| gone(m, j.dest)));
            false
        });
        return;
    };
    let mut at = 0u64;
    for job in jobs.iter_mut() {
        for &(g, _, bytes) in &job.transforms {
            // SAFETY: `data` maps `48 * n` bytes of upload memory the list holds until it is
            // reset; `at` stays below that.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), data.add(at as usize), 48) };
            job.geometries[g].Anonymous.Triangles.Transform3x4 = gpu + at;
            at += 48;
        }
    }
}


/// Records `jobs` on the host list of the title's list `list`: the decodes and instance
/// passes, then the builds and the compacted sizes.
///
/// A call that holds both levels is recorded as two, its bottom levels first. Recorded as one,
/// the instance pass ran before any build of the call and read the bottom levels alive before
/// it ([`live`]): an instance naming a bottom level the same call builds found none and was
/// masked out (the object without ray-traced shadow or reflection until the next top-level
/// build), and the top level's build read bottom levels the call updates with no wait between,
/// which D3D12 leaves undefined. As two calls the bottom levels are in the map when the
/// instances are rewritten, and the top levels' builds settle the wait the bottom levels are
/// owed ([`Owed`]: a top-level call joins no bottom-level one).
fn record(list: usize, jobs: Vec<Job>) {
    let copies = COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if jobs.is_empty() {
        return;
    }
    let _ = made().and_then(|ready| {
        crate::list::with_recording(list as crate::object::This, |l, state| {
            for (copy, at, len) in &copies {
                copy.refresh(l, *at, *len);
            }
            let mixed = jobs.iter().any(|j| j.top) && jobs.iter().any(|j| !j.top);
            let passes = if mixed {
                let (tops, bottoms): (Vec<Job>, Vec<Job>) = jobs.into_iter().partition(|j| j.top);
                // (not short-circuited: both are recorded)
                record_jobs(ready, l, bottoms) | record_jobs(ready, l, tops)
            } else {
                record_jobs(ready, l, jobs)
            };
            if passes {
                // Our passes set the compute root signature and pipeline.
                state.host_compute_lost();
            }
        })
    });
}

/// Takes the next entry for a job index from an index-sorted table list.
#[inline]
fn next_indexed<'a, T>(items: &'a [(usize, T)], cursor: &mut usize, index: usize) -> Option<&'a T> {
    while items.get(*cursor).is_some_and(|(at, _)| *at < index) {
        *cursor += 1;
    }
    let (at, item) = items.get(*cursor)?;
    if *at != index {
        return None;
    }
    *cursor += 1;
    Some(item)
}

/// Reuse the backing allocations across build calls on this thread.
/// The lists hold no resources, pointers to geometry or ranges between calls.
#[derive(Default)]
#[allow(clippy::type_complexity)]
struct BuildLists {
    written: Vec<ID3D12Resource>,
    tables: Vec<(usize, (u64, Arc<Holds>))>,
    arrays_written: Vec<Arc<Range>>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
    descs: Vec<(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<u32>)>,
    scratch_at: Vec<Result<(u64, u64), (u64, u64)>>,
    // Destination size, bottom-level copies (job, range), and top levels
    // whose heap views must be refreshed by `shown_built`.
    sizes: Vec<u64>,
    writes: Vec<(usize, Arc<Range>)>,
    tops: Vec<(u64, ID3D12Resource, u64, Option<Arc<Span>>, Option<Arc<Holds>>)>,
}

thread_local! {
    static BUILD_LISTS: std::cell::Cell<BuildLists> = Default::default();
}

/// [`record`] on the host list `l`; whether a pass of ours ran.
fn record_jobs(ready: &Ready, l: &HostList, mut jobs: Vec<Job>) -> bool {
    let _pass = l.pass_own(crate::gpuprof::STRUCTURES);
    let l4 = &l.list7();
    place_transforms(l, &mut jobs);
    if jobs.is_empty() {
        return false;
    }
    // What each update finds of the structure it updates in place, before the call records
    // anything ([`standing`]): its kept indices, which the update takes and decodes none
    // ([`Kept`]), and whether it is given a compacted size ([`takes_size`]; `sized`: the
    // structures of the call that are).
    let mut sized = 0u32;
    {
        let m = map_read();
        for i in 0..jobs.len() {
            let s = standing(m.as_ref(), &jobs, i);
            if takes_size(jobs[i].flags, s.map(|s| s.compactable), !jobs[i].posts.is_empty()) {
                sized += 1;
            }
            let kept = s.and_then(|s| s.indices.clone()).filter(|k| k.takes(&jobs[i].decodes));
            jobs[i].kept = kept;
        }
    }
    for job in &mut jobs {
        let Some(kept) = &job.kept else { continue };
        for &(g, at, ..) in &kept.at {
            job.geometries[g].Anonymous.Triangles.IndexBuffer = at;
        }
        l.keep(&kept.resource);
    }
    // A bottom level that takes updates and took no kept indices ([`keeps`]) decodes its indices
    // into a buffer of their own, kept with the structures for their updates; the call's other
    // decoded indices ([`decoded_indices`]) and its positions (12 bytes a vertex) go in one
    // buffer only the list holds. In each, one decode for each distinct input
    // ([`decode_plan`]); in the call's, indices first.
    let index_key = |&(_, source, n, swap): &(usize, (u64, u64), u32, bool)| DecodeKey::Indices(source, n, swap);
    let (keeping, mut own_plan) = decode_plan(jobs.iter().filter(|j| keeps(j)).flat_map(|j| j.decodes.iter().map(index_key)));
    let own = (keeping > 0).then(|| buffer(keeping, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)).flatten();
    // (without that buffer nothing is kept: the call's buffer has those indices too)
    let in_call = |j: &Job| j.kept.is_none() && !(own.is_some() && keeps(j));
    let indices = jobs.iter().filter(|j| in_call(j)).flat_map(|j| j.decodes.iter().map(index_key));
    let positions =
        jobs.iter().flat_map(|j| j.positions.iter().map(|&(_, source, n, stride)| DecodeKey::Positions(source, n, stride)));
    let (decoded, plan) = decode_plan(indices.chain(positions));
    let out = (decoded > 0).then(|| transient(decoded)).flatten();
    if decoded > 0 && out.is_none() {
        // No buffer: the structures with indices or quantised positions to decode in it get none.
        jobs.retain(|j| {
            if (!in_call(j) || j.decodes.is_empty()) && j.positions.is_empty() {
                return true;
            }
            let old = refused_at(j.dest);
            drop(old);
            false
        });
        // (the kept buffer's plan counted the jobs taken out: made again for those left)
        own_plan = decode_plan(jobs.iter().filter(|j| keeps(j)).flat_map(|j| j.decodes.iter().map(index_key))).1;
    }
    let mut offsets = plan.into_iter();
    // The kept buffer's offsets: one per decode of the jobs that keep, in their order.
    let mut own_offsets = own_plan.into_iter();
    let mut passes = false;
    let BuildLists {
        mut written, mut tables, mut arrays_written, mut barriers, mut descs,
        mut scratch_at, mut sizes, mut writes, mut tops,
    } = BUILD_LISTS.take();
    // SAFETY: live buffers.
    let (call_base, own_base) = unsafe {
        (out.as_ref().map(|o| o.GetGPUVirtualAddress()), own.as_ref().map(|o| o.GetGPUVirtualAddress()))
    };
    // Whether nothing the title's shaders wrote on this list is still running where our passes
    // begin ([`after_title_writes`]). So it is for a call that follows builds still owed their
    // wait: every list call of the title's settles that wait first (`crate::list::host_list`),
    // so none was recorded since the wait of the first call of that run.
    let mut waited = l.rt_owed.load(Ordering::Relaxed);
    // The jobs whose kept indices are the standing structure's, not decoded below.
    let took: Vec<bool> = jobs.iter().map(|j| j.kept.is_some()).collect();
    if jobs.iter().any(|j| j.kept.is_none() && !j.decodes.is_empty()) {
        ready.decode.bind(l);
        after_title_writes(l, &mut waited);
        passes = true;
    }
    for job in &mut jobs {
        if job.kept.is_some() || job.decodes.is_empty() {
            continue;
        }
        let keep = own_base.filter(|_| keeps(job));
        let mut kept_at = Vec::new();
        for &(g, (source, bias), triangles, swap) in &job.decodes {
            let (to, first) = match keep {
                Some(base) => {
                    let (at, first) = own_offsets.next().expect("one offset per kept decode");
                    kept_at.push((g, base + at, triangles, swap));
                    (base + at, first)
                }
                None => {
                    // (the call's buffer: made, or the job was taken out above)
                    let Some(base) = call_base else { break };
                    let (at, first) = offsets.next().expect("one offset per decode");
                    (base + at, first)
                }
            };
            if first {
                // SAFETY: an open list, live buffers (the copy is held by the list).
                unsafe {
                    let constants = [triangles, u32::from(swap), bias as u32, 0];
                    l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list().SetComputeRootShaderResourceView(1, source);
                    l.list().SetComputeRootUnorderedAccessView(2, to);
                    l.list().Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                }
            }
            job.geometries[g].Anonymous.Triangles.IndexBuffer = to;
        }
        if keep.is_some()
            && let Some(resource) = &own
        {
            job.kept = Some(Arc::new(Kept { resource: resource.clone(), at: kept_at }));
        }
    }
    if let Some(base) = call_base {
        if jobs.iter().any(|j| !j.positions.is_empty()) {
            ready.positions.bind(l);
            after_title_writes(l, &mut waited);
        }
        for job in &mut jobs {
            for &(g, (source, bias), vertices, stride) in &job.positions {
                let (at, first) = offsets.next().expect("one offset per decode");
                if !first {
                    job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = base + at;
                    continue;
                }
                // SAFETY: an open list, live buffers (the copy is held by the list).
                unsafe {
                    let constants = [vertices, stride, bias as u32, 0];
                    l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list().SetComputeRootShaderResourceView(1, source);
                    l.list().SetComputeRootUnorderedAccessView(2, base + at);
                    l.list().Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                    job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = base + at;
                }
            }
        }
        passes = true;
    }
    // (the call's buffer: held by the list through its last submission; the kept indices' buffer
    // is kept with the structures too)
    if let Some(out) = out {
        written.push((*out).clone());
        l.hold(Box::new(out));
    }
    if let Some(own) = own {
        l.keep(&own);
        written.push(own);
    }
    // Top levels: the instances with host addresses, and each instance's copy in the top
    // level's instance array. Entries stay in job-index order for the cursor below.
    // The table and offset views stay bound while the snapshot is current.
    let mut bound_table = 0;
    // The instances pass is bound at the first top level that runs it: nothing between its
    // dispatches sets another root signature or pipeline.
    // What is left of the last instances' buffer (its next card address and bytes): the call's
    // top levels write their instances one after another in a buffer while they fit.
    let mut space = (0u64, 0u64);
    for (k, job) in jobs.iter_mut().enumerate() {
        // (an empty top level has its array too: a list recorded while it was empty binds it, and
        // may run after a build with instances)
        if job.top {
            job.array = instance_array(job);
        }
        let Some((source, bias)) = job.instances else { continue };
        let Some(array) = job.array.clone() else {
            // No room for its instance array: the top level gets no host structure.
            continue;
        };
        let live = live();
        let Some(upload) = live.upload.get_or_init(|| live.upload()) else { continue };
        let bytes = (u64::from(job.count) * 64).max(256).next_multiple_of(256);
        if space.1 < bytes {
            let Some(fresh) = transient(bytes) else { continue };
            // SAFETY: a live buffer.
            space = (unsafe { fresh.GetGPUVirtualAddress() }, fresh.len);
            written.push((*fresh).clone());
            l.hold(Box::new(fresh));
        }
        let out = space.0;
        space = (space.0 + bytes, space.1 - bytes);
        if bound_table != upload.table {
            if bound_table == 0 {
                ready.copies.instances.bind(l);
            }
            l.hold(Box::new(live.clone()));
            // SAFETY: this list holds the immutable upload through reset.
            unsafe {
                l4.SetComputeRootShaderResourceView(2, upload.table);
                l4.SetComputeRootShaderResourceView(3, upload.offsets);
            }
            bound_table = upload.table;
        }
        l.hold(Box::new(array.clone()));
        let array_gpu = ready.copies.gpu + array.at;
        // The array may be written again in place: after any dispatch on this list that read
        // it. Before the first dispatch here, and before one whose array a dispatch here wrote
        // already; the others write arrays of their own and read none. The first of our passes
        // waits for the title's writes too, on all resources: that wait is this one as well.
        let again = arrays_written.iter().any(|a| Arc::ptr_eq(a, &array));
        let order = (arrays_written.is_empty() || again) && !after_title_writes(l, &mut waited);
        if !again {
            arrays_written.push(array.clone());
        }
        // SAFETY: an open list, live buffers.
        unsafe {
            let constants = [job.count, live.entries, bias, 0];
            l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list().SetComputeRootShaderResourceView(1, source - u64::from(bias));
            l.list().SetComputeRootUnorderedAccessView(4, out);
            l.list().SetComputeRootUnorderedAccessView(5, array_gpu);
            if order {
                l.list().ResourceBarrier(&[uav_barrier_for(&ready.copies._pool)]);
            }
            l.list().Dispatch(job.count.div_ceil(64), 1, 1);
        }
        passes = true;
        tables.push((k, (out, live.holds.clone())));
    }
    if !written.is_empty() {
        barriers.reserve(written.len() + 1);
        // (the pool: the instance arrays written above; a call of bottom levels alone wrote
        // none of it)
        if !tables.is_empty() {
            barriers.push(uav_barrier_for(&ready.copies._pool));
        }
        barriers.extend(written.iter().map(|w| {
            transition(w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
        }));
        // SAFETY: an open list, live buffers in unordered access.
        unsafe { l.list().ResourceBarrier(&barriers) };
    }
    // The builds.
    // Each build's scratch: the title's (a host address) or a range of the layer's buffer (an
    // offset in it, for a rehydrate or a bottom-level update made a full build), and the bytes
    // the build needs of it.
    let mut scratch_len = 0u64;
    // The bytes of it given to bottom-level updates made full builds.
    let mut rebuild_len = 0u64;
    // A qword of the call's post-build buffer for each structure given its compacted size
    // ([`takes_size`]; one counted for a structure skipped below stays unused).
    let post = (sized > 0).then(|| post_build(u64::from(sized))).flatten();
    let mut slots = 0u32;
    // The rehydrates' structures to keep for reuse ([`SHARED`]), and the flag of this list's run.
    let mut to_keep: Vec<(blake3::Hash, Shared)> = Vec::new();
    let mut ran: Option<Arc<std::sync::atomic::AtomicBool>> = None;
    {
        let mut table_cursor = 0;
        for (k, job) in jobs.iter_mut().enumerate() {
            let instances = next_indexed(&tables, &mut table_cursor, k);
            if job.top && job.count > 0 && job.array.is_none() {
                // No room for its instance array.
                let old = refused_at(job.dest);
                drop(old);
                continue;
            }
            if job.top && job.count > 0 && instances.is_none() {
                let old = refused_at(job.dest);
                drop(old);
                continue;
            }
            // The structure mapped there now (its level, whether it takes updates, its size,
            // buffer and address, its range of a slab, its copy's length): the map is not
            // locked over the host's calls below.
            let mapped = map_read().as_ref().and_then(|m| m.get(&job.dest)).map(|s| {
                (
                    s.top,
                    s.updatable,
                    s.size,
                    s.resource.clone(),
                    s.gpu,
                    s.lease.clone(),
                    s.range.as_ref().map(|r| r.len),
                    s.compactable,
                    s.flags,
                    s.shared,
                )
            });
            let mapped_copy = mapped.as_ref().and_then(|s| Some((s.4, s.6?)));
            let mut flags = job.flags;
            let update = flags & 0x20 != 0;
            // An update runs with the flags its structure was built with: D3D12 requires an
            // update to repeat its build's flags, and with others what the card does is
            // undefined. The title's own updates repeat them; a structure the layer built from
            // other inputs than the title's update names (a rehydrate's, from the stored
            // descriptions) is where the two differ. The sizes are then those of the build's
            // flags too.
            let mut info = job.info;
            match mapped.as_ref().filter(|s| update && s.0 == job.top && s.1) {
                Some(s) => {
                    if s.8 != flags & !0x20 {
                        let stand_in = if job.top && job.count > 0 { ready.empty_gpu } else { 0 };
                        info = prebuild_info(
                            &ready.device,
                            &host_inputs(job.top, s.8, job.count, &job.geometries, stand_in),
                        );
                    }
                    flags = s.8 | 0x20;
                }
                None => flags &= !0x20,
            }
            let instance_descs = instances.map_or(0, |t| t.0);
            let inputs = host_inputs(job.top, flags, job.count, &job.geometries, instance_descs);
            let updating = flags & 0x20 != 0;
            // An update leaves its structure as compactable as it was (a compacted one is not
            // compacted again, [`copied`]) unless the title asks its size; it is given a size
            // only then ([`takes_size`]), and only while the call's buffer has a qword left
            // (the map may have changed since they were counted).
            let was = mapped.as_ref().filter(|_| updating).map(|s| s.7);
            let compactable = takes_size(flags, was, !job.posts.is_empty());
            let sized_here = compactable && slots < sized;
            // (buffer, address, the structure's range of a slab) it is built into. One the
            // title allocated: at its destination, in its block ([`placed`]), the console's
            // structure the same bytes; an update is in place there. A rehydrate's (a prebuilt
            // structure, [`Lease`]): into the mapped one's range where that is one and large
            // enough (the console's rehydrate is in place too, at the same address), else into
            // a new range, and the mapped one's goes back when the new one replaces it.
            // A bottom level whose build here writes more than the bytes the title gave its
            // destination is built in a range of a slab instead, under its name: an update the
            // structure there no longer takes is a full build, larger than the compacted
            // structure's range it stands in. Refused, as it was, it was refused again at
            // every update the title sent (it only updates that structure from then on), and
            // the object stayed out of ray tracing until the title built it anew.
            let block = job.block.clone().filter(|_| {
                let full = info.ResultDataMaxSizeInBytes;
                let writes = if updating { mapped.as_ref().map_or(full, |s| s.2) } else { full };
                job.top || writes <= job.span.as_ref().map_or(job.range, |s| s.1.min(job.range))
            });
            let in_block = block.is_some();
            let placed = match &block {
                Some(block) => Some((block.clone(), job.dest, None)),
                None => match mapped.filter(|s| s.0 == job.top && s.2 >= info.ResultDataMaxSizeInBytes && s.5.is_some() && !s.9) {
                    Some(s) => {
                        Some((s.3, s.4, s.5))
                    }
                    None => Lease::take(info.ResultDataMaxSizeInBytes)
                        .map(|l| (l.resource.clone(), l.gpu, Some(Arc::new(l)))),
                },
            };
            // A bottom level's copy: its bytes and triangles. Where the structure mapped there
            // has no copy of that length at this address, a range for it is taken here, before
            // the map's lock ([`allocate`] may map memory), and used below only if the
            // structure there has no such copy still.
            let copy = (!job.top).then(|| copy_len(&job.geometries));
            let mut early = match (&placed, copy) {
                (Some((_, gpu, _)), Some((len, triangles)))
                    if triangles > 0 && !mapped_copy.is_some_and(|(g, l)| g == *gpu && l >= len) =>
                {
                    Some(allocate(len))
                }
                _ => None,
            };
            // A structure taken out or replaced below: dropped after the map's lock, as are an
            // unused early range and the guard.
            let _ended: Option<Structure>;
            let mut m = map();
            let m = m.get_or_insert_with(BTreeMap::new);
            let Some((resource, gpu, lease)) = placed else {
                _ended = refused(m, job.dest);
                continue;
            };
            // The structure there now: the map does not change before `put` below.
            let current = m.get(&job.dest);
            // The update and its kept indices were chosen from the map before this lock, and a
            // title thread may have taken out or replaced the structure since ([`released`]):
            // an update of one no longer there, or with indices not its own, is undefined on
            // the card. Refused (the title's next build makes it again). Not a full build, whose
            // kept indices are its own, decoded in this call: refused, a mesh that takes updates
            // (a car's body) was never in the ray-traced scene.
            if updating
                && !current.is_some_and(|s| {
                    s.top == job.top
                        && s.updatable
                        && s.gpu == gpu
                        && (!took[k]
                            || job.kept.as_ref().zip(s.indices.as_ref()).is_some_and(|(k, i)| Arc::ptr_eq(k, i)))
                })
            {
                _ended = refused(m, job.dest);
                continue;
            }
            // A build writes no more than the bytes the title gave its destination and, in a
            // reserved block, the span taken at the call ([`built`]): an update the structure
            // there no longer takes is a full build here, larger than a compacted structure's
            // range, and written there it runs over the structures packed after it (the next
            // top-level build then reads garbage: a device lost). A bottom level's was taken to
            // a slab above; a top level's, and one the map changed under since, is refused as
            // a structure larger than its range. (A rehydrate's has no block: its range of a
            // slab is taken for it.)
            if in_block {
                let full = info.ResultDataMaxSizeInBytes;
                let writes = if updating { current.map_or(full, |s| s.size) } else { full };
                if writes > job.span.as_ref().map_or(job.range, |s| s.1.min(job.range)) {
                    _ended = refused(m, job.dest);
                    continue;
                }
            }
            let need = if updating { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
            // A bottom level's update the layer makes a full build (no structure to update, or
            // one that takes none) needs the full build's scratch, more than the title gave it:
            // the layer's own, at most [`REBUILD_MOST`] a build and [`REBUILD_CALL`] a call.
            // Refused, its object lost its ray-traced shadow at every update the title sent.
            let rebuilt = !job.top && job.flags & 0x20 != 0 && !updating;
            let own_len = need.max(1).next_multiple_of(256);
            let own = rebuilt && own_len <= REBUILD_MOST && rebuild_len + own_len <= REBUILD_CALL;
            match job.scratch {
                Some((_, range)) if need > range && own => {
                    let len = own_len;
                    rebuild_len += len;
                    scratch_at.push(Err((scratch_len, len)));
                    scratch_len += len;
                }
                Some((_, range)) if need > range => {
                    _ended = refused(m, job.dest);
                    continue;
                }
                Some((at, _)) => scratch_at.push(Ok((at, need.max(1)))),
                None => {
                    let len = need.max(1).next_multiple_of(256);
                    scratch_at.push(Err((scratch_len, len)));
                    scratch_len += len;
                }
            }
            // (a range of a slab keeps its size; an update keeps the structure's)
            let size = match &lease {
                Some(l) => l.len,
                None if updating => current.map_or(info.ResultDataMaxSizeInBytes, |s| s.size),
                None => info.ResultDataMaxSizeInBytes,
            };
            l.keep(&resource);
            // (the span of its destination's bytes: only for one built there)
            let span = job.span.as_ref().filter(|_| in_block).map(|s| s.0.clone());
            keep_span(l, &span);
            // (a prebuilt structure's range: not handed out again before this list has run,
            // should its memory be taken back first)
            if let Some(lease) = &lease {
                l.hold(Box::new(lease.clone()));
            }
            let holds = instances.map(|t| t.1.clone());
            if let Some(h) = &holds {
                keep_holds(l, h);
                // (a top level's build reads the bottom levels its instances name)
                l.structure_reach(&h.under);
            }
            // A bottom level's copy: in its own range again where its structure is built in
            // place (an update always is) and the range is large enough, else in a new one. A
            // top level built before keeps the range it was built with, so a structure built
            // in place whose copy moved is read through its old copy until the next top-level
            // build: positions of before, bounded by that copy's own counts.
            let range = match copy {
                None => job.array.clone(),
                Some((len, triangles)) => {
                    let own = current
                        .filter(|s| s.gpu == gpu)
                        .and_then(|s| s.range.clone())
                        .filter(|r| r.len >= len);
                    let range = if triangles == 0 {
                        None
                    } else if let Some(own) = own {
                        Some(own)
                    } else if let Some(early) = early.take() {
                        early
                    } else {
                        allocate(len)
                    };
                    if let Some(r) = &range {
                        writes.push((k, r.clone()));
                    }
                    range
                }
            };
            // What the build writes, for the order between the host queues: the structure and
            // its positions' copy (a top level's instance array).
            l.structure_write(gpu, size);
            if let Some(r) = &range {
                l.structure_write(ready.copies.gpu + r.at, r.len);
            }
            // Its compacted size's qword.
            let slot = post.as_ref().filter(|_| sized_here).map(|p| {
                slots += 1;
                (p.clone(), slots - 1)
            });
            let at = slot.as_ref().map(|s| s.1);
            if job.top {
                tops.push((job.dest, resource.clone(), gpu, span.clone(), holds.clone()));
            }
            sizes.push(size.max(1));
            // (an update keeps the full build's qword of the structure it updates, and its own
            // is its newest update's, [`Structure::compacted_size`])
            let (compacted, updated) =
                if updating { (current.and_then(|s| s.compacted.clone()), slot) } else { (slot, None) };
            // A rehydrate's kept for reuse once the builds are recorded ([`remember`]).
            let keep = job.key.zip(lease.clone()).zip(range.clone()).map(|((key, lease), range)| {
                let triangles = job.decodes.iter().map(|d| u64::from(d.2)).sum();
                let ran = ran.get_or_insert_with(Default::default).clone();
                let flags = flags & !0x20;
                (key, Shared { resource: resource.clone(), gpu, size, lease, range, flags, triangles, ran })
            });
            let shared = keep.is_some();
            to_keep.extend(keep);
            _ended = put_on(
                l,
                m,
                job.dest,
                Structure {
                    resource,
                    gpu,
                    size,
                    lease,
                    span,
                    top: job.top,
                    // Not with decoded positions: a garbage vertex is written as NaN (an inactive
                    // triangle) on the card, and an update must keep its build's active triangles.
                    updatable: flags & 0x1 != 0 && job.positions.is_empty(),
                    flags: flags & !0x20,
                    holds,
                    range,
                    compactable,
                    compacted,
                    updated,
                    indices: job.kept.clone(),
                    shared,
                },
            );
            descs.push((
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: if updating { gpu } else { 0 },
                    ScratchAccelerationStructureData: 0,
                },
                k,
                at,
            ));
        }
    }
    if descs.is_empty() {
        return passes;
    }
    let scratch = if scratch_len == 0 {
        None
    } else {
        let Some(scratch) = transient(scratch_len) else {
            // The structures stay mapped but unbuilt this time: they are taken out (and dropped
            // after the map's lock).
            let mut ended = Vec::new();
            let mut m = map();
            for (_, k, _) in &descs {
                ended.extend(m.as_mut().and_then(|m| gone(m, jobs[*k].dest)));
            }
            return passes;
        };
        Some(scratch)
    };
    // SAFETY: a live buffer.
    let base = scratch.as_ref().map_or(0, |s| unsafe { s.GetGPUVirtualAddress() });
    // A call of one level alone, whose builds read nothing another of them writes: the memory
    // they write (destination and scratch), for the calls that follow it on the list
    // ([`Owed`]).
    let top = !tops.is_empty();
    let apart = (!top || tops.len() == descs.len()).then(|| {
        let mut ranges = Vec::with_capacity(descs.len() * 2);
        for (((desc, _, _), at), &size) in descs.iter().zip(&scratch_at).zip(&sizes) {
            let (scratch, len) = match *at {
                Ok((title, len)) => (title, len),
                Err((offset, len)) => (base + offset, len),
            };
            ranges.push((scratch, scratch.saturating_add(len)));
            ranges.push((desc.DestAccelerationStructureData, desc.DestAccelerationStructureData.saturating_add(size)));
        }
        merged(&mut ranges);
        ranges
    });
    let joined = apart.as_ref().is_some_and(|ranges| joins(l, top, ranges));
    // One barrier for the builds and the copies of the positions: both read what shaders
    // wrote earlier on this list (skinned vertices), and a copy written again in place may
    // have been read by a dispatch before it. Not for a call that joins the one before it:
    // nothing but that call's work was recorded since its barrier. The wait owed for
    // earlier builds that this call does not join is that barrier too. (The post-build
    // buffer is new, in the common state, and written from there as any buffer may be.)
    if !joined && !settle(l) {
        // SAFETY: an open list.
        unsafe { l4.ResourceBarrier(&[uav_barrier()]) };
    }
    // The copies of the positions, from what the builds read.
    if !writes.is_empty() {
        write_copies(&ready.copies, l, &jobs, &writes);
        passes = true;
    }
    // SAFETY: an open list; the structures, scratch and inputs live while the list holds
    // them; the geometry descriptions live through the calls.
    unsafe {
        // (the post-build buffer's GPU address: a live buffer)
        let post_gpu = post.as_ref().map_or(0, |p| p.resource.GetGPUVirtualAddress());
        for ((desc, _, slot), at) in descs.iter_mut().zip(&scratch_at) {
            desc.ScratchAccelerationStructureData = match *at {
                Ok((title, _)) => title,
                Err((offset, _)) => base + offset,
            };
            let info = slot.map(|s| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: post_gpu + 8 * u64::from(s),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            });
            l4.BuildRaytracingAccelerationStructure(desc, info.as_ref().map(std::slice::from_ref));
        }
        // What reads the builds waits for them: at once, or, after a call of one level
        // alone, where the list next records anything else ([`Owed`]).
        match apart {
            Some(ranges) => owe(l, top, ranges, joined),
            None => after_builds(l),
        }
    }
    for (dest, resource, gpu, span, holds) in &tops {
        shown_built(l, *dest, resource, *gpu, span, holds);
    }
    remember(l, to_keep);
    give_sizes(l, post.as_ref(), &jobs, &descs);
    if let Some(scratch) = scratch {
        l.hold(Box::new(scratch));
    }
    tops.clear();
    writes.clear();
    sizes.clear();
    scratch_at.clear();
    descs.clear();
    barriers.clear();
    arrays_written.clear();
    tables.clear();
    written.clear();
    BUILD_LISTS.set(BuildLists { written, tables, arrays_written, barriers, descs, scratch_at, sizes, writes, tops });
    passes
}

/// The layer's scratch a bottom-level update made a full build takes at most ([`record_jobs`]),
/// and all such builds of one call together.
const REBUILD_MOST: u64 = 16 << 20;
const REBUILD_CALL: u64 = 64 << 20;

/// D3D12's (and the title's build descriptions') `ALLOW_COMPACTION` build flag.
const ALLOW_COMPACTION: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;

/// The structure job `index` of `jobs` updates in place, from the map `m` before the call
/// records them: the one at an update's destination that takes it (its level, built with
/// `ALLOW_UPDATE`). `None` for a full build, and for a job whose destination an earlier job
/// of the call builds (that one's structure is not made yet).
fn standing<'a>(m: Option<&'a BTreeMap<u64, Structure>>, jobs: &[Job], index: usize) -> Option<&'a Structure> {
    let j = &jobs[index];
    if j.flags & 0x20 == 0 || jobs[..index].iter().any(|earlier| earlier.dest == j.dest) {
        return None;
    }
    m?.get(&j.dest).filter(|s| s.top == j.top && s.updatable)
}

/// Whether `j` decodes its packed indices into the buffer kept with its structure ([`Kept`]):
/// a bottom level built with `ALLOW_UPDATE` that took none from the structure it updates and
/// decodes no positions (such a structure is never updated in place).
fn keeps(j: &Job) -> bool {
    j.kept.is_none() && !j.top && j.flags & 0x1 != 0 && !j.decodes.is_empty() && j.positions.is_empty()
}

/// Whether a build with `flags` is given its compacted size (D3D12 post-build information,
/// a qword of the call's [`PostBuild`]): built with `ALLOW_COMPACTION`, and, for an update
/// (`standing`: whether the structure it updates may still be compacted), only while that
/// structure may be compacted, whose copy reads its newest size
/// ([`Structure::compacted_size`]), or where the title asks. A compacted structure the title
/// updates every frame asks nothing: each size written for it was a query on the card for no
/// reader.
fn takes_size(flags: u32, standing: Option<bool>, asked: bool) -> bool {
    flags & ALLOW_COMPACTION != 0 && (standing.unwrap_or(true) || asked)
}

/// A [`PostBuild`] of `qwords` qwords, zeroed; `None` when it cannot be
/// made, and then the call's structures have no compacted size.
fn post_build(qwords: u64) -> Option<Arc<PostBuild>> {
    let (resource, data) = host()?.shared_scratch(qwords * 8)?;
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, qwords as usize * 8) };
    Some(Arc::new(PostBuild { resource, data }))
}

/// After the builds of [`record_jobs`] on `l` (their post-build information
/// written into `post`, in unordered access), each title ask for a compacted size of a
/// structure built here is answered: the qword copied from `post` into the host copy of the
/// title's destination, declared written, so that the layer puts it back into title memory
/// after the submission, where the title reads it (`gbuf_readback_size_qword_then_alloc_q`,
/// two BVH frames later). As a title copy into that memory is (`list.rs` `copy_owned`): a
/// buffer object there leaves its class first; a destination whose copy is the GPU's own
/// memory, or that has no copy, is not answered.
fn give_sizes(
    l: &HostList,
    post: Option<&Arc<PostBuild>>,
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<u32>)],
) {
    if let Some(post) = post {
        l.keep(&post.resource);
    }
    // Whether a size was copied on the card: only then is the buffer moved to the copy's
    // state behind the builds (and the wait they may still be owed made first), and the
    // copies waited for. A size stored by the CPU once the list has run needs neither.
    let mut copied = false;
    // The buffers the sizes were copied into, each once: what is waited for after the
    // copies (before, a wait on every resource).
    let mut written: Vec<ID3D12Resource> = Vec::new();
    for (_, k, slot) in descs {
        let job = &jobs[*k];
        if job.posts.is_empty() {
            continue;
        }
        // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be made.
        let (Some(post), Some(slot)) = (post, slot) else { continue };
        for &dest in &job.posts {
            // At a piece's address (`crate::pieces`): not memory; refused.
            if crate::pieces::holds(dest) {
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            // The destination is a slot of the title's staging buffer, memory the GPU owns
            // (the write-combined heap): the size is stored there when the list has run, and
            // the slot remembers its answer for the title's own copy of it into the entry's
            // readback buffer ([`size_copied`]), which is what its CPU reads.
            if crate::regions::owned(dest as usize, 8) {
                let from = post.data as usize + 8 * *slot as usize;
                l.defer_write(dest as *mut u8, crate::queue::Written::Mapped(from), 8);
                SLOTS.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, (post.clone(), from));
                continue;
            }
            let Some(copy) = crate::shadow::find(dest, 8).filter(|c| c.left(dest) >= 8 && !c.owned() && !c.uploaded())
            else {
                continue;
            };
            if !copied {
                copied = true;
                settle(l);
                // SAFETY: an open list; the buffer was written by this list's builds, which
                // their wait (recorded after them or by `settle` just above) is behind: no
                // second wait on every resource with the transition.
                unsafe {
                    l.list().ResourceBarrier(&[transition(
                        &post.resource,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                }
            }
            copy.refresh(l, dest, 8);
            copy.gpu_writes(l, dest, 8);
            // SAFETY: an open list; both buffers live while the list holds them (the copy is
            // kept by its refresh).
            unsafe { l.list().CopyBufferRegion(&copy.buffer, copy.offset(dest), &post.resource, 8 * u64::from(*slot), 8) };
            if !written.iter().any(|w| w.as_raw() == copy.buffer.as_raw()) {
                written.push(copy.buffer.clone());
            }
        }
    }
    if !written.is_empty() {
        let waits: Vec<_> = written.iter().map(|w| uav_barrier_for(w)).collect();
        // SAFETY: an open list; the buffers live while the list holds them.
        unsafe { l.list().ResourceBarrier(&waits) };
    }
}

/// The builds a list recorded last, of one level alone, whose closing wait is still owed
/// (`HostList::rt_owed`): the level, and the memory they write (destinations and scratch),
/// in order and apart. The title sends its builds in calls of a few structures one after the
/// other, with a barrier of its own only where it uses its scratch again; a wait of ours
/// around each call made the card finish one call's builds before it began the next's. A
/// call of the same level that follows with nothing recorded between, and that writes none
/// of that memory, joins them: no wait before it, and one wait for all of them where the
/// list next records anything else ([`settle`]: at its next title call, at a copy of a
/// structure, at a size copied on the card, or at its close).
#[derive(Default)]
pub(crate) struct Owed {
    top: bool,
    ranges: Vec<(u64, u64)>,
}

/// `ranges` in order, those that meet made one.
fn merged(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    let mut kept = 0;
    for i in 1..ranges.len() {
        if ranges[i].0 <= ranges[kept].1 {
            ranges[kept].1 = ranges[kept].1.max(ranges[i].1);
        } else {
            kept += 1;
            ranges[kept] = ranges[i];
        }
    }
    ranges.truncate(kept + 1);
}

/// Whether a call of level `top` that writes `ranges` ([`merged`]) joins the builds `l` owes
/// a wait for ([`Owed`]): then its ranges are theirs too.
fn joins(l: &HostList, top: bool, ranges: &[(u64, u64)]) -> bool {
    if !l.rt_owed.load(Ordering::Relaxed) {
        return false;
    }
    let mut owed = l.rt_run.lock().unwrap_or_else(|e| e.into_inner());
    let meets = |&(from, to): &(u64, u64)| {
        let i = owed.ranges.partition_point(|r| r.1 <= from);
        owed.ranges.get(i).is_some_and(|r| r.0 < to)
    };
    if owed.top != top || ranges.iter().any(meets) {
        return false;
    }
    owed.ranges.extend_from_slice(ranges);
    merged(&mut owed.ranges);
    true
}

/// The builds just recorded on `l`, of level `top`, writing `ranges`, are owed their wait
/// (`joined`: with those owed already, [`joins`]).
fn owe(l: &HostList, top: bool, ranges: Vec<(u64, u64)>, joined: bool) {
    if joined {
        return;
    }
    *l.rt_run.lock().unwrap_or_else(|e| e.into_inner()) = Owed { top, ranges };
    l.rt_owed.store(true, Ordering::Relaxed);
}

/// The wait `l` owes its last builds ([`Owed`]) is recorded, if it owes one (whether): what
/// follows reads what they wrote, or may.
pub(crate) fn settle(l: &HostList) -> bool {
    if !l.rt_owed.swap(false, Ordering::Relaxed) {
        return false;
    }
    after_builds(l);
    true
}

/// The first build's global UAV wait already ordered earlier title shaders.
/// Until settlement only our compute passes and builds (including size
/// writes) can add UAV or structure accesses. A structure copy settles
/// first and has its own barriers. Both host queues run DIRECT lists.
///
/// Keep the wait global through list close. Other lists in the submission
/// may read or replace a structure or its pool range. Scratch can be
/// reused as title buffer memory, including inputs, indirect arguments
/// or either side of a copy. No texture aliases it. Cross-queue ordering
/// remains with the submissions' structure and buffer dependencies.
fn after_builds(l: &HostList) {
    use crate::barriers::*;
    const BUILD: u32 = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    const COPY_AS: u32 = D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    const POST: u32 = D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32;
    const UAV_AS: u32 = ACCESS_UNORDERED_ACCESS
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;
    let wait = Global {
        sync: [
            BUILD | POST | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            BUILD | POST | COPY_AS | SYNC_ALL_SHADING | SYNC_COPY | SYNC_EXECUTE_INDIRECT
                | D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32 | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
        ],
        access: [
            UAV_AS,
            UAV_AS | ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32 | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32,
        ],
    };
    l.barrier_groups(&[wait], &[]);
}

/// Before the first of a call's own passes that run ahead of its builds (the decodes, the
/// instance pass): a wait on all resources, once a call (`waited`; whether it is recorded
/// here). Those passes read title memory that the title's shaders may have written just before
/// on this list (skinned positions, packed indices, instance descriptions), in buffers not
/// known here. With a wait on our own buffers alone, or none, the card may start the pass while
/// those writes are still running, and the pass reads a half-written mesh or instance.
fn after_title_writes(l: &HostList, waited: &mut bool) -> bool {
    if std::mem::replace(waited, true) {
        return false;
    }
    // SAFETY: an open list.
    unsafe { l.list().ResourceBarrier(&[uav_barrier()]) };
    true
}

/// Thread groups a pass of ours dispatches at most in x; its threads step by the threads
/// dispatched (D3D12's limit is 65535).
const MOST_GROUPS: u32 = 65535;

/// The instance counts the title asked top-level sizes for ([`prebuild`]): the host's size to
/// the largest count answered with it. The title sizes a top level's memory once, by a
/// prebuild of its capacity (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

fn top_asks() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The top levels' instance arrays by the structure's name, from its first build until the
/// title gives the memory at that name back ([`arrays_end`]). Taken with no other lock of this
/// module held but the pool's inside it.
static ARRAYS: Mutex<BTreeMap<u64, Arc<Range>>> = Mutex::new(BTreeMap::new());

fn arrays() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Range>>> {
    ARRAYS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the
/// top levels named there go (a list or record that holds one keeps it until it is reset or
/// replaced).
fn arrays_end(at: u64, len: u64) {
    let ended: Vec<Arc<Range>> = {
        let mut a = arrays();
        let names: Vec<u64> = a.range(at..at + len.max(1)).map(|(&n, _)| n).collect();
        names.into_iter().filter_map(|n| a.remove(&n)).collect()
    };
    drop(ended);
}

/// The range of top-level `job`'s instance array: one for the structure's name, at one place
/// from its first build on. The structure is built in place at its name, so a list recorded
/// before a build and run after it traces the new structure: the array it bound when it was
/// recorded ([`structure`]) must be the one that build writes, in the same list order. So the
/// array is made for every count the title can build there: the largest count it asked a
/// top-level size for that fits the range it gave the structure ([`TOP_ASKS`]: its capacity),
/// and no less than this build's. A build of more instances than the array holds gets a new
/// one at another place (none is expected: a list recorded before then reads the old one,
/// which is short of the new structure's instances). `None` when the pool has no room:
/// the top level gets no host structure.
fn instance_array(job: &Job) -> Option<Arc<Range>> {
    let len = u64::from(job.count) * 4;
    if let Some(r) = arrays().get(&job.dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    // (the title's arena entries take a lock of its own: with none of ours held)
    let given = range_at(job.dest).map_or(0, |r| r.1);
    let most = top_asks().range(..=given).map(|(_, &count)| count).max().unwrap_or(0);
    let made = allocate(u64::from(most.max(job.count)) * 4);
    match &made {
        Some(r) => {
            arrays().insert(job.dest, r.clone());
        }
        None => {
            let old = map().as_mut().and_then(|m| gone(m, job.dest));
            drop(old);
        }
    }
    made
}

/// Records [`TRIANGLES`] for each bottom level of `writes` (its job in `jobs`, its range):
/// one dispatch a geometry, from the geometry descriptions as the build takes them (the
/// decoded indices and positions in place of the console's formats).
fn write_copies(copies: &Copies, l: &HostList, jobs: &[Job], writes: &[(usize, Arc<Range>)]) {
    let list = l.list();
    // SAFETY: both pipelines use this signature and live with the pool.
    unsafe { list.SetComputeRootSignature(&copies.triangles.root) };
    let mut fast_bound = None;
    let mut views = [0u64; 4];
    let align = |a: u64| (a & !15, (a & 15) as u32);
    for (k, range) in writes {
        let job = &jobs[*k];
        let geometries = job.geometries.len() as u32;
        let mut first = 0u32;
        for (g, d) in job.geometries.iter().enumerate() {
            let triangles = triangles_of(d);
            // SAFETY: triangle descriptions (`geometry` makes only those).
            let t = unsafe { d.Anonymous.Triangles };
            let index_size = match t.IndexFormat {
                DXGI_FORMAT_R16_UINT => 2,
                DXGI_FORMAT_R32_UINT => 4,
                _ => 0,
            };
            // (a view nothing reads, where a geometry has no such buffer: the vertices', or the
            // pool's)
            let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { copies.gpu };
            let (vb, vbias) = align(any);
            let (ib, ibias) = align(if index_size != 0 && t.IndexBuffer != 0 { t.IndexBuffer } else { any });
            let (tf, tbias) = align(if t.Transform3x4 != 0 { t.Transform3x4 } else { any });
            let fast = t.VertexFormat == DXGI_FORMAT_R32G32B32_FLOAT && index_size == 2
                && t.Transform3x4 == 0 && vbias & 3 == 0 && t.VertexBuffer.StrideInBytes & 3 == 0;
            let groups = triangles.div_ceil(128).clamp(1, MOST_GROUPS);
            let constants = [
                triangles,
                first,
                g as u32,
                geometries,
                t.VertexFormat.0 as u32,
                t.VertexBuffer.StrideInBytes as u32,
                t.VertexCount,
                vbias,
                index_size,
                ibias,
                u32::from(t.Transform3x4 != 0),
                tbias,
                groups * 128,
                0,
                0,
                0,
            ];
            let output = copies.gpu + range.at;
            // SAFETY: an open list. All root addresses are nonzero and held
            // by the list or the pool. Changing PSO preserves the signature.
            unsafe {
                if fast_bound != Some(fast) {
                    list.SetPipelineState(if fast { &copies.triangles_f32_i16 } else { &copies.triangles.pso });
                    fast_bound = Some(fast);
                }
                list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                if vb != views[0] {
                    list.SetComputeRootShaderResourceView(1, vb);
                }
                if ib != views[1] {
                    list.SetComputeRootShaderResourceView(2, ib);
                }
                if tf != views[2] {
                    list.SetComputeRootShaderResourceView(3, tf);
                }
                if output != views[3] {
                    list.SetComputeRootUnorderedAccessView(4, output);
                }
                views = [vb, ib, tf, output];
                list.Dispatch(groups, 1, 1);
            }
            first += triangles;
        }
        l.hold(Box::new(range.clone()));
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed pointer; barrier does not release it (same as host::transition).
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

// ---- our passes ----

/// A compute pass of ours.
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pass {
    fn bind(&self, l: &HostList) {
        // SAFETY: an open list; the objects live as long as the process.
        unsafe {
            l.list().SetComputeRootSignature(&self.root);
            l.list().SetPipelineState(&self.pso);
        }
    }
}

/// Root parameters: `constants` constants at b0, then root SRVs and UAVs from register 0 each.
struct RootShape {
    constants: u32,
    srvs: u32,
    uavs: u32,
}

const DECODE_ROOT: RootShape = RootShape { constants: 4, srvs: 1, uavs: 1 };
/// [`INSTANCES`]: the copies' offsets beside the table (t2), the instance array (u1).
const INSTANCES_ROOT: RootShape = RootShape { constants: 4, srvs: 3, uavs: 2 };
const TRIANGLES_ROOT: RootShape = RootShape { constants: 16, srvs: 3, uavs: 1 };
const COPY_ROOT: RootShape = RootShape { constants: 4, srvs: 0, uavs: 1 };

/// One of our passes, `source` compiled for a root signature of `shape`.
fn pass(device: &ID3D12Device, what: &str, source: &str, shape: &RootShape) -> Option<Pass> {
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = crate::host::root_signature_from_params(device, &params).ok()?;
    match crate::host::compute_pipeline(device, source, &root) {
        Ok(pso) => Some(Pass { root, pso }),
        Err(e) => {
            tracing::warn!(what, error = %e, "host ray tracing: a pass of ours has no pipeline");
            None
        }
    }
}

/// The bytes [`DECODE`] writes for `triangles` triangles, on 256 bytes: 12 a pair.
fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// Every input of one decode in [`record_jobs`]: indices (source and bias, triangles, corner
/// swap) or positions (source and bias, vertices, stride). The sources are not written
/// between the decodes of one call, and the builds only read the outputs, so two decodes
/// with one key write the same bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum DecodeKey {
    Indices((u64, u64), u32, bool),
    Positions((u64, u64), u32, u32),
}

/// The decode buffer's bytes for `keys`, and per key, in order, its output's offset in the
/// buffer and whether it is the first with that key (the one decoded).
fn decode_plan(keys: impl Iterator<Item = DecodeKey>) -> (u64, Vec<(u64, bool)>) {
    let mut seen: crate::host::FastMap<DecodeKey, u64> = crate::host::FastMap::default();
    let mut bytes = 0;
    let mut plan = Vec::new();
    for key in keys {
        let size = match key {
            DecodeKey::Indices(_, n, _) => decoded_indices(n),
            DecodeKey::Positions(_, n, _) => (u64::from(n) * 12).next_multiple_of(256),
        };
        let mut first = false;
        let offset = *seen.entry(key).or_insert_with(|| {
            first = true;
            let at = bytes;
            bytes += size;
            at
        });
        plan.push((offset, first));
    }
    (bytes, plan)
}

/// The console's packed index buffer (DXGI format 53) as 16-bit
/// indices (R16_UINT, what the title's prebuilds are told; an index is one of the buffer's
/// 16-bit values), in triangle order, one pair of triangles a thread: the pair's six indices are
/// three whole dwords at 12 bytes a pair, so no two threads write one dword (a store to a
/// `RWByteAddressBuffer` is of dwords). The last pair of an odd count has a second triangle of
/// 0 0 0, past the build's index count. At `bias` bytes into t0: a 12-byte header (dword 0 bits
/// 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records, a dword per
/// triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a
/// block's base in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. A triangle
/// past the triangle dwords is 0 0 0. `swap`: corners 0 and 2 change places (the geometry's
/// stride bit 15).
const DECODE: &str = r"
cbuffer C : register(b0) { uint triangles; uint swap; uint bias; uint unused; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
uint u16at(uint o) {
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint2 rec = ib.Load2(bias + 12u + 16u * (tri >> 21));
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    return uint3(u16at(at + 2u * (base + c0)), u16at(at + 2u * (base + c1)), u16at(at + 2u * (base + c2)));
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    uint first = 12u + 16u * blocks;
    uint3 a = corners(2u * p, first, words);
    uint3 b = corners(2u * p + 1u, first, words);
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
";

/// Bytes of vertex format 16's header before the vertex buffer ([`POSITIONS`]).
const HEADER: u64 = 32;

/// The console's vertex format 16, a quantised position of 8 bytes, as the console's builder
/// decodes it (`LeafRehydration` block 404), written as R32G32B32_FLOAT
/// for every vertex of a geometry, one vertex a thread. [`HEADER`] bytes before the vertex
/// buffer (at `bias` bytes into t0): the offset (3 floats) and a mode dword, then the scale (3
/// floats) at -16. A vertex is two dwords d0, d1 at the stride's step: a = d0 bits 31:8, b = d1
/// bits 15:0 << 8 | d0 bits 7:0, c = d1 bits 31:16, as unsigned integers;
/// p = (a, b, c) * scale + offset per component. The mode orders p's components as x, y, z:
/// 0 (p2, p1, p0), 1 (p1, p2, p0), any other (p0, p1, p2). A position with a component that
/// is NaN, infinite or past [`SOUND_MOST`] (a header not written yet) is written as three
/// NaNs, which makes its triangles inactive.
const POSITIONS: &str = r"
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint unused; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 b = asuint(o) & 0x7FFFFFFFu;
    bool sound = b.x <= 0x501502F9u && b.y <= 0x501502F9u && b.z <= 0x501502F9u;
    outb.Store3(12u * v, sound ? asuint(o) : uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u));
}
";

/// The title's instance descriptions (64 bytes, the bottom level's title address at +56) with
/// that address replaced by its host structure's, found in the table of (title, host) pairs
/// sorted by title address, and with the flags byte (+55) cut to the four D3D12 instance flags
/// (the title's `rt_instance_flags_to_d3d12` can set 0xC0 there, which is no D3D12 flag). An instance whose structure is not there gets mask 0 and no
/// structure (it stays in its place, so instance indices do not move).
///
/// Beside the table, a dword an entry (t2), the pool
/// offset of the entry's copy or [`NONE`]; instance i's goes to dword i of the instance array
/// (u1), [`NONE`] for an instance that names no bottom level or one with no host structure.
const INSTANCES: &str = r"
cbuffer C : register(b0) { uint count; uint entries; uint bias; uint unused; };
ByteAddressBuffer src : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);
ByteAddressBuffer copies : register(t2);
RWByteAddressBuffer arrayb : register(u1);
bool before(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint lo = 0u;
        uint hi = entries;
        while (lo < hi) {
            uint mid = (lo + hi) / 2u;
            if (before(table.Load2(16u * mid), blas)) lo = mid + 1u; else hi = mid;
        }
        bool found = false;
        if (lo < entries) {
            uint2 k = table.Load2(16u * lo);
            found = k.x == blas.x && k.y == blas.y;
        }
        if (found) {
            d3.zw = table.Load2(16u * lo + 8u);
            copy = copies.Load(4u * lo);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
";

/// A bottom level's copy of its triangles' positions ([`Range`]), one geometry a dispatch,
/// from the inputs its build reads: vertices at `vbias` bytes into t0 (stride, count, the DXGI
/// format the build takes: the decoded format 16 is R32G32B32_FLOAT), indices at `ibias` into
/// t1 (2 or 4 bytes; 0: none, the vertices in threes), the Transform3x4 at `tbias` into t2
/// (when `transform`), into u0 from the range's start. A vertex is decoded as D3D12 reads it:
/// UNORM n / (2^b - 1), SNORM max(n / (2^(b-1) - 1), -1), a two-component format's z 0, a
/// fourth component not read. An index past the vertices reads the last vertex (a root view
/// has no bounds). Thread 0 writes the geometry's dword of the header (and the first
/// geometry's the count, the last's the total); the threads step by `threads`.
const TRIANGLES: &str = r"
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
// The common case compiles the same loop and tail with a single
// vertex and index format, without a transform.
#ifdef F32_I16
#define format 6u
#define index_size 2u
#define transform 0u
#endif
uint3 bytes3(uint a) {
    uint shift = (a & 3u) * 8u;
    uint w = vb.Load(a & ~3u) >> shift;
    if (shift > 8u) w |= vb.Load((a & ~3u) + 4u) << (32u - shift);
    return uint3(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u);
}
uint2 bytes2(uint a) {
    uint shift = (a & 3u) * 8u;
    uint w = vb.Load(a & ~3u) >> shift;
    if (shift == 24u) w |= vb.Load((a & ~3u) + 4u) << 8u;
    return uint2(w & 255u, (w >> 8u) & 255u);
}
uint3 halves3(uint a) {
    uint2 w = vb.Load2(a & ~3u);
    return (a & 2u) == 0u
        ? uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu)
        : uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
}
uint2 halves2(uint a) {
    uint w = vb.Load(a & ~3u);
    if ((a & 2u) != 0u) w = (w >> 16u) | (vb.Load((a & ~3u) + 4u) << 16u);
    return uint2(w & 0xFFFFu, w >> 16u);
}
float3 unorm16_3(uint3 h) { return float3(h) / 65535.0; }
float2 unorm16_2(uint2 h) { return float2(h) / 65535.0; }
float3 snorm16_3(uint3 h) { return max(float3(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float2 snorm16_2(uint2 h) { return max(float2(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float3 unorm8_3(uint3 b) { return float3(b) / 255.0; }
float2 unorm8_2(uint2 b) { return float2(b) / 255.0; }
float3 snorm8_3(uint3 b) { return max(float3(asint(b << 24u) >> 24) / 127.0, -1.0); }
float2 snorm8_2(uint2 b) { return max(float2(asint(b << 24u) >> 24) / 127.0, -1.0); }
float3 vertex(uint v) {
    uint a = vbias + stride * min(v, vertices - 1u);
    switch (format) {
        case 6u:  return asfloat(vb.Load3(a));
        case 10u: return f16tof32(halves3(a));
        case 34u: return float3(f16tof32(halves2(a)), 0.0);
        case 13u: return snorm16_3(halves3(a));
        case 37u: return float3(snorm16_2(halves2(a)), 0.0);
        case 11u: return unorm16_3(halves3(a));
        case 35u: return float3(unorm16_2(halves2(a)), 0.0);
        case 24u: {
            uint w = vb.Load(a);
            return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0;
        }
        case 28u: return unorm8_3(bytes3(a));
        case 31u: return snorm8_3(bytes3(a));
        case 49u: return float3(unorm8_2(bytes2(a)), 0.0);
        case 51u: return float3(snorm8_2(bytes2(a)), 0.0);
        default:  return float3(0.0, 0.0, 0.0);
    }
}
uint3 indices_of(uint t) {
    uint3 idx = uint3(3u * t, 3u * t + 1u, 3u * t + 2u);
    if (index_size == 2u) {
        uint a = ibias + 6u * t;
        uint2 w = ib.Load2(a & ~3u);
        idx = (a & 2u) == 0u
            ? uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu)
            : uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
    } else if (index_size == 4u) {
        idx = ib.Load3(ibias + 12u * t);
    }
    return idx;
}
float3 placed(float3 p, float4 r0, float4 r1, float4 r2) {
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
groupshared uint gs[128u * 9u];
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    uint area = 4u * (geometries + 2u);
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u && gid.x * 128u < triangles) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    for (uint base_t = gid.x * 128u; base_t < triangles; base_t += threads) {
        uint t = base_t + gtid.x;
        if (t < triangles) {
            uint3 idx = indices_of(t);
            float3 p0 = vertex(idx.x);
            float3 p1 = vertex(idx.y);
            float3 p2 = vertex(idx.z);
            if (transform != 0u) {
                p0 = placed(p0, r0, r1, r2);
                p1 = placed(p1, r0, r1, r2);
                p2 = placed(p2, r0, r1, r2);
            }
            uint dst = gtid.x * 9u;
            uint3 u0 = asuint(p0);
            uint3 u1 = asuint(p1);
            uint3 u2 = asuint(p2);
            gs[dst + 0u] = u0.x; gs[dst + 1u] = u0.y; gs[dst + 2u] = u0.z;
            gs[dst + 3u] = u1.x; gs[dst + 4u] = u1.y; gs[dst + 5u] = u1.z;
            gs[dst + 6u] = u2.x; gs[dst + 7u] = u2.y; gs[dst + 8u] = u2.z;
        }
        GroupMemoryBarrierWithGroupSync();
        uint n = min(128u, triangles - base_t);
        uint dwords = n * 9u;
        uint quads = dwords >> 2u;
        uint base_byte = area + 36u * (first + base_t);
        for (uint q = gtid.x; q < quads; q += 128u) {
            uint o = q * 4u;
            outb.Store4(base_byte + o * 4u, uint4(gs[o], gs[o + 1u], gs[o + 2u], gs[o + 3u]));
        }
        uint rem = dwords & 3u;
        if (gtid.x < rem) {
            uint o = quads * 4u + gtid.x;
            outb.Store(base_byte + o * 4u, gs[o]);
        }
        if (base_t + threads < triangles) {
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
";

/// A range of the pool copied to another: `quads` 16-byte units from byte `source` to byte
/// `dest` of u0, the threads stepping by `threads`.
const COPY: &str = r"
cbuffer C : register(b0) { uint source; uint dest; uint quads; uint threads; };
RWByteAddressBuffer pool : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint q = id.x; q < quads; q += threads) {
        pool.Store4(dest + 16u * q, pool.Load4(source + 16u * q));
    }
}
";
