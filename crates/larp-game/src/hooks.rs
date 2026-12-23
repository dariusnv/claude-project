//! The hooks we place in the title's own code, by build: where each
//! function is, what its first instructions are (the signature a detour
//! checks before it writes, and what it moves), and what the function
//! means to us. Offsets are for one exact executable.

/// A title function to detour.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what the detour's
    /// jump displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative
    /// operands.
    pub rip_relative: &'static [usize],
}

/// Streamed buffers on the card as pieces of the layer's buffers
/// (`larp_gpu` `pieces`, `apps/larp` `pieces.rs`): the title functions
/// that give a buffer object its GPU address or read one, replaced whole
/// (each with its first instructions, compared before the replacement's
/// jump is written over them), the loads of +0x18 as a GPU address
/// rewritten to read +0x38, and the title functions, globals and offsets the
/// replacements use.
#[derive(Debug, Clone, Copy)]
pub struct Pieces {
    /// `gbuf_create_resource(buf, init) -> byte`: the buffer's memory (its
    /// own allocation when `init` is null or its +0x10 is 0, with `init`'s
    /// +0 source of +8 bytes copied in), a resource object at its GPU
    /// address for a buffer that wants one, +0x18 the memory, +0x38 the GPU
    /// address or, for bind & 4, a constant-view record made from it.
    pub create: Function,
    /// `tex_lock(lock) -> byte`: points the lock at a texture's or a
    /// buffer's memory (`rage_tex_lock`: +0 the pointer, +8 and +0xC the
    /// pitches, +0x10 the resource to unmap, +0x18 the size, +0x30 the
    /// resource, +0x38 the subresource).
    pub lock: Function,
    /// `gctx_set_root_srv(context, address, size) -> size` and
    /// `cctx_set_root_srv`: store a root shader resource view's address and
    /// size in the recording context.
    pub graphics_root_view: Function,
    pub compute_root_view: Function,
    /// `xmem_bvh_title_geometry_from_drawable_q(out, geometry, opaque,
    /// own_format)`: a 48-byte ray-tracing geometry from a drawable's.
    pub bvh_geometry: Function,
    /// `gbuf_uav_alias_slot_create_q(slot, key, source) -> byte`: an
    /// unordered-access buffer over the compute graph's constants.
    pub uav_alias: Function,
    /// The thirteen `mov rdx, [reg+18h]` that load a buffer's memory as the
    /// address given to a root view setter.
    pub loads: &'static [Load],
    pub calls: PiecesCalls,
    pub globals: PiecesGlobals,
    /// In the graphics context: the root view's address and size, the
    /// dirty byte (bit 0x10), the transient page whose reference the setter
    /// lets go. In the compute context: the address, the size, the dirty
    /// byte.
    pub graphics_address_at: usize,
    pub graphics_size_at: usize,
    pub graphics_dirty_at: usize,
    pub graphics_page_at: usize,
    pub compute_address_at: usize,
    pub compute_size_at: usize,
    pub compute_dirty_at: usize,
}

/// A load in title code rewritten in place: its bytes and what they become
/// (the same length).
#[derive(Debug, Clone, Copy)]
pub struct Load {
    pub rva: usize,
    pub old: &'static [u8],
    pub new: &'static [u8],
}

/// Title functions the pieces' replacements call, by offset in the image.
#[derive(Debug, Clone, Copy)]
pub struct PiecesCalls {
    /// `xmem_alloc_gpu_memory(gpu_kind, cpu_kind, size, align) -> memory`.
    pub alloc_gpu_memory: usize,
    /// `xmem_free_gpu_memory(cpu_kind, memory)`.
    pub free_gpu_memory: usize,
    /// `gbuf_wants_d3d_resource(buf) -> byte`.
    pub wants_d3d_resource: usize,
    /// `rdev_check_hresult_fatal_q(hr)`.
    pub check_hresult: usize,
    /// `desc_view_pool_alloc_thunk(out)`: a slot of the view pool, its
    /// record's address at `out+0` (56 bytes of room).
    pub view_pool_alloc: usize,
    /// `gctx_transient_page_release_ref(context, page) -> byte`.
    pub transient_page_release: usize,
    /// `tex_get_plane_layout_cached(out, desc, bind, swizzle, plane)`: a
    /// plane's layout (0x6C8 bytes): +0x10 an array slice's bytes; per mip
    /// from +0x38, 0x70 apart: +0 the size, +8 the offset, +0x10 the dword
    /// the lock takes at +0xC, +0x1C the one it takes at +8 (the pitches).
    pub plane_layout: usize,
    /// `d3dx_format_bits_per_element_q(format) -> bits`.
    pub bits_per_element: usize,
    /// `gbuf_new_rw(count, stride, cpu_kind, init, bind, gpu_kind, format,
    /// format2, owner) -> buffer`.
    pub new_rw: usize,
    /// `gbuf_uav_alias_slot_make_views_q(views, buffer)`; the views' release
    /// `sub_141190230(views)`; `gbuf_release_q(buffer)`.
    pub alias_make_views: usize,
    pub alias_views_release: usize,
    pub buffer_release: usize,
}

/// Title globals the pieces' replacements read, by offset in the image.
#[derive(Debug, Clone, Copy)]
pub struct PiecesGlobals {
    /// `g_rdev_device` (its method +0x428 makes a resource at an address)
    /// and `g_rdev_device_main` (byte +0x18: its method +0x88 writes a
    /// constant-view record; else the record is written inline).
    pub device: usize,
    pub device_main: usize,
    /// The resource interface's identifier the creation passes, and the
    /// qword of the buffer description's format, sample count, quality and
    /// layout (`qword_14615C080`).
    pub resource_iid: usize,
    pub buffer_desc: usize,
    /// The pager's windows: A's base, their size, B's base.
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
}

/// The streaming pager's statements about its physical chunks, the bytes
/// the GPU reads of a streamed resource.
#[derive(Debug, Clone, Copy)]
pub struct StreamedChunks {
    /// `xmem_pager_writeback_ranges_if_unaliased_q(map)`: every store's
    /// place function ends with it, on the resource's map, once the
    /// resource is built. It walks the map's physical chunks and on the
    /// console writes their cache lines back only when the pager's two
    /// windows are one: the title's own point at which those chunks are
    /// final. The map: byte +0 the virtual chunks' count, +1 the physical
    /// chunks', chunks of 24 bytes `{source, destination, size}` from +16,
    /// the physical ones after the virtual ones; a destination is an
    /// address in window A.
    pub place: Function,
    /// `xmem_stream_free_single_chunk_q(address, size, is_physical)`:
    /// gives one chunk's range back to the pager (its address space is
    /// free at once, for the next hand-out).
    pub release: Function,
    /// `xmem_resource_map_release_q(manager, map)`: releases a resource's
    /// chunks, the last first. Chunks under 0x801 bytes go back to the tiny
    /// slab one by one (`release` sees only a slab block that empties),
    /// and a map with a page count at +2 goes back whole
    /// (`xmem_stream_free_resource_map`), neither through `release`.
    pub release_map: Function,
    /// Offsets in the image of the title's globals: window A's base (the
    /// CPU's), the windows' size, window B's base (the GPU's).
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
    /// The three functions that write the vertices of a vertex-buffer
    /// editor copy, each `fn(owner, ...)` of at most four integer
    /// arguments: `gbuf_vertex_copy_fill_q`,
    /// `gbuf_vertex_copy_fill_from_editor_q`, `gbuf_vertex_copy_fill_b_q`.
    /// The copy's memory is an allocation in the pager's windows that its
    /// vertex buffer uses in place (made before any vertex is written); the
    /// bytes are final when the function returns, with the copy at
    /// owner +32 and its memory at copy +24.
    pub vertex_copy_fills: [Function; 3],
}

/// The write-combined heap's write windows: where a buffer there is
/// written by the CPU and where it stops being written (`larp_gpu`
/// `wcheap`). `tex_lock` and `gbuf_create_resource`, whose events it hears
/// too, are replaced whole with them inside ([`Pieces`]). The lock (`rage_tex_lock`, 64 bytes): +0 the pointer, +0x18
/// the size (four bytes), +0x30 the resource, +0x3C the mode (a byte: 1
/// read, 2 write, 3 read-write, 4 discard, 5 no-overwrite). The buffer
/// (`rage_gpu_buffer`): +8 the count (four bytes), +0xC the stride (low 12
/// bits of two bytes), +0x10 mem_flags (two bytes: cpu_kind in bits 0-1,
/// bit 2 memory it owns, & 0x1F80 is 0x980 for a texture), +0x18 the
/// memory.
#[derive(Debug, Clone, Copy)]
pub struct WcHeapWrites {
    /// `tex_unlock(lock)`: the end of every write window; called even when
    /// the lock failed (the caller zeroed the lock).
    pub unlock: Function,
    /// `gbuf_release_parts(parts)`: gives a buffer's memory back (+0x18,
    /// the memory if the buffer owns it, else 0; +0x10 cpu_kind, a byte).
    pub release: Function,
    /// `gbuf_ring_fill(ring, flags, factory) -> bool` (a byte): makes the
    /// ring's two or three members through `factory->make`, synchronously
    /// on the calling thread; every buffer ring makes its members here,
    /// whatever their bind: ring members are told apart by it.
    pub ring_fill: Function,
    /// The functions that make rings whose members are the GPU's from their
    /// creation (each at most three arguments): the ring members with a
    /// GPU-write bind made while one runs on its thread are taken; a write
    /// lock's close sends the whole member up, and shader writes stay on the
    /// card. Each makes its rings through `gbuf_ring_create` and so
    /// `gbuf_ring_fill`, synchronously on its thread:
    /// - `sub_145D158A0(sim)`, the shallow-water simulation's two rings
    ///   (`gbuf_ring_create_rw_q`, two members, bind 0x88): no CPU code
    ///   writes or locks them after their creation; shaders write them and
    ///   read them;
    /// - `gbuf_rtobj_create_instance_rings_q(object)`, the ray-tracing
    ///   scene object's instance rings (+104[i], `gbuf_ring_create_rw_q`):
    ///   the CPU writes whole instance descriptions under the ring lock in
    ///   `rt_MakeBvhRecord_Prebuild`, then in the same `rt_scene_fill` the
    ///   top-level build reads them and `instance_rotation_fixup` rewrites
    ///   them in place, which the frame's resolve programs read; no CPU code
    ///   reads them. It also makes each object's u16 index rings (+120[i],
    ///   bind 8), which are not taken;
    /// - `gbuf_ring_create_rw_uav3_q(ring, count, stride)`, one ring of three
    ///   members, bind 0x88, per call; its only callers make ring
    ///   14AB1A5A8+0x10 (`sub_1415E2A60`, 128 records of 1472 B) and the
    ///   per-view record writer's ring (`sub_14577D1E0`, writer+40, 6976
    ///   records of 164 B). The CPU writes each between a lock and its
    ///   unlock in one render-update run (nodes 44 and 103) or one run of
    ///   graph b (nodes 228 and 235), before the frame that dispatches the
    ///   programs reading it is recorded; programs rewrite +180 of each
    ///   record (`BuildProjDecalTrailProjectionBoxInstances`) or whole
    ///   records below the count (`FarScatter`); no CPU code reads them.
    pub taken_rings: [Function; 4],
    /// The functions that make rings whose members are buffer objects of
    /// the CPU-written class despite a
    /// copy-destination bind (each at most three arguments): the ring
    /// members made while one runs on its thread are in the class, so the
    /// whole member goes up at each close of a write lock on it and nothing
    /// asks the write watch for it. Each makes its ring through
    /// `gbuf_ring_create` and so `gbuf_ring_fill`, synchronously on its
    /// thread:
    /// - `gbuf_rec64_ring_create()`, the rec64 ring (`g_gbuf_rec64_ring`,
    ///   two members of 24,000 x 64 B, bind 0x108, so a resource and a
    ///   state-track slot) and nothing else that reaches
    ///   `gbuf_create_resource`; one caller. The CPU writes a member whole
    ///   from its shadow between `gbuf_ring_lock_write` and `tex_unlock` in
    ///   `gbuf_rec64_ring_upload_shadow`; the ring's other users bind the
    ///   current member's SRV, transition it to the SRV state, or release
    ///   it: no copy or unordered view reaches a member.
    pub object_rings: [Function; 1],
    /// `gbuf_release(buf)`: what a buffer object's destructor calls while
    /// its memory or resource is set; passes `gbuf_release_parts` the
    /// memory only when the buffer allocated it (mem_flags bit 2), so a
    /// buffer on borrowed memory is named here only.
    pub buffer_release: Function,
}

/// The title's two stores of render-target memory sized for the console
/// it sees, each fixed at start and never grown, each ending the title at
/// a break when a set of targets does not fit. Offsets in the image.
#[derive(Debug, Clone, Copy)]
pub struct Capacities {
    /// The write-combined heap's size (memtype 2) in the two rows of
    /// `g_mem_memtype_size_table`, Series S then Series X: the u64 and its
    /// value. `xmem_init_memtype_heaps` commits that much once and gives
    /// it to the heap's allocator (`xmem_extheap_ctor`), which keeps
    /// offsets and lengths as u32: under 4 GiB. Every dedicated render
    /// target, and every buffer and texture made with CPU kind 0 or 1,
    /// draws on it; `xmem_allocator_alloc_or_break` breaks when no free
    /// range fits.
    pub wc_heap: [(usize, u64); 2],
    /// `g_mem_wc_heap_allocator`, that heap's allocator object: +48 the
    /// heap's size, +88 the bytes handed out (what its entry +0x60
    /// returns), +128 the largest allocation made.
    pub wc_heap_allocator: usize,
    /// `xmem_extheap_alloc_vfn(allocator, size, align) -> address`: the entry
    /// of the allocator's class (the heap's object and the ray-tracing
    /// structure arena's) that every allocation of the heap ends in; returns
    /// 0 when no range fits.
    pub wc_heap_alloc: Function,
    /// The alias pool's count of 64 KiB pages, Series S then Series X: the
    /// instruction that loads it (`mov eax, imm32`, `mov esi, imm32`, in
    /// the pool's page allocation called from `rdev_graphics_init_q`), its
    /// opcode byte and the count. The count goes through a 32-bit `shl 16`
    /// to bytes: under 0x10000. `xmem_aliaspool_place_resources_q` breaks
    /// when the most bytes of aliased targets and buffers alive at one
    /// render step pass it.
    pub alias_pages: [(usize, u8, u32); 2],
    /// `g_mem_aliaspool_pages`, the pool's page numbers: a u64 a page, with
    /// room for 0x4000 before the next global.
    pub alias_page_table: usize,
    /// The four instructions that address that table, each `lea reg,
    /// [rip + disp32]` of seven bytes: its offset and its first three
    /// bytes (three in the placer, one in the page allocation). No other
    /// code names the table.
    pub alias_page_table_uses: [(usize, [u8; 3]); 4],
}

/// Two of the title's GPU record pools, 20,000 records each in its config:
/// the 48-byte render records in GPU slab R3 and the 32-byte GPU records
/// (sub-pool 9, hash 0x037D22C8) in slab R4. With every record live the
/// take finds the empty free-list mark and the title writes through a null
/// record at title+0x4F3FC13. From gimzzy/GimzzyLarp@d9fd3b1
/// (`apps/larp/src/poolfix.rs`).
#[derive(Debug, Clone, Copy)]
pub struct RecordPools {
    /// `gpu_slabs_init() -> u64` (low byte: made): makes slabs R3 and R4
    /// from the u64 byte sizes at `r3_slab_size` and `r4_slab_size`.
    pub slabs_init: Function,
    pub r3_slab_size: usize,
    pub r4_slab_size: usize,
    /// `frameheap_layout_init(cfg, r4_bytes, flag)`: slices R3 and R4; the
    /// 48-byte record count is the u32 at `cfg + record48_count_at`.
    pub layout_init: Function,
    pub record48_count_at: usize,
    /// `gpupool_count_lookup(pool) -> count`: the count of each of the 24
    /// GPU sub-pools, read by R4's sizing, the pools' setup and their binds.
    pub count_lookup: Function,
    /// The 32-byte record pool's index.
    pub record32_pool: u32,
}

/// The frame task graph's pool of parallel-for batch contexts. Each batch
/// of a parallel-for takes one context (0x9660 bytes) from a free list made
/// once at boot; when every context is taken the next batch asserts (`int3`
/// at title+0x8F67E7). The pool's maker asks the title's pool-size lookup
/// (`lookup(table, buckets, hash, default) -> count`, the one every pool's
/// size comes from) for its count at `size_lookup`. From
/// gimzzy/GimzzyLarp@d9fd3b1 (`apps/larp/src/jobpool.rs`).
#[derive(Debug, Clone, Copy)]
pub struct JobPool {
    pub size_lookup: CallSite,
    pub lookup: usize,
    /// The pool's hash in the size config.
    pub hash: u32,
}

/// The title's 16-bit range allocator, whose two defects are issue #395's:
/// the slot ensure reads a slot's two sizes outside the allocator's lock and
/// only then runs helpers that each lock around themselves, so two workers
/// can both pass the size test on one slot and overwrite a live node (the
/// lists take a cycle: a walker spins, or a link becomes -1); and
/// `is_free_node` accepts -1 as an index, which the merge then scales by the
/// node's 20 bytes into a write far outside the array. Both fixes are ported
/// from Victory-xmem (`crates/victory-loader/src/range_allocator.rs`,
/// upstream PR #466, by vMohammad24, GPL-3.0-or-later; ported 2026-12-06):
/// same sites, same mechanism, with the detour's relay and copy of the
/// displaced instructions built by `larp_loader::detour` (`apps/larp`
/// `hooks.rs` `range_allocator`).
#[derive(Debug, Clone, Copy)]
pub struct RangeAllocator {
    /// `slot_ensure(this, size, slot) -> usize` (`+0xBC0380`, `.pdata`
    /// `0xBC0380..0xBC0442`, one caller at `+0x82CD41`): reads slot A's and
    /// slot B's sizes, then frees and allocates on whichever is short, and
    /// ends in a tail call that reads the slot again. Wrapped whole so the
    /// read, the four helper calls and the tail call are one step under the
    /// allocator's lock.
    pub slot_ensure: Function,
    /// Offset in the image of the allocator's recursive critical section:
    /// the lock object, its lock entry (`+0x4B40`, which counts its owner's
    /// re-entries) and its unlock entry (`+0x4D9DAB0`). The helpers the slot
    /// ensure calls take the same object, so the wrapper's lock nests.
    pub lock_object: usize,
    pub lock: usize,
    pub unlock: usize,
    /// `is_free_node`'s head check (`+0xAD52DB`), `je` -> `jbe`: the two
    /// list heads are the array's last two nodes (`capacity-2`,
    /// `capacity-1`), so "from the lower head up" is exactly the out-of-range
    /// half, -1 included, and every legal node index means what it did.
    pub is_free_node_head: Load,
}

/// The title's record-set 16-bit capacity overflow guard: `reserve/grow`
/// (`+0x4DA2E30`) computes the new capacity in 32 bits but stores it with a
/// 16-bit move (`mov [r14+0x28], di` at `+0x4DA2EB0`), so once live records
/// pass `0xFFE0` bytes the capacity wraps modulo 65536 and subsequent pushes
/// write ~64 KiB below the buffer. Type-`0x1a` records (48 bytes, pushed only
/// by `+0x4E4E010`) are exempt from compaction dedup (`+0x4E4E59E`), so long
/// sessions accumulate them until the wrap corrupts adjacent memory.
///
/// Ported from GIMZZY larp V4 (`crates/larp-hle/src/recguard.rs`,
/// GPL-3.0-or-later): entry hook at the type-`0x1a` pusher verifies every
/// relied-on instruction sequence before installing and trims oldest live
/// records via the title's own kill (`+0x4E4E790`) and compact (`+0x5296600`)
/// whenever a push would cross `0xFF00` live bytes.
#[derive(Debug, Clone, Copy)]
pub struct RecordSetGuard {
    /// Type-`0x1a` pusher (`+0x4E4E010`) and its 9-byte position-independent
    /// prologue (`push r14; push rsi; push rdi; push rbx; sub rsp, 0x28`).
    pub pusher: Function,
    /// Record kill helper (`+0x4E4E790`, `fn(record_addr)`).
    pub kill: usize,
    /// Record-set compaction helper (`+0x5296600`, `fn(set_addr)`).
    pub compact: usize,
    /// Every instruction sequence relied on by the guard: `(rva, expected_bytes, label)`.
    /// All entries are verified against the mapped image before placing the hook.
    pub checks: &'static [(usize, &'static [u8], &'static str)],
}

/// The title's pick of its upscaler (`larp_gpu::dlss`).
#[derive(Debug, Clone, Copy)]
pub struct UpscalerMode {
    /// `frame_upscaler_pick_mode() -> u32`: 7 (FidelityFX) when the device
    /// class is 6 (a Series S) and the caps have 0x40, else 6 (the title's
    /// own temporal upscaler). It fills the caps on first use.
    pub pick: Function,
    /// Offset in the image of `g_frame_upscaler_caps` (a byte is enough).
    pub caps: usize,
    /// `frame_upscaler_fsr_render_size(fsr, *width, *height, output width,
    /// output height)`, the FidelityFX object's render size: the output
    /// size times 0.6667 when the device class is 6, times 1.0 otherwise.
    pub render_size: Function,
    /// `frame_reset_cb_output_render_size()`, the frame reset's callback
    /// that sets the output and the render size from the current settings
    /// and the upscaler's answer: the first that makes anything again
    /// (after the one that commits the settings), called only by the
    /// reset.
    pub reset_sizes: Function,
    /// Offset in the image of `g_frame_reset_request`, the byte the
    /// title's settings set to 1 to have the frame reset run.
    pub reset_request: usize,
}

/// The textures the card writes and the title's CPU reads by address
/// (`larp_gpu` `copyback::buffers`): the title functions
/// `apps/larp` `copyback.rs` replaces whole (each with its first
/// instructions, compared before the replacement's jump is written), the
/// query step's call it retargets, and the title functions and globals the
/// replacements use.
#[derive(Debug, Clone, Copy)]
pub struct CopyBack {
    /// `tex_rtgt_cpu_view_init_q(view, rtgt, _)`: a region map's CPU view.
    pub view_init: Function,
    /// `tex_water_query_cpu_views_setup_q(query, slots, f, f, f) -> byte`
    /// (its one caller drops the result).
    pub views_setup: Function,
    /// `tex_water_uav_target_create_cpu_view_q(object, format, width,
    /// height, cpu)`: a water set target with its CPU pointer (+0x10).
    pub target_create: Function,
    /// `tex_water_targets_a_clear_cpu_q()`: set A's ten targets zeroed
    /// through their pointers.
    pub targets_a_clear: Function,
    /// `gctx_copy_from_texture_memory_q(context, item)`: a readback item's
    /// copy into its destination (+0x50).
    pub copy_from_texture: Function,
    /// `tex_readback_item_free_copy_dest_q(item)`: frees +0x50.
    pub free_copy_dest: Function,
    /// `tex_water_query_item_create(item, layout)`: one of the 32 water
    /// query items, with its target (+0x278 the target object, +0x288 its
    /// texture).
    pub query_item_create: Function,
    /// The call of `tex_cpu_address_of_q(memory, resource)` in
    /// `tex_water_query_readback_step_q` (state 3): a query target's address,
    /// read right after.
    pub query_read: CallSite,
    pub calls: CopyBackCalls,
    pub globals: CopyBackGlobals,
}

/// A direct call in title code: where it is and its five bytes.
pub use crate::mips::CallSite;

/// The rain collision volume's height range, read by the height map's
/// build after the next tick may have rewritten it
/// (`larp_hle::rainrange`): where the layer copies it and the two reads
/// it points at the copy.
#[derive(Debug, Clone, Copy)]
pub struct RainHeightRange {
    /// `pass_rain_collision_render_prepare_q(phase) -> byte`, the phase's
    /// vt+0x88, run for every phase at the update/render sync: copies the
    /// phase's view (+32) to the copy its depth draws use (+1984).
    pub prepare: Function,
    /// The two calls of `pass_rain_collision_phase_get()` in
    /// `pass_weathering_heightmap_build`, each followed by one load from
    /// what it returns: the top (`[rax+range_at]`), then the bottom
    /// (`[rax+range_at+4]`). The function's other reads are of the render
    /// index's viewport.
    pub reads: [CallSite; 2],
    /// In the phase object: the top, then the bottom (two floats, world
    /// heights), written only by the phase's update
    /// (`pass_rain_collision_update_view`).
    pub range_at: usize,
}

/// Title functions the copy-back replacements call, by offset in the image.
#[derive(Debug, Clone, Copy)]
pub struct CopyBackCalls {
    /// `d3dx_format_bits_per_element_q(format) -> bits`.
    pub bits_per_element: usize,
    /// `sub_1400063F0() -> thread id` (`GetCurrentThreadId`, zero-extended),
    /// which the title keeps in its TLS block.
    pub thread_id: usize,
    /// `tex_water_uav_target_create_q(object, format, width, height, lifetime,
    /// cpu, _)`.
    pub uav_target_create: usize,
    /// `tex_water_uav_target_create_square_q(object, format, size, lifetime,
    /// bind)`.
    pub uav_target_create_square: usize,
    /// `sub_141FB66C0(buffer, layout)`: one of a query item's two plain
    /// CPU buffers.
    pub query_item_buffer: usize,
    /// The three CPU sampler view fills the query setup calls first:
    /// `tex_cpu_view_fill_watersystemheightmap_q`,
    /// `tex_cpu_view_fill_heightmap_bc7_q`, `tex_cpu_view_fill_rgba8_256x128_q`.
    pub fill_watersystemheightmap: usize,
    pub fill_heightmap_bc7: usize,
    pub fill_rgba8_256x128: usize,
    /// `tex_get_gpu_address(texture) -> address`.
    pub gpu_address: usize,
    /// `gctx_cmdlist_begin(context + list_begin_at)`.
    pub cmdlist_begin: usize,
    /// `j_j_xmem_free_any_allocator_0(memory)`.
    pub free: usize,
}

/// Title globals and offsets the copy-back replacements read.
#[derive(Debug, Clone, Copy)]
pub struct CopyBackGlobals {
    /// `g_tex_region_map_layout_q`: the region views' layout object.
    pub region_map_layout: usize,
    /// The three sampler views the query setup needs filled (their first
    /// qword: the view's address field is tested): `xmmword_147ED03D0`,
    /// `qword_147EC8950`, `xmmword_147ED0410`.
    pub views: [usize; 3],
    /// `qword_147EC8678`: what the setup puts at query+0xD0; and the float
    /// at `qword_14A91D740` it puts at query+0xD8.
    pub query_sampler: usize,
    pub query_scale: usize,
    /// In the graphics context: its command list (`+0x127C8`) and what
    /// `gctx_cmdlist_begin` takes (`+0x12780`).
    pub context_list: usize,
    pub context_begin: usize,
    /// In the calling thread's TLS block 0: the thread id cached (`+0x1438`)
    /// and its flag (`+0x1440`).
    pub tls_thread_id: usize,
    pub tls_thread_id_set: usize,
}

/// The video player's statement that a decoded frame is complete, which
/// the texture events (`larp_gpu` `texevents`) hear for the movie's
/// planes: the decoder writes them through pointers it keeps, with no
/// lock.
#[derive(Debug, Clone, Copy)]
pub struct VideoPlanes {
    /// `tex_bink_writeback_frame_planes(player)`: called at the end of
    /// `tex_bink_decode_frame` after the decode was waited for; it covers
    /// every present plane of the set just decoded (CLWB), and does nothing
    /// unless the player has plane textures of its own and plays. One
    /// argument in rcx.
    pub writeback: Function,
    /// Offsets in the player: a byte that is 0 when the player has plane
    /// textures of its own (1: none, nothing is decoded), the state byte and
    /// its value while playing (the only state in which frames are decoded),
    /// the set just decoded (a dword, Bink's `FrameNum`), and the sets'
    /// planes: plane `p` of set `i` at `sets_at + set_stride * i +
    /// plane_stride * p`, its pointer (window A) at +0 and, present when not
    /// 0, its `Allocate` dword at +8.
    pub no_textures_at: usize,
    pub state_at: usize,
    pub playing: u8,
    pub set_at: usize,
    pub sets_at: usize,
    pub set_stride: usize,
    pub plane_stride: usize,
    /// Sets and planes a set the player has at most.
    pub sets: u32,
    pub planes: u32,
}

/// The title's settings manager, through which the layer's settings
/// (`crate::settings`) reach it: at every apply of a settings block, and
/// for a change made while the game runs, by the route the title's own
/// changes take.
#[derive(Debug, Clone, Copy)]
pub struct SettingsManager {
    /// `frame_settings_mgr_apply(manager, settings, flag)`: copies a settings
    /// block (0x6F8 bytes) over the manager's current one and applies it. The
    /// only writer of the current block: the boot preset, the pending and the
    /// restart-pending blocks all go through it, the boot one before the
    /// device's frame interval and the game timer's least step are made from
    /// the frame-rate cap.
    pub apply: Function,
    /// `frame_settings_mgr_update(manager)`, the manager's vt+0x18: commits
    /// the pending block when its flag is set (`frame_settings_mgr_commit_pending`,
    /// then `apply`) and clears the flag. One argument; `al` returned.
    pub update: Function,
    /// `frame_settings_mgr_needs_update(manager) -> bool`, the manager's
    /// vt+0x20: the condition of the update's node in a job graph the title
    /// begins every frame. True while the settings file is being read or
    /// written or a pending block waits; in the world neither holds and
    /// the update is not entered.
    pub needs_update: Function,
    /// Offsets in the manager: the current block, the pending block's flag
    /// (a byte, 1 while a pending block waits for the update) and the
    /// restart-pending flag (a byte; while it is 1 the update commits
    /// nothing).
    pub current_at: usize,
    pub pending_flag_at: usize,
    pub restart_flag_at: usize,
    /// The manager's vtable slot of `frame_settings_mgr_set(manager, settings)
    /// -> bool`: nothing when the block equals the current one; else a copy
    /// of it becomes the restart-pending block when a field of the title's
    /// restart list differs (`frame_settings_needs_restart_cmp`), the pending
    /// block otherwise. The title's menu pages change a setting so: a copy
    /// of the current block, the field changed, this call.
    pub set_slot: usize,
}

/// The title's own globals for the world LOD scale and the distance made of
/// it (`larp_hle::settings` `lod_scale_once`): the scale is a f32 at
/// +0xa15e200, reset to 1.0 by the LOD start-up (+0x1df5040, `vmovups
/// [0xa15e200], xmm0` at +0x1df504d) and to 0.0 by a subsystem init
/// (+0x5c7c855), while the layer's `lod_scale` option wanted another value
/// for the whole session. The hold puts that value back where the title's
/// per-frame consumer divides by it. The metres global at +0x6b520b0 is
/// written only by the title's settings apply and never clobbered, so the
/// hold never writes it.
///
/// The places and globals are ToLIManl/VIctory-Hydra's (ecbd78be7, "Stage 14"); the code here is ours.
#[derive(Debug, Clone, Copy)]
pub struct LodScale {
    /// Offset in the image of the world LOD scale (a f32).
    pub scale: usize,
    /// Offset in the image of the distance made of it (a f32).
    pub metres: usize,
}

/// Where the layer holds a mip slot's drops after a raise of it.
#[derive(Debug, Clone, Copy)]
pub struct MipDropHold {
    /// `tex_mip_request_eligible_q(class, slot, job, target, force) -> al`:
    /// ecx the class key, dx the slot's index, r8 the job, r9b the target
    /// level count, the fifth (force, a byte) on the stack. Forced, it
    /// answers 1 unless the slot's +10 word is nonzero and the class allows
    /// one job per texture; otherwise 0 when the slot requests nothing or
    /// the class holds no more than the target and the job's fresh loads
    /// reached their limit, or the job's entries or pages reached theirs;
    /// then as forced. One caller, `tex_mip_job_fill_from_requests_q`.
    pub eligible: Function,
    /// Offset in the image of `g_tex_mip_slots`: a pointer to the 16-byte
    /// slots (+14 the levels resident).
    pub slots: usize,
}

/// The streaming pager's entry points, which the layer's allocator
/// (`larp_gpu::pager`) replaces whole: every call the rest of the title
/// makes into the pager for memory, and the readback's destination, which
/// decides between a copy and a read in place by the pager's windows. Each
/// `entry` is the function's first whole instructions, compared before the
/// replacement's jump is written over them.
#[derive(Debug, Clone, Copy)]
pub struct StreamPager {
    /// `xmem_pager_init(window_size, pool_size) -> bool`: reserves (or takes
    /// the prereserved) windows, the pool's physical pages, its view and the
    /// pager's copy queue; 0 if window A is already set. Its one caller is
    /// `xmem_pager_init_from_budget`, at the graphics init, after the device.
    pub init: Function,
    /// `xmem_pager_alloc_resource_map(cmds, map) -> bool` and
    /// `xmem_pager_free_resource_map(cmds, map)`, under `g_xmem_pager_lock`;
    /// reached through the stream devices' vfns.
    pub alloc_map: Function,
    pub free_map: Function,
    /// `xmem_pager_span_encode(address, size) -> u64`: a read's destination
    /// as a span of pool pages, 0 for none (the read then names the address).
    pub span_encode: Function,
    /// `xmem_readback_item_alloc_dest_q(item) -> i64`, and the title
    /// functions it calls: the format substitution, the blocks of a
    /// dimension, the bits per element, the getter's make and set, whether
    /// a copy is wanted, `xmem_new16`, the size of a plain texture.
    pub readback_dest: Function,
    pub readback_calls: ReadbackCalls,
    /// Offsets in the image of `g_xmem_pager_lock` and the functions that
    /// take and give it.
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget`,
    /// `g_mem_stream_starved`, the used count's peak.
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_sys_pause_q`: the title's pause reasons, a byte. Under its own
    /// lock `sys_pause_update_q` counts the pause requests held by kind and
    /// holds bit 0 while one of kind 1 is held, bit 1 while one of kind 2
    /// is; the one site that makes a request of kind 2 is the wait for the
    /// streaming around a point, while some of what it counts there is not
    /// in (`larp_gpu::pager` `STREAMING_PAUSE`).
    pub pause: usize,
    /// `g_mem_pager_window_A_prereserved` and
    /// `g_mem_pager_window_size_prereserved`: the windows the boot reserved
    /// (`xmem_init_memtype_heaps`), whose size overrides the init's argument.
    pub prereserved: usize,
    pub prereserved_size: usize,
    /// The windows' bases and size.
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
}

/// Title functions `xmem_readback_item_alloc_dest_q` calls, by offset.
#[derive(Debug, Clone, Copy)]
pub struct ReadbackCalls {
    /// `fn(format) -> format`, for formats 20, 40, 55 and 118.
    pub substitute: usize,
    /// `fn(dimension, format, 0) -> blocks`.
    pub blocks: usize,
    /// `d3dx_format_bits_per_element_q(format)`.
    pub bits: usize,
    /// `fn(&block) -> getter` and `fn(item, getter)`.
    pub getter: usize,
    pub set_getter: usize,
    /// `tex_readback_copy_wanted_q(attributes, flags)`.
    pub copy_wanted: usize,
    /// `xmem_new16(size)`.
    pub new16: usize,
    /// `fn(&item.desc) -> bytes`.
    pub plain_size: usize,
}

/// The title's shared tables of views, one per global shader block and
/// frame half (`g_desc_global_tables`): the first bind of a block in a
/// frame runs the block's setter and rewrites every entry of its table,
/// then sets the block's byte in `g_desc_global_table_written`; a bind
/// that finds the byte set binds the table's address alone. Nothing orders
/// the threads that record: each that binds a block before the first has
/// set its byte rewrites the same table, while one that has finished may be
/// recording draws that name it. The console reads the entries when the
/// card runs the draws; we read them when a draw is recorded.
#[derive(Debug, Clone, Copy)]
pub struct GlobalTables {
    /// `desc_global_table_bind_gfx_q(context, block)` and
    /// `desc_global_table_bind_compute_q(context, block)`, two integer
    /// arguments each.
    pub binds: [Function; 2],
    /// Offset in the image of `g_desc_global_table_written`, a byte per
    /// block (bit 0: written this frame), and the number of blocks.
    pub written: usize,
    pub blocks: usize,
    /// `desc_rings_create(settings, a, b)`, three integer arguments: the
    /// title's renderer start-up makes the descriptor rings the tables'
    /// entries are placed in. On the console it has returned before the
    /// first frame binds a block; here a frame's first bind may come
    /// before it, and waits for it.
    pub rings: Option<Function>,
}

/// What describes the title's descriptor tables to the layer
/// (`larp_gpu` `tablefill`).
/// A transient table is filled whole by one of two functions and
/// bound right after, in the same call on the same thread; the persistent
/// tables of the global blocks are objects made once at the title's init.
#[derive(Debug, Clone, Copy)]
pub struct DescriptorTables {
    /// `descriptor_table_fill(binding block, layout, table)` (graphics, and
    /// dispatches on a graphics context) and
    /// `cctx_descriptor_table_fill_impl` (async compute), the same
    /// arguments; neither returns a value. Each is reached only through the
    /// jump of its thunk, and writes every entry the layout names into the
    /// table, which nothing writes after.
    pub fills: [Function; 2],
    /// Offset in the image of `g_desc_global_tables`, `count` pointers to
    /// the table objects (null until the title's init makes them, and for
    /// a block whose hash has no layout); of the byte
    /// `desc_global_tables_create_q` sets when it has made them all; in an
    /// object, the layout pointer (its low two bits the root table index)
    /// and the table's address.
    pub objects: usize,
    pub count: usize,
    pub made: usize,
    pub layout_at: usize,
    pub table_at: usize,
}

/// The title's statements that a range of its graphics heap (regions R2 to
/// R4) is written, for the heap as a card buffer (`larp_gpu` `heapfeed`).
/// Each function is reached only by direct
/// calls, a function pointer or a jump to its entry, and none has an
/// inlined copy, so a detour at the entry sees every call.
#[derive(Debug, Clone, Copy)]
pub struct HeapEvents {
    /// `xmem_cache_writeback_range(address, len) -> u64`: the only cache
    /// write-back form for R4; [address, address + len) is final at the
    /// call (a len of 0 still writes one line back: empty). The frame
    /// heaps' write-back job calls it with [base, base + bottom cursor) of
    /// heaps 1 to 3 and the whole gpupool region.
    pub writeback: Function,
    /// `frameheap_flip()`: moves each frame heap to its next buffer (new
    /// base, cursors reset). Runs on the update thread at the sync with the
    /// render thread idle; at its entry base and cursors of the ending
    /// frame still stand.
    pub flip: Function,
    /// `frame_gpuqueue_enqueue_lists(batch, ...) -> u64`: the graphics
    /// queue's enqueue. At its entry the pages on the freed chains of the
    /// batch's entries are final. Also the nested enqueue of `kick` and
    /// `end_phase_submit`, on their thread, after the list close and the
    /// trim of the cursor and before anything is posted.
    pub enqueue_lists: Function,
    /// `frame_gpuqueue_enqueue_batch(queue, batch, ...) -> u64`: the compute
    /// queues' enqueue (from the async scheduler); the same chains.
    pub enqueue_batch: Function,
    /// `frame_gpuqueue_discard_batch_items_q(queue, batch) -> u64`: a batch
    /// that is never executed (an async context that recorded nothing): the
    /// pages on its entries' freed chains go back to the free list through
    /// `transient_pages_release_marked_q`, the one release besides the
    /// enqueues'. The same chains as the enqueues; nothing is read there.
    pub discard_batch: Function,
    /// `gctx_kick_q(cmdbuf, &token, ctx) -> u64`: a graphics context's
    /// mid-frame enqueue that keeps its page; closes the list, trims the
    /// cursor, then calls `enqueue_lists` on the same thread.
    pub kick: Function,
    /// `cctx_kick_async_q(cmdbuf, &token, cctx) -> u64`: an async compute
    /// context's enqueue that keeps its page; hands the batch to the async
    /// scheduler, which may enqueue it later on another thread.
    pub kick_async: Function,
    /// `gctx_end_phase_submit(ctx)`: when the context's flag byte at
    /// `submit_flag_at` is 1, closes its lists keeping the page and calls
    /// `enqueue_lists` on the same thread.
    pub end_phase_submit: Function,
    /// The four writers of material constants in the matcb pool (R3), each
    /// `fn(material, ...)`, whose bytes are final at their return:
    /// `gbuf_material_cb_instances_create_q(material)` (every block and the
    /// texture-index table), `gbuf_material_set_cb_param_q(material, u8
    /// param, source, size)` (one block, copy-on-write when stamped),
    /// `gbuf_material_set_texture_index_q(material, slot) -> u64` and
    /// `gbuf_material_rebuild_texture_indices_q(material)` (the table).
    pub material_create: Function,
    pub material_set_param: Function,
    /// `gbuf_material_copy_param_q(material, u8 param, source material, u8
    /// source param)`: a fifth writer. It copies one parameter from another
    /// material; for a constant parameter it writes the parameter's whole
    /// block in place into the pool, whatever the instance's stamp (its
    /// callers write a material they have just made or cloned). The block
    /// is final at its return. (For a texture parameter it goes on into
    /// `gbuf_material_set_texture_index_q`.)
    pub material_copy_param: Function,
    pub material_set_texture: Function,
    pub material_rebuild_textures: Function,
    /// `gbuf_material_bind_instances_q(material, ctx, descriptor)`: binds
    /// the table and the blocks the descriptor names and stamps each named
    /// handle with the frame counter, bound or not; a handle not stamped
    /// since it was written is bound for the first time. Once per draw.
    pub material_bind: Function,
    /// `gpupool_record48_rebuild_q(set) -> u64`: writes one 48-byte record
    /// of the record pool (R3) when the set's word at `rebuild_at` is
    /// negative at entry; returns the record's index in its low bits.
    pub record_rebuild: Function,
    /// `drawpacket_build(item, model, u8, u32, u8 on the stack) -> u64`:
    /// writes the 92-byte draw record at item `record_at` (heap 1, top
    /// down) after its own write-backs, on every path; nothing writes it
    /// back.
    pub drawpacket_build: Function,
    /// `frameheap_view_finish_fill_items(vis) -> u64`: the first call of a
    /// view's finish job, on a job worker. For the view's entities that are
    /// not culled on the card it stores their instances into the per-LOD
    /// lists of their drawpacket items, which lie in frame heap 5 (R3,
    /// write-combined: no write-back announces them); the view's phases are
    /// recorded only after the job that follows releases the view's
    /// waiters, so at the function's return those lists are final. It ends
    /// in a jump to another function, whose return is its own.
    pub view_finish: Function,
    pub view_items: ViewItems,
    pub frame_heaps: FrameHeapGlobals,
    pub transient: TransientPages,
    pub materials: MaterialInstances,
    pub record_pool: RecordPool,
    /// Offset in the drawpacket item of the 92-byte record's address, and
    /// the record's size.
    pub draw_record_at: usize,
    pub draw_record: usize,
}

/// The instance lists a view's finish job fills on the CPU
/// (`HeapEvents::view_finish`), as the title's structures hold them.
#[derive(Debug, Clone, Copy)]
pub struct ViewItems {
    /// Offset in `vis` of the view's id (an i32).
    pub view_at: usize,
    /// `g_frameheap_view_cpu_instance_lists` (offset in the image): per
    /// view, `list_stride` bytes apart, a u32 count at `count_at` and the
    /// address of the entries at `entries_at`.
    pub lists: usize,
    pub list_stride: usize,
    pub count_at: usize,
    pub entries_at: usize,
    /// An entry's size, and where it holds its entity.
    pub entry: usize,
    pub entry_entity_at: usize,
    /// An entity is passed over when the byte at `skip_at` has `skip_bit`.
    pub skip_at: usize,
    pub skip_bit: u8,
    /// An entity's drawpacket items: a u32 count at `item_count_at`, their
    /// addresses from `items_at`, at most `items_most` stored; an address
    /// of 0 is no item.
    pub item_count_at: usize,
    pub items_at: usize,
    pub items_most: usize,
    /// The u32 of an item that names its view (the bits from `view_shift`
    /// up) and its sub-item (`sub_mask` at `sub_shift`): the finish job
    /// takes the view's item with sub-item 0
    /// (`pass_entity_view_item_find(entity, view, 0)`).
    pub item_key_at: usize,
    pub view_shift: u32,
    pub sub_shift: u32,
    pub sub_mask: u32,
    /// An item's per-LOD lists: `lods` addresses from `lod_lists_at` (0: no
    /// list), each of as many `list_entry`-byte entries as the u32 at
    /// `record_count_at` of the item's draw record
    /// (`HeapEvents::draw_record_at`) says.
    pub lod_lists_at: usize,
    pub lods: usize,
    pub list_entry: usize,
    pub record_count_at: usize,
    /// The frame's instance map, which the finish job asks for the slot of
    /// each listed object whose entity has an item, and asks without an end:
    /// its probe goes on to the next group until it finds the key, so an
    /// object the map does not hold keeps the job (and with it the frame)
    /// turning for ever. Offset in the image of the map's u32 count of
    /// groups (a power of two); its u32 count of entries follows, its
    /// groups' address at `map + 8`. A group is `map_group` bytes: 16
    /// control bytes (the hash's low 7 bits, 0x80 empty), then 16 slots of
    /// 8 bytes whose u32 key comes first.
    pub map: usize,
    pub map_group: usize,
    /// Where an entry holds the object whose key the job asks for (the
    /// entity is at `entry_entity_at`).
    pub entry_object_at: usize,
    /// The object's key: its pool's index is the byte at `pool_at`; the
    /// pools' descriptors are eight bytes apart from `pools` (offset in the
    /// image), each with the pool's base at 0, its u32 stride at
    /// `pool_stride_at` and the address of its u32 generations at
    /// `pool_generations_at`. The key is the object's index in the pool (17
    /// bits), the pool's index (5 bits) above it and the index's
    /// generation shifted left by five in the top ten bits; an entry
    /// without an object has key 0x1FFFF.
    pub pool_at: usize,
    pub pools: usize,
    pub pool_stride_at: usize,
    pub pool_generations_at: usize,
}

/// The frame heaps as the title's globals hold them (offsets in the image),
/// valid once `frameheap_init_layout` has run.
#[derive(Debug, Clone, Copy)]
pub struct FrameHeapGlobals {
    /// `g_frameheap_base`: per heap (index 0 to 5) the current buffer's
    /// base, eight bytes; written only by plain stores (the flip, the
    /// layout).
    pub base: usize,
    /// `g_frameheap_state`: per heap eight bytes, the low dword the bottom
    /// cursor and the high dword the top cursor, both byte offsets from
    /// the base; written only by `lock cmpxchg` and the flip.
    pub state: usize,
    /// `g_frameheap_buffers`: per heap `buffer_slots` buffers of eight
    /// bytes, `buffer_stride` apart; a slot past the heap's count is 0.
    pub buffers: usize,
    pub buffer_stride: usize,
    pub buffer_slots: usize,
    /// Per heap its size in bytes and its count of buffers (u32 each).
    pub sizes: usize,
    pub counts: usize,
    /// The heaps the CPU writes bottom up and the write-back job writes
    /// back (1 to 3, in R4), and the one only the card writes (4, in R3).
    /// Heap 5 (R3) the CPU writes: the instance lists of [`ViewItems`].
    pub written_back: [usize; 3],
    pub cards: [usize; 1],
}

/// The transient pool (R2) and what the enqueues read of its pages.
#[derive(Debug, Clone, Copy)]
pub struct TransientPages {
    /// Offsets in the image, written once by `transient_pool_init`:
    /// `g_transient_pool_base` (u64, page 0's address),
    /// `g_transient_page_count` and `g_transient_page_size` (u32 each).
    /// Page i is [base + i * size, + size).
    pub pool_base: usize,
    pub page_count: usize,
    pub page_size: usize,
    /// In a submit batch: its first entry (a pointer). In an entry: the
    /// next entry and the head of its freed page chain (pointers; both
    /// chains end at 0). In a page record: the next record and the page's
    /// memory.
    pub batch_entries_at: usize,
    pub entry_next_at: usize,
    pub entry_freed_at: usize,
    pub page_next_at: usize,
    pub page_memory_at: usize,
    /// In an entry: the head of the chain of pages first taken while it was
    /// its context's newest entry; in a page record: the next on that chain
    /// (`transient_page_take` links them; the chain ends at 0).
    pub entry_taken_at: usize,
    pub page_next_taken_at: usize,
    /// In a context's page state (`cmdbuf`): the current page record (0
    /// none), the top-down cursor (a pointer) and the bytes left (u32).
    pub page_at: usize,
    pub cursor_at: usize,
    pub left_at: usize,
    /// The granule of the trim before a keep-enqueue: the cursor is lowered
    /// by `min(cursor % trim, bytes left)`.
    pub trim: usize,
    /// In a graphics context: its page state, and the byte
    /// `gctx_end_phase_submit` acts on when it is `submit_flag`.
    pub context_cmdbuf_at: usize,
    pub submit_flag_at: usize,
    pub submit_flag: u8,
    /// A context's close-and-release routine (the page state in RCX, the
    /// keep flag in DL): its call of the close proper
    /// (`close_call`, to `close`, which takes the page state), after which
    /// the final cursor stands until the routine clears it. In a page
    /// record: its references (u32), its generation (u32, raised when a
    /// context takes it) and its owner (the context, 0 once released). The
    /// context's batch, which the routine hands to the enqueue, at the page
    /// state minus `batch_below`.
    pub close_call: CallSite,
    pub close: usize,
    pub page_refs_at: usize,
    pub page_generation_at: usize,
    pub page_owner_at: usize,
    pub batch_below: usize,
}

/// A material's constant instances in the matcb pool. P = *material,
/// S = *P; the handles H at `handles_at` in the material (16 bytes each,
/// `{ptr, stamp}`; 0 none): block i at H[i], the texture-index table at
/// H[n] when the table has slots.
#[derive(Debug, Clone, Copy)]
pub struct MaterialInstances {
    pub handles_at: usize,
    pub handle: usize,
    pub stamp_at: usize,
    /// In S: n, the count of constant blocks (a byte); the pointer to their
    /// sizes (u16 each); the pointer to the parameter table, whose entry
    /// for parameter p (from 1) is at `param_stride * (p - 1)` and holds
    /// its block's index (u16) at `param_block_at`.
    pub block_count_at: usize,
    pub block_sizes_at: usize,
    pub params_at: usize,
    pub param_stride: usize,
    pub param_block_at: usize,
    /// In a parameter's record: its kind (a byte) at `param_kind_at`;
    /// `param_constant` is a constant parameter, whose bytes lie in a block.
    pub param_kind_at: usize,
    pub param_constant: u8,
    /// In P: t, the texture-index table's slots (a byte; 4 bytes each).
    pub table_slots_at: usize,
    pub table_slot: usize,
    /// In the bind descriptor (bytes): the table's root constant
    /// (`no_root_constant`: none) and its view flag (non-zero: bound as a
    /// view); either names the table. Then the count c of texture indices,
    /// the c indices, the count m of blocks and the m block indices.
    pub bind_root_at: usize,
    pub bind_view_at: usize,
    pub bind_textures_at: usize,
    pub no_root_constant: u8,
}

/// The record pool (R3) as `gpupool_record48_rebuild_q` writes it.
#[derive(Debug, Clone, Copy)]
pub struct RecordPool {
    /// In the set: the word that is negative when a record is to be
    /// written (i64).
    pub rebuild_at: usize,
    /// The bits of the return value that are the record's index.
    pub index_mask: u64,
    /// Offset in the image of the pool's descriptor Q (a pointer); in Q the
    /// records' base (a pointer) and their stride (u32); a record's size.
    pub pool: usize,
    pub records_at: usize,
    pub stride_at: usize,
    pub record: usize,
}

/// The audio mixer's lock leak, and the title's mode without an audio
/// output (`apps/larp` `hooks.rs` `audio_mix_unlock`).
///
/// `aud_mix_output_streams_q(manager, params)` (title+0x526_7720) takes
/// the stream manager's lock (`manager+0`, a recursive lock of the title's)
/// and, when the manager has no output stream (`manager+0x52C` is 0),
/// returns at once without giving it back. It is the engine's vtable
/// +0x80 (`aud_engine_mix_q`, title+0x526_7350), which every engine update
/// (`aud_engine_update_q`, title+0x6D_8DA0, run on a job worker) calls
/// last; the output setup also calls it to prefill, once the streams
/// exist. The manager has no stream when the title's setup of the default
/// playback device failed (`aud_engine_init_devices_q`, title+0x43A_EA20:
/// the endpoint enumeration, then `ISpatialAudioClient` and its render
/// stream, all the host's own COM): the engine then runs in its mode
/// without an output (`aud_engine_set_no_output_q(engine, on)`,
/// title+0x5A6_5430, `engine+0x3CDF9`). Its first update leaves the lock
/// held by the job worker, the audio thread (title+0x1E9_5040) waits for it
/// forever on its next pass, nothing empties the effect command buffers the
/// game thread fills each tick, and the title breaks in
/// `aud_cmdbuf_write_q` (title+0x4DC_BC9D) once one is full, about 15 s in
/// (frame 82). On the console the setup does not fail, so the path is not
/// taken. The early return is pointed at the function's own unlocking
/// exit, which ends the same way otherwise: the title then runs, without
/// sound. Whether sound
/// comes back is up to the title: its recovery thread (title+0x1DA_8740)
/// sets the outputs up again on a device change and leaves the mode when
/// the setup had failed at init; entered from the audio loop (no render
/// endpoint), nothing seen leaves it until the title restarts.
///
/// Seen on one PC on its first runs, with the default playback device's
/// spatial sound never set; after it was set once (Windows Sonic for
/// Headphones, then Off again) the setup succeeded every time. On 1.0.2.1,
/// `aud_engine_init_devices_q` (`title+0x43A_EA20`) delegates device setup to
/// `SpatialAudioInit::init` (`title+0x1E7_F580`), which runs the COM chain
/// `IMMDevice::Activate(IID_ISpatialAudioClient)` ->
/// `GetSupportedAudioObjectFormatEnumerator` -> `GetCount` ->
/// `IsAudioObjectFormatSupported` -> `ActivateSpatialAudioStream`. Virtual
/// audio routers such as SteelSeries GG Sonar (#2451) or misconfigured
/// default endpoints (#3044) fail in this chain and return 0.
#[derive(Debug, Clone, Copy)]
pub struct AudioMixUnlock {
    /// Offset in the image of the early return's `je rel32` (after the
    /// lock and `cmp dword [rdi+52Ch], 0`), with its bytes.
    pub rva: usize,
    pub bytes: [u8; 6],
    /// Offset in the image of the function's unlocking exit (`mov rcx,
    /// rdi`, the epilogue, `vzeroupper` and a jump to the unlock; `rdi`
    /// holds the manager from before the lock on), with all its bytes. The
    /// early return's epilogue is the same but for the unlock, so the frame
    /// is as the exit expects it.
    pub tail: usize,
    pub tail_bytes: [u8; 30],
}

impl AudioMixUnlock {
    /// The `je rel32` that goes to [`Self::tail`] in place of
    /// [`Self::bytes`]; `None` if the distance does not fit.
    pub fn patched(&self) -> Option<[u8; 6]> {
        let rel = i32::try_from(self.tail as i64 - (self.rva as i64 + 6)).ok()?;
        let mut code = [0x0F, 0x84, 0, 0, 0, 0];
        code[2..].copy_from_slice(&rel.to_le_bytes());
        Some(code)
    }
}

/// The title's viewport records (`g_frame_viewports_q`), from which its
/// post-processing pass takes the planes and the field of view it gives
/// its upscaler: the camera of the frame being drawn, for frame generation
/// (`larp_gpu::dlssfg`).
#[derive(Debug, Clone, Copy)]
pub struct Viewports {
    /// Offset in the image of the records, and the size of one.
    pub table: usize,
    pub record: usize,
    /// Offsets in the image of the two indices of the record in use (two
    /// dwords): the first for a thread whose flags have none of
    /// `thread_mask`, the second for the others (the threads that draw).
    pub index: [usize; 2],
    /// The thread's flags in the title's static TLS block.
    pub thread_flags: usize,
    pub thread_mask: u32,
    /// In a record: the camera matrix (sixteen floats: the rows right, up,
    /// back and position in the world), and the near and far distance, the
    /// vertical field of view in degrees and the aspect (four floats).
    pub camera: usize,
    pub perspective: usize,
}

/// The hooks of one build.
#[derive(Debug, Clone, Copy)]
pub struct Hooks {
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    pub pieces: Option<Pieces>,
    pub streamed: Option<StreamedChunks>,
    pub stream_pager: Option<StreamPager>,
    /// `frame_render_phases_create()`: builds every render phase once, in
    /// the session start that follows the start press. Its constructors
    /// create the title's second batch of pipelines, and it ends by
    /// waiting for all its pipeline jobs (`shd_pso_jobs_wait_all`).
    pub render_phases_create: Option<Function>,
    /// `frame_game_state_ingame_tick_q(state)`: one frame of the game in
    /// play, on the title's update thread, called by its state machine
    /// with the state object alone. It runs the tick's job graph (the pads
    /// are read in it, then the game updates), waits for the render thread
    /// and builds the frame's draws. The loading screen does not come
    /// through it.
    pub ingame_tick: Option<Function>,
    /// `frame_post_frame_token(token)`: the render thread, at the start of
    /// each of its frames (`frame_new_gpu_frame_q`, its one caller), posts
    /// the frame's token item to the submit thread. `token` is 0 for a
    /// frame whose record has none: the submit thread then runs the item as
    /// `WaitFrameEventX(origin)`. A record that has its token passes it,
    /// and the item makes no device call.
    pub post_frame_token: Option<Function>,
    pub global_tables: Option<GlobalTables>,
    pub descriptor_tables: Option<DescriptorTables>,
    pub wcheap: Option<WcHeapWrites>,
    pub upscaler_mode: Option<UpscalerMode>,
    pub capacities: Option<Capacities>,
    /// The title's 16-bit range allocator: its slot ensure wrapped in the
    /// allocator's own lock, and its free-node check made to reject the -1
    /// link (issue #395, `apps/larp` `hooks.rs` `range_allocator`).
    pub range_allocator: Option<RangeAllocator>,
    /// The element pools' take (title+0xC32580): when the pool's free list
    /// is empty (head 0x1FFFE) or its storage was never made, both checks
    /// branch to an `int3` (title+0xC32642) and the process dies with
    /// 0x80000003. Its other empty return (`xor edi, edi; jmp` to the
    /// epilogue, just before the trap) gives 0, which all of the take's
    /// callers test (title+0x665418, +0x6655F4, +0x1BD8CCD, +0x549D228, and
    /// +0x1BD8C2A for the one that hands it on). `new` turns the trap into
    /// a short jump back to that return; the two bytes after it are dead
    /// code no branch reaches. gimzzy/GimzzyLarp@d9fd3b1 `poolfull.rs`
    /// (`apps/larp` `hooks.rs` `pool_take_trap`).
    pub pool_take_trap: Option<Load>,
    /// The frame task graph's pool of parallel-for batch contexts, scaled
    /// at its making (`apps/larp` `hooks.rs` `job_pool`).
    pub job_pool: Option<JobPool>,
    /// Two GPU record pools with twice their stock records
    /// (`apps/larp` `record_pools.rs`).
    pub record_pools: Option<RecordPools>,
    /// Guard against 16-bit capacity overflow in type-`0x1a` record sets
    /// (`apps/larp` `hooks.rs` `record_set_guard`).
    pub record_set_guard: Option<RecordSetGuard>,
    /// More recording threads than the build's five (`crate::subrender`).
    pub subrender: Option<&'static crate::subrender::Subrender>,
    pub viewports: Option<Viewports>,
    /// `xmem_alloc_wc_256_or_break(size) -> address`: a block of ray-tracing structure memory
    /// from the write-combined heap (it calls `xmem_alloc_bvh_q(size, 1)` and breaks on a null
    /// return). Its callers: the structure arena's block (`xmem_bvh_arena_create_q`), each top
    /// level's block (`gbuf_rtobj_create_instance_rings_q`), the cube's and the quad's
    /// (`rt_make_single_geometry_bvh_record_q`). Its entry displaces the frame's allocation and
    /// `mov dl, 1`; the relative call after them cannot be displaced. Detoured with
    /// `bvh_free`, or neither is.
    pub bvh_alloc: Option<Function>,
    /// `xmem_free_bvh(memory)`: gives the memory of a ray-tracing structure back (to the
    /// structure arena when the arena's owns entry says it holds it, else to the
    /// write-combined heap); every caller delays it past the GPU's last use. Its callers are
    /// reached through a jump to it.
    pub bvh_free: Option<Function>,
    /// Offset in the image of `g_mem_bvh_arena_q`: the ray-tracing structure arena, an
    /// allocator object (null before it is made and after the device's end) whose vtable entry
    /// +0x48 takes (this, address) and returns, under a lock of the title's, the size of the
    /// range it handed out there, 0 for an address it did not hand out, and entry +0xC0 (this,
    /// address) whether the address lies in its block (`larp_gpu::bvh`).
    pub bvh_arena: Option<usize>,
    /// `desc_view_pool_free(slot)`: gives a slot of the view heap's pool of
    /// single views back by storing the free list's link into the first
    /// dword of the slot's 32-byte record; no device call. The only writer
    /// of the free list besides the pool's init and its alloc; its callers
    /// reach it through a jump and a tail call.
    pub view_pool_free: Option<Function>,
    pub settings: Option<SettingsManager>,
    /// The title's world LOD scale and the metres global beside it, which
    /// the layer's `lod_scale` option holds (`apps/larp` `hooks.rs`
    /// `lod_scale`).
    pub lod_scale: Option<LodScale>,
    /// The title's mip job limits, three u32 4 apart in the image: fresh
    /// loads, entries and pages a job may hold. A texture's request is
    /// refused once the frame's job holds the first two
    /// (`tex_mip_request_eligible_q`, title+0xFCF00, compares the job
    /// against all three); the title sets them when it starts. The layer
    /// keeps the first two in step with the frame rate (`larp_gpu::texjobs`).
    pub tex_job_limits: Option<usize>,
    /// The title's mip eligibility test, where the layer holds a texture's
    /// drops for a while after a raise (`apps/larp` `hooks.rs` `mip_drop_hold`).
    pub mip_drop_hold: Option<MipDropHold>,
    pub copy_back: Option<CopyBack>,
    pub video_planes: Option<VideoPlanes>,
    pub heap_events: Option<HeapEvents>,
    pub rain_height_range: Option<RainHeightRange>,
    pub audio_mix_unlock: Option<AudioMixUnlock>,
    /// From SAS CNF LARP LAUNCHER 1.4.2 (SASKOMANDO, GPL-3.0, its `sas` branch, 3c3ed03):
    /// the jump to where the title turns the last frame's camera towards
    /// this one when the turn between them is above a rate (about 330
    /// degrees a second) times the frame's time. The motion vectors are made
    /// from that last camera, so a fast turn's are far too short (at 30
    /// degrees a frame 105 pixels where 530 are true), and the upscaler
    /// draws things twice and breaks up what the camera follows. Made nops
    /// of its length: the way of a slow turn.
    pub turn_limit: Option<Load>,
    /// From larp frontier RC9 (cuddlyblanket, GPL-3.0-or-later, its pull request 13), as
    /// GimzzyLarp 159e75f ships it: where the strand hair's submit (title+0x3B_0180) makes bit
    /// 28 of the hair's draw flags from three bytes that the title sets once, at its start,
    /// only with the `rt_local_shadows` setting above low (`cmp byte [rip+..], 0; je; mov cl,
    /// [rip+..]`, then `or cl, [rip+..]; mov eax, [rbp-10h]; movzx ecx, cl; and ecx, 1; shl
    /// ecx, 1Ch; jmp +5`, which meets the other way at title+0x3B_10CD: `and eax, 0EFFFFFFFh`
    /// and later `or eax, ecx`). With the bit the submit adds a box around a character's
    /// hair (title+0x3B_14B9), the one box of type 4 in the list the sun's tile classifier
    /// (9991e29feaa26e3e) reads; a tile in such a box goes to the four hair programs
    /// (CS_ShadowRenderTiledMiscHair*). At low, the title's own setting, no box is made, the
    /// hair's tiles go to CS_ShadowRenderTiledMiscAlpha, and hair with the sun behind or
    /// beside it glows through its whole volume. `new` sets the bit whatever the bytes say
    /// (`mov eax, [rbp-10h]; mov ecx, 10000000h; jmp title+0x3B_10CD` and a no-op never
    /// reached) over the first three instructions; the rest of the block is no longer
    /// reached, and nothing else in the image branches into it. The three bytes stay the
    /// title's, so the local lights' ray-traced shadows, which they also turn on, do not
    /// change. The box list is bounded (title+0x516_E2D0 drops a box when it is full).
    pub hair_box: Option<Load>,
    /// From PengVIn 16fff0c: `(view) -> byte`, whether the view's heat haze (the shimmer of
    /// hot air) is active: three of the view's parts asked in turn (at +0x44, +0x90 and
    /// +0xDC). Its two callers are the one that decides whether the HeatHaze pass renders
    /// (title+0x17B_D8B4) and the one that sets the pass's flag in the shader constants
    /// (title+0xAA_1241); with a false answer the title binds its fallback texture. The
    /// layer's `heat_haze` option answers false while it is off (`apps/larp` `hooks.rs`
    /// `heat_haze`).
    pub heat_haze: Option<Function>,
    /// From ZiZc3's VI-Patch, as Frontier 9f414d8 ports it: the two `jne`s ahead of the
    /// blocks of the exposure spot meter's function (title+0x49_6970) that apply
    /// `SPOTMETER_aiming` (aiming) and `SPOTMETER_fast` (moving fast). Each block brings a black
    /// vignette and moves the spot the exposure is metered on; with `new` (`jmp`) both are
    /// skipped. The layer's `aim_vignette` option writes `new` while it is off and `old` while
    /// it is on (`apps/larp` `hooks.rs` `aim_vignette`).
    pub aim_vignette: Option<[Load; 2]>,
    /// The title's once-a-frame build of its post-processing settings from
    /// the frame's time-of-day values; the layer's `film_grain` and
    /// `lens_flare` options make their values the ones that do nothing
    /// while it runs (`apps/larp` `hooks.rs` `screen_fx`).
    pub screen_fx: Option<ScreenFx>,
    /// The title's weather and season state, which the layer's weather fix
    /// looks at from the entry of the title's weather update
    /// (`larp_hle::weather`).
    pub weather: Option<Weather>,
    /// Offsets in the image of `mov r8d, 10h` (`41 B8 10 00 00 00`), the
    /// alignment each function that uploads a constant buffer passes to
    /// the transient pool's allocator for it: the deferred uploads
    /// (`gctx_upload_cbv_slot_impl`, `cctx_upload_cbv_slot_impl_q`), the
    /// immediate ones (`gctx_upload_cbv_now_impl`,
    /// `cctx_upload_cbv_now_impl`) and the ranges the caller fills
    /// (`gctx_fill_cbv_now_impl`, `cctx_fill_cbv_now_impl`). The
    /// allocator aligns from the pool's base, top down, and nothing else
    /// reads the alignment: the view's size is rounded by other code, no
    /// two allocations are taken to be adjacent, and a page that fills
    /// earlier is followed by a new one. With 100h the constants lie on
    /// 256 bytes, which a constant buffer view on the PC must.
    pub constant_alignments: &'static [usize],
    /// The title's population density getters, which the crowd and traffic
    /// density options scale (`apps/larp` `hooks.rs` `population`).
    pub population: Option<Population>,
    /// Where the F1-F5 keys run script natives on a script thread
    /// (`larp_hle::cheats`).
    pub cheats: Option<Cheats>,
    /// The title's job graph join and worker pools (`apps/larp` `join_wake.rs`).
    pub task_graph: Option<TaskGraph>,
    /// The ray-traced reflections' grid and its resolve (`apps/larp` `hooks.rs`
    /// `reflections`).
    pub reflections: Option<Reflections>,
    /// The phone's exposure step (`apps/larp` `phone_exposure.rs`).
    pub phone_exposure: Option<PhoneExposure>,
}

/// The title's timecycle modifier set and clear, both of which end in a request that the
/// auto exposure drop its history (`apps/larp` `phone_exposure.rs`). From PengVIn 9293224
/// (GPL-3.0-or-later).
#[derive(Debug, Clone, Copy)]
pub struct PhoneExposure {
    /// The set by hash `(hash)`, the script native's only callee: the modifier looked up, its
    /// index stored as the script's modifier, then the request.
    pub set: Function,
    /// The clear `()`: no modifier and strength 1 stored, then the request.
    pub clear: Function,
    /// Offsets in the image of the counter the request sets (a u32, which the auto exposure
    /// reads and counts down) and of the script's modifier index (an i32, -1 for none).
    pub counter: usize,
    pub script_modifier: usize,
    /// The frames the set and the clear request, and the phone's modifier hash.
    pub frames: u32,
    pub phone: u32,
}

/// From fablinoo/kelvaroq@0.3.1-test.46 (`crates/kelvaroq-game/src/hooks/reflections.rs`;
/// GPL-3.0-or-later, the Kelvaroq contributors): where the title keeps the grid its
/// ray-traced reflections are traced on and how it brings the result to the screen.
#[derive(Debug, Clone, Copy)]
pub struct Reflections {
    /// Per level of `global_illumination_quality` (low to ultra), three u32: the shift from
    /// the screen's size to the reflections'. The build has 1 for the first three levels and
    /// 0 for ultra.
    pub shifts: [usize; 4],
    /// A byte: 1 while the reflections' result is upscaled to the screen from its grid, 0
    /// while it is resolved directly. The build has 1.
    pub upscale: usize,
    /// The title's own store of that byte, `seta byte [rip + disp]`, in its settings update.
    pub update: (usize, [u8; 7]),
    /// The teardown of the reflections' tile lists, `() -> usize`.
    pub teardown: Function,
    /// Two pairs of arrays of three list pointers, a layer each: where the second pair's
    /// lists are also the first's (borrowed, with the direct resolve), the teardown must not
    /// free them twice.
    pub lists: [[usize; 2]; 2],
}

/// The F1-F5 keys' way into the title's scripts (`larp_hle::cheats`).
///
/// `PLAYER_PED_ID`'s native handler (title+0x450_4480, ViceHook's tick
/// site) ends in `jmp` to the release of a lock it took
/// (title+0x4D9_DAB0): scripts call it on nearly every frame, on their
/// script threads. While a key's work waits, that jump is aimed at the
/// layer's hook, which releases the lock and runs the work; when it is
/// done the jump is aimed back. Only the jump's displacement changes, in
/// one aligned 8-byte write, and the handler's first bytes (where
/// ViceHook's own hook and native scan look) are left alone.
#[derive(Debug, Clone, Copy)]
pub struct Cheats {
    /// The aligned 8 bytes that hold the `jmp rel32` (at +2), as the
    /// image has them.
    pub tail: usize,
    pub tail_bytes: [u8; 8],
    /// The lock's release, where the jump goes.
    pub unlock: usize,
    /// Native handlers: the native's id, the handler's offset, and the
    /// offset from it of its cold block, which loads the id (`48 B8+r
    /// imm64` at +3), checked before anything is placed. Found by
    /// ViceHook's scan (0x000NULL/vicehook@baeb45c `src/core.cpp`
    /// `scanNatives`, MIT); the ids are its SDK's
    /// (`template/SDK/inc/natives.h`).
    pub natives: &'static [(u64, usize, usize)],
}

/// From fablinoo/kelvaroq@0.3.1-test.46 (`crates/kelvaroq-game/data/builds/b99f876b74d4a77f.facts`,
/// `[task_graph]`): the title's job graph join and its two worker pools, for the wake of
/// sleeping workers as the frame's thread joins a graph (`apps/larp` `join_wake.rs`). Every
/// range is the image's bytes, compared before the hook is placed.
#[derive(Debug, Clone, Copy)]
pub struct TaskGraph {
    /// The two pools' descriptors, 0x40 bytes each: +0 the workers' flags (pointer; 0x40 bytes
    /// a worker, the busy word at +0x10), +8 the queues (pointer; 0x6008 bytes a level),
    /// +0x10 the pool's index, +0x14 its workers, +0x18 its last level, +0x20 1 once made.
    pub pools: usize,
    /// The frame function's call of the join: the caller that tells the frame's thread.
    pub frame_call: (usize, &'static [u8]),
    /// The join, `(graph) -> usize`: a graph's count of unfinished jobs is the i32 at +0x48.
    pub finish: (usize, &'static [u8]),
    /// The title's own `(pool, workers wanted awake)`: wakes sleeping workers until that many
    /// are busy.
    pub signal: (usize, &'static [u8]),
    /// The one call by which a thread waits for a descriptor another thread is making: a
    /// `call` of `event_wait`.
    pub descriptor_wait: (usize, &'static [u8; 5]),
    /// The title's `(event) -> u32` wait without end (`mov edx, -1`, then the system's wait).
    pub event_wait: (usize, &'static [u8]),
    /// Code that fixes the layout above.
    pub layout: [(usize, &'static [u8]); 5],
}

const HOOKS: &[Hooks] = &[Hooks {
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    constant_alignments: &[0x4D9_F530, 0x4EE_CCD0, 0x3_78DD, 0x4_C11D, 0x248_D6ED, 0x248_D79D],
    pieces: Some(Pieces {
        create: Function {
            rva: 0x006_DC20,
            // Three pushes.
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
            rip_relative: &[],
        },
        lock: Function {
            rva: 0x512_1690,
            // Three pushes.
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            rip_relative: &[],
        },
        graphics_root_view: Function {
            rva: 0x4F8_0240,
            // Three pushes and the frame's allocation.
            entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
            rip_relative: &[],
        },
        compute_root_view: Function {
            rva: 0x248_FF90,
            // The load of window A's base, RIP-relative.
            entry: &[0x4C, 0x8B, 0x0D, 0x29, 0xDB, 0x98, 0x07],
            rip_relative: &[3],
        },
        bvh_geometry: Function {
            rva: 0x4EE_0430,
            // Three pushes.
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
            rip_relative: &[],
        },
        uav_alias: Function {
            rva: 0x06E_B570,
            // Four pushes.
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
            rip_relative: &[],
        },
        loads: &[
            // sub_140033CC0, twice.
            Load { rva: 0x003_3EF9, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
            Load { rva: 0x003_433E, old: &[0x49, 0x8B, 0x51, 0x18], new: &[0x49, 0x8B, 0x51, 0x38] },
            // sub_1409D3540.
            Load { rva: 0x09D_3995, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
            // xmem_vglass_draw_vertex_copy_q.
            Load { rva: 0x0EF_5F6F, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
            // sub_14141F930.
            Load { rva: 0x142_01C5, old: &[0x48, 0x8B, 0x56, 0x18], new: &[0x48, 0x8B, 0x56, 0x38] },
            // sub_1439DAA00.
            Load { rva: 0x39D_B069, old: &[0x49, 0x8B, 0x57, 0x18], new: &[0x49, 0x8B, 0x57, 0x38] },
            // xmem_vglass_entry_draw_vertex_copy_q.
            Load { rva: 0x39D_B2F6, old: &[0x48, 0x8B, 0x57, 0x18], new: &[0x48, 0x8B, 0x57, 0x38] },
            // gbuf_thread_ring_draw_all_q.
            Load { rva: 0x3A0_0EFC, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
            // pass_geom_draw_vb_override_q (displacement at +4).
            Load { rva: 0x43C_5937, old: &[0x49, 0x8B, 0x54, 0x24, 0x18], new: &[0x49, 0x8B, 0x54, 0x24, 0x38] },
            // gctx_bind_vpull_vb_and_ib_q.
            Load { rva: 0x4B9_5C27, old: &[0x48, 0x8B, 0x57, 0x18], new: &[0x48, 0x8B, 0x57, 0x38] },
            // pass_vfxvbuffer_draw_geom_cb.
            Load { rva: 0x4E9_6CBB, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
            // sub_144F80120.
            Load { rva: 0x4F8_01C6, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
            // The compute setter's one caller.
            Load { rva: 0x325_A33B, old: &[0x48, 0x8B, 0x50, 0x18], new: &[0x48, 0x8B, 0x50, 0x38] },
        ],
        calls: PiecesCalls {
            alloc_gpu_memory: 0x247_4690,
            free_gpu_memory: 0x010_86B0,
            wants_d3d_resource: 0x55A_C2B0,
            check_hresult: 0x4E9_B660,
            view_pool_alloc: 0x006_DE60,
            transient_page_release: 0x4DA_9F50,
            plane_layout: 0x512_1980,
            bits_per_element: 0x4D9_F3C0,
            new_rw: 0x06E_BAA0,
            alias_make_views: 0x06E_B6B0,
            alias_views_release: 0x119_0230,
            buffer_release: 0x4FA_F600,
        },
        globals: PiecesGlobals {
            device: 0x75D_F048,
            device_main: 0x875_9D00,
            resource_iid: 0x63F_A690,
            buffer_desc: 0x615_C080,
            window_a: 0x9E1_DAC0,
            window_size: 0x9E1_DAC8,
            window_b: 0x9E1_DAD0,
        },
        graphics_address_at: 0xDA40,
        graphics_size_at: 0xDA60,
        graphics_dirty_at: 0x24,
        graphics_page_at: 0x4_7A00,
        compute_address_at: 0xDAC0,
        compute_size_at: 0xDAE0,
        compute_dirty_at: 0x1_252C,
    }),
    streamed: Some(StreamedChunks {
        place: Function {
            rva: 0x50F_75C0,
            // The load of window A's base, RIP-relative (then the compare
            // with window B's, a short branch and a return).
            entry: &[0x48, 0x8B, 0x05, 0xF9, 0x64, 0xD2, 0x04],
            rip_relative: &[3],
        },
        release: Function {
            rva: 0x4F8_EB60,
            // The frame's allocation.
            entry: &[0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00],
            rip_relative: &[],
        },
        release_map: Function {
            rva: 0x4F8_EA40,
            // Five pushes.
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53],
            rip_relative: &[],
        },
        window_a: 0x9E1_DAC0,
        window_size: 0x9E1_DAC8,
        window_b: 0x9E1_DAD0,
        // Each begins with four pushes (r15, r14, r13, r12).
        vertex_copy_fills: [
            Function { rva: 0x9B_1CC0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
            Function { rva: 0xF8_33E0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
            Function { rva: 0x336_1680, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
        ],
    }),
    stream_pager: Some(StreamPager {
        // Four pushes (r15, r14, r13, r12).
        init: Function { rva: 0x1E6_C110, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
        // Four pushes (r14, rsi, rdi, rbx).
        alloc_map: Function { rva: 0x14_C640, entry: &[0x41, 0x56, 0x56, 0x57, 0x53], rip_relative: &[] },
        // Three pushes (r15, r14, r13).
        free_map: Function { rva: 0x4F8_ED40, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // Four pushes (r14, rsi, rdi, rbx).
        span_encode: Function { rva: 0x4FF_D920, entry: &[0x41, 0x56, 0x56, 0x57, 0x53], rip_relative: &[] },
        // Six pushes (r15, r14, rsi, rdi, rbp, rbx).
        readback_dest: Function {
            rva: 0x97_99E0,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
            rip_relative: &[],
        },
        readback_calls: ReadbackCalls {
            substitute: 0x248_4B20,
            blocks: 0x515_1F10,
            bits: 0x4D9_F3C0,
            getter: 0x97_9BC0,
            set_getter: 0x19_C380,
            copy_wanted: 0x4F6_68F0,
            new16: 0x4F9_7130,
            plain_size: 0x97_9820,
        },
        lock: 0x71B_FAD8,
        lock_fn: 0x4B40,
        unlock_fn: 0x4D9_DAB0,
        used: 0x98D_26D8,
        budget: 0x9C3_E060,
        starved: 0x98D_26D0,
        peak: 0x75D_DB98,
        // `sys_pause_update_q` at title+0x22264D0 (`or`/`and` of the byte at
        // +0x2226990/+0x22269A0); the kind 2 request at +0x23D5232 (larpcity 9704be8d6).
        pause: 0x744_6278,
        prereserved: 0x71B_F970,
        prereserved_size: 0x71B_F980,
        window_a: 0x9E1_DAC0,
        window_size: 0x9E1_DAC8,
        window_b: 0x9E1_DAD0,
    }),
    // `push r15`, `push r14`, `push rsi`, `push rdi`; `push rbx` and
    // `sub rsp, 40h` follow.
    render_phases_create: Some(Function { rva: 0x1D8_7EF0, entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57], rip_relative: &[] }),
    // `push rsi`, `sub rsp, 30h`; `mov rsi, rcx` and a call follow.
    ingame_tick: Some(Function { rva: 0x81_2620, entry: &[0x56, 0x48, 0x83, 0xEC, 0x30], rip_relative: &[] }),
    // `sub rsp, 58h`, `mov rax, cs:g_frame_index`.
    post_frame_token: Some(Function {
        rva: 0x248_44D0,
        entry: &[0x48, 0x83, 0xEC, 0x58, 0x48, 0x8B, 0x05, 0x2D, 0x9E, 0x86, 0x04],
        rip_relative: &[7],
    }),
    global_tables: Some(GlobalTables {
        // Each begins with four pushes (r15, r14, r13, r12).
        binds: [
            Function { rva: 0x4D_5880, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
            Function { rva: 0x10_2830, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
        ],
        written: 0x765_1190,
        blocks: 62,
        // Four pushes (r15, r14, r13, r12).
        rings: Some(Function { rva: 0xCC_8170, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] }),
    }),
    descriptor_tables: Some(DescriptorTables {
        // Each begins with eight pushes and the frame's allocation; the
        // first four pushes (r15, r14, r13, r12) are displaced.
        fills: [
            Function { rva: 0x4D9_EFD0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
            Function { rva: 0x4EE_C8E0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], rip_relative: &[] },
        ],
        objects: 0x765_0D90,
        count: 124,
        made: 0x765_118C,
        layout_at: 8,
        table_at: 0x10,
    }),
    wcheap: Some(WcHeapWrites {
        unlock: Function {
            rva: 0x4E8_ABE0,
            // The lock kept in r8, the load of its unmap resource.
            entry: &[0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10],
            rip_relative: &[],
        },
        release: Function {
            rva: 0x4FA_FE10,
            // A push and the frame's allocation.
            entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
            rip_relative: &[],
        },
        ring_fill: Function {
            rva: 0x249_59D0,
            // Three pushes.
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
            rip_relative: &[],
        },
        taken_rings: [
            Function {
                rva: 0x5D1_58A0,
                // Three pushes and the frame's allocation.
                entry: &[0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00],
                rip_relative: &[],
            },
            Function {
                rva: 0x22_C990,
                // Four pushes (r15, r14, r13, r12).
                entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
                rip_relative: &[],
            },
            Function {
                rva: 0x15E_1170,
                // Three pushes and the frame's allocation.
                entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
                rip_relative: &[],
            },
            // `gbuf_ring_1498FB580_create`: ring 1498FB580's three members
            // and nothing else; one caller. Its window opens in the game
            // tick and closes before the frame that names the member is
            // recorded.
            Function {
                rva: 0xCB_C970,
                // Three pushes and the frame's allocation.
                entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x50],
                rip_relative: &[],
            },
        ],
        object_rings: [
            // `gbuf_rec64_ring_create`: the rec64 ring's two members.
            Function {
                rva: 0xCB_BFE0,
                // Two pushes and the frame's allocation.
                entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x58],
                rip_relative: &[],
            },
        ],
        buffer_release: Function {
            rva: 0x4FA_FDB0,
            // A push and the frame's allocation.
            entry: &[0x56, 0x48, 0x83, 0xEC, 0x40],
            rip_relative: &[],
        },
    }),
    subrender: Some(&crate::subrender::SUBRENDER),
    viewports: Some(Viewports {
        // g_frame_viewports_q; g_frame_render_thread +0x58 and +0x5C, as
        // pass_postfx_chain_q picks between them.
        table: 0xA94_BBB0,
        record: 0x730,
        index: [0xA21_0D10, 0xA21_0D14],
        thread_flags: 0x12D8,
        thread_mask: 0x26,
        camera: 0xC0,
        perspective: 0x6D0,
    }),
    capacities: Some(Capacities {
        wc_heap: [(0x618_6268, 0x4FD0_0000), (0x618_62B8, 0x8970_0000)],
        wc_heap_allocator: 0x71C_2808,
        // Four pushes and the frame's allocation.
        wc_heap_alloc: Function {
            rva: 0x221_A620,
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
            rip_relative: &[],
        },
        alias_pages: [(0x1D4_88AC, 0xB8, 0x1290), (0x1D4_88B1, 0xBE, 0x2C60)],
        alias_page_table: 0x75E_AEE0,
        alias_page_table_uses: [
            (0x247_3FA1, [0x4C, 0x8D, 0x1D]),
            (0x247_4079, [0x4C, 0x8D, 0x1D]),
            (0x247_40EC, [0x4C, 0x8D, 0x1D]),
            (0x5EB_278D, [0x4C, 0x8D, 0x05]),
        ],
    }),
    // push rsi, rdi, rbp, rbx; sub rsp, 28h; mov ebp, [r8+4]; mov rdi, r8.
    range_allocator: Some(RangeAllocator {
        slot_ensure: Function {
            rva: 0xBC_0380,
            entry: &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x41, 0x8B, 0x68, 0x04, 0x4C, 0x89, 0xC7],
            rip_relative: &[],
        },
        lock_object: 0x76B_8E70,
        lock: 0x4B40,
        unlock: 0x4D9_DAB0,
        // cmp word [908F030h], cx; je short (the free node's head check).
        is_free_node_head: Load {
            rva: 0xAD_52DB,
            old: &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x74, 0x0A],
            new: &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x76, 0x0A],
        },
    }),
    pool_take_trap: Some(Load {
        rva: 0xC3_263B,
        old: &[0x31, 0xFF, 0xE9, 0xA6, 0x00, 0x00, 0x00, 0xCC, 0x31, 0xFF],
        new: &[0x31, 0xFF, 0xE9, 0xA6, 0x00, 0x00, 0x00, 0xEB, 0xF7, 0xCC],
    }),
    record_pools: Some(RecordPools {
        // push r15, r14, rsi, rdi, rbx; sub rsp, 40h. It adds the two u64
        // sizes at title+0xA943918 (vpaddq) and rounds them to 64 KiB.
        slabs_init: Function {
            rva: 0x5C5_FF00,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40],
            rip_relative: &[],
        },
        r3_slab_size: 0xA94_3918,
        r4_slab_size: 0xA94_3920,
        // push r15, r14, r13, r12, rsi, rdi, rbp, rbx; its one caller
        // (title+0xCBA720) passes a 32-byte config copied to its stack, and
        // at title+0xCC83ED it reads the count at +0x18 and stores it times 48.
        layout_init: Function {
            rva: 0x0CC_8170,
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
            rip_relative: &[],
        },
        record48_count_at: 0x18,
        // mov rax, [rip + 0x5AEFFD9] (the pool config); then the pool's hash
        // from a table by index and a jump to the size lookup, default 1.
        count_lookup: Function {
            rva: 0x50C_EF10,
            entry: &[0x48, 0x8B, 0x05, 0xD9, 0xFF, 0xAE, 0x05],
            rip_relative: &[3],
        },
        record32_pool: 9,
    }),
    job_pool: Some(JobPool {
        // In the pool's maker (title+0x5ADA140): `mov r8d, 2B868553h; mov
        // r9d, 1` then this call; the count goes on to the pool of 0x9660-byte
        // contexts.
        size_lookup: CallSite { rva: 0x5AD_A160, bytes: [0xE8, 0xDB, 0x4D, 0x5F, 0xFF] },
        lookup: 0x50C_EF40,
        hash: 0x2B86_8553,
    }),
    record_set_guard: Some(RecordSetGuard {
        pusher: Function {
            rva: 0x04E4_E010,
            // push r14; push rsi; push rdi; push rbx; sub rsp, 0x28.
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
            rip_relative: &[],
        },
        kill: 0x04E4_E790,
        compact: 0x0529_6600,
        checks: &[
            (
                0x04E4_E010,
                &[
                    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x4D, 0x89, 0xCE, 0x4C, 0x89,
                    0xC3, 0x41, 0xB0, 0x1A, 0x41, 0xB1, 0x20, 0x48, 0x89, 0xCE, 0xE8, 0x63, 0x4D, 0xF5,
                    0xFF,
                ],
                "type-0x1a pusher",
            ),
            (
                0x04E4_E790,
                &[
                    0x56, 0x48, 0x83, 0xEC, 0x20, 0x0F, 0xB7, 0x41, 0x0C, 0xA9, 0x00, 0x10, 0x00, 0x00,
                    0x75, 0x1A, 0x25, 0xFF, 0xEF, 0x00, 0x00, 0xC7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00,
                    0xC6, 0x41, 0x0F, 0x00, 0x66, 0x89, 0x41, 0x0C,
                ],
                "record kill",
            ),
            (
                0x04E4_E7BA,
                &[0x48, 0x89, 0xCE, 0xE8, 0xDE, 0x34, 0xF8, 0xFF],
                "record kill release call",
            ),
            (
                0x0529_6600,
                &[
                    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83,
                    0xEC, 0x18,
                ],
                "record-set compact",
            ),
            (
                0x04DA_2EAC,
                &[0x49, 0x89, 0x5E, 0x08, 0x66, 0x41, 0x89, 0x7E, 0x28],
                "grow 16-bit cap store",
            ),
            (
                0x04E4_E59E,
                &[0x80, 0xFB, 0x1A, 0x74, 0xB8],
                "dedup type-0x1a exemption",
            ),
            (
                0x04E4_DF49,
                &[0xE8, 0xC2, 0x00, 0x00, 0x00],
                "type-0x1a pusher call site",
            ),
        ],
    }),
    upscaler_mode: Some(UpscalerMode {
        pick: Function {
            rva: 0x7E_93F0,
            // The frame's allocation and the compare of the caps' guard
            // byte, RIP-relative (an 8-bit immediate after it).
            entry: &[0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0x6D, 0xF0, 0x3A, 0x07, 0x00],
            rip_relative: &[6],
        },
        caps: 0x7B9_846C,
        render_size: Function {
            rva: 0x28E_F680,
            // push r14, rsi, rdi, rbx.
            entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
            rip_relative: &[],
        },
        reset_sizes: Function {
            rva: 0x261_92A0,
            // push rsi; sub rsp, 0x210.
            entry: &[0x56, 0x48, 0x81, 0xEC, 0x10, 0x02, 0x00, 0x00],
            rip_relative: &[],
        },
        reset_request: 0x75D_E420,
    }),
    // sub rsp, 28h; mov dl, 1.
    bvh_alloc: Some(Function { rva: 0x56A_BF90, entry: &[0x48, 0x83, 0xEC, 0x28, 0xB2, 0x01], rip_relative: &[] }),
    // A push and the frame's allocation.
    bvh_free: Some(Function { rva: 0xBF_AFB0, entry: &[0x56, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] }),
    bvh_arena: Some(0x842_0808),
    // mov rax, rcx; sub rax, [the pool's base], RIP-relative.
    view_pool_free: Some(Function {
        rva: 0x4FB_0580,
        entry: &[0x48, 0x89, 0xC8, 0x48, 0x2B, 0x05, 0x5E, 0x6F, 0x63, 0x02],
        rip_relative: &[6],
    }),
    settings: Some(SettingsManager {
        apply: Function {
            rva: 0x1D7_0C40,
            // push r15, r14, r13, r12, rsi, rdi, rbp, rbx.
            entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
            rip_relative: &[],
        },
        // push rsi; sub rsp, 20h.
        update: Function { rva: 0xCA_B420, entry: &[0x56, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] },
        // mov edx, [rcx+840h]; mov al, 1.
        needs_update: Function { rva: 0x4F_6C90, entry: &[0x8B, 0x91, 0x40, 0x08, 0x00, 0x00, 0xB0, 0x01], rip_relative: &[] },
        current_at: 0x848,
        pending_flag_at: 0x2488,
        restart_flag_at: 0x248B,
        set_slot: 0x40,
    }),
    // The world LOD scale (a f32, reset to 1.0 at +0x1df504d and zeroed at
    // +0x5c7c855) and the metres global it is made into. The latter is
    // never clobbered: the hold does not write it.
    lod_scale: Some(LodScale { scale: 0x0A15_E200, metres: 0x06B5_20B0 }),
    tex_job_limits: Some(0x9C3_E1C0),
    mip_drop_hold: Some(MipDropHold {
        // push rsi; push rdi; and ecx, 0FFFh.
        eligible: Function { rva: 0xF_CF00, entry: &[0x56, 0x57, 0x81, 0xE1, 0xFF, 0x0F, 0x00, 0x00], rip_relative: &[] },
        slots: 0x9C3_E108,
    }),
    copy_back: Some(CopyBack {
        // push rsi, rdi, rbx; sub rsp, 20h.
        view_init: Function { rva: 0x1FE_2E30, entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] },
        // push r15, r14, rsi, rdi, rbp, rbx.
        views_setup: Function { rva: 0x4F4_1850, entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53], rip_relative: &[] },
        // push rsi, rdi; sub rsp, 38h.
        target_create: Function { rva: 0x291_3410, entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38], rip_relative: &[] },
        // sub rsp, 28h; movsxd rax, [rip+disp] (never run again: its
        // displacement needs no fixing).
        targets_a_clear: Function {
            rva: 0x5EB_EA10,
            entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x63, 0x05, 0xBD, 0x57, 0x7F, 0x01],
            rip_relative: &[],
        },
        // push rsi, rdi, rbx; sub rsp, 30h.
        copy_from_texture: Function { rva: 0x97_9650, entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30], rip_relative: &[] },
        // push rsi; sub rsp, 20h.
        free_copy_dest: Function { rva: 0x1F7_9130, entry: &[0x56, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] },
        // push rsi, rdi, rbx; sub rsp, 30h.
        query_item_create: Function { rva: 0x292_60E0, entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30], rip_relative: &[] },
        query_read: CallSite { rva: 0x149_1356, bytes: [0xE8, 0xE5, 0x15, 0xB4, 0x03] },
        calls: CopyBackCalls {
            bits_per_element: 0x4D9_F3C0,
            thread_id: 0x63F0,
            uav_target_create: 0x291_34E0,
            uav_target_create_square: 0x291_34B0,
            query_item_buffer: 0x1FB_66C0,
            fill_watersystemheightmap: 0xB_4760,
            fill_heightmap_bc7: 0xB_46E0,
            fill_rgba8_256x128: 0xB_4670,
            gpu_address: 0x4EC_C8F0,
            cmdlist_begin: 0x18_8430,
            free: 0x4D9_C130,
        },
        globals: CopyBackGlobals {
            region_map_layout: 0x7EC_8940,
            views: [0x7ED_03D0, 0x7EC_8950, 0x7ED_0410],
            query_sampler: 0x7EC_8678,
            query_scale: 0xA91_D740,
            context_list: 0x1_27C8,
            context_begin: 0x1_2780,
            tls_thread_id: 0x1438,
            tls_thread_id_set: 0x1440,
        },
    }),
    video_planes: Some(VideoPlanes {
        // push rsi, rdi, rbx; sub rsp, 20h.
        writeback: Function { rva: 0x532_F140, entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] },
        no_textures_at: 408,
        state_at: 452,
        playing: 9,
        set_at: 108,
        sets_at: 112,
        set_stride: 80,
        plane_stride: 16,
        sets: 3,
        planes: 5,
    }),
    heap_events: Some(HeapEvents {
        // lea rax, [rdx+rcx-1].
        writeback: Function { rva: 0x4E4_B670, entry: &[0x48, 0x8D, 0x44, 0x0A, 0xFF], rip_relative: &[] },
        // movzx eax, byte [rip+...] (a buffer index), RIP-relative.
        flip: Function { rva: 0x267_84B0, entry: &[0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05], rip_relative: &[3] },
        // push r15, r14, r13.
        enqueue_lists: Function { rva: 0x2A_42D0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r15, r14, r13.
        enqueue_batch: Function { rva: 0x60_7530, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r15, r14, r13.
        discard_batch: Function { rva: 0x1F_6130, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r15, r14, rsi.
        kick: Function { rva: 0x5_7300, entry: &[0x41, 0x57, 0x41, 0x56, 0x56], rip_relative: &[] },
        // push r15, r14, rsi.
        kick_async: Function { rva: 0x9_4460, entry: &[0x41, 0x57, 0x41, 0x56, 0x56], rip_relative: &[] },
        // push rsi, rbx; sub rsp, 28h.
        end_phase_submit: Function { rva: 0x6_0780, entry: &[0x56, 0x53, 0x48, 0x83, 0xEC, 0x28], rip_relative: &[] },
        // push r15, r14, r13.
        material_create: Function { rva: 0x4F9_66A0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r15, r14, r13.
        material_set_param: Function { rva: 0x4F9_6890, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r15, r14, r12.
        material_copy_param: Function { rva: 0x128_08C0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54], rip_relative: &[] },
        // push r15, r14, r12.
        material_set_texture: Function { rva: 0x4F6_69B0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54], rip_relative: &[] },
        // push rbp, r15, r14.
        material_rebuild_textures: Function { rva: 0x249_A790, entry: &[0x55, 0x41, 0x57, 0x41, 0x56], rip_relative: &[] },
        // push r15, r14, r13.
        material_bind: Function { rva: 0x4DA_8BD0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r14, rsi, rdi, rbx.
        record_rebuild: Function { rva: 0x4F3_F640, entry: &[0x41, 0x56, 0x56, 0x57, 0x53], rip_relative: &[] },
        // push r15, r14, r13.
        drawpacket_build: Function { rva: 0x35A_3B80, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        // push r15, r14, r13.
        view_finish: Function { rva: 0x3_1890, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        view_items: ViewItems {
            view_at: 0x184,
            lists: 0x856_3F08,
            list_stride: 16,
            count_at: 4,
            entries_at: 8,
            entry: 24,
            entry_entity_at: 8,
            skip_at: 0x33C,
            skip_bit: 4,
            item_count_at: 0x2B0,
            items_at: 0x160,
            items_most: 23,
            item_key_at: 0xA0,
            view_shift: 25,
            sub_shift: 23,
            sub_mask: 3,
            lod_lists_at: 0x28,
            lods: 4,
            list_entry: 4,
            record_count_at: 32,
            map: 0x876_FC48,
            map_group: 0x90,
            entry_object_at: 0,
            pool_at: 0x30,
            pools: 0xABB_E7C0,
            pool_stride_at: 8,
            pool_generations_at: 0x28,
        },
        frame_heaps: FrameHeapGlobals {
            base: 0x77A_E310,
            state: 0x77A_E340,
            buffers: 0x77A_E1D0,
            buffer_stride: 0x18,
            buffer_slots: 3,
            sizes: 0x77A_E260,
            counts: 0x77A_E280,
            written_back: [1, 2, 3],
            cards: [4],
        },
        transient: TransientPages {
            pool_base: 0x75D_F1B8,
            page_count: 0x75D_F1C8,
            page_size: 0x75D_F1CC,
            batch_entries_at: 0x58,
            entry_next_at: 0x70,
            entry_freed_at: 0x68,
            page_next_at: 0x38,
            page_memory_at: 0x10,
            entry_taken_at: 0x60,
            page_next_taken_at: 0x30,
            page_at: 0x88,
            cursor_at: 0x90,
            left_at: 0x98,
            trim: 0x80,
            context_cmdbuf_at: 0x1_2780,
            submit_flag_at: 0xC,
            submit_flag: 1,
            // The close-and-release routine 0x144DAA110 calls the close 0x140007270 at +0xB.
            close_call: CallSite { rva: 0x4DA_A11B, bytes: [0xE8, 0x50, 0xD1, 0x25, 0xFB] },
            close: 0x7270,
            page_refs_at: 0x20,
            page_generation_at: 0x24,
            page_owner_at: 0x40,
            batch_below: 0x590,
        },
        materials: MaterialInstances {
            handles_at: 0x30,
            handle: 16,
            stamp_at: 8,
            block_count_at: 0,
            block_sizes_at: 24,
            params_at: 80,
            param_stride: 16,
            param_block_at: 8,
            param_kind_at: 12,
            param_constant: 3,
            table_slots_at: 3325,
            table_slot: 4,
            bind_root_at: 0,
            bind_view_at: 1,
            bind_textures_at: 2,
            no_root_constant: 0xFF,
        },
        record_pool: RecordPool {
            rebuild_at: 16,
            index_mask: 0x3F_FFFF,
            pool: 0x8F2_37C8,
            records_at: 16,
            stride_at: 32,
            record: 48,
        },
        draw_record_at: 0x60,
        draw_record: 92,
    }),
    rain_height_range: Some(RainHeightRange {
        // push rsi, rdi; sub rsp, 38h.
        prepare: Function { rva: 0x200_E050, entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38], rip_relative: &[] },
        reads: [
            CallSite { rva: 0x359_DEFD, bytes: [0xE8, 0x2E, 0xB5, 0xC0, 0xFD] },
            CallSite { rva: 0x359_DF10, bytes: [0xE8, 0x1B, 0xB5, 0xC0, 0xFD] },
        ],
        range_at: 0xF50,
    }),
    audio_mix_unlock: Some(AudioMixUnlock {
        // je title+0x526_7CFB (the epilogue and ret that skip the unlock).
        rva: 0x526_7747,
        bytes: [0x0F, 0x84, 0xAE, 0x05, 0x00, 0x00],
        // mov rcx, rdi; add rsp, 468h; pop rbx, rbp, rdi, rsi, r12, r13,
        // r14, r15; vzeroupper; jmp title+0x4D9_DAB0 (the unlock).
        tail: 0x526_7C7F,
        tail_bytes: [
            0x48, 0x89, 0xF9, 0x48, 0x81, 0xC4, 0x68, 0x04, 0x00, 0x00, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D,
            0x41, 0x5E, 0x41, 0x5F, 0xC5, 0xF8, 0x77, 0xE9, 0x13, 0x5E, 0xB3, 0xFF,
        ],
    }),
    // ja +326h becomes nops.
    turn_limit: Some(Load { rva: 0x87_52D4, old: &[0x0F, 0x87, 0x26, 0x03, 0, 0], new: &[0x90; 6] }),
    hair_box: Some(Load {
        rva: 0x3B_10A5,
        old: &[0x80, 0x3D, 0x34, 0x9A, 0x9C, 0x08, 0x00, 0x74, 0x1A, 0x8A, 0x0D, 0x75, 0x8B, 0x9A, 0x08],
        new: &[0x8B, 0x45, 0xF0, 0xB9, 0x00, 0x00, 0x00, 0x10, 0xEB, 0x1E, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    }),
    // `push rsi`, `sub rsp, 20h`; `mov rsi, rcx`, `add rcx, 44h` and a call follow.
    heat_haze: Some(Function { rva: 0xAA_1290, entry: &[0x56, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] }),
    // `cmp byte [rip+...], 1; jne +27h` and `test al, 40h; sete cl; or cl, bl; test cl, 1;
    // jne +43h`, read in this image; each `jne` becomes `jmp`.
    aim_vignette: Some([
        Load {
            rva: 0x49_6AAF,
            old: &[0x80, 0x3D, 0xF6, 0x0F, 0x70, 0x07, 0x01, 0x75, 0x27],
            new: &[0x80, 0x3D, 0xF6, 0x0F, 0x70, 0x07, 0x01, 0xEB, 0x27],
        },
        Load {
            rva: 0x49_6B47,
            old: &[0xA8, 0x40, 0x0F, 0x94, 0xC1, 0x08, 0xD9, 0xF6, 0xC1, 0x01, 0x75, 0x43],
            new: &[0xA8, 0x40, 0x0F, 0x94, 0xC1, 0x08, 0xD9, 0xF6, 0xC1, 0x01, 0xEB, 0x43],
        },
    ]),
    // larpcity/larp crates/larp-hle/src/weather.rs (v1.3.1, e04f8f0a on main), each
    // instruction and entry read again in this image.
    // From larpcity/larp's screenfx.rs (v1.3.1): the builder, called only from
    // title+0x162_DDA4 with no argument, and its own reads of the two values.
    screen_fx: Some(ScreenFx {
        // push r15, r14, r13, r12, rsi.
        builder: Function { rva: 0x162_DDB0, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56], rip_relative: &[] },
        values: 0xAB4_8D40,
        film_grain: 0x28F,
        lens_flare: 0x33C,
        reads: [
            RipUse { rva: 0x162_F11A, len: 8, op: &[0xC5, 0xFB, 0x10, 0x05], target: 0xAB4_977C }, // postfx_noise
            RipUse { rva: 0x163_03B1, len: 8, op: &[0xC5, 0xFB, 0x10, 0x05], target: 0xAB4_9A30 }, // postfx_lens_flares_intensity
        ],
    }),
    weather: Some(Weather {
        // push rsi; sub rsp, 50h.
        update: Function { rva: 0x237_0F50, entry: &[0x56, 0x48, 0x83, 0xEC, 0x50], rip_relative: &[] },
        // push rsi; sub rsp, 40h; vmovups ymm0, [rcx].
        hold_expired: Function { rva: 0x237_10A0, entry: &[0x56, 0x48, 0x83, 0xEC, 0x40, 0xC5, 0xFC, 0x10, 0x01], rip_relative: &[] },
        // sub rsp, 28h; vxorps xmm1, xmm1, xmm1; mov ecx, -1; mov r8b, 1; mov dword [forced], ...
        clear_forced: Function {
            rva: 0x237_0E70,
            entry: &[0x48, 0x83, 0xEC, 0x28, 0xC5, 0xF0, 0x57, 0xC9, 0xB9, 0xFF, 0xFF, 0xFF, 0xFF, 0x41, 0xB0, 0x01, 0xC7, 0x05],
            rip_relative: &[],
        },
        // push rsi; movzx r9d, word [set count].
        set_cycle_by_hash: Function { rva: 0x237_0890, entry: &[0x56, 0x44, 0x0F, 0xB7, 0x0D], rip_relative: &[] },
        weather_lock: 0xAB4_5E60,
        lock: 0x4B40,
        unlock: 0x4D9_DAB0,
        over_type: 0xAB4_61B0,
        hold_until: 0xAB4_61C8,
        forced_type: 0xAB4_61CC,
        frozen: 0xAB4_61D0,
        transition_from: 0xAB4_61E8,
        sets: 0xAB4_6538,
        set_count: 0xAB4_6540,
        active_set: 0xAB4_6548,
        active_cycle: 0xAB4_654C,
        clock: 0xAB5_CDC0,
        flags_capacity: 0x9DF_7A28,
        flags_used: 0x9DF_7A2C,
        flags_entries: 0x9DF_7A30,
        type_count: 0xAB4_5E80,
        types: 0xAB4_5EB8,
        uses: &[
            RipUse { rva: 0x237_0F62, len: 7, op: &[0x80, 0x3D], target: 0xAB4_61D0 }, // the update's frozen test
            RipUse { rva: 0x237_0F9B, len: 7, op: &[0x83, 0x3D], target: 0xAB4_61CC }, // the update's forced type test
            RipUse { rva: 0x237_0976, len: 6, op: &[0x8B, 0x05], target: 0xAB4_61E8 }, // the scripted transition read
            RipUse { rva: 0x237_0FA8, len: 6, op: &[0x8B, 0x05], target: 0xAB4_6548 }, // the update's active set read
            RipUse { rva: 0x237_0FAE, len: 7, op: &[0x48, 0x8B, 0x0D], target: 0xAB4_6538 }, // the update's season sets read
            RipUse { rva: 0x237_0FB5, len: 6, op: &[0x8B, 0x15], target: 0xAB4_654C }, // the update's active cycle read
            RipUse { rva: 0x236_FB3C, len: 7, op: &[0x0F, 0xB7, 0x15], target: 0xAB4_6540 }, // the season set count read
            RipUse { rva: 0x237_0891, len: 8, op: &[0x44, 0x0F, 0xB7, 0x0D], target: 0xAB4_6540 }, // set-cycle-by-hash's count
            RipUse { rva: 0x237_089E, len: 7, op: &[0x4C, 0x8B, 0x15], target: 0xAB4_6538 }, // set-cycle-by-hash's sets
            RipUse { rva: 0x237_1038, len: 8, op: &[0xC5, 0xFC, 0x10, 0x05], target: 0xAB5_CDC0 }, // the update's clock read
            RipUse { rva: 0x237_104C, len: 5, op: &[0xE8], target: 0x237_10A0 }, // the update's expired hold test
            RipUse { rva: 0x237_1055, len: 10, op: &[0xC7, 0x05], target: 0xAB4_61C8 }, // the update's expired hold clear
            RipUse { rva: 0x237_10DF, len: 6, op: &[0x8B, 0x35], target: 0xAB4_61C8 }, // the expired hold test's read
            RipUse { rva: 0x237_0E80, len: 10, op: &[0xC7, 0x05], target: 0xAB4_61CC }, // the release's forced type write
            RipUse { rva: 0x237_0E8F, len: 7, op: &[0xC6, 0x05], target: 0xAB4_61D0 }, // the release's frozen write
            RipUse { rva: 0x237_1B69, len: 6, op: &[0x8B, 0x0D], target: 0xAB4_61B0 }, // the timed transition's type read
            RipUse { rva: 0x1AC_662F, len: 7, op: &[0x44, 0x8B, 0x05], target: 0x9DF_7A28 }, // the flag lookup's capacity
            RipUse { rva: 0x1AC_6642, len: 7, op: &[0x48, 0x8B, 0x05], target: 0x9DF_7A30 }, // the flag lookup's entries
            RipUse { rva: 0x3B2_6D10, len: 6, op: &[0xFF, 0x05], target: 0x9DF_7A2C }, // the flag insert's count
            RipUse { rva: 0x4C3_9B00, len: 7, op: &[0x48, 0x8D, 0x0D], target: 0xAB4_5E60 }, // a caller's weather lock
            RipUse { rva: 0x4C3_9B07, len: 5, op: &[0xE8], target: 0x4B40 }, // its lock call
            RipUse { rva: 0x4C3_9B46, len: 5, op: &[0xE8], target: 0x237_0890 }, // its set-cycle-by-hash call
            RipUse { rva: 0x4C3_9B59, len: 5, op: &[0xE9], target: 0x4D9_DAB0 }, // its unlock jump
            RipUse { rva: 0x236_F4FA, len: 6, op: &[0x8B, 0x1D], target: 0xAB4_5E80 }, // the type loader's count
            RipUse { rva: 0x236_F500, len: 7, op: &[0x4C, 0x8B, 0x35], target: 0xAB4_5EB8 }, // its table
            RipUse { rva: 0x237_15AC, len: 7, op: &[0x48, 0x8B, 0x0D], target: 0xAB4_5EB8 }, // the update's blend's table
        ],
        // The type loader's `imul r15, rbx, 38h; mov [r14+r15+28h], rax`
        // (the settings) and `mov [r14+r15+30h], rax` (the kind).
        type_writes: [
            (0x236_F50A, &[0x4C, 0x6B, 0xFB, 0x38, 0x4B, 0x89, 0x44, 0x3E, 0x28]),
            (0x236_F51B, &[0x4B, 0x89, 0x44, 0x3E, 0x30]),
        ],
        // The release's `mov dword [forced], -1` and `mov byte [frozen], 0` immediates.
        release_writes: [(0x237_0E86, &[0xFF; 4]), (0x237_0E95, &[0])],
        season_hashes: [0x3EAC_282A, 0x6A4F_DBC9, 0x91F6_D955, 0x6C51_F409],
        story: [
            (0x9817_5B29, 0x6C51_F409, 0xB0F3_4E0C, "autumn, cycle 0"),
            (0x47B0_3A5C, 0x91F6_D955, 0xE402_EEEA, "summer, cycle 0"),
            (0x35C1_167E, 0x6A4F_DBC9, 0x6F9D_6D8A, "spring, cycle 1"),
            (0x63F7_F2EB, 0x6A4F_DBC9, 0x011C_FBC6, "spring, cycle 0"),
            (0x0161_2DBB, 0x3EAC_282A, 0xD74C_17E3, "winter, cycle 1"),
        ],
    }),
    // vodka (skuza-oss) 225e47f8, from larpcity/larp PR #2563. Read in this
    // image: four leaves that load a global and multiply it by others
    // (`vmovss xmm0, [rip+disp32]` first), and one with a frame that reads
    // no argument; all return the f32 in xmm0.
    population: Some(Population {
        // sub rsp, 48h; vmovaps [rsp+30h], xmm7.
        ped_desired_scale: Function {
            rva: 0x4_0580,
            entry: &[0x48, 0x83, 0xEC, 0x48, 0xC5, 0xF8, 0x29, 0x7C, 0x24, 0x30],
            rip_relative: &[],
        },
        ped_density: Function { rva: 0x4ED_4F00, entry: &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x09, 0xF0, 0x01], rip_relative: &[4] },
        ped_scenario_density: Function { rva: 0xE_9F40, entry: &[0xC5, 0xFA, 0x10, 0x05, 0x3C, 0xB9, 0xCE, 0x06], rip_relative: &[4] },
        vehicle_density: Function { rva: 0x513_F300, entry: &[0xC5, 0xFA, 0x10, 0x05, 0x0C, 0x8A, 0x36, 0x05], rip_relative: &[4] },
        vehicle_parked_density: Function {
            rva: 0x4F5_66A0,
            entry: &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x16, 0x55, 0x05],
            rip_relative: &[4],
        },
    }),
    // Our own reading of this image (`pop rdi; pop rsi; jmp 4D9DAB0h`,
    // then the cold block's first byte); the handlers from ViceHook's scan.
    cheats: Some(Cheats {
        tail: 0x450_44C0,
        tail_bytes: [0x5F, 0x5E, 0xE9, 0xE9, 0x95, 0x89, 0x00, 0x48],
        unlock: 0x4D9_DAB0,
        natives: &[
            (0x26A8_372B_B81C_7A4F, 0x450_1320, 0x37), // GET_PLAYER_INDEX
            (0x2DFE_46C8_D8A0_DAA1, 0x450_13E0, 0x4C), // GET_PLAYER_PED
            (0x9410_969F_AAAD_A3CB, 0x446_8FF0, 0x3A), // GET_ID_OF_THIS_THREAD
            (0x030E_FF3E_8820_56A7, 0x3E8_5700, 0x22), // GET_FRAME_COUNT
            (0x3BD9_0347_5A3C_78C9, 0x3C1_4370, 0x48), // SET_ENTITY_INVINCIBLE
            (0x46F1_79E0_F2F9_2ADD, 0x3C1_3310, 0x48), // SET_ENTITY_CAN_BE_DAMAGED
            (0x76DA_47AD_CB9C_F589, 0x3E9_0490, 0x62), // SET_EVERYONE_IGNORE_PLAYER
            (0x3CDC_5451_252F_7504, 0x3E9_0FF0, 0x62), // SET_POLICE_IGNORE_PLAYER
            (0x11DC_91E6_D75B_42D3, 0x3E9_0B70, 0x36), // SET_MAX_WANTED_LEVEL
            (0x1D48_67B5_2FB3_052E, 0x3E8_6760, 0x3A), // GET_MAX_WANTED_LEVEL
            (0x6D73_8559_B1B4_6693, 0x3E8_3400, 0x5A), // CLEAR_PLAYER_WANTED_LEVEL
            (0xC6E0_04E4_798B_2EC7, 0x3E9_1860, 0x62), // _SET_DISABLE_PLAYER_WANTED_LEVEL
            (0xE5D1_5782_9F6B_52FE, 0x4BF_5050, 0x79), // GET_VEHICLE_PED_IS_USING
            (0x562E_51A9_867E_ED7D, 0x4A9_3300, 0x41), // SET_VEHICLE_FIXED
            (0x74B9_AB10_7423_A466, 0x4A9_3100, 0x46), // SET_VEHICLE_ENGINE_HEALTH
            (0x0D73_985F_AA33_551B, 0x4A9_1FD0, 0x46), // SET_VEHICLE_BODY_HEALTH
            (0x1C41_36B3_954D_6E71, 0x4A9_4170, 0x46), // SET_VEHICLE_PETROL_TANK_HEALTH
            (0xE96D_F8FD_94B9_3678, 0x4A9_4CE0, 0x44), // SET_VEHICLE_TYRE_FIXED
            (0x116E_A2F5_8A73_CB9F, 0x4A9_2AA0, 0x46), // SET_VEHICLE_DIRT_LEVEL
            (0x3954_A11B_DFD4_E440, 0x44C_0DE0, 0x3B), // IS_WAYPOINT_ACTIVE
            (0x3C08_78C4_D64C_F2F8, 0x44B_E440, 0x47), // _GET_WAYPOINT_COORDS
            (0x9CE6_1954_D5D6_3565, 0x3E8_5910, 0x3B), // GET_GROUND_Z_AND_NORMAL_FOR_3D_COORD
            (0x9D5F_CC36_F5C8_DF0E, 0x446_9E80, 0x41), // REQUEST_COLLISION_AT_COORD
            (0xF9F5_FD94_F97B_C258, 0x3C1_3760, 0x82), // SET_ENTITY_COORDS
            (0x6C66_0BB2_5792_A0F9, 0x3C0_9D00, 0x5F), // GET_ENTITY_COORDS
            (0x294E_68AB_8261_0485, 0x3C0_8A00, 0x48), // FREEZE_ENTITY_POSITION
            (0xAD46_30A3_414E_9FF6, 0x3C0_CE60, 0x4B), // HAS_COLLISION_LOADED_AROUND_ENTITY
            (0x9169_2E90_E366_4484, 0x3C1_4F10, 0x4F), // SET_ENTITY_VELOCITY
            (0x5D9D_3FC0_230C_96F5, 0x4A8_7930, 0x4F), // GET_WATER_HEIGHT_NO_WAVES
            (0xD1F0_E988_2BD4_2914, 0x3C0_7510, 0x4B), // DOES_ENTITY_EXIST
            (0x18AF_B445_82A4_E077, 0x3C0_DDB0, 0x4B), // IS_ENTITY_DEAD
            // For the frame log's record of the player's place: the handlers
            // from ViceHook's native table (`data/natives-1794606036.json`),
            // their cold blocks our own reading of this image.
            (0x3D4E_6E66_37D3_0DF7, 0x3CD_0E10, 0x3A), // GET_CLOCK_HOURS
            (0x47DC_2440_B1E9_DDCE, 0x3CD_0E60, 0x3A), // GET_CLOCK_MINUTES
            (0x5ACC_207E_0494_5AEF, 0x3C0_A900, 0x54), // GET_ENTITY_SPEED
            (0xA89B_909E_4BE8_9767, 0x3E8_5E00, 0x4A), // GET_INTERIOR_FROM_ENTITY
        ],
    }),    reflections: Some(Reflections {
        shifts: [0x6B4_D780, 0x6B4_D880, 0x6B4_D980, 0x6B4_DA80],
        upscale: 0x6B4_DF58,
        update: (0x15E_B674, [0x0F, 0x97, 0x05, 0xDD, 0x28, 0x56, 0x05]),
        // Three pushes.
        teardown: Function { rva: 0x358_D170, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], rip_relative: &[] },
        lists: [[0x876_E640, 0x876_E660], [0x876_E680, 0x876_E6A0]],
    }),
    phone_exposure: Some(PhoneExposure {
        // `sub rsp, 28h`, `mov edx, ecx`.
        set: Function { rva: 0x3C2_3680, entry: &[0x48, 0x83, 0xEC, 0x28, 0x89, 0xCA], rip_relative: &[] },
        // `mov rax, 3F800000FFFFFFFFh`.
        clear: Function { rva: 0x3C3_5F40, entry: &[0x48, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x80, 0x3F], rip_relative: &[] },
        counter: 0x765_9800,
        script_modifier: 0xAB4_BB04,
        frames: 3,
        phone: 0x89FC_4A95,
    }),
    task_graph: Some(TaskGraph {
        pools: 0x71B_FD00,
        // `call` of the join, in the frame's function.
        frame_call: (0x67_B774, &[0xE8, 0xC7, 0xD1, 0xA1, 0x04]),
        // `push rsi`, `sub rsp, 20h`, `mov eax, [rcx+48h]`: the count of unfinished jobs.
        finish: (0x509_8940, &[
            0x56, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x41, 0x48, 0x85, 0xC0, 0x75, 0x24, 0xC6, 0x81, 0xC1, 0x00, 0x00, 0x00,
            0x00, 0x48, 0x8D, 0x15, 0x56, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x01, 0x48, 0x8B, 0x40, 0x40, 0x48, 0x39, 0xD0,
            0x75, 0x33, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0xE9, 0x40, 0x00, 0x00, 0x00, 0xB8, 0x00, 0x00, 0x00, 0x80, 0xF0,
            0x0F, 0xC1, 0x41, 0x48, 0x85, 0xC0, 0x74, 0x12, 0x48, 0x8B, 0x41, 0x50, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xC1,
            0xE8, 0x43, 0xFB, 0x0D, 0xFB, 0x48, 0x89, 0xF1, 0xC7, 0x41, 0x48, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xB3, 0x48,
            0x83, 0xC4, 0x20, 0x5E, 0x48, 0xFF, 0xE0,
        ]),
        // `mov esi, [rcx+14h]` (the workers), `mov rax, [rcx]` (their flags, 40h apart, the busy word at +10h).
        signal: (0x4DA_4240, &[
            0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x71, 0x14, 0x48, 0x85, 0xF6, 0x74, 0x79,
            0x48, 0x8B, 0x01, 0x39, 0xF2, 0x49, 0x89, 0xF0, 0x0F, 0x4D, 0xD6, 0x49, 0xC1, 0xE0, 0x06, 0x45, 0x31, 0xC9,
            0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46, 0x8B, 0x54, 0x08, 0x10, 0x49,
            0x83, 0xC1, 0x40, 0x44, 0x29, 0xD2, 0x4D, 0x39, 0xC8, 0x75, 0xEF, 0x85, 0xD2, 0x7E, 0x46, 0xBF, 0x01, 0x00,
            0x00, 0x00, 0xBB, 0x10, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x01, 0x44, 0x8B, 0x04, 0x18, 0x45, 0x85, 0xC0, 0x75,
            0x20, 0xC7, 0x04, 0x18, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xCA, 0x49, 0x89, 0xCE, 0x48, 0x8B, 0x44, 0x18, 0x08,
            0x89, 0xD5, 0x48, 0x89, 0xC1, 0xE8, 0x7A, 0x16, 0x26, 0xFB, 0x4C, 0x89, 0xF1, 0x89, 0xEA, 0x48, 0x39, 0xF7,
            0x73, 0x0B, 0x48, 0xFF, 0xC7, 0x48, 0x83, 0xC3, 0x40, 0x85, 0xD2, 0x7F, 0xC4, 0x48, 0x83, 0xC4, 0x20, 0x5B,
            0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3,
        ]),
        descriptor_wait: (0x5D_F640, &[0xE8, 0x8B, 0x8E, 0xB9, 0xFF]),
        event_wait: (0x17_84D0, &[0xBA, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0xFF, 0x25, 0x44, 0xB6, 0x61, 0x06]),
        layout: [
            // The pool of an index: the table's address and 40h a descriptor.
            (0x582_CAB0, &[
                0x89, 0xC8, 0x49, 0x89, 0xD0, 0x89, 0xCA, 0x48, 0x8D, 0x0D, 0x42, 0x32, 0x99, 0x01, 0x48, 0xC1, 0xE0, 0x06,
                0x48, 0x01, 0xC1, 0xE9, 0x96, 0x42, 0x2A, 0xFC,
            ]),
            // A descriptor's fields as it is made: +10h index, +14h workers, +18h last level, +20h made.
            (0x1AD_0D6F, &[
                0xC7, 0x41, 0x20, 0x01, 0x00, 0x00, 0x00, 0x89, 0x51, 0x10, 0xC7, 0x41, 0x1C, 0x00, 0x00, 0x00, 0x00, 0x48,
                0x89, 0xCF, 0x4C, 0x89, 0xC6, 0x45, 0x8B, 0x20, 0x44, 0x89, 0x61, 0x18, 0x41, 0x8D, 0x44, 0x24, 0x01, 0x41,
                0x8B, 0x58, 0x04, 0x4C, 0x69, 0xF0, 0x08, 0x60, 0x00, 0x00, 0x89, 0x59, 0x14,
            ]),
            // The queues, 6008h apart, from the pointer at +8.
            (0x4D9_D9F7, &[
                0x48, 0x63, 0x79, 0x18, 0x48, 0x85, 0xFF, 0x78, 0x44, 0x48, 0x69, 0xDF, 0x08, 0x60, 0x00, 0x00, 0x48, 0x89,
                0xCE, 0x48, 0xFF, 0xC7, 0x48, 0x8B, 0x4E, 0x08, 0x48, 0x01, 0xD9, 0xE8, 0x37, 0x00, 0x00, 0x00,
            ]),
            // A queue: +0 tail, +4 head, 2048 tickets from +8, a filled one the ticket plus one.
            (0x4D9_DA50, &[
                0x8B, 0x01, 0x8B, 0x49, 0x04, 0x39, 0xC8, 0x0F, 0x94, 0xC0, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x8B, 0x41,
                0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2, 0x41, 0x81, 0xE0, 0xFF, 0x07, 0x00, 0x00, 0x8D, 0x42, 0x01, 0x46, 0x8B,
                0x4C, 0x81, 0x08, 0x41, 0x39, 0xC1, 0x75, 0x20, 0x89, 0xD0, 0xF0, 0x44, 0x0F, 0xB1, 0x49, 0x04, 0x39, 0xC2,
                0x75, 0xDB, 0x4A, 0x8B, 0x84, 0xC1, 0x08, 0x20, 0x00, 0x00,
            ]),
            // A worker's busy word at +10h, cleared as it goes to sleep and set as it wakes.
            (0x221_C398, &[
                0x31, 0xC0, 0x87, 0x46, 0x10, 0x48, 0x89, 0xF9, 0xE8, 0x4B, 0x16, 0xB8, 0x02, 0x48, 0x85, 0xC0, 0x74, 0x0F,
                0x48, 0x89, 0xC3, 0xC7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00, 0xE9, 0x9B, 0xFE, 0xFF, 0xFF, 0x48, 0x8B, 0x4E,
                0x18, 0xE8, 0x0E, 0xC1, 0xF5, 0xFD, 0x8B, 0x47, 0x20, 0xBB, 0x00, 0x00, 0x00, 0x00, 0x85, 0xC0,
            ]),
        ],
    }),
}];

/// The title's population density getters (vodka's names): each returns a
/// multiplier in xmm0 that the title's people or vehicle population takes
/// for how many to have around, which the layer scales on its way back.
#[derive(Debug, Clone, Copy)]
pub struct Population {
    /// The share of the people pool to fill, at most 1.
    pub ped_desired_scale: Function,
    /// People walking about.
    pub ped_density: Function,
    /// People at scenario points.
    pub ped_scenario_density: Function,
    /// Vehicles on the roads.
    pub vehicle_density: Function,
    /// Parked vehicles.
    pub vehicle_parked_density: Function,
}

/// An instruction of the title with a 32-bit displacement right after its
/// first bytes (a RIP-relative operand or a `call`/`jmp rel32`): it must
/// start with `op` and reach `target`.
#[derive(Debug, Clone, Copy)]
pub struct RipUse {
    pub rva: usize,
    pub len: usize,
    pub op: &'static [u8],
    pub target: usize,
}

/// The title's post-processing settings build (`apps/larp` `hooks.rs`
/// `screen_fx`). `values` is the frame's time-of-day values, one f32 a
/// variable by its index in the title's variable table (title+0x65D_9A20,
/// 24 bytes a variable: index, name hash, default), where `postfx_noise`
/// (the film grain, default 0) and `postfx_lens_flares_intensity` (default
/// 1) have the indices below.
#[derive(Debug, Clone, Copy)]
pub struct ScreenFx {
    /// Takes no argument; its return is not used.
    pub builder: Function,
    pub values: usize,
    pub film_grain: usize,
    pub lens_flare: usize,
    /// The builder's reads of the two values, compared before it is hooked.
    pub reads: [RipUse; 2],
}

/// The title's weather and season state (`larp_hle::weather`). The title
/// picks each in-game day's weather from the active cycle of the active
/// season set (four sets of up to eight cycles), unless a script forces a
/// type, freezes the weather or holds it until a time.
#[derive(Debug, Clone, Copy)]
pub struct Weather {
    /// `CWeather::UpdateDynamic()`, run on the title's update thread: the
    /// fix looks at the state from its entry.
    pub update: Function,
    /// `hold_expired(clock) -> bool`: a hold is set and its end is before
    /// the clock with the weather's day and time offsets.
    pub hold_expired: Function,
    /// `clear_forced_weather()`: the title's release of a forced type, which
    /// also ends a freeze.
    pub clear_forced: Function,
    /// `set_cycle_by_hash(set, cycle)`: the title's season switch, called
    /// under the weather lock.
    pub set_cycle_by_hash: Function,
    /// The weather lock (recursive), its take and its release (functions
    /// that take it).
    pub weather_lock: usize,
    pub lock: usize,
    pub unlock: usize,
    /// i32: the type a timed transition heads for, -1 none.
    pub over_type: usize,
    /// i32: the end of a timed hold, seconds since 1970 in game time, 0 none.
    pub hold_until: usize,
    /// i32: the type a script forced, -1 none.
    pub forced_type: usize,
    /// u8: the weather frozen by a script.
    pub frozen: usize,
    /// i32: the type a scripted transition comes from, -1 none.
    pub transition_from: usize,
    /// The season sets (pointer; 24 bytes each: the hash, the cycles at +8,
    /// their count at +0x10 as u16; a cycle is 40 bytes, its hash first),
    /// their count (u16), and the active set and cycle (u32 indices).
    pub sets: usize,
    pub set_count: usize,
    pub active_set: usize,
    pub active_cycle: usize,
    /// The in-game clock: eight i32 (weekday, day, month 0-11, year, hour,
    /// minute, second, millisecond).
    pub clock: usize,
    /// The story flags: capacity (u32, a power of two), count used (u32),
    /// and the entries (pointer; 12 bytes each, the flag's hash first, at
    /// `hash & (capacity - 1)` and probed on, 0 empty).
    pub flags_capacity: usize,
    pub flags_used: usize,
    pub flags_entries: usize,
    /// The weather types (`larp_hle::rain`): their count (u32) and the
    /// table (pointer; 0x38 bytes each: the type's settings at +0x28, whose
    /// f32 at +0x18 is how much it rains, and at +0x30 a pointer to its
    /// kind's name hash; the 17 base types first, each its own hash first).
    pub type_count: usize,
    pub types: usize,
    /// Instructions of the title that use the addresses above, compared
    /// before the hook is placed.
    pub uses: &'static [RipUse],
    /// Bytes of the release that must be what the fix takes it to write.
    pub release_writes: [(usize, &'static [u8]); 2],
    /// Bytes of the type loader that write a type's settings and kind at
    /// the offsets the rain fix uses.
    pub type_writes: [(usize, &'static [u8]); 2],
    /// The season sets' name hashes, in the year's order.
    pub season_hashes: [u32; 4],
    /// The story chapters, latest first: the flag's hash, the season set's
    /// and the cycle's hash, a name (ZiZc3's VI-Patch's mapping).
    pub story: [(u32, u32, u32, &'static str); 5],
}

/// The hooks of the build with this BLAKE3 hash, if we have any for it.
pub fn hooks(blake3_hex: &str) -> Option<&'static Hooks> {
    HOOKS.iter().find(|h| h.blake3.eq_ignore_ascii_case(blake3_hex))
}

