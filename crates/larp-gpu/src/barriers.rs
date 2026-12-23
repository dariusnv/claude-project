//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transitions`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - An entry that leaves UNDEFINED with SyncBefore NONE has SyncBefore
//!   ALL ([`before_side`]): NONE orders it after nothing, and the work
//!   before it on the queue (the copies to and from a depth twin, another
//!   list of the same call) may still be running on the texture.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the present), bracketed from and to the
//! layout each subresource has there ([`bracket_into`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]), and two
//! dispatches of the title's that it orders behind ([`Wait::after_compute`]).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE,
    D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_COPY: u32 = 0x200;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
/// The syncs D3D12 allows a constant buffer read with: ALL, DRAW,
/// VERTEX_SHADING, PIXEL_SHADING, COMPUTE_SHADING, ALL_SHADING,
/// NON_PIXEL_SHADING (not RAYTRACING: DirectX-Specs
/// D3D12EnhancedBarriers.md, "Access Bits Barrier Sync Compatibility").
const SYNC_SHADING: u32 = 0x1 | 0x2 | 0x8 | 0x10 | 0x80 | 0x1000 | 0x2000;
const SYNC_CLEAR_UNORDERED_ACCESS_VIEW: u32 = 0x8000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
pub(crate) const LAYOUT_GENERIC_READ: u32 = 1;
pub(crate) const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
pub(crate) const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
pub(crate) const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    pub(crate) resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    pub(crate) flags: u32,
}

impl Texture {
    /// The texture's interface pointer.
    pub(crate) fn resource(&self) -> *mut core::ffi::c_void {
        self.resource
    }
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated_all`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// The layout a title texture entry leaves its subresources in, if it changes it: an entry
/// from UNDEFINED to UNDEFINED is an access-only barrier (D3D12's enhanced barriers), which
/// leaves the layout as it was. Taken as UNDEFINED, the texture was tracked as holding
/// nothing to read while it still held what the title drew (Ray Reconstruction's guides
/// then counted "not readable"), and the layer's own uses of it started from UNDEFINED.
fn stated_layout(layout: [u32; 2]) -> Option<u32> {
    (layout != [LAYOUT_UNDEFINED, LAYOUT_UNDEFINED]).then_some(layout[1])
}

/// Subresource ranges `a` and `b` (`[first mip, mips, first slice, slices,
/// first plane, planes]`) joined into one when `b` carries on from `a` in
/// mips or in slices and matches it in the rest: exactly the subresources
/// of the two. None for any other pair, and for a range by subresource
/// index (no mip count) or with no planes.
fn adjacent_range(a: [u32; 6], b: [u32; 6]) -> Option<[u32; 6]> {
    if a[4..] != b[4..] || a[5] == 0 {
        return None;
    }
    let mut joined = a;
    let mut extended = false;
    for i in [0, 2] {
        let (x, n, y, m) = (a[i], a[i + 1], b[i], b[i + 1]);
        if n == 0 || m == 0 {
            return None;
        }
        if (x, n) == (y, m) {
            continue;
        }
        if extended || x.checked_add(n)? != y {
            return None;
        }
        y.checked_add(m)?;
        joined[i + 1] = n.checked_add(m)?;
        extended = true;
    }
    extended.then_some(joined)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 {
        SYNC_ALL
    } else if sync == SYNC_NONE && access != ACCESS_NO_ACCESS {
        SYNC_ALL
    } else {
        sync
    };
    (layout, access, sync)
}

/// The side before of a title texture entry, from [`side`]'s: one that
/// leaves UNDEFINED with SyncBefore NONE waits for all work before it.
/// NONE orders the entry after nothing: within a list a barrier that left
/// the texture with SyncAfter NONE comes first, but [`after_side`] widens
/// such a SyncAfter to ALL (the layer's twin copies may follow it), the
/// title sends lists that let a texture go and take it up again in one
/// `ExecuteCommandLists` call, and a barrier of one list orders no work of
/// another there; so the new contents' first writes may run beside the old
/// ones' last uses. The access stays NO_ACCESS, which ALL goes with. The
/// side after is left as it is: a wait there would hold all the work behind
/// it.
fn before_side(before: (u32, u32, u32)) -> (u32, u32, u32) {
    match before {
        (LAYOUT_UNDEFINED, access, SYNC_NONE) => (LAYOUT_UNDEFINED, access, SYNC_ALL),
        before => before,
    }
}

/// The after-side of a title texture entry on the host.
///
/// In D3D12 Enhanced Barriers, `SyncAfter = SYNC_NONE` promises that the
/// subresource will not be accessed again in the same `ExecuteCommandLists`
/// scope (Debug Layer ID 1417). Because the layer batches title lists into
/// a single `ExecuteCommandLists` (and may emit depth-twin copies in the
/// same list), widen a non-`UNDEFINED` destination layout with `SYNC_NONE`
/// to `(ACCESS_COMMON, SYNC_ALL)`. `LAYOUT_UNDEFINED` keeps
/// `(ACCESS_NO_ACCESS, SYNC_NONE)` as required by the spec.
fn after_side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    let (layout, access, sync) = side(layout, access, sync, depth_unordered);
    if layout != LAYOUT_UNDEFINED && sync == SYNC_NONE {
        (layout, ACCESS_COMMON, SYNC_ALL)
    } else {
        (layout, access, sync)
    }
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (COPY_SOURCE, COPY_DEST, SHADER_RESOURCE or UNORDERED_ACCESS) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_UNORDERED_ACCESS => matches!(layout, LAYOUT_UNORDERED_ACCESS | 20 | 26),
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks. The
/// first are pushed onto `there`, the second onto `back`; whether any were.
pub(crate) fn bracket_into(
    texture: &crate::resource::HostTexture,
    access: u32,
    there: &mut Vec<Texture>,
    back: &mut Vec<Texture>,
) -> bool {
    let mut pushed = false;
    // (`around` takes no lock: the layouts stay locked over it.)
    texture.each_layout(|sub, layout| {
        if holds(layout, access) {
            return;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
        pushed = true;
    });
    pushed
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`], [`ACCESS_SHADER_RESOURCE`] or [`ACCESS_UNORDERED_ACCESS`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        ACCESS_UNORDERED_ACCESS => (LAYOUT_UNORDERED_ACCESS, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    // (UNDEFINED holds no access, and is left and entered with no sync.)
    let (sync, held) = if layout == LAYOUT_UNDEFINED { (SYNC_NONE, ACCESS_NO_ACCESS) } else { (SYNC_ALL, ACCESS_COMMON) };
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    record(&list7(list), &[], barriers);
}

/// `list`, a list of the layer's own, as `ID3D12GraphicsCommandList7`
/// (for [`record_textures7`]).
pub(crate) fn list7(list: &ID3D12GraphicsCommandList) -> ID3D12GraphicsCommandList7 {
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => list7,
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// [`record_textures`] into a list of the layer's own already cast.
pub(crate) fn record_textures7(list7: &ID3D12GraphicsCommandList7, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record(list7, &[], barriers);
    }
}

/// Builds enhanced discard transitions (`LAYOUT_UNDEFINED -> layout`) for `resource`
/// over each `(subresource_range, layout)` pair, skipping `LAYOUT_UNDEFINED` entries.
fn discard_texture_barriers(resource: *mut core::ffi::c_void, subs: &[([u32; 6], u32)]) -> Vec<Texture> {
    subs.iter()
        .filter(|&&(_, layout)| layout != LAYOUT_UNDEFINED)
        .map(|&(sub, layout)| Texture {
            sync: [SYNC_NONE, SYNC_ALL],
            access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
            layout: [LAYOUT_UNDEFINED, layout],
            resource,
            sub,
            flags: 0,
        })
        .collect()
}

/// Records enhanced discard transitions (`LAYOUT_UNDEFINED -> layout`) on
/// `texture` for `list`, dropping prior contents cleanly across any layout.
pub(crate) fn discard_textures_with_layouts(
    list: &HostList,
    texture: &ID3D12Resource,
    subs: &[([u32; 6], u32)],
) {
    let barriers = discard_texture_barriers(texture.as_raw(), subs);
    if !barriers.is_empty() {
        list.noted_barrier();
        list.barrier_groups(&[], &barriers);
    }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_COMMON || after == ACCESS_COMMON {
            return after == ACCESS_COMMON && before != ACCESS_NO_ACCESS;
        }
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        let textures = (before | after) & LAYOUTS.iter().fold(0, |all, l| all | l);
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether it orders all that `other` orders, so that `other` beside it
    /// in one `Barrier` call adds nothing: each of its syncs holds every
    /// stage of `other`'s (ALL holds all), and each of its accesses every
    /// access of `other`'s (COMMON is any access, and is held only by
    /// COMMON).
    fn covers(&self, other: &Global) -> bool {
        // DRAW and ALL_SHADING include these individual stages on a direct
        // list. Neither covers a copy, an indirect fetch or a build. Keep
        // every access check, including the clamp's added shader read.
        let sync = |mut wide: u32, narrow: u32| {
            if wide & SYNC_ALL != 0 || narrow & !wide == 0 {
                return true;
            }
            const VERTEX_PIXEL: u32 = 0x8 | 0x10;
            if wide & SYNC_DRAW != 0 {
                wide |= 0x4 | VERTEX_PIXEL | SYNC_DEPTH_STENCIL | 0x40;
            }
            if wide & SYNC_ALL_SHADING != 0 {
                wide |= VERTEX_PIXEL | SYNC_COMPUTE_SHADING;
            }
            narrow & !wide == 0
        };
        let access = |wide: u32, narrow: u32| wide == ACCESS_COMMON || (narrow != ACCESS_COMMON && narrow & !wide == 0);
        (0..2).all(|i| sync(self.sync[i], other.sync[i]) && access(self.access[i], other.access[i]))
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }
}

/// The wait before a copy on the card ([`Wait::CopyBefore`]): everything
/// before it, with the writes a copy may read or write over named (a
/// shader's unordered access, a copy's), to the copy after, which reads and
/// writes. Any access (COMMON) before and after ordered nothing on NVIDIA:
/// its driver takes COMMON with COPY after as no access, and a copy read a
/// counter ahead of the atomic writes of the dispatch before it. The pair is
/// one the common layout holds, so D3D12 takes it in a global barrier
/// ([`Global::global_takes`]); the sync before stays ALL.
const COPY_WAIT: Global = Global {
    sync: [SYNC_ALL, SYNC_COPY],
    access: [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
};

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order, each as it
    /// is recorded and once ([`Read::keep`]).
    pub(crate) kept: Vec<Global>,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What `textures` say of their textures to the list
    /// (`crate::host::HostList::stated_all`), in order: the texture's place
    /// in `copies`, the subresource range, the layout the entries leave it
    /// in ([`stated_layout`]), and whether one goes to a layout the title
    /// writes it in. Entries in a row on one texture that leave it in one
    /// layout, on the same range or on ranges that join into one
    /// ([`adjacent_range`]: a mip chain taken one mip at a time), are said
    /// as one: the layouts they leave are the same, and the list takes one
    /// lookup of its named textures, one reference and, at submission, one
    /// update of the texture's layouts for them.
    says: Vec<(usize, [u32; 6], Option<u32>, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// The texture of the last entry passed in this call: the title's
    /// resource, its place in `copies`, its host texture, whether it is a
    /// depth texture the title also writes as unordered access, and its
    /// twin. A title texture's host side does not change once made
    /// (`crate::resource::host_side`), so the entries that follow on the
    /// same texture (one a subresource) take these as they are.
    last: Option<(usize, usize, *mut std::ffi::c_void, bool, Option<std::sync::Arc<crate::resource::Twin>>)>,
    /// The title textures an entry of the call discards into UNORDERED_ACCESS and the layer
    /// then zeroes ([`zeroed_on_discard`]), each once.
    zero: Vec<usize>,
    /// The places in `textures`, rising, of the entries that change no layout and only order
    /// ([`Read::texture`]): what [`Read::drop_ordered`] looks at.
    same: Vec<usize>,
}

/// A texture barrier's flag for a discard (`D3D12_TEXTURE_BARRIER_FLAG_DISCARD`).
const FLAG_DISCARD: u32 = 1;

/// Whether the layer zeroes `texture` when the title discards it into unordered access. The
/// console's discard leaves a texture that reads as zeros (larpcity/larp #6271); the host's
/// leaves what the texture last held, here its own texels of an earlier frame. Of the kinds
/// of texture the title discards, one is read where nothing has written it since: the
/// reflection radiance (R11G11B10_FLOAT, one mip, one slice) at the render size, as GI High
/// and Ultra trace it, or at half of it (each side rounded either way), the only kind of PengVIn's table of them
/// (`discard_classes.txt`) whose discards show in the picture. No render size given yet (the
/// title's upscaler is not answered by ours): none.
fn zeroed_on_discard(texture: &crate::resource::HostTexture) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
    let Some((width, height)) = crate::dlss::last_render_size() else {
        return false;
    };
    if texture.shape() != [1, 1, 1] {
        return false;
    }
    // SAFETY: a live host texture.
    let desc = unsafe { texture.texture.GetDesc() };
    let half = |side: u64, of: u32| side == u64::from(of / 2) || side == u64::from(of.div_ceil(2));
    desc.Format == DXGI_FORMAT_R11G11B10_FLOAT
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && ((desc.Width == u64::from(width) && desc.Height == height)
            || (half(desc.Width, width) && half(u64::from(desc.Height), height)))
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`].
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.zero.clear();
    read.same.clear();
    read.last = None;
    if groups.is_null() || count > MOST_GROUPS {
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        read.texture(r);
                    }
                }
                _ => {
                    read.keep(FULL);
                }
            }
        }
    }
}

impl Read {
    /// Keeps global barrier `g` as it is recorded, unless one kept already
    /// orders all it orders ([`Global::covers`]), and drops those kept that
    /// it orders all of (all barriers of one `Barrier` call execute
    /// together):
    /// - One that orders execute-indirect after it also orders the clamp's
    ///   read of the record, a compute shader's (`crate::indirect`) that
    ///   stands between it and the fetch: SyncAfter EXECUTE_INDIRECT gets
    ///   COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// - One whose access pair D3D12 refuses in a global barrier
    ///   ([`Global::global_takes`]: the title states it of one buffer)
    ///   keeps its syncs, which order, and names any access before and
    ///   after.
    /// - One whose AccessAfter has SHADER_RESOURCE behind a sync a constant
    ///   buffer read may have ([`SYNC_SHADING`]) gets CONSTANT_BUFFER too.
    fn keep(&mut self, mut g: Global) {
        if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
            g.sync[1] |= SYNC_COMPUTE_SHADING;
        }
        if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
            g.access[1] |= ACCESS_SHADER_RESOURCE;
        }
        // What the title's shaders read as shader resources some read here
        // as constant buffers (the constants of its tables at fixed
        // offsets, `larp_shader::emit::CONSTANT_WINDOW`).
        if g.access[1] & ACCESS_SHADER_RESOURCE != 0 && g.sync[1] & SYNC_SHADING != 0 {
            g.access[1] |= ACCESS_CONSTANT_BUFFER;
        }
        if !g.global_takes() {
            g.access = [ACCESS_COMMON, ACCESS_COMMON];
        }
        if self.kept.iter().any(|k| k.covers(&g)) {
            return;
        }
        self.kept.retain(|k| !g.covers(k));
        self.kept.push(g);
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let (at, host, depth_unordered, twin) = match &self.last {
            Some((resource, at, host, depth_unordered, twin)) if *resource == r.resource => {
                (*at, *host, *depth_unordered, twin.clone())
            }
            _ => {
                let resource = r.resource as crate::object::This;
                let Some((copy, twin)) = crate::resource::host_side_ref(resource)
                else {
                    return;
                };
                // A texture of the layer's own (an object at a loaded handle,
                // `crate::resource::HostTexture::rest`): its uses move it.
                if copy.rest().is_some() {
                    return;
                }
                let depth_unordered = crate::resource::depth_and_unordered(resource);
                let host = copy.texture.as_raw();
                // A place in `copies` is only the entry's handle to the
                // host copy it keeps alive: runs of one texture reuse it
                // (`last`), and another texture takes a new one, with no
                // search of those before (quadratic in a call's textures).
                self.copies.push(copy.clone());
                let at = self.copies.len() - 1;
                self.last = Some((r.resource, at, host, depth_unordered, twin.clone()));
                (at, host, depth_unordered, twin.clone())
            }
        };
        let before = before_side(side(r.layout[0], r.access[0], r.sync[0], depth_unordered));
        let mut after = after_side(r.layout[1], r.access[1], r.sync[1], depth_unordered);
        // An entry that takes a texture to UNDEFINED with no discard leaves the host texture's
        // contents as they were (its memory is its own, not the title's). A guide target of
        // Ray Reconstruction's stays in its layout, so the guides' pass reads what the title
        // drew this frame: taken to UNDEFINED, the dispatch found the G-buffer "not readable"
        // and ran without fresh guides.
        if r.flags & FLAG_DISCARD == 0
            && r.layout[0] != LAYOUT_UNDEFINED
            && r.layout[1] == LAYOUT_UNDEFINED
            && crate::rr::guide_target(r.resource)
        {
            after = (before.0, ACCESS_NO_ACCESS, SYNC_NONE);
        }
        // A range whose first mip is ALL_SUBRESOURCES and whose mip count is 0 names every
        // subresource, whatever its slice and plane fields hold (D3D12's enhanced barriers
        // ignore them then). Taken as [`WHOLE`], so the twin copies and their proofs see the
        // whole texture: compared field by field, a stencil plane's twin was not copied.
        let sub = if r.sub[0] == ALL_SUBRESOURCES && r.sub[1] == 0 { WHOLE } else { r.sub };
        // An entry that leaves the texture in the host layout it has and discards nothing
        // changes no layout: its sync and access are all it states. Not one of a depth
        // texture the title writes as unordered access (the copies to and from its twin
        // stand at its entries), and not one with a side the title names no access or no
        // stage for, which says more than an order.
        let same = r.flags & FLAG_DISCARD == 0
            && before.0 == after.0
            && !depth_unordered
            && twin.is_none()
            && before.1 != ACCESS_NO_ACCESS
            && after.1 != ACCESS_NO_ACCESS
            && before.2 != SYNC_NONE
            && after.2 != SYNC_NONE;
        if let Some(twin) = twin {
            let [from, to] = r.layout;
            // The twin is only read/written in UNORDERED_ACCESS (and its
            // entry/exit copies); skip emitting a global barrier for non-UAV
            // depth transitions (e.g. DEPTH_STENCIL_WRITE <-> SHADER_RESOURCE)
            // that otherwise widen to ACCESS_COMMON full-GPU cache flushes.
            if from == LAYOUT_UNORDERED_ACCESS || to == LAYOUT_UNORDERED_ACCESS {
                self.take(Global { sync: r.sync, access: r.access });
            }
            // An entry that discards carries nothing over: what the
            // texture held is not the title's to read behind it, so
            // neither side is copied into the other.
            if r.flags & FLAG_DISCARD != 0 {
            } else if to == LAYOUT_UNORDERED_ACCESS && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((true, at, twin, sub));
            } else if from == LAYOUT_UNORDERED_ACCESS && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
                self.twins.push((false, at, twin, sub));
            }
        }
        // A discard the layer zeroes behind the call: the clear is one of the uses the entry
        // makes way for. An entry of the call that takes the texture on from there leaves
        // nothing to clear in unordered access.
        let zero = r.flags & FLAG_DISCARD != 0
            && after.0 == LAYOUT_UNORDERED_ACCESS
            && after.1 != ACCESS_NO_ACCESS
            && after.1 & ACCESS_UNORDERED_ACCESS != 0
            && zeroed_on_discard(&self.copies[at]);
        let sync_after = if zero && after.2 & SYNC_ALL == 0 { after.2 | SYNC_CLEAR_UNORDERED_ACCESS_VIEW } else { after.2 };
        if !zero {
            self.zero.retain(|&resource| resource != r.resource);
        } else if !self.zero.contains(&r.resource) {
            self.zero.push(r.resource);
        }
        let barrier = Texture {
            sync: [before.2, sync_after],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: host,
            sub,
            flags: r.flags,
        };
        // One transition over the exact union. Only consecutive ranges
        // within this call join. Neither the scopes nor the order change.
        // Leave the indexed same-layout entries and twin copies alone.
        if before.0 != after.0 && !depth_unordered && r.flags == 0
            && let Some(last) = self.textures.last_mut()
            && last.resource == host && last.layout == barrier.layout
            && last.sync == barrier.sync && last.access == barrier.access && last.flags == 0
            && let Some(joined) = adjacent_range(last.sub, sub)
        {
            last.sub = joined;
        } else {
            if same {
                self.same.push(self.textures.len());
            }
            self.textures.push(barrier);
        }
        let layout = stated_layout([before.0, after.0]);
        let written = written_layout(r.layout[1]);
        if let Some(last) = self.says.last_mut()
            && last.0 == at
            && last.2 == layout
        {
            // (With no layout stated, the range says nothing.)
            let joined = if layout.is_none() || last.1 == sub { Some(last.1) } else { adjacent_range(last.1, sub) };
            if let Some(joined) = joined {
                last.1 = joined;
                last.3 |= written;
                return;
            }
        }
        self.says.push((at, sub, layout, written));
    }

    /// Takes out of `textures` the entries that change no layout ([`Read::texture`]) and
    /// that a global barrier of the same call stands for: all barriers of one `Barrier`
    /// call execute together, and a global barrier orders its accesses of every resource,
    /// this texture among them.
    /// - One that names stages and accesses on both sides (no sync ALL, no access COMMON:
    ///   the title's wait between two passes that write one texture, say) goes as the
    ///   global barrier of its sync and access ([`Read::take`]), which is kept once
    ///   however many textures of the call state it.
    /// - Any other is left out where a global barrier kept from the call orders all of
    ///   its sync and access ([`Global::covers`]), and stays a texture barrier otherwise:
    ///   as a global barrier it would be a wait for everything.
    ///
    /// (After the list was told what the entries state: the places in `textures` no
    /// longer match `says`.)
    /// After MrEikka/jaxe@c3a9cd2d, crates/jaxe-gpu/src/barriers.rs (`noop_tex_drop`).
    fn drop_ordered(&mut self) {
        if self.same.is_empty() {
            return;
        }
        let mut same = std::mem::take(&mut self.same);
        let scoped = |g: &Global| g.sync.iter().all(|s| s & SYNC_ALL == 0) && g.access.iter().all(|&a| a != ACCESS_COMMON);
        let global = |t: &Texture| Global { sync: t.sync, access: t.access };
        // The global barriers first: every one is kept before any is asked what it orders.
        for &at in &same {
            let g = global(&self.textures[at]);
            if scoped(&g) {
                self.take(g);
            }
        }
        same.retain(|&at| {
            let g = global(&self.textures[at]);
            scoped(&g) || self.kept.iter().any(|k| k.covers(&g))
        });
        // (from the last: the entry moved into a place taken out is one that stays)
        for &at in same.iter().rev() {
            self.textures.swap_remove(at);
        }
        same.clear();
        self.same = same;
    }

    /// One entry of a group: kept, dropped (SyncBefore or SyncAfter NONE),
    /// or made [`FULL`].
    fn take(&mut self, g: Global) {
        if !g.known() {
            self.keep(FULL);
        } else if g.sync[0] != SYNC_NONE && g.sync[1] != SYNC_NONE {
            self.keep(g);
        }
    }
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// After a copy on the card.
    CopyAfter,
    /// After a dispatch of the title's that writes what later work on the
    /// queue reads with no barrier of the title's between, or none that
    /// orders it on the host ([`Wait::after_compute`]).
    ComputeAfter,
}

impl Wait {
    /// The wait after each dispatch of the compute program `hash`, if it
    /// has one: the cull of the distant windows' emissives
    /// (CS_DistanceWindowEmissivesCulling) writes the list of the windows
    /// seen and their draw arguments, and the title records no barrier
    /// before what reads them. Without one the host may run the readers
    /// on what the dispatch has not written yet: far windows flash white.
    /// And the temporal resolve (CS_SceneColorTemporalResolveDualOutputDOFAware),
    /// whose outputs later shaders sample through typed views: on Blackwell
    /// the title's own barriers were seen not to order those reads behind
    /// its stores (dagorhir 03af738).
    pub(crate) fn after_compute(hash: &str) -> Option<Self> {
        matches!(hash, "a1f6cdf8874960a9" | "c89f7bd38af4f529").then_some(Wait::ComputeAfter)
    }

    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after ([`COPY_WAIT`]).
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - After a dispatch that needs it: its compute writes before; anything
    ///   after (what reads them is not known).
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close), so such a wait
    /// names what follows by its sync.
    fn global(self) -> Global {
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::ComputeAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            },
            Wait::CopyBefore => COPY_WAIT,
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
        }
    }
}

/// Records a targeted `D3D12_BARRIER_TYPE_BUFFER` barrier for `wait` scoped
/// strictly to `buffers` (deduplicated by raw COM pointer) instead of a full
/// global barrier, so unrelated GPU render/RT work is not stalled.
pub(crate) fn wait_buffers(
    list: &HostList,
    wait: Wait,
    buffers: &[&windows::Win32::Graphics::Direct3D12::ID3D12Resource],
) {
    if buffers.is_empty() {
        return;
    }
    let g = wait.global();
    let mut entries = [const {
        BufferBarrier {
            sync: [0; 2],
            access: [0; 2],
            resource: std::ptr::null_mut(),
            offset: 0,
            size: u64::MAX,
        }
    }; 4];
    let mut count = 0usize;
    for res in buffers {
        let raw = res.as_raw();
        if entries[..count].iter().any(|e| e.resource == raw) {
            continue;
        }
        if count < entries.len() {
            entries[count] = BufferBarrier {
                sync: g.sync,
                access: g.access,
                resource: raw,
                offset: 0,
                size: u64::MAX,
            };
            count += 1;
        }
    }
    buffer_barriers(list, &entries[..count]);
}

/// What can write a title buffer's host copy inside a submission: shaders
/// through unordered views (draws, mesh and compute dispatches, indirect
/// ones; the layer records no ray dispatch and no stream output), the
/// clears of unordered views, and copies (buffer to buffer, texture to
/// buffer, a structure's build sizes). Render targets and depth are
/// textures, and no texture is placed over a copy's memory; the queries'
/// answers go to read-back buffers of ours. Other queues and the CPU are
/// ordered by fences and the submission's start.
const COPY_WRITERS_SYNC: u32 = SYNC_ALL_SHADING | SYNC_CLEAR_UNORDERED_ACCESS_VIEW | SYNC_COPY;
/// The accesses of [`COPY_WRITERS_SYNC`]'s writers.
const COPY_WRITERS_ACCESS: u32 = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
/// What reads a list's constants on the card: its draws' and dispatches'
/// root constant buffers (`DATA_STATIC_WHILE_SET_AT_EXECUTE`, which takes
/// `SYNC_DRAW` besides the shader stages) and raw views. Every host list is
/// a direct list or has its barriers narrowed ([`on_compute`]).
const CARD_CONSTANTS_SYNC: u32 = SYNC_DRAW | SYNC_ALL_SHADING;
const CARD_CONSTANTS_ACCESS: u32 = ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE;

/// The `D3D12_BUFFER_BARRIER` layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferBarrier {
    sync: [u32; 2],
    access: [u32; 2],
    resource: *mut std::ffi::c_void,
    offset: u64,
    size: u64,
}
const _: () = assert!(
    std::mem::size_of::<BufferBarrier>() == std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_BARRIER>()
);

/// One group of whole-buffer barriers into `list`.
fn buffer_barriers(list: &HostList, barriers: &[BufferBarrier]) {
    list.noted_barrier();
    record_buffers(&list.list7(), barriers);
}

/// One `Barrier` call of the buffer barriers `barriers` into `list7`.
fn record_buffers(list7: &ID3D12GraphicsCommandList7, barriers: &[BufferBarrier]) {
    let narrowed: Vec<BufferBarrier>;
    let barriers = if on_compute(list7) {
        narrowed = barriers
            .iter()
            .filter_map(|b| compute_pairs(b.sync, b.access).map(|(sync, access)| BufferBarrier { sync, access, ..*b }))
            .collect();
        &narrowed[..]
    } else {
        barriers
    };
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr().cast() },
    };
    // SAFETY: an open list; `BufferBarrier` matches `D3D12_BUFFER_BARRIER`
    // (checked at compile time) and the buffers outlive the call.
    unsafe { list7.Barrier(&[group]) };
}

/// Whether `list7` is of the compute type (`crate::queues::COMPUTE_TYPE`).
/// A barrier in one may name only the stages, accesses and layouts such a
/// list has: any other makes its `Close` fail, and with it everything it
/// recorded. What the others stand for neither ran in the list nor can
/// follow in it, so leaving them out leaves nothing unordered.
fn on_compute(list7: &ID3D12GraphicsCommandList7) -> bool {
    // SAFETY: a plain query on a live list.
    unsafe { list7.GetType() == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE }
}

/// The syncs a compute list takes: ALL, COMPUTE_SHADING, RAYTRACING, COPY,
/// EXECUTE_INDIRECT, CLEAR_UNORDERED_ACCESS_VIEW and the ray tracing
/// structures' three.
const COMPUTE_SYNC: u32 =
    SYNC_ALL | SYNC_COMPUTE_SHADING | 0x100 | SYNC_COPY | SYNC_EXECUTE_INDIRECT | SYNC_CLEAR_UNORDERED_ACCESS_VIEW | 0x4000 | 0x80_0000 | 0x100_0000;
/// The accesses it takes; the last two are the ray tracing structures'.
const COMPUTE_ACCESS: u32 = ACCESS_CONSTANT_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE
    | 0x4000
    | 0x8000;

/// `sync` in a compute list: graphics stages and sets of shading stages
/// become compute shading.
const fn compute_sync(sync: u32) -> u32 {
    if sync & SYNC_ALL != 0 {
        return SYNC_ALL;
    }
    let kept = sync & COMPUTE_SYNC;
    if sync & !COMPUTE_SYNC != 0 { kept | SYNC_COMPUTE_SHADING } else { kept }
}

/// A global or buffer barrier's syncs and accesses in a compute list; none
/// where a side is of the graphics pipeline alone: it orders nothing there.
fn compute_pairs(sync: [u32; 2], access: [u32; 2]) -> Option<([u32; 2], [u32; 2])> {
    let kept = access.map(|a| if a == ACCESS_COMMON { a } else { a & COMPUTE_ACCESS });
    let nothing = (0..2).any(|i| kept[i] == 0 && access[i] != ACCESS_COMMON);
    (!nothing).then(|| (sync.map(compute_sync), kept))
}

/// One side of a texture barrier in a compute list: the direct queue's own
/// layouts (18 to 23) become the compute queue's (24 to 29), a layout of
/// the graphics pipeline the common one.
fn compute_side(sync: u32, access: u32, layout: u32) -> (u32, u32, u32) {
    let layout = match layout {
        LAYOUT_UNDEFINED
        | LAYOUT_COMMON
        | LAYOUT_GENERIC_READ
        | LAYOUT_UNORDERED_ACCESS
        | LAYOUT_SHADER_RESOURCE
        | LAYOUT_COPY_SOURCE
        | LAYOUT_COPY_DEST
        | 24..=29 => layout,
        18..=23 => layout + 6,
        _ => LAYOUT_COMMON,
    };
    if access == ACCESS_COMMON || access == ACCESS_NO_ACCESS {
        return (compute_sync(sync), access, layout);
    }
    match access & COMPUTE_ACCESS {
        0 => (SYNC_NONE, ACCESS_NO_ACCESS, layout),
        kept => (compute_sync(sync), kept, layout),
    }
}

fn compute_texture(t: &Texture) -> Texture {
    let [(s0, a0, l0), (s1, a1, l1)] = [0, 1].map(|i| compute_side(t.sync[i], t.access[i], t.layout[i]));
    Texture { sync: [s0, s1], access: [a0, a1], layout: [l0, l1], ..*t }
}

/// The barriers before a copy from the title buffer's host copy `src` into
/// the list's constants buffer `dst`: `src`'s writes ([`COPY_WRITERS_SYNC`])
/// are made visible to the copy's read, and, when the list's shaders may
/// already read `dst` (`dst_readable`), those reads end before the copy
/// writes it. A legacy UAV barrier orders only unordered accesses, not a
/// copy's read, and left the title's GPU-written counters (its weather and
/// rain among them) read as stale zeros; waiting for the writers alone, not
/// `SYNC_ALL`/`ACCESS_COMMON`, leaves the targets and depth draining on.
/// No `src`: the copy reads what the CPU wrote before the submission.
pub(crate) fn card_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
    dst_readable: bool,
) {
    let source = src.map(|src| BufferBarrier {
        sync: [COPY_WRITERS_SYNC, SYNC_COPY],
        access: [COPY_WRITERS_ACCESS, ACCESS_COPY_SOURCE],
        resource: src.as_raw(),
        offset: 0,
        size: u64::MAX,
    });
    let dest = BufferBarrier {
        sync: [CARD_CONSTANTS_SYNC, SYNC_COPY],
        access: [CARD_CONSTANTS_ACCESS, ACCESS_COPY_DEST],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    match (dst_readable, source) {
        (true, Some(source)) => buffer_barriers(list, &[dest, source]),
        (true, None) => buffer_barriers(list, &[dest]),
        (false, Some(source)) => buffer_barriers(list, &[source]),
        (false, None) => {}
    }
}

/// The barriers after that copy: `dst` readable by the list's shaders, and
/// `src`'s later writers wait for the copy's read.
pub(crate) fn card_copy_after(list: &HostList, src: Option<&ID3D12Resource>, dst: &ID3D12Resource) {
    let dest = BufferBarrier {
        sync: [SYNC_COPY, CARD_CONSTANTS_SYNC],
        access: [ACCESS_COPY_DEST, CARD_CONSTANTS_ACCESS],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    let Some(src) = src else {
        return buffer_barriers(list, &[dest]);
    };
    buffer_barriers(list, &[dest, BufferBarrier {
        sync: [SYNC_COPY, COPY_WRITERS_SYNC],
        access: [ACCESS_COPY_SOURCE, COPY_WRITERS_ACCESS],
        resource: src.as_raw(),
        offset: 0,
        size: u64::MAX,
    }]);
}

/// Ahead of copies on `list`, a list of the layer's own, that read the
/// host copies `sources` (a prelude's fills on the card, the copies back of
/// readback objects): their writers ([`COPY_WRITERS_SYNC`]) made visible to
/// the copies' reads, one buffer barrier each. A legacy UAV barrier orders
/// a shader's unordered writes before later shaders', not before a copy.
pub(crate) fn copy_reads<'a>(list: &ID3D12GraphicsCommandList, sources: impl IntoIterator<Item = &'a ID3D12Resource>) {
    let mut barriers: Vec<BufferBarrier> = Vec::new();
    for source in sources {
        let resource = source.as_raw();
        if barriers.iter().any(|b| b.resource == resource) {
            continue;
        }
        barriers.push(BufferBarrier {
            sync: [COPY_WRITERS_SYNC, SYNC_COPY],
            access: [COPY_WRITERS_ACCESS, ACCESS_COPY_SOURCE],
            resource,
            offset: 0,
            size: u64::MAX,
        });
    }
    if !barriers.is_empty() {
        record_buffers(&list7(list), &barriers);
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    list.noted_barrier();
    list.barrier_groups(&[wait.global()], &[]);
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
pub(crate) fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    if on_compute(list7) {
        let globals: Vec<Global> = globals
            .iter()
            .filter_map(|g| compute_pairs(g.sync, g.access).map(|(sync, access)| Global { sync, access }))
            .collect();
        let textures: Vec<Texture> = textures.iter().map(compute_texture).collect();
        if !(globals.is_empty() && textures.is_empty()) {
            emit(list7, &globals, &textures);
        }
        return;
    }
    emit(list7, globals, textures);
}

fn emit(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
    // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
    // call, and the textures they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::keep`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated_all`), those not recorded too
/// ([`Read::drop_ordered`]). Gives the title textures the caller zeroes
/// behind the call ([`zeroed_on_discard`]; none allocates nothing).
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> Vec<usize> {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        self::read(count, groups, read);
        if !read.textures.is_empty() {
            let copies = &read.copies;
            list.stated_all(
                read.says.iter().map(|&(at, sub, layout, written)| (&copies[at], sub, layout, written)),
            );
        }
        read.drop_ordered();
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            if !read.kept.is_empty() {
                list.noted_barrier();
            }
            list.barrier_groups(&read.kept, &read.textures);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated_all`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.last = None;
        std::mem::take(&mut read.zero)
    })
}

/// A legacy transition of the title's (`ResourceBarrier`): title texture
/// `resource`, of one subresource or all (`u32::MAX`), from state `before`
/// to `after` ([`title_transitions`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Transition {
    pub(crate) resource: usize,
    pub(crate) subresource: u32,
    pub(crate) before: u32,
    pub(crate) after: u32,
}

/// The legacy transitions `transitions` of one title call, in order: each
/// the texture barrier between the layouts the specification gives the two
/// states, with every access either holds (sync ALL to ALL), recorded as a
/// title entry is ([`title_groups`]), in as few `Barrier` calls as
/// [`transition_runs`] allows. A title texture is driven by enhanced
/// barriers alone.
pub(crate) fn title_transitions(list: &HostList, transitions: &[Transition]) {
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<TextureRecord>, crate::host::FastSet<usize>)> =
            Default::default();
    }
    if transitions.is_empty() {
        return;
    }
    SCRATCH.with_borrow_mut(|(records, seen)| {
        for run in transition_runs(transitions, seen) {
            records.clear();
            records.extend(run.iter().map(|t| TextureRecord {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                layout: [state_layout(t.before), state_layout(t.after)],
                resource: t.resource,
                sub: [t.subresource, 0, 0, 0, 0, 0],
                flags: 0,
                _pad: 0,
            }));
            let group = Group {
                kind: GROUP_TEXTURE,
                count: records.len() as u32,
                records: records.as_ptr().cast(),
            };
            // (no discard among them: nothing to zero)
            let _ = title_groups(list, 1, std::ptr::from_ref(&group).cast());
        }
    });
}

/// `transitions` cut, in order, into runs that each name a texture at most
/// once and hold at most [`MOST_RECORDS`]: the entries of one `Barrier`
/// call are not ordered among themselves, so a texture named again (A to B,
/// then B to C) starts a new call, behind the one before. `seen` holds the
/// textures of the run being cut, so each transition is looked at once.
fn transition_runs<'a>(
    transitions: &'a [Transition],
    seen: &mut crate::host::FastSet<usize>,
) -> impl Iterator<Item = &'a [Transition]> {
    let mut rest = transitions;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        seen.clear();
        let end = rest
            .iter()
            .take(MOST_RECORDS as usize)
            .take_while(|t| seen.insert(t.resource))
            .count();
        let (run, tail) = rest.split_at(end);
        rest = tail;
        Some(run)
    })
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    list.noted_barrier();
    list.barrier_groups(&[FULL], &[]);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

