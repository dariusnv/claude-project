//! The reflections' hit distance for DLSS Ray Reconstruction (`DLSSD.SpecularHitDistance`): how
//! far each reflected ray went, which lets the model move a reflection with its own depth instead
//! of the surface's (less smear) and keep mirror-like ones sharp.
//!
//! The title keeps it for a moment only: when its reflection temporal resolve
//! (`CS_TemporalResolve2_Opaque_FrameStatistics`, `71883e40620a567a`) runs, the view 16 dwords
//! into its second root table is an RGBA16F texture whose reflection region holds the signed
//! world-space hit distance in red, written by the spatial filter and written over later in the
//! frame. At half resolution the region is the top-left quarter. At full resolution it is the whole
//! texture. [`capture`] reads the reflections' size from the resolve's constant buffer, writes
//! that region's red into one of a ring of R16_FLOAT textures of ours (each value as it is, its
//! sign with it) and stamps it with the frame; the guides'
//! pass (`crate::rr`) takes the one of its own frame ([`newest`]) and none else, so a resolve
//! that did not run or a capture that failed leaves no stale guide.
//!
//! Where the reflections are traced at the render size, `CS_TemporalResolveOpaque_FrameStatistics`
//! (`4031c6c05fa7ec48`) runs in that program's place. It has no hit distance bound but, 40 dwords
//! into its second root table, the depth along the view of each reflection's mirror image (it takes
//! the pixel's ray times that to the previous frame), below 0 where the pixel has a ray of this
//! frame and 0 where it has no reflection. That is captured the same way ([`Capture::mirror`]), and
//! the guides' pass takes the surface's depth off it. After larp-nerr (`rrhit.rs`, GPL-3.0).
//!
//! After GimzzyLarp V5 (`crates/larp-gpu/src/rrhit.rs`), which has it from rickestrickster/larp
//! v1.3.0-rr-release (GPL-3.0-or-later, `crates/larp-gpu/src/dlssrr.rs` `snapshot_hit_distance`).
//! Not taken: its leases of a ring's textures by the lists that use them (the lists of a frame
//! run in the order the title submits them, and a texture is written again four captures later)
//! and its guess of the region from the quality setting where the constant buffer is not read
//! (no guide then).
//!
//! The same dispatch has the camera the reflections were traced with ([`camera`]): its rays' basis
//! and the matrix from a point relative to this frame's camera to the previous frame's clip space,
//! which the guides' pass reprojects each reflection's virtual point with (the specular motion
//! vectors). After VODKA PRO (GCSC666/VODKA-PRO@0ea416a `crates/larp-gpu/src/dlssrr/camera.rs`,
//! after rickestrickster/larp ed7eb43).

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, WHOLE};
use crate::host::HostList;
use crate::object::This;
use crate::resource::HostTexture;

/// The program whose dispatch the capture is taken at.
pub(crate) const RESOLVE: &str = "71883e40620a567a";
/// Its hit-distance texture's view: the second root table, 16 dwords (64 bytes) in.
pub(crate) const VIEW: (usize, u64) = (1, 16);
/// The mirror images' depth, of the program that resolves reflections at the render size.
pub(crate) const MIRROR_VIEW: (usize, u64) = (1, 40);
/// Its constant buffer with the reflections' size: the first root table, 1032 dwords (4128
/// bytes) in. Its first eight bytes are the width and the height, two `f32`.
pub(crate) const SIZE_CONSTANTS: (usize, u64) = (0, 1032);
/// Its buffer of the rays' basis: the second root table, 8 dwords in. A world ray is
/// `x * vx + y * vy + vz` at normalised device coordinates x, y; `vx` at bytes 16, 28 and 40, `vy`
/// at 20, 32 and 44, `vz` at 24, 36 and 48.
pub(crate) const RAY_BASIS: (usize, u64) = (1, 8);
/// Its constant buffer with the previous frame's matrix: the second root table, 152 dwords in;
/// bytes 416 to 480 hold the row-major matrix from a point relative to this frame's camera to the
/// previous frame's clip space (row vectors, the fourth row the translation).
pub(crate) const PREVIOUS_CONSTANTS: (usize, u64) = (1, 152);
/// The same constant buffer, of the program that resolves reflections at the render size.
pub(crate) const MIRROR_PREVIOUS_CONSTANTS: (usize, u64) = (1, 144);
const PREVIOUS_AT: u64 = 416;
/// Captures in turn.
pub(crate) const RING: usize = 4;

struct Ring {
    size: [u32; 2],
    textures: [ID3D12Resource; RING],
    next: usize,
    /// The last one written, the frame it was written in, the camera of its dispatch and
    /// [`Capture::mirror`].
    newest: Option<(usize, u64, Option<Camera>, bool)>,
}

/// The capture of a frame.
pub(crate) struct Capture {
    pub(crate) texture: ID3D12Resource,
    pub(crate) size: [u32; 2],
    pub(crate) camera: Option<Camera>,
    /// It holds the depth of the reflections' mirror images, not their hit distance.
    pub(crate) mirror: bool,
}

/// The camera the reflections were traced with, from the resolve's bindings.
#[derive(Clone, Copy)]
pub(crate) struct Camera {
    /// Its axes in the world, of length one, and the half width and height of the view at
    /// distance 1.
    pub(crate) right: [f64; 3],
    pub(crate) up: [f64; 3],
    pub(crate) forward: [f64; 3],
    pub(crate) half: [f64; 2],
    /// From a point relative to this frame's camera to the previous frame's clip space.
    pub(crate) previous: [[f32; 4]; 4],
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Ring {}

static RING_NOW: Mutex<Option<Ring>> = Mutex::new(None);
/// A capture was taken in this run: the guide is given from then on (64 m where a frame has
/// none), and not at all before, so a title whose resolve is never captured keeps what it had.
static EVER: AtomicBool = AtomicBool::new(false);

pub(crate) fn ever() -> bool {
    EVER.load(Relaxed)
}

fn ring() -> std::sync::MutexGuard<'static, Option<Ring>> {
    RING_NOW.lock().unwrap_or_else(|e| e.into_inner())
}

/// The width and height in the resolve's constant buffer at title address `address`, `len`
/// bytes long; none where it is not there to read.
pub(crate) fn size_constants(address: u64, len: u32) -> Option<[f32; 2]> {
    // (A buffer the card owns holds its bytes there, not at the title's address.)
    if address == 0 || len < 8 || crate::regions::touches_taken(address as usize, 8) {
        return None;
    }
    let mut bytes = [0u8; 8];
    crate::host::read_title(address as *const u8, &mut bytes).then(|| {
        let word = |at: usize| f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        [word(0), word(4)]
    })
}

pub(crate) fn read_bytes<const N: usize>(address: u64, len: u64) -> Option<[u8; N]> {
    // (A buffer the card owns holds its bytes there, not at the title's address.)
    if address == 0 || len < N as u64 || crate::regions::touches_taken(address as usize, N) {
        return None;
    }
    let mut bytes = [0u8; N];
    crate::host::read_title(address as *const u8, &mut bytes).then_some(bytes)
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The camera in the rays' basis buffer at title memory `ray` and the previous frame's matrix in
/// the constant buffer at `previous` (address, bytes); none unless the basis is a camera's (axes
/// at right angles, a forward axis of length one) and the matrix moves the camera less than 50 m
/// since the previous frame.
pub(crate) fn camera(ray: (u64, u64), previous: (u64, u64)) -> Option<Camera> {
    let basis: [u8; 52] = read_bytes(ray.0, ray.1)?;
    let matrix: [u8; 64] = read_bytes(previous.0.checked_add(PREVIOUS_AT)?, previous.1.checked_sub(PREVIOUS_AT)?)?;
    let axis = |at: usize| [at, at + 12, at + 24].map(|at| f64::from(f32_at(&basis, at)));
    let (vx, vy, vz) = (axis(16), axis(20), axis(24));
    let (sx, sy, z) = (dot(vx, vx).sqrt(), dot(vy, vy).sqrt(), dot(vz, vz).sqrt());
    if !(0.05..6.0).contains(&sx) || !(0.05..6.0).contains(&sy) || !(0.9..1.1).contains(&z) {
        return None;
    }
    let right = vx.map(|v| v / sx);
    let up_hint = vy.map(|v| v / sy);
    if dot(right, up_hint).abs() > 0.02 {
        return None;
    }
    let mut forward = cross(right, up_hint);
    let length = dot(forward, forward).sqrt();
    forward = forward.map(|v| v / length);
    if dot(forward, vz) < 0.0 {
        forward = forward.map(|v| -v);
    }
    if dot(forward, vz) / z < 0.995 {
        return None;
    }
    let mut up = cross(forward, right);
    if dot(up, up_hint) < 0.0 {
        up = up.map(|v| -v);
    }
    let clip: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| f32_at(&matrix, 16 * r + 4 * c)));
    if !clip.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    // The camera's move since the previous frame, solved from the rows' x, y and w, which hold the
    // whole basis with any depth projection.
    let row = |i: usize| [clip[i][0], clip[i][1], clip[i][3]].map(f64::from);
    let (a, b, c, t) = (row(0), row(1), row(2), row(3));
    let bc = cross(b, c);
    let det = dot(a, bc);
    if det.abs() <= 1e-6 {
        return None;
    }
    let moved = [dot(t, bc), dot(a, cross(t, c)), dot(a, cross(b, t))].map(|v| v / det);
    (dot(moved, moved) < 50.0f64.powi(2)).then_some(Camera { right, up, forward, half: [sx, sy], previous: clip })
}

/// The reflections' region of a texture of `source` pixels: what the constant buffer says
/// (`said`) if that lies in the texture; without it, the whole of a texture that is no larger
/// than half the render size each way, and none of a larger one, whose quarter and whole
/// cannot be told apart.
fn region(source: [u32; 2], said: Option<[f32; 2]>, render: [u32; 2]) -> Option<[u32; 2]> {
    if source.contains(&0) {
        return None;
    }
    if let Some([w, h]) = said {
        let fits = |v: f32, most: u32| v.is_finite() && v >= 1.0 && v <= most as f32 + 0.5;
        return (fits(w, source[0]) && fits(h, source[1]))
            .then(|| [(w.round() as u32).clamp(1, source[0]), (h.round() as u32).clamp(1, source[1])]);
    }
    (!render.contains(&0) && source[0] <= render[0].div_ceil(2) && source[1] <= render[1].div_ceil(2)).then_some(source)
}

/// A ring of textures of ours of `size`, `format` and `flags`, resting in the common layout.
pub(crate) fn textures(size: [u32; 2], format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> Option<[ID3D12Resource; RING]> {
    let host = crate::host::host()?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let make = || {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain committed texture of ours.
        unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }
            .ok()?;
        made
    };
    Some([make()?, make()?, make()?, make()?])
}

/// After the resolve's dispatch on `list`, which only reads it: the red of the reflections'
/// region of its hit-distance texture `source` (the title's; `said` its constant buffer's size;
/// `mirror`: [`Capture::mirror`]) goes into the ring's next texture, for `render`, the size the
/// title renders at. Some where that bound a pipeline of ours on `list`.
pub(crate) fn capture(
    list: &HostList,
    source: This,
    said: Option<[f32; 2]>,
    camera: Option<Camera>,
    render: [u32; 2],
    mirror: bool,
) -> Option<()> {
    let copy = crate::resource::host_copy(source)?;
    // (A texture of the layer's own is none of the title's reflections.)
    if copy.rest().is_some() {
        return None;
    }
    // SAFETY: a live texture's description.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width > u64::from(u32::MAX)
        || desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    let size = region([desc.Width as u32, desc.Height], said, render)?;
    let frame = crate::frame::current();
    let (to, at) = {
        let mut ring = ring();
        if ring.as_ref().is_none_or(|r| r.size != size) {
            let textures = textures(size, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
            if let Some(old) = ring.replace(Ring { size, textures, next: 0, newest: None }) {
                crate::host::retire(old.textures);
            }
        }
        let r = ring.as_mut()?;
        let at = r.next;
        r.next = (at + 1) % RING;
        // (Not the newest while it is written: set again below.)
        r.newest = None;
        (r.textures[at].clone(), at)
    };
    crate::rr::raw::red_into(list, &copy, &to, size)?;
    if let Some(r) = ring().as_mut().filter(|r| r.size == size) {
        r.newest = Some((at, frame, camera, mirror));
        EVER.store(true, Relaxed);
    }
    Some(())
}

/// Copies the top-left `size` of the title's texture `copy`, in `layout` where `list` stands,
/// into `to`, a texture of ours resting in the common layout, on `list`; both are kept by it.
/// The bound pipeline and roots are not touched.
pub(crate) fn copy_into(list: &HostList, copy: Arc<HostTexture>, layout: u32, to: &ID3D12Resource, size: [u32; 2]) {
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer for the call's time.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let around = (!crate::barriers::holds(layout, ACCESS_COPY_SOURCE))
        .then(|| crate::barriers::around(&copy.texture, [0; 6], layout, ACCESS_COPY_SOURCE));
    let [ours_there, ours_back] = crate::barriers::around(to, WHOLE, LAYOUT_COMMON, ACCESS_COPY_DEST);
    let whole = D3D12_BOX { left: 0, top: 0, front: 0, right: size[0], bottom: size[1], back: 1 };
    let _pass = list.pass_own(crate::gpuprof::RECONSTRUCTION);
    // SAFETY: an open host list; both textures live and kept by the list; the title's goes to a
    // layout a copy reads and back around the copy, ours from its rest to copy destination and
    // back. The bound pipeline and roots are not touched.
    unsafe {
        let l = list.list();
        if let Some([enter, leave]) = around {
            crate::barriers::record_textures(&l, &[ours_there, enter]);
            l.CopyTextureRegion(&location(to), 0, 0, 0, &location(&copy.texture), Some(&whole));
            crate::barriers::record_textures(&l, &[ours_back, leave]);
        } else {
            crate::barriers::record_textures(&l, &[ours_there]);
            l.CopyTextureRegion(&location(to), 0, 0, 0, &location(&copy.texture), Some(&whole));
            crate::barriers::record_textures(&l, &[ours_back]);
        }
    }
    list.keep(to);
    list.keep(&copy.texture);
}

/// The capture of this frame, kept by `list`.
pub(crate) fn newest(list: &HostList) -> Option<Capture> {
    let ring = ring();
    let r = ring.as_ref()?;
    let (at, frame, camera, mirror) = r.newest?;
    if frame != crate::frame::current() {
        return None;
    }
    list.keep(&r.textures[at]);
    Some(Capture { texture: r.textures[at].clone(), size: r.size, camera, mirror })
}

/// The title's frame reset: its targets are made again.
pub(crate) fn forget() {
    if let Some(r) = ring().as_mut() {
        r.newest = None;
    }
}
