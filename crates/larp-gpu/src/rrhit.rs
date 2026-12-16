//! The reflections' hit distance for DLSS Ray Reconstruction (`DLSSD.SpecularHitDistance`): how
//! far each reflected ray went, which lets the model move a reflection with its own depth instead
//! of the surface's (less smear) and keep mirror-like ones sharp.
//!
//! The title keeps it for a moment only: when its reflection temporal resolve
//! (`CS_TemporalResolve2_Opaque_FrameStatistics`, `71883e40620a567a`) runs, the view 16 dwords
//! into its second root table is an RGBA16F texture whose reflection region holds the signed
//! world-space hit distance in red, written by the spatial filter and written over later in the
//! frame. With the reflections at half resolution (the console's, global illumination quality
//! high) the region is the top-left quarter; at the screen's resolution (ultra) it is the whole
//! texture. [`capture`] reads the reflections' size from the resolve's constant buffer, copies
//! that region into one of a ring of textures of ours and stamps it with the frame; the guides'
//! pass (`crate::rr`) takes the one of its own frame ([`newest`]) and none else, so a resolve
//! that did not run or a capture that failed leaves no stale guide.
//!
//! After GimzzyLarp V5 (`crates/larp-gpu/src/rrhit.rs`), which has it from rickestrickster/larp
//! v1.3.0-rr-release (GPL-3.0-or-later, `crates/larp-gpu/src/dlssrr.rs` `snapshot_hit_distance`).
//! Not taken: its leases of a ring's textures by the lists that use them (the lists of a frame
//! run in the order the title submits them, and a texture is written again four captures later)
//! and its guess of the region from the quality setting where the constant buffer is not read
//! (no guide then).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, WHOLE};
use crate::host::HostList;
use crate::object::This;

/// The program whose dispatch the capture is taken at.
pub(crate) const RESOLVE: &str = "71883e40620a567a";
/// Its hit-distance texture's view: the second root table, 16 dwords (64 bytes) in.
pub(crate) const VIEW: (usize, u64) = (1, 16);
/// Its constant buffer with the reflections' size: the first root table, 1032 dwords (4128
/// bytes) in. Its first eight bytes are the width and the height, two `f32`.
pub(crate) const SIZE_CONSTANTS: (usize, u64) = (0, 1032);
/// Captures in turn.
const RING: usize = 4;

struct Ring {
    size: [u32; 2],
    textures: [ID3D12Resource; RING],
    next: usize,
    /// The last one written, and the frame it was written in.
    newest: Option<(usize, u64)>,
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

fn textures(size: [u32; 2]) -> Option<[ID3D12Resource; RING]> {
    let host = crate::host::host()?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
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

/// At the resolve's dispatch on `list`: copies the reflections' region of its hit-distance
/// texture `source` (the title's; `said` its constant buffer's size) into the ring's next
/// texture, for `render`, the size the title renders at.
pub(crate) fn capture(list: &HostList, source: This, said: Option<[f32; 2]>, render: [u32; 2]) {
    let Some(copy) = crate::resource::host_copy(source) else { return };
    // (A texture of the layer's own is none of the title's reflections.)
    if copy.rest().is_some() {
        return;
    }
    let Some(layout) = list.layouts_now(&copy).layout_of(0) else { return };
    // SAFETY: a live texture's description.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width > u64::from(u32::MAX)
    {
        return;
    }
    let Some(size) = region([desc.Width as u32, desc.Height], said, render) else { return };
    let frame = crate::frame::current();
    let (to, at) = {
        let mut ring = ring();
        if ring.as_ref().is_none_or(|r| r.size != size) {
            let Some(textures) = textures(size) else { return };
            if let Some(old) = ring.replace(Ring { size, textures, next: 0, newest: None }) {
                crate::host::retire(old.textures);
            }
        }
        let Some(r) = ring.as_mut() else { return };
        let at = r.next;
        r.next = (at + 1) % RING;
        // (Not the newest while it is written: set again below.)
        r.newest = None;
        (r.textures[at].clone(), at)
    };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer for the call's time.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let around = (!crate::barriers::holds(layout, ACCESS_COPY_SOURCE))
        .then(|| crate::barriers::around(&copy.texture, [0; 6], layout, ACCESS_COPY_SOURCE));
    let [ours_there, ours_back] = crate::barriers::around(&to, WHOLE, LAYOUT_COMMON, ACCESS_COPY_DEST);
    let whole = D3D12_BOX { left: 0, top: 0, front: 0, right: size[0], bottom: size[1], back: 1 };
    // SAFETY: an open host list; both textures live and kept by the list; the title's goes to a
    // layout a copy reads and back around the copy, ours from its rest to copy destination and
    // back. The bound pipeline and roots are not touched.
    unsafe {
        let mut there = vec![ours_there];
        there.extend(around.as_ref().map(|[to, _]| *to));
        let l = list.list();
        crate::barriers::record_textures(&l, &there);
        l.CopyTextureRegion(&location(&to), 0, 0, 0, &location(&copy.texture), Some(&whole));
        let mut back = vec![ours_back];
        back.extend(around.as_ref().map(|[_, back]| *back));
        crate::barriers::record_textures(&l, &back);
    }
    list.keep(&to);
    list.hold(Box::new(copy));
    if let Some(r) = ring().as_mut().filter(|r| r.size == size) {
        r.newest = Some((at, frame));
        EVER.store(true, Relaxed);
    }
}

/// The capture of this frame and its size, kept by `list`.
pub(crate) fn newest(list: &HostList) -> Option<(ID3D12Resource, [u32; 2])> {
    let ring = ring();
    let r = ring.as_ref()?;
    let (at, frame) = r.newest?;
    if frame != crate::frame::current() {
        return None;
    }
    list.keep(&r.textures[at]);
    Some((r.textures[at].clone(), r.size))
}

/// The title's frame reset: its targets are made again.
pub(crate) fn forget() {
    if let Some(r) = ring().as_mut() {
        r.newest = None;
    }
}
