//! Static samplers given to NVIDIA's Windows driver in one order in every run.
//!
//! The driver gives each distinct static sampler a place in a table of the
//! device's when a root signature with it is made, first come first served,
//! and a compiled pipeline holds its samplers' places. So does its cached
//! blob (`super::blobs`), and the driver takes the blob in a later run
//! whatever the places are then: the pipeline samples through other samplers,
//! with no error. The pipeline workers' order differs from run to run, so a
//! first start was right and the next ones showed blocky shadows and dark
//! skin (gamingwithhomie/larp #1554, #1607).
//!
//! On an RTX 5080 a compute pipeline loaded from its blob read wrong values
//! with other samplers made before its own, and right ones with its
//! samplers made first in a fixed order.
//!
//! So the title's samplers ([`TITLE`]) are made right after the device, in
//! the table's order, and kept ([`prime`]). The places are part of a blob's
//! name ([`places`]): blobs written before this are not read.
//!
//! So is a [`GENERATION`]: blobs with static samplers written before it
//! (larp 1.2.2 to 1.2.6-rc.1, whose names had none) are not read either, and
//! their pipelines are compiled again, once, in the same order and places.
//! Only larp's own blob names change: the serialized root signatures stay
//! byte for byte the same, so the driver's own shader cache still serves
//! what it holds, and pipelines without static samplers are as before.
//!
//! The same idea as Darner's static sampler order (TrustNo1/Darner,
//! GPL-3.0-or-later).

use std::sync::{Mutex, OnceLock};

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
/// Filter, the three address modes, LOD bias (bits), anisotropy, comparison,
/// border, least and greatest LOD (bits).
type Words = [u32; 10];

/// Every static sampler of the title's shaders and of `shaders/replace`, as
/// [`words`] gives them: an anisotropic one with the host's anisotropy 16
/// (`crate::sampler::max_anisotropy`), whatever the title asked. No two
/// entries are the same, so the driver gives each its own place, and an
/// entry's index is its place, which blobs are named by. Append only within
/// a [`GENERATION`].
///
/// Generation 2 made the title's anisotropic samplers 16 and dropped the
/// entry that then became a copy of the one before it (`0x55` clamp with
/// anisotropy 8 after the same with 4): every entry after it moved up one
/// place, as the driver's places did. The last two (linear with mirror on
/// every axis; point with clamp, clamp, wrap) are in pixel programs alone
/// and were found by a count over all of the title's programs: appended,
/// they move no place.
const TITLE: [Words; 26] = [
    [0x15, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x4, 0x4, 0x3, 0x0, 0x1, 0x4, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x3, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x3, 0x3, 0x3, 0x0, 0x1, 0x4, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x2, 0x2, 0x2, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
];

/// Part of the name of every blob with static samplers ([`places`]). Bumped
/// when a release must pass over the blobs with static samplers written
/// before it on native Windows NVIDIA, without touching the serialized root
/// signatures or the driver's own shader cache. The old blobs stay on disk
/// under names no longer asked for. Also bumped when [`TITLE`]'s places
/// change: generation 2 (anisotropy 16) changed them and the root signatures
/// of the anisotropic samplers' pipelines.
const GENERATION: u32 = 2;

fn seeded_at(place: usize, seeded_len: usize) -> Option<&'static Words> {
    if place >= seeded_len {
        return None;
    }
    TITLE.get(place)
}

/// The samplers made, by place, and their root signatures: kept, so that the
/// driver keeps the places.
struct Made {
    samplers: Vec<Words>,
    seeded_len: usize,
    _roots: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

/// Set by [`prime`] where the order matters (NVIDIA, native Windows).
static MADE: OnceLock<Mutex<Made>> = OnceLock::new();
/// Set once [`prime`] created every entry in [`TITLE`] in order, enabling
/// lock-free [`TITLE`] lookups in [`places`] and [`identity`].
static PRIMED_TITLE_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes the title's samplers in their order. Called right after the device
/// is made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    let seeded = TITLE.to_vec();
    let seeded_len = seeded.len();
    let mut roots = Vec::with_capacity(seeded_len);
    for w in &seeded {
        match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(_) => {
                // The places after it would be off: [`places`] then names
                // every blob for this run alone.
                let _ = MADE.set(Mutex::new(Made {
                    samplers: Vec::new(),
                    seeded_len: 0,
                    _roots: roots,
                }));
                return;
            }
        }
    }
    let _ = MADE.set(Mutex::new(Made { samplers: seeded, seeded_len, _roots: roots }));
    // Every entry of [`TITLE`] made in order: [`places`] and [`identity`]
    // answer from [`TITLE`] alone.
    PRIMED_TITLE_OK.store(true, std::sync::atomic::Ordering::Release);
}

/// [`places`] without the device: looks each sampler up in `made` (the
/// samplers made, by place), appends one not there and calls `on_new` with
/// it to make it, and gives the bytes of the name. The run's number is
/// asked only for a sampler whose place is not in the primed seed table
/// ([`seeded_at`]), so a place every run's keeps its own blob name.
fn places_in(
    made: &mut Vec<Words>,
    seeded_len: usize,
    samplers: &[StaticSampler],
    mut on_new: impl FnMut(&Words),
) -> (Vec<u8>, bool) {
    let mut name = b"sampler places".to_vec();
    name.extend(GENERATION.to_le_bytes());
    let mut run_own = false;
    for s in samplers {
        let w = words(s);
        let place = made.iter().position(|m| *m == w).unwrap_or_else(|| {
            on_new(&w);
            made.push(w);
            made.len() - 1
        });
        name.extend((place as u32).to_le_bytes());
        if seeded_at(place, seeded_len) != Some(&w) {
            name.extend(run().to_le_bytes());
            run_own = true;
        }
    }
    (name, run_own)
}

/// The bytes [`places`] gives: the [`GENERATION`], then each place, followed
/// by the run's number for one not in the primed seed table. Nothing for no
/// places.
fn encode(places: &[(u32, Option<u128>)]) -> Vec<u8> {
    if places.is_empty() {
        return Vec::new();
    }
    let mut name = b"sampler places".to_vec();
    name.extend(GENERATION.to_le_bytes());
    for &(place, run) in places {
        name.extend(place.to_le_bytes());
        if let Some(run) = run {
            name.extend(run.to_le_bytes());
        }
    }
    name
}

/// What the name of a blob takes besides its root signature: the places of
/// its samplers. Empty without samplers and where the order does not matter.
/// For a sampler not in [`TITLE`] the place is this run's own, and so is the
/// name: a later run never reads the blob. Call before the root signature is
/// made.
/// [`places`] without the device, for the whole [`TITLE`] table: the places
/// of [`TITLE`] with no run suffix, or `None` where a sampler is not in it.
fn places_from_title_fast(samplers: &[StaticSampler]) -> Option<Vec<u8>> {
    let mut places = Vec::with_capacity(samplers.len());
    for s in samplers {
        let w = words(s);
        let place = TITLE.iter().position(|m| *m == w)?;
        places.push((place as u32, None));
    }
    Some(encode(&places))
}

/// The fast path in front of [`places_in`]: where [`prime`] made every
/// entry of [`TITLE`] in order (`title_ok`), every sampler of a list is
/// looked up in [`TITLE`] with no lock held and no run suffix asked for;
/// only a list with a sampler outside it takes the lock.
fn places_with_fast(
    title_ok: &std::sync::atomic::AtomicBool,
    made_lock: &Mutex<Made>,
    samplers: &[StaticSampler],
    mut unlisted: impl FnMut(&Words) -> Option<ID3D12RootSignature>,
) -> Vec<u8> {
    if samplers.is_empty() {
        return Vec::new();
    }
    if title_ok.load(std::sync::atomic::Ordering::Acquire)
        && let Some(name) = places_from_title_fast(samplers)
    {
        return name;
    }
    let mut made = made_lock.lock().unwrap_or_else(|e| e.into_inner());
    let Made { samplers: made_samplers, seeded_len, _roots: roots } = &mut *made;
    let seeded_len = *seeded_len;
    let (name, run_own) = places_in(made_samplers, seeded_len, samplers, |w| {
        if let Some(root) = unlisted(w) {
            roots.push(root);
        }
    });
    if run_own {
        RUN_OWN.set(true);
    }
    name
}

/// What the name of a blob takes besides its root signature: the places of
/// its samplers. Empty without samplers and where the order does not matter.
pub(crate) fn places(device: &ID3D12Device, samplers: &[StaticSampler]) -> Vec<u8> {
    let Some(made) = MADE.get().filter(|_| !samplers.is_empty()) else {
        return Vec::new();
    };
    places_with_fast(
        &PRIMED_TITLE_OK,
        made,
        samplers,
        |w| root_with(device, w).ok(),
    )
}

thread_local! {
    /// A name [`places`] made on this thread since [`take_run_own`] holds
    /// this run's own number.
    static RUN_OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a name [`places`] made on this thread since the last call holds
/// this run's own number: its blob is never read in a later run, which must
/// not pass the pipeline over for it (`super::manifest`).
pub(crate) fn take_run_own() -> bool {
    RUN_OWN.replace(false)
}

/// What [`places`] puts in this run's names, for the identity of the
/// pipelines' warm manifest (`super::manifest`): nothing where the order does
/// not matter, the places of [`TITLE`] when [`prime`] made it whole, or this
/// run's own places when it refused one.
pub(crate) fn identity() -> &'static [u8] {
    let Some(made) = MADE.get() else {
        return b"unordered";
    };
    if PRIMED_TITLE_OK.load(std::sync::atomic::Ordering::Acquire) {
        return b"title places";
    }
    let made = made.lock().unwrap_or_else(|e| e.into_inner());
    if made.samplers.starts_with(&TITLE) {
        b"title places"
    } else {
        b"this run's places"
    }
}

/// A number of this run's own.
fn run() -> u128 {
    static RUN: OnceLock<u128> = OnceLock::new();
    *RUN.get_or_init(|| std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos()) ^ u128::from(std::process::id()) << 96)
}

fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        crate::sampler::max_anisotropy(s.filter, s.max_anisotropy),
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// A root signature with the one static sampler `w`.
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumStaticSamplers: 1, pStaticSamplers: &sampler, ..Default::default() };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

