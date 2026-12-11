//! Static samplers given to NVIDIA's Windows driver in one order in every run.
//!
//! The driver gives each distinct static sampler a place in a table of the
//! device's when a root signature with it is made, first come first served,
//! and a compiled pipeline holds its samplers' places. So does its cached
//! blob (`super::blobs`), and the driver takes the blob in a later run
//! whatever the places are then: the pipeline samples through other samplers,
//! with no error. The pipeline workers' order differs from run to run, so a
//! first start was right and the next ones showed blocky shadows and dark
//! skin (gamingwithhomie/larp #1554, #1607; Linux: #1007).
//!
//! Measured on an RTX 5080, driver 617.42: a compute pipeline loaded from its
//! blob read 0.800 for 0.500 with one to thirty other samplers made before
//! its own, and 0.500 with its samplers made first in a fixed order.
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
//! what it holds, and pipelines without static samplers, AMD, Intel and Wine
//! are as before.
//!
//! The same idea as Darner's static sampler order (TrustNo1/Darner,
//! GPL-3.0-or-later) and its Wine version in larpcity/larp #1008.

use std::sync::{Mutex, OnceLock};

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};

/// Filter, the three address modes, LOD bias (bits), anisotropy, comparison,
/// border, least and greatest LOD (bits).
type Words = [u32; 10];

/// Every static sampler of the title's shaders and of `shaders/replace`.
/// Append only: an entry's index is its place, which blobs are named by.
const TITLE: [Words; 25] = [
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
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x8, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x2, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
];

/// Part of the name of every blob with static samplers ([`places`]). Bumped
/// when a release must pass over the blobs with static samplers written
/// before it on native Windows NVIDIA, without touching the serialized root
/// signatures or the driver's own shader cache. The old blobs stay on disk
/// under names no longer asked for.
const GENERATION: u32 = 1;

/// Distinct 16x-promoted forms of the anisotropic entries in [`TITLE`]
/// (`TITLE[10]`, `TITLE[14]`, `TITLE[16]`/`TITLE[17]`, `TITLE[18]`), primed
/// immediately after [`TITLE`] at places `25..29` only when opt-in
/// `LARP_ANISO_16=1` is latched for this run. Assigning separate places isolates
/// promoted blobs from default-off blobs (affected pipelines recompile once on
/// first opt-in run, then hit cache with zero per-run fallback). Append only.
const TITLE_ANISO16: [Words; 4] = [
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x10, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x10, 0x1, 0x0, 0x0, 0x41400000],
];

fn seeded_at(place: usize, seeded_len: usize) -> Option<&'static Words> {
    if place >= seeded_len {
        return None;
    }
    TITLE.get(place).or_else(|| place.checked_sub(TITLE.len()).and_then(|i| TITLE_ANISO16.get(i)))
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

fn seed_samplers(prime_aniso16: bool) -> Vec<Words> {
    if prime_aniso16 {
        TITLE.iter().chain(&TITLE_ANISO16).copied().collect()
    } else {
        TITLE.to_vec()
    }
}

/// Makes the title's samplers in their order. Called right after the device
/// is made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    if crate::host::on_wine() || !nvidia(device) {
        return;
    }
    let seeded = seed_samplers(crate::sampler::aniso_16_active());
    let seeded_len = seeded.len();
    let mut roots = Vec::with_capacity(seeded_len);
    for w in &seeded {
        match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(e) => {
                // The places after it would be off: [`places`] then names
                // every blob for this run alone.
                tracing::warn!(error = %e, sampler = ?w, "static samplers: one was refused, pipelines with any are not kept");
                let _ = MADE.set(Mutex::new(Made {
                    samplers: Vec::new(),
                    seeded_len: 0,
                    _roots: roots,
                }));
                return;
            }
        }
    }
    tracing::info!(samplers = roots.len(), "static samplers: made first, in a fixed order (NVIDIA)");
    let _ = MADE.set(Mutex::new(Made { samplers: seeded, seeded_len, _roots: roots }));
    // Only the plain `TITLE` table (no `TITLE_ANISO16` promotion) lets
    // [`places`] and [`identity`] answer from [`TITLE`] alone: a promoted
    // run seeds more entries, so the fast paths stay off and the lock is taken.
    if seeded_len == TITLE.len() {
        PRIMED_TITLE_OK.store(true, std::sync::atomic::Ordering::Release);
    }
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
    run: impl Fn() -> u128,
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
        || {
            RUN_OWN.set(true);
            run()
        },
        |w| match root_with(device, w) {
            Ok(root) => Some(root),
            Err(e) => {
                tracing::warn!(error = %e, "static samplers: refused");
                None
            }
        },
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

fn nvidia(device: &ID3D12Device) -> bool {
    // SAFETY: plain calls on live objects.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| d.VendorId == 0x10de)
    }
}

fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(w: &Words) -> StaticSampler {
        StaticSampler {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            mip_lod_bias: f32::from_bits(w[4]),
            max_anisotropy: w[5],
            comparison: w[6],
            border: w[7],
            min_lod: f32::from_bits(w[8]),
            max_lod: f32::from_bits(w[9]),
        }
    }

    #[test]
    fn the_titles_samplers_are_distinct() {
        let all: Vec<_> = TITLE.iter().chain(&TITLE_ANISO16).collect();
        let distinct: std::collections::HashSet<_> = all.iter().copied().collect();
        assert_eq!(distinct.len(), all.len());
    }

    #[test]
    fn promoted_title_anisotropic_samplers_get_deterministic_places_and_isolate_blob_names() {
        let mut made: Vec<Words> = TITLE.iter().chain(&TITLE_ANISO16).copied().collect();
        let seeded_len = made.len();
        assert!(made.starts_with(&TITLE), "identity() keeps b\"title places\"");

        // Every original TITLE sampler keeps its original 0..25 place with zero run() fallback.
        for (i, w) in TITLE.iter().enumerate() {
            let (name, run_own) = places_in(&mut made, seeded_len, &[sampler(w)], |_| panic!("unexpected new sampler"));
            assert_eq!(name, [b"sampler places".as_slice(), &GENERATION.to_le_bytes(), &(i as u32).to_le_bytes()].concat());
            assert!(!run_own);
        }

        // Every anisotropic TITLE entry promoted to 16x hits TITLE_ANISO16 (places 25..29)
        // with zero run() fallback, and produces a distinct VICBLOB1 blob name from its
        // unpromoted form.
        let mut promoted_count = 0usize;
        for (i, w) in TITLE.iter().enumerate() {
            let orig = sampler(w);
            let promoted = crate::sampler::promote_static_sampler(&orig, true);
            if !crate::sampler::is_anisotropic_filter(orig.filter) {
                assert_eq!(promoted, orig);
                continue;
            }
            promoted_count += 1;
            assert_eq!(promoted.max_anisotropy, 16);

            let (orig_places, orig_run_own) = places_in(&mut made, seeded_len, &[orig], |_| panic!("unexpected new sampler"));
            let (prom_places, prom_run_own) = places_in(&mut made, seeded_len, &[promoted], |_| panic!("unexpected new sampler"));
            assert!(!orig_run_own);
            assert!(!prom_run_own, "promoted TITLE[{i}] fell back to run()");
            assert_ne!(orig_places, prom_places, "promoted TITLE[{i}] must use a distinct place");
            assert_eq!(prom_places.len(), 14 + 4 + 4, "no 16-byte run() suffix");

            let orig_blob = super::super::blobs::name("graphics", &orig_places, &[b"dxil"], "state");
            let prom_blob = super::super::blobs::name("graphics", &prom_places, &[b"dxil"], "state");
            assert_ne!(orig_blob, prom_blob, "VICBLOB1 names must isolate 2/4/8x from 16x");
        }
        assert_eq!(promoted_count, 5, "all 5 anisotropic entries in TITLE covered");
        assert_eq!(made.len(), TITLE.len() + TITLE_ANISO16.len());

        // An unlisted sampler still falls back to run().
        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let mut added = 0usize;
        let (other_places, other_run_own) = places_in(&mut made, seeded_len, &[sampler(&other)], |_| added += 1);
        assert_eq!(added, 1);
        assert!(other_run_own);
        assert_eq!(other_places.len(), 14 + 4 + 4 + 16);
    }

    #[test]
    fn unprimed_title_aniso16_keeps_title_slots_and_marks_16x_run_own() {
        let mut made = seed_samplers(false);
        let seeded_len = made.len();
        assert_eq!(seeded_len, TITLE.len());
        assert_eq!(made.len(), 25);
        assert_eq!(seed_samplers(true).len(), TITLE.len() + TITLE_ANISO16.len());

        // Original TITLE samplers stay deterministic at 0..25 with zero run() fallback.
        for (i, w) in TITLE.iter().enumerate() {
            let (name, run_own) = places_in(&mut made, seeded_len, &[sampler(w)], |_| panic!("unexpected new sampler"));
            assert_eq!(name, [b"sampler places".as_slice(), &GENERATION.to_le_bytes(), &(i as u32).to_le_bytes()].concat());
            assert!(!run_own);
        }

        // When TITLE_ANISO16 was NOT primed (`seeded_len == TITLE.len()`), a 16x sampler
        // dynamically landing at slot 25 must NOT be misclassified as seeded.
        let mut added = 0usize;
        let (prom_places, prom_run_own) =
            places_in(&mut made, seeded_len, &[sampler(&TITLE_ANISO16[0])], |_| added += 1);
        assert_eq!(added, 1);
        assert!(prom_run_own, "unprimed 16x sampler at slot 25 must carry run() suffix");
        assert_eq!(prom_places.len(), 14 + 4 + 4 + 16);
        assert_eq!(made.len(), TITLE.len() + 1);
    }

    /// A blob written by larp 1.2.2 to 1.2.6-rc.1 was named by
    /// `"sampler places"` and the places alone. With the [`GENERATION`] after
    /// the tag, the same root signature names another blob, so those are
    /// never read; a blob with no static samplers keeps its name. (The old
    /// bytes cannot come back either: under one root signature the sampler
    /// count is the same, so the new bytes are 4 longer for every stage with
    /// samplers than old ones without a run's number, and those with one were
    /// never read.)
    #[test]
    fn generation_passes_over_earlier_blobs() {
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");

        // With seeded_len = 0, all samplers get run suffix (not seeded).
        // This mimics old behavior where unlisted samplers got run suffix.
        let seeded_len = 0;

        for place in [0u32, 1, 7, 24] {
            let before = [b"sampler places".as_slice(), &place.to_le_bytes()].concat();
            let w = [0u32, 0, 0, 0, 0, 0, 0, 0, 0, place];
            let mut made = Vec::new();
            let (now, run_own) = places_in(&mut made, seeded_len, &[sampler(&w)], |_| {});
            assert!(run_own, "unlisted sampler should get run suffix");
            // Check structure: "sampler places" + GENERATION(4) + place(4) + run_suffix(16) = 38 bytes
            // Since made starts empty, the sampler lands at place 0 inside places_in.
            assert_eq!(now.len(), 14 + 4 + 4 + 16);
            assert_eq!(&now[..14], b"sampler places");
            assert_eq!(&now[14..18], &GENERATION.to_le_bytes());
            assert_eq!(&now[18..22], &0u32.to_le_bytes());
            assert_ne!(now, before);
            assert_ne!(named(&now), named(&before));
        }

        // Two samplers
        let mut made2 = Vec::new();
        let (two, run_own) = places_in(&mut made2, seeded_len, &[sampler(&[0u32, 0, 0, 0, 0, 0, 0, 0, 0, 3]), sampler(&[0u32, 0, 0, 0, 0, 0, 0, 0, 0, 5])], |_| {});
        assert!(run_own);
        assert_ne!(two, [b"sampler places".as_slice(), &3u32.to_le_bytes(), &5u32.to_le_bytes()].concat());

        // With run suffix
        let mut made3 = Vec::new();
        let (with_run, run_own) = places_in(&mut made3, seeded_len, &[sampler(&[0u32, 0, 0, 0, 0, 0, 0, 0, 0, 3])], |_| {});
        assert!(run_own);
        assert_eq!(with_run.len(), 14 + 4 + 4 + 16); // tag + gen + place + run(16)

        // Empty
        let (empty, run_own) = places_in(&mut Vec::new(), seeded_len, &[], |_| {});
        assert!(!run_own);
        assert_eq!(empty.len(), 14 + 4); // tag + GENERATION only
        assert_eq!(named(&[]), super::super::blobs::name("compute", root, &[b"code"], ""));
    }

    /// [`places`] without a device, on the list [`prime`] makes: every
    /// listed sampler gets its index after the [`GENERATION`], so its blob
    /// is named apart from 1.2.2 to 1.2.6-rc.1; one not listed is made once,
    /// appended, and named with this run's number; no samplers, no bytes.
    #[test]
    fn places_lookup_encodes_title_and_unlisted_with_generation() {
        use std::cell::Cell;
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");
        let tag = |places: &[u32]| {
            let mut bytes = b"sampler places".to_vec();
            bytes.extend(GENERATION.to_le_bytes());
            places.iter().for_each(|p| bytes.extend(p.to_le_bytes()));
            bytes
        };
        let made_now = Cell::new(0);
        let mut made = TITLE.to_vec();
        let seeded_len = made.len();

        for (i, w) in TITLE.iter().enumerate() {
            let (now, run_own) = places_in(&mut made, seeded_len, &[sampler(w)], |_| made_now.set(made_now.get() + 1));
            assert!(!run_own);
            assert_eq!(now, tag(&[i as u32]));
            let before = [b"sampler places".as_slice(), &(i as u32).to_le_bytes()].concat();
            assert_ne!(now, before);
            assert_ne!(named(&now), named(&before));
        }
        let (two, run_own) = places_in(&mut made, seeded_len, &[sampler(&TITLE[3]), sampler(&TITLE[5])], |_| unreachable!());
        assert!(!run_own);
        assert_eq!(two, tag(&[3, 5]));
        assert_ne!(named(&two), named(&[b"sampler places".as_slice(), &3u32.to_le_bytes(), &5u32.to_le_bytes()].concat()));
        assert_eq!(made_now.get(), 0);
        assert_eq!(made.len(), TITLE.len());

        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let (first, run_own) = places_in(&mut made, seeded_len, &[sampler(&TITLE[2]), sampler(&other)], |w| {
            assert_eq!(*w, other);
            made_now.set(made_now.get() + 1);
        });
        assert!(run_own);
        assert_eq!(first.len(), tag(&[2, TITLE.len() as u32]).len() + 16);
        assert_eq!(&first[..tag(&[2, TITLE.len() as u32]).len()], &tag(&[2, TITLE.len() as u32])[..]);
        assert_eq!((made_now.get(), made.len(), made[TITLE.len()]), (1, TITLE.len() + 1, other));
        let (again, run_own) = places_in(&mut made, seeded_len, &[sampler(&TITLE[2]), sampler(&other)], |_| unreachable!());
        assert!(run_own, "other is unseeded so run() suffix is added");
        assert_eq!(again, first);
        assert_eq!(made.len(), TITLE.len() + 1);

        let (none, run_own) = places_in(&mut made, seeded_len, &[], |_| unreachable!());
        assert!(!run_own);
        assert_eq!(none.len(), 14 + 4); // tag + GENERATION only
        // With no samplers, places() returns empty bytes, so blob name uses only root.
        assert_eq!(named(&[]), super::super::blobs::name("compute", root, &[b"code"], ""));
    }

    /// Needs an NVIDIA card on native Windows, where [`prime`] makes the
    /// list: every listed sampler is accepted and has its index as its place;
    /// one not listed gets a name of this run's own. Skipped elsewhere.
    #[test]
    #[ignore = "needs an NVIDIA card on native Windows"]
    fn places_are_the_lists() {
        let device = &crate::host::host().expect("a device").device;
        if crate::host::on_wine() || !nvidia(device) {
            assert_eq!(identity(), b"unordered");
            eprintln!("not NVIDIA on native Windows, static samplers are not primed; skipped");
            return;
        }
        assert_eq!(identity(), b"title places");
        let _ = take_run_own();
        for (i, w) in TITLE.iter().enumerate() {
            let name = places(device, &[sampler(w)]);
            assert_eq!(
                name,
                [b"sampler places".as_slice(), &GENERATION.to_le_bytes(), &(i as u32).to_le_bytes()].concat()
            );
            assert!(!take_run_own(), "a listed sampler's place is every run's");
        }
        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let name = places(device, &[sampler(&other)]);
        assert_eq!(name.len(), 14 + 4 + 4 + 16);
        assert!(take_run_own(), "one not listed has this run's own");
        assert!(!take_run_own(), "taken");
        assert_eq!(name, places(device, &[sampler(&other)]));
        assert!(take_run_own());
        assert!(places(device, &[]).is_empty());
        assert!(!take_run_own());
        // Samplers made past the list leave the identity as it was.
        assert_eq!(identity(), b"title places");
    }

    #[test]
    fn title_sampler_fast_path_skips_lock_and_matches_slow_path() {
        use std::sync::atomic::AtomicBool;
        let _ = take_run_own();

        let title_ok = AtomicBool::new(true);
        let made_fast = Mutex::new(Made { samplers: TITLE.to_vec(), seeded_len: TITLE.len(), _roots: Vec::new() });
        let slow_flag = AtomicBool::new(false);
        let made_slow = Mutex::new(Made { samplers: TITLE.to_vec(), seeded_len: TITLE.len(), _roots: Vec::new() });
        let with_run = || {
            RUN_OWN.set(true);
            run()
        };

        let batch = [sampler(&TITLE[0]), sampler(&TITLE[12]), sampler(&TITLE[24])];
        let expected = places_with_fast(&slow_flag, &made_slow, &batch, with_run, |_| None);
        assert!(!take_run_own());

        // Hold `made_fast` across the call to prove TITLE lookups never touch the mutex.
        let held = made_fast.lock().unwrap();
        let actual = places_with_fast(&title_ok, &made_fast, &batch, with_run, |_| panic!("TITLE lookup should not make root"));
        assert_eq!(actual, expected);
        assert!(!take_run_own());
        assert!(places_with_fast(&title_ok, &made_fast, &[], with_run, |_| panic!("empty should not make root")).is_empty());
        drop(held);

        // Non-TITLE sampler falls back to the slow path and marks RUN_OWN.
        let mut custom = TITLE[0];
        custom[4] = 0.25f32.to_bits();
        let mixed = [sampler(&TITLE[3]), sampler(&custom)];
        let mixed_fast = places_with_fast(&title_ok, &made_fast, &mixed, with_run, |_| None);
        assert!(take_run_own());
        let mixed_slow = places_with_fast(&slow_flag, &made_slow, &mixed, with_run, |_| None);
        assert!(take_run_own());
        assert_eq!(mixed_fast, mixed_slow);

        // When prime failed (`title_ok == false`), TITLE samplers still use the locked path.
        let failed_made = Mutex::new(Made { samplers: Vec::new(), seeded_len: 0, _roots: Vec::new() });
        let failed_name = places_with_fast(&slow_flag, &failed_made, &[sampler(&TITLE[1])], with_run, |_| None);
        assert_eq!(failed_name.len(), 14 + 4 + 4 + 16);
        assert!(take_run_own());
    }

    #[ignore = "benchmark"]
    #[test]
    fn samplers_places_benchmark() {
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        const THREADS: usize = 8;
        const PIPELINES_PER_THREAD: usize = 10_500; // 84,000 total lookups

        let samples: Vec<[StaticSampler; 3]> = (0..64)
            .map(|i| [sampler(&TITLE[i % TITLE.len()]), sampler(&TITLE[(i + 7) % TITLE.len()]), sampler(&TITLE[(i + 19) % TITLE.len()])])
            .collect();

        let samples = &samples;
        let slow_flag = AtomicBool::new(false);
        let slow_made = Mutex::new(Made { samplers: TITLE.to_vec(), seeded_len: TITLE.len(), _roots: Vec::new() });
        let slow_began = Instant::now();
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let slow_flag = &slow_flag;
                let slow_made = &slow_made;
                s.spawn(move || {
                    let mut sum = 0usize;
                    for i in 0..PIPELINES_PER_THREAD {
                        let out = places_with_fast(slow_flag, slow_made, &samples[(i + t) % samples.len()], || 1, |_| None);
                        sum = sum.wrapping_add(out.len());
                    }
                    std::hint::black_box(sum);
                });
            }
        });
        let slow_ms = slow_began.elapsed().as_secs_f64() * 1000.0;

        let fast_flag = AtomicBool::new(true);
        let fast_made = Mutex::new(Made { samplers: TITLE.to_vec(), seeded_len: TITLE.len(), _roots: Vec::new() });
        let fast_began = Instant::now();
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let fast_flag = &fast_flag;
                let fast_made = &fast_made;
                s.spawn(move || {
                    let mut sum = 0usize;
                    for i in 0..PIPELINES_PER_THREAD {
                        let out = places_with_fast(fast_flag, fast_made, &samples[(i + t) % samples.len()], || 1, |_| None);
                        sum = sum.wrapping_add(out.len());
                    }
                    std::hint::black_box(sum);
                });
            }
        });
        let fast_ms = fast_began.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BENCH_PR_A_SAMPLERS threads={THREADS} lookups={} baseline_locked_ms={slow_ms:.2} lockfree_fast_ms={fast_ms:.2} speedup={:.2}x",
            THREADS * PIPELINES_PER_THREAD,
            slow_ms / fast_ms.max(0.001),
        );
    }
}

