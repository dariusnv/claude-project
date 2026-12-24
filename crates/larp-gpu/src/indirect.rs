//! Indirect dispatches executed in parts. A program that takes the number of
//! its first group may be dispatched with more groups in x than the host runs
//! in one dimension (65,535). Its record is copied, on the GPU and just
//! before execution, into [`SPLIT`] records of at most [`PART`] groups each
//! by a compute shader of ours (HLSL compiled by the system's compiler; a
//! 5.1 shader with its root signature inside), leaving the title's argument
//! buffer untouched; the dispatch then runs once per part
//! (`crate::draw`).
//!
//! Each split writes a place of the list's scratch buffer of its own
//! (`HostList::indirect_slot`), which stays in the common state as the host
//! copies do: what orders the record's write before the split's read is the
//! title's barrier to execute-indirect, widened to the split's compute read
//! (`crate::barriers` `Read::widen`), and the split's write before the fetch
//! one buffer barrier on its scratch buffer (`crate::barriers::Wait::ClampAfter`).
//!
//! A record that is not one-dimensional, or asks more than [`SPLIT`] parts
//! hold, is clamped to 65,535 groups in each dimension, and one over 2^20
//! groups in all (a slot the title has not filled) runs empty.

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};

// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
StructuredBuffer<uint> src_args : register(t0);
RWStructuredBuffer<uint> dst_args : register(u0);
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 3;
[numthreads(1, 1, 1)]
void main() {
    uint3 given = uint3(src_args[0], src_args[1], src_args[2]);
    uint3 g = min(given, uint3(65535u, 65535u, 65535u));
    // In parts: one dimension, and not the garbage of an argument nothing
    // wrote.
    if (g.y <= 1u && g.z <= 1u && given.x <= SPLIT * 65535u) {
        g.x = given.x;
    }
    // x * y fits 32 bits; the whole count may not.
    if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
        g = uint3(0, 0, 0);
    }
    for (uint part = 0; part < SPLIT; part++) {
        uint before = part * 65535u;
        dst_args[part * 3u] = g.x > before ? min(g.x - before, 65535u) : 0u;
        dst_args[part * 3u + 1u] = g.y;
        dst_args[part * 3u + 2u] = g.z;
    }
}
"#;

struct Split {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Split {}
// SAFETY: as above.
unsafe impl Sync for Split {}

fn split() -> Option<&'static Split> {
    static SPLITTER: std::sync::OnceLock<Option<Split>> = std::sync::OnceLock::new();
    SPLITTER
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no dispatch split: indirect dispatches in parts dropped");
                None
            }
        })
        .as_ref()
}

/// Makes the split's pipeline if it is not made yet: on the thread of
/// `crate::ahead`, not under its start (`make` asks for the host, which
/// starts that thread).
pub(crate) fn warm() {
    let _ = split();
}

/// The split's pipeline: SRV t0 and UAV u0 at the root.
fn make() -> windows::core::Result<Split> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    let pso = crate::host::compute_pipeline(device, SOURCE, &root)?;
    Ok(Split { root, pso })
}

/// The parts [`bound_split`] makes of a dispatch, the most groups of each,
/// and the bytes between them.
pub(crate) const SPLIT: u32 = 3;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

/// Records, in `list`, the split of the record at `src` of one dispatch that
/// a program with a group base runs (`larp_shader::emit::USER_GROUP_BASE`),
/// one of [`OVER`], into a device-local scratch buffer: [`SPLIT`] records
/// follow each other there, of which the first has the first [`PART`] groups
/// in x and each next one the ones after (empty if there are none). The console
/// runs 115,200 groups in one dispatch (the title's final gather of indirect
/// light: 8 for each 16x16 tile of 2560x1440); clamped to what the host
/// runs, the tiles at the bottom of the screen kept what they showed before.
/// The scratch buffer, and where in it the records are; `None` (nothing
/// recorded) if the record is not 4-byte aligned.
pub(crate) fn bound_split(list: &HostList, (src, offset): (&ID3D12Resource, u64)) -> Option<(ID3D12Resource, u64)> {
    let c = split()?;
    let (dst, at) = list.indirect_slot(u64::from(SPLIT) * PART_BYTES)?;
    // SAFETY: live D3D12 buffer resources.
    let (src_gpu, dst_gpu) = unsafe { (src.GetGPUVirtualAddress() + offset, dst.GetGPUVirtualAddress() + at) };
    if !src_gpu.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) {
        return None;
    }
    let _pass = list.pass_own(crate::gpuprof::INDIRECT);
    // SAFETY: an open list; our root signature and pipeline; live source and
    // scratch buffers. The source stays in `COMMON` / `GENERIC_READ` via
    // implicit buffer promotion, and the scratch stays `COMMON`, as the host
    // copies do.
    unsafe {
        list.list().SetComputeRootSignature(&c.root);
        list.list().SetPipelineState(&c.pso);
        list.list().SetComputeRootShaderResourceView(0, src_gpu);
        list.list().SetComputeRootUnorderedAccessView(1, dst_gpu);
        list.list().Dispatch(1, 1, 1);
    }
    crate::barriers::wait_buffers(list, crate::barriers::Wait::ClampAfter, &[&dst]);
    Some((dst, at))
}

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it, not in parts ([`bounded`]): what keeps its record at
/// or below [`PART`] groups in x at every render size the layer gives (at
/// most 3840x2160: 240 x 136 tiles of 16 pixels), or that nothing read
/// says it can pass them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile of the screen (at most 32,640).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]).
    Unread = 3,
    /// One of [`OVER`] whose record counts tiles of the screen, at an
    /// output size this run gave the title (fixed at the start:
    /// `crate::output_mode`) that keeps the count at or below [`PART`]:
    /// 57,600 tiles of 8 pixels at 2560x1440.
    Output = 4,
    /// One of [`OVER`] whose record counts 16-pixel tiles of the render
    /// size, eight groups each (the final gathers), at an output size that
    /// does not bound it: as the title made it while every render size the
    /// title was given in this run keeps the count at or below [`PART`]
    /// ([`render_bounds`], asked at each dispatch), in parts from then on.
    /// 51,360 at 1712x960, DLSS quality of 2560x1440.
    Render = 5,
}

/// Whether a dispatch of a program of [`Bound::Render`] is executed as the
/// title made it: eight groups for each 16-pixel tile of the largest render
/// size the title was given so far (`crate::dlss::most_render_tiles`) are
/// at most [`PART`]. No with no such size (the title's own upscaler, whose
/// render size is not known here): in parts, as before. The record then is
/// what the split would have made its first part, with an empty second.
pub(crate) fn render_bounds() -> bool {
    crate::dlss::most_render_tiles().is_some_and(|tiles| tiles.saturating_mul(8) <= u64::from(PART))
}

/// The programs whose indirect dispatches are executed in parts
/// ([`bound_split`]): by their writer's arithmetic the record can pass
/// [`PART`] groups in x at a render size the layer gives. One whose count
/// the run's output size keeps below that is executed as the title made
/// it ([`Bound::Output`]); with no size given by the run (the title's own,
/// not known here) every one is executed in parts.
/// By hash, in order; each with what its record counts ([`Over`]).
const OVER: &[(&str, Over)] = &[
    ("002e93a6cc2aa355", Over::Content), // CS_TraceShadowRays, lamp shadows by tile records: by content
    ("06bb6e728c7c99bf", Over::Gather),  // RayMiss, 32 missed rays a group: 115,200 at 1440p where all of it reflects sky
    ("07c93bfb77fecebb", Over::Content), // as 002e93a6cc2aa355
    ("08e50a381bf0a55d", Over::Content), // RaytraceVBuffer_RayBinning, a group for at most 32 rays of one bin and direction
    ("0e64f14fae060d04", Over::Content), // as 002e93a6cc2aa355
    ("0ea6fac38d096770", Over::Content), // DenoiseShadowMaskLDSPacked: by content
    ("0f303afc7d91c03a", Over::Content), // TrailMapBlitBlurCombineFade_indirect: 65,536 at any size
    ("0fa0a1fcb90a8d21", Over::Gather),  // RaytraceVBuffer_ShaderBinning: 115,200 at 1440p
    ("1a90e86251be0059", Over::Wide),    // IndirectApplyDiffusionInScattering: 130,680 at 2160p
    ("1f1fbd86759b3da2", Over::Tiles),   // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    ("2dc364df5d3278b8", Over::Gather),  // FinalGather_0_1_1_0: 115,200 at 1440p
    ("306e8053bb5c7b83", Over::Content), // ScreenProbes_TraceRays_RayBinning, as 08e50a381bf0a55d
    ("34992f2b65a789a5", Over::Tiles),   // TemporalResolve1_Alpha: 129,600 at 2160p
    ("3592426e3e9142d8", Over::Gather),  // Primary_GatherVBuffer_WithFar, a group for 32 rays: 115,200 at 1440p where a ray leaves every pixel
    ("36f04a4ed0ad1d9b", Over::Gather),  // GatherAlphaVBuffer_WithFar, as 3592426e3e9142d8
    ("381ef16494cc782d", Over::Gather),  // RaytraceVBuffer_ShaderBinning_WithFar, as 0fa0a1fcb90a8d21
    ("3adb6fc86da11a5b", Over::Content), // ScreenProbes_TraceRays_RayBinning, as 08e50a381bf0a55d
    ("3b91b8b7fbd36f87", Over::Gather),  // ResolveGBuffer_Water at full resolution: 115,200 at 1440p
    ("3d121c93c7f9a057", Over::Gather),  // GatherAlphaVBuffer, as 3592426e3e9142d8
    ("41d9434155880e8a", Over::Content), // RaytraceVBuffer_RayBinning, as 08e50a381bf0a55d
    ("4be59685cba35bdf", Over::Gather),  // ResolveScreenSpace_GBufferSSR, as 06bb6e728c7c99bf
    ("526c84818961beb6", Over::Gather),  // RaytraceVBuffer_Voxels, as 0fa0a1fcb90a8d21
    ("559d9f0184e15fe3", Over::Content), // TraceShadowRays_Checkerboard: by content
    ("697f2629f7dc5be0", Over::Content), // RaytraceVBuffer_Voxels_RayBinning, as 08e50a381bf0a55d
    ("6d7fe7745ab9c6d8", Over::Content), // RaytraceVBuffer_RayBinning, as 08e50a381bf0a55d
    ("71883e40620a567a", Over::Tiles),   // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    ("731a39171b568298", Over::Wide),    // IndirectApplyDiffusionInScattering_HeatHaze: 130,680 at 2160p
    ("8e5d070d8d4793ea", Over::Content), // RaytraceVBuffer_RayBinning, as 08e50a381bf0a55d
    ("940c2635dc1312f4", Over::Gather),  // FinalGather_1_1_1_0: 115,200 at 1440p
    ("96ccb14ef981fd85", Over::Content), // as 002e93a6cc2aa355
    ("9ac4b1d124bf5473", Over::Content), // ScreenProbes_TraceRays_RayBinning, as 08e50a381bf0a55d
    ("a6478bc7f3711c07", Over::Gather),  // ResolveGBuffer_Opaque, as 3b91b8b7fbd36f87
    ("aeb93e0888250bd3", Over::Gather),  // Primary_GatherVBuffer, as 3592426e3e9142d8
    ("b1eb5db361c10621", Over::Content), // lamp shadow filter (Ultra), a group a record: 130,859 seen (Nerr)
    ("b96880482a17f632", Over::Tiles),   // ProjDecalReduceClassification_Vectorized: a group a listed tile
    ("bb85ae39b74872a7", Over::Gather),  // ResolveGBuffer_Alpha, as 3b91b8b7fbd36f87
    ("c07823591d4c66c0", Over::Content), // lamp shadow filter, a group for two records
    ("c4183d3cbee28e8e", Over::Tiles),   // ProjDecalResolve_Vectorized: a group a listed tile
    ("cad2edef5ecea3ba", Over::Tiles),   // Transmission: 129,600 at 2160p
    ("dbdbf36298727135", Over::Content), // as 002e93a6cc2aa355
    ("e4a9f58e3acfcf7b", Over::Tiles),   // ProjDecalResolve_Scalarized: a group a listed tile
    ("e6ac855a4cddb16d", Over::Content), // lamp shadows by tile records
    ("eb9a057a81d18c42", Over::Content), // TraceShadowRays_ScreenSpaceOnlyFullRes: by content
    ("f22a76fcb967ee59", Over::Content), // ScreenProbes_TraceRays_RayBinning, as 08e50a381bf0a55d
    ("f41afb810c1e29c6", Over::Gather),  // GenerateShaderBins_Tiled, 8x4 rays a group: 115,200 at 1440p
];

/// What the record of one of [`OVER`] counts, which says how far it can go
/// at an output size.
#[derive(Clone, Copy)]
enum Over {
    /// At most one group for each 8x8 tile of the screen (the decal
    /// programs take theirs from a list with a word a tile).
    Tiles,
    /// One group for each 8x8 tile of a target 32 pixels wider than the
    /// screen: 58,320 at 2560x1440.
    Wide,
    /// Eight groups for each 16x16 tile of the screen (the final gathers, the
    /// reflections' G-buffer resolves).
    Gather,
    /// What the scene holds, or a map of a size of its own: no bound from
    /// the screen.
    Content,
}

impl Over {
    /// The most groups the record asks at an output of `width` x `height`
    /// (the render size is at most the output's), if the screen bounds it.
    fn most(self, width: u32, height: u32) -> Option<u64> {
        let tiles = |side: u32| u64::from(width.div_ceil(side)) * u64::from(height.div_ceil(side));
        match self {
            Over::Tiles => Some(tiles(8)),
            Over::Wide => Some(u64::from((width + 32).div_ceil(8)) * u64::from(height.div_ceil(8))),
            Over::Gather => Some(tiles(16) * 8),
            Over::Content => None,
        }
    }
}

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`] that this run's
/// output size does not bound. Asked where a pipeline is made; the size is
/// set before the title runs. A final gather the output size does not bound
/// is [`Bound::Render`]: decided at each dispatch.
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    if let Ok(i) = OVER.binary_search_by(|(h, _)| (*h).cmp(hash)) {
        let over = OVER[i].1;
        let by_output = crate::output_mode::selected()
            .and_then(|(width, height)| over.most(width, height))
            .is_some_and(|most| most <= u64::from(PART));
        return match over {
            _ if by_output => Some(Bound::Output),
            Over::Gather => Some(Bound::Render),
            _ => None,
        };
    }
    Some(BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).map_or(Bound::Unread, |i| BOUNDED[i].1))
}

