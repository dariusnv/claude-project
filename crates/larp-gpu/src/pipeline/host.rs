//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use larp_shader::emit::{
    Direct, FLAT_TABLE_SPACE, PROMO_CBV_SPACE, PromoCbv, ROOT_CBV_SPACE, SAMPLER_SPACE, STATIC_VIEW_SPACE, StaticView,
    USER_DATA_SPACE,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    /// The title's depth format is one of the console's 16-bit ones
    /// (118-120), which the host holds in 24 bits ([`Self::host_rasterizer`]).
    depth_d16: bool,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            depth_d16: false,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The slots of `targets` whose format stores floats, a bit each: of 16 bits or fewer (the
/// packed 11/10-bit and shared-exponent ones too) in the low byte, of 32 in the high byte. A
/// second export beside one float target may be the other source of its blending: slot 1 counts
/// as 32-bit then.
fn float_targets(targets: &D3D12_RT_FORMAT_ARRAY) -> u16 {
    let half = |format| {
        matches!(
            format,
            DXGI_FORMAT_R16G16B16A16_FLOAT
                | DXGI_FORMAT_R16G16_FLOAT
                | DXGI_FORMAT_R16_FLOAT
                | DXGI_FORMAT_R11G11B10_FLOAT
                | DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        )
    };
    let full = |format| {
        matches!(
            format,
            DXGI_FORMAT_R32G32B32A32_FLOAT
                | DXGI_FORMAT_R32G32B32_FLOAT
                | DXGI_FORMAT_R32G32_FLOAT
                | DXGI_FORMAT_R32_FLOAT
        )
    };
    let count = (targets.NumRenderTargets as usize).min(8);
    let mask = (0..count).fold(0u16, |mask, n| {
        let format = targets.RTFormats[n];
        mask | u16::from(half(format)) << n | u16::from(full(format)) << (n + 8)
    });
    if count == 1 && mask != 0 { mask | 1 << 9 } else { mask }
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets, and off on unused targets 1-7 when single-target
/// independent blending uses dual-source (`SRC1`) factors on RT0. The
/// console ignores blending on integer targets and unused slots, but D3D12
/// refuses the pipeline otherwise, losing its draws. With one description
/// for every target, each target gets its own copy so the others keep
/// theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    let mut host = *blend;
    if (0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        if !per_target {
            host.IndependentBlendEnable = true.into();
            host.RenderTarget = [blend.RenderTarget[0]; 8];
        }
        for i in 0..count {
            if integer_format(targets.RTFormats[i]) {
                host.RenderTarget[i].BlendEnable = false.into();
            }
        }
    } else if count == 1 && per_target && dual_source(&host.RenderTarget[0]) {
        // Both pixel outputs feed RT0. With independent blending on, D3D12
        // rejects the PSO if even an unused target still enables blending.
        for target in &mut host.RenderTarget[1..] {
            target.BlendEnable = false.into();
        }
    }
    host
}

fn dual_source(t: &D3D12_RENDER_TARGET_BLEND_DESC) -> bool {
    t.BlendEnable.as_bool()
        && [t.SrcBlend, t.DestBlend, t.SrcBlendAlpha, t.DestBlendAlpha]
            .into_iter()
            .any(|factor| {
                matches!(
                    factor,
                    D3D12_BLEND_SRC1_COLOR
                        | D3D12_BLEND_INV_SRC1_COLOR
                        | D3D12_BLEND_SRC1_ALPHA
                        | D3D12_BLEND_INV_SRC1_ALPHA
                )
            })
}

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_d16 = matches!(f, 118..=120);
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// The title's rasterizer state as the host takes it. D3D12 adds
    /// `DepthBias * 2^-N` on an N-bit unsigned normalized depth buffer: the
    /// console's 16-bit depth is held in 24 bits on the host, where the
    /// title's constant bias would be 256 times too small, so it is scaled by
    /// 256. The slope-scaled bias and the clamp are in depth units and stay.
    fn host_rasterizer(&self) -> D3D12_RASTERIZER_DESC {
        let mut r = self.rasterizer;
        if self.depth_d16 {
            r.DepthBias = r.DepthBias.saturating_mul(256);
        }
        r
    }

    /// What the host changes in the state ([`Self::host_rasterizer`]), as
    /// text added to a blob's name on disk, so a blob made before the change
    /// is not taken for one made with it. Not part of [`Self::describe`]:
    /// the key a title pipeline has across runs stays.
    fn host_changes(&self) -> &'static str {
        if self.depth_d16 && self.rasterizer.DepthBias != 0 { " d16 bias x256" } else { "" }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// The joined pixel shader's root CBV at b13, space50.
    pub(crate) layer_constants: Option<u32>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The root constant buffer views of its tables' lists (`HostShader::flat_tables`): the
    /// table's root parameter in the title's, ours.
    pub(crate) flat_tables: Vec<(u8, u32)>,
    /// Those of the constants it reads by address (`HostShader::promo_cbvs`), and ours.
    pub(crate) promo_cbvs: Vec<(PromoCbv, u32)>,
    /// The root parameter of its own table of views (`HostShader::static_views`).
    pub(crate) static_views: Option<u32>,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// What its translation binds without the view heap (`Shader::bound_as`).
    pub(crate) direct: Direct,
    /// What a bind reads of the stage's program ([`Plan`]), shared across all
    /// pipelines using the same translated shader.
    pub(crate) plan: Arc<Plan>,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`), or what a bind finds in them
    /// (`static_views`, `view_shifts`, the stage's constant buffers).
    pub(crate) lists: bool,
    /// The views of its own descriptor table, the read-only ones first, each at its register.
    pub(crate) static_views: Box<[StaticView]>,
    /// The raw views whose shifts it takes from the user data (`HostShader::view_shifts`).
    pub(crate) view_shifts: Box<[(u8, u32)]>,
    /// It reads title memory by address (`t<SLOT_MEMORY>`).
    pub(crate) memory: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// Its user data, where each dword goes and what fills it (the
    /// translation's `host.user_data`): a bind reads it here, beside the
    /// rest, instead of in the translation at every stage of every draw.
    pub(crate) user_data: Box<[larp_shader::emit::UserData]>,
    /// It stores (`Translated::stores`), and through title addresses
    /// (`Translated::stores_by_address`).
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`) or whose reads need the view's end
    /// ([`ended_entries`]), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// Whether it takes any entry as a slot (`every_slot`, or a bit of
    /// `slot_bits`).
    pub(crate) takes_slots: bool,
    /// The constants the shader reads others of than the title's here
    /// (`crate::darkedges`).
    pub(crate) edges: Option<&'static crate::darkedges::Edges>,
    /// Whether the shader can read the table's list as it is built: no
    /// halves, no `edges`.
    pub(crate) as_built: bool,
    /// The entries, from the first on, that the shader reads in the list bound as a constant
    /// buffer or that a bind looks up for it: the list has them whatever the table's size, null
    /// where the title has no table there.
    pub(crate) direct: u32,
}

/// The entries of table `slot` whose reads run past the view's end and count
/// on the zeros the console gives there, for a program that uses `used`
/// through its tables: bytes named by their place have no end
/// (`larp_shader::emit::BYTES_IN_HEAP`).
///
/// They are the paint records of batched props, trunks and trees (64 bytes
/// each) in the programs that look up what a ray hit
/// (`<material>:CS_RaytracingResolve_*`). An instance reads
/// `records[list[n]]`, n being its number in the batch. For a batch without
/// records of its own the title binds a single one and a list that counts
/// 0, 1, 2, ...: every instance but the first reads past its end, and zero is
/// the palette's first row.
///
/// The records' register differs from material to material, so the programs
/// are told by two lists of the scene's records that all of them read (68
/// and 116 bytes a record), and every list of 64-byte records of theirs
/// counts: the paint's and the top levels' instances. The programs that trace
/// the rays or make a G-buffer of the hits read the two lists as well: those
/// with a 64-byte list (the instances again) get its end too, as on the
/// console, and the shadow tracers have none.
fn ended_entries(used: &[larp_shader::UsedResource], slot: u8) -> impl Iterator<Item = u32> + '_ {
    let list = |u: &larp_shader::UsedResource, stride: u32| u.kind == larp_shader::ResourceType::Srv && u.stride == stride;
    let looks_up_hits = [68, 116].iter().all(|&stride| used.iter().any(|u| list(u, stride)));
    used.iter().filter(move |u| looks_up_hits && u.slot == slot && list(u, 64)).map(|u| u.table_offset_dwords / 8)
}

impl Plan {
    pub(super) fn of(t: &Translated, hash: &str) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        // The entries looked up in the lists beside those read through `t<SLOT_TABLES>`.
        let direct: Vec<(u8, u32)> = host
            .flat_tables
            .iter()
            .copied()
            .chain(host.promo_cbvs.iter().filter(|c| c.entry_idx != larp_shader::emit::ROOT_ENTRY).map(|c| (c.table_slot, u32::from(c.entry_idx) + 1)))
            .chain(host.static_views.iter().map(|v| (v.table_slot, u32::from(v.entry_idx) + 1)))
            .chain(host.view_shifts.iter().map(|&(slot, entry)| (slot, entry + 1)))
            .collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .chain(direct.iter().map(|d| d.0))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                // (An entry inside a range the used-resource list names by its first.)
                for v in host.static_views.iter().filter(|v| v.table_slot == slot) {
                    let k = usize::from(v.entry_idx);
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    let kind = if v.uav { larp_shader::ResourceType::Uav } else { larp_shader::ResourceType::Srv };
                    named[k].get_or_insert(kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                let mut slot_bits = Vec::new();
                let slots = host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY);
                for k in slots.map(|v| v.1).chain(ended_entries(&table_used, slot)) {
                    let at = k as usize / 64;
                    if slot_bits.len() <= at {
                        slot_bits.resize(at + 1, 0u64);
                    }
                    slot_bits[at] |= 1 << (k % 64);
                }
                let every_slot = host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY));
                let takes_slots = every_slot || slot_bits.iter().any(|&w| w != 0);
                let edges = if slot == crate::darkedges::SLOT { crate::darkedges::of(hash) } else { None };
                let as_built = half_dwords.is_empty() && edges.is_none();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    halves,
                    half_dwords,
                    slot_bits,
                    every_slot,
                    takes_slots,
                    edges,
                    as_built,
                    direct: direct.iter().filter(|d| d.0 == slot).map(|d| d.1).max().unwrap_or(0),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES) || !direct.is_empty(),
            static_views: host.static_views.clone().into_boxed_slice(),
            view_shifts: host.view_shifts.clone().into_boxed_slice(),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            biased,
            structure_user,
            table_used,
            tables,
            user_data: host.user_data.clone().into_boxed_slice(),
            stores: t.stores,
            stores_by_address: t.stores_by_address,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader.bound_as(self.quad, self.direct)
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    pub(crate) reflection: Option<crate::rr::raw::Program>,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`larp_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// Where a compute pipeline's program takes the number of its first
    /// thread group (`larp_shader::emit::USER_GROUP_BASE`): the root
    /// parameter of its user data and the dword in it; with whether an
    /// indirect dispatch of it is executed as the title made it, and why
    /// (`crate::indirect::bounded`).
    pub(crate) group: Option<((u32, u32), Option<crate::indirect::Bound>)>,
    /// The wait recorded after each dispatch of a compute pipeline, if its
    /// program has one (`crate::barriers::Wait::after_compute`).
    pub(crate) wait_after: Option<crate::barriers::Wait>,
    /// It is the hair resolve (`crate::hairtables`).
    pub(crate) hair: bool,
    /// A first `SetPipelineState` of it has returned ([`HostPipeline::first_bind`]).
    pub(crate) first_bind: AtomicBool,
    /// Its pass, for the pass profiler (`crate::gpuprof::pass_of`).
    pub(crate) pass: u32,
}

/// The pass of a pipeline of `shaders`.
fn pass(shaders: &[Arc<Shader>]) -> u32 {
    crate::gpuprof::pass_of(shaders.iter().map(|s| (s.stage, s.program(), s.hash.as_str())))
}

/// Locks for [`HostPipeline::first_bind`], by the pipeline's address.
static FIRST_BIND_LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

/// How [`with_rect_fallback`] ended.
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it if the host refused that. A creation
/// `passed_over` says was passed over, the first or the one without the
/// geometry stage, is neither tried again nor refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(_) if gs => (make(false), false),
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// The most dwords a root signature holds.
const ROOT_DWORDS: u32 = 64;

/// Whether pixel program `s` takes the layer's constants (`Stage::layer_constants`).
fn joined(s: &Shader) -> bool {
    s.stage == "pixel" && u64::from_str_radix(&s.hash, 16).is_ok_and(larp_shader::emit::hdr_join::joined)
}

/// Whether root view `slot` is a one-view table in our root signature: the title's root UAVs,
/// a view of the buffer's host copy whose size bounds the shader's writes, and our table lists
/// (`SLOT_TABLES`), which the view of the scratch chunk bounds. Everything else is a root
/// descriptor: the title's root SRVs and constant views, at their bytes in the host copy
/// (`crate::draw`), and ours (the tables of strides and of raw view shifts, the directory of
/// title memory by address and its fault notes, ray tracing's).
fn tabled(kind: D3D12_ROOT_PARAMETER_TYPE, slot: u8) -> bool {
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_UAV => {
            !(slot == larp_shader::emit::SLOT_FAULTS || crate::rt::is_positions_slot(slot))
        }
        D3D12_ROOT_PARAMETER_TYPE_SRV => slot == larp_shader::emit::SLOT_TABLES,
        _ => false,
    }
}

/// The dwords a stage translated as `t` takes of a root signature: its user data, two for a
/// root descriptor and one for a table.
fn root_dwords(t: &larp_shader::emit::HostShader) -> u32 {
    let views = |kind, slots: &[u8]| slots.iter().map(|&s| if tabled(kind, s) { 1 } else { 2 }).sum::<u32>();
    t.user_data_dwords()
        + views(D3D12_ROOT_PARAMETER_TYPE_CBV, &t.root_cbvs)
        + views(D3D12_ROOT_PARAMETER_TYPE_SRV, &t.root_srvs)
        + views(D3D12_ROOT_PARAMETER_TYPE_UAV, &t.root_uavs)
        + 2 * (t.flat_tables.len() + t.promo_cbvs.len()) as u32
        + u32::from(!t.static_views.is_empty())
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// Runs `bind` (a `SetPipelineState` of this pipeline): until a first
    /// one has returned, one thread at a time per lock. Two recording
    /// threads making the first bind of one pipeline at once have faulted
    /// in NVIDIA's driver (`nvwgf2umx`, 621.24 and 621.47). Graphics
    /// pipelines a worker makes are bound first there (`super::firstbind`);
    /// compute pipelines and those made on a title thread are not.
    /// Whether a first bind has returned: any thread may bind it now.
    pub(crate) fn first_bound(&self) -> bool {
        self.first_bind.load(Ordering::Acquire)
    }

    pub(crate) fn first_bind<R>(&self, bind: impl FnOnce() -> R) -> R {
        if self.first_bind.load(Ordering::Acquire) {
            return bind();
        }
        self.first_bind_locked(bind)
    }

    #[cold]
    #[inline(never)]
    fn first_bind_locked<R>(&self, bind: impl FnOnce() -> R) -> R {
        // (The low bits of an address are its alignment: mixed first.)
        let key = (std::ptr::from_ref(self) as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let _held = FIRST_BIND_LOCKS[(key >> 58) as usize].lock().unwrap_or_else(|e| e.into_inner());
        let bound = bind();
        self.first_bind.store(true, Ordering::Release);
        bound
    }

    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // Render targets of floats: the pixel program's variant that keeps its exports to them
        // finite, and stores 16-bit ones as the console does (`super::float_variant`), where it
        // translates.
        if let (Some(g), Some(ps)) = (g, find("pixel"))
            && ps.floats == 0
        {
            let mask = float_targets(&g.targets);
            if mask != 0 {
                let variant = super::float_variant(ps, mask);
                let made = if quad { variant.quad_translated() } else { variant.translated() };
                if made.is_some() {
                    let with: Vec<Arc<Shader>> =
                        shaders.iter().map(|s| if Arc::ptr_eq(s, ps) { variant.clone() } else { s.clone() }).collect();
                    return Self::new(&with, Some(g), quad);
                }
            }
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        // Bound without the view heap: all the stages can, the constants bound by address left
        // out where a root signature has no room for them, then everything.
        let mut direct = Direct::All;
        loop {
            let mut dwords = 0;
            for &(s, _, quad) in &stages {
                dwords += root_dwords(&s.bound_as(quad, direct)?.host) + 2 * u32::from(joined(s));
            }
            direct = match direct {
                Direct::All if dwords > ROOT_DWORDS => Direct::NoConstants,
                Direct::NoConstants if dwords > ROOT_DWORDS => Direct::None,
                _ => break,
            };
        }
        let host = host()?;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<[D3D12_DESCRIPTOR_RANGE1]>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        for &(shader, visibility, quad) in &stages {
            let translated = shader.bound_as(quad, direct)?;
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                layer_constants: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                flat_tables: Vec::new(),
                promo_cbvs: Vec::new(),
                static_views: None,
                heap_structures: crate::shader_replace::heap_structures(&shader.hash),
                quad,
                direct,
                plan: translated.plan(&shader.hash),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            if joined(shader) {
                stage.layer_constants = Some(params.len() as u32);
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: larp_shader::emit::LAYER_CONSTANTS_REGISTER,
                            RegisterSpace: larp_shader::emit::LAYER_CONSTANTS_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    if tabled(kind, slot) {
                        ranges.push(Box::new([D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }]));
                        let range = ranges.last()?.as_ptr();
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: root_descriptor_flags(kind, slot),
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            // The lists are written before they are bound and never after; the constants bound by
            // address may be where shaders and copies write.
            let lists = t.flat_tables.iter().map(|f| {
                (u32::from(f.0), FLAT_TABLE_SPACE, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE)
            });
            let constants = t
                .promo_cbvs
                .iter()
                .map(|c| (u32::from(c.reg), PROMO_CBV_SPACE, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE));
            let first = params.len() as u32;
            params.extend(lists.chain(constants).map(|(register, space, flags)| D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: register, RegisterSpace: space, Flags: flags },
                },
                ShaderVisibility: visibility,
            }));
            stage.flat_tables = t.flat_tables.iter().map(|f| f.0).zip(first..).collect();
            stage.promo_cbvs = t.promo_cbvs.iter().copied().zip(first + t.flat_tables.len() as u32..).collect();
            if !t.static_views.is_empty() {
                let uavs = t.static_views.iter().filter(|v| v.uav).count() as u32;
                let srvs = t.static_views.len() as u32 - uavs;
                let range = |kind, count, from| D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: kind,
                    NumDescriptors: count,
                    BaseShaderRegister: 0,
                    RegisterSpace: STATIC_VIEW_SPACE,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                    OffsetInDescriptorsFromTableStart: from,
                };
                let both = [
                    range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, srvs, 0),
                    range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, uavs, srvs),
                ];
                ranges.push(both.into_iter().filter(|r| r.NumDescriptors != 0).collect());
                let ranges = ranges.last()?;
                stage.static_views = Some(params.len() as u32);
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: ranges.len() as u32,
                            pDescriptorRanges: ranges.as_ptr(),
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: crate::sampler::max_anisotropy(s.filter, s.max_anisotropy),
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let mut root_blob = match serialize_root_signature(&params, &samplers, compute.is_some()) {
            Ok(blob) => blob,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        let root_len = root_blob.len();
        // Appended static-sampler places only name the cached blobs; D3D12 root
        // signature creation reads only `&root_blob[..root_len]`.
        root_blob.extend(places);
        let make_root = || match cached_root(&host.device, &root_blob[..root_len]) {
            Ok(root) => Some(root),
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                None
            }
        };
        let code = |i: usize| {
            stages.get(i).and_then(|&(s, _, quad)| s.bound_as(quad, direct)).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        // The same code by its BLAKE3, made once per translation, for the
        // pipeline's name on disk (a stage's DXIL runs to hundreds of
        // kilobytes); no stage is no code.
        let dxil = |i: usize| {
            stages
                .get(i)
                .and_then(|&(s, _, quad)| s.bound_as(quad, direct))
                .map_or_else(|| *blake3::hash(&[]).as_bytes(), Translated::dxil_digest)
        };
        if compute.is_some() {
            let root = make_root()?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &[dxil(0)], "");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    return None;
                }
            };
            let group = bound.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let base = larp_shader::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                Some(((param, word.index), crate::indirect::bounded(stage.shader.hash.as_str())))
            });
            let wait_after =
                bound.first().and_then(|stage| crate::barriers::Wait::after_compute(stage.shader.hash.as_str()));
            let hair = bound.first().is_some_and(|stage| crate::hairtables::resolves(stage.shader.hash.as_str()));
            return Some(HostPipeline {
                compute: true,
                reflection: bound.first().and_then(|stage| crate::rr::raw::Program::of(&stage.shader.hash, &stage.plan.user_data))
                    .inspect(|program| program.prepare()),
                mesh: false,
                pso,
                root,
                stages: bound,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                samples: 1,
                sample_mask: u32::MAX,

                group,
                wait_after,
                hair,
                first_bind: AtomicBool::new(false),
                pass: pass(shaders),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = g.depth_bounds;
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() } + g.host_changes();
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name("mesh triangles", &root_blob, &[dxil(0), dxil(1)], &state);
            // Its blob is on disk: skip before looking up or creating a D3D12
            // root signature (`super::blobs::unless_on_disk`).
            if super::blobs::skip_if_on_disk(&name) {
                return None;
            }
            let root = make_root()?;
            let pso = match mesh_pipeline(&root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    return None;
                }
            };
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                group: None,
                reflection: None,
                wait_after: None,
                hair: false,
                first_bind: AtomicBool::new(false),
                pass: pass(shaders),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|&(s, _, quad)| s.bound_as(quad, direct));
            let vs = &stages[0].0.bound_as(stages[0].2, direct)?.host.dxil;
            rect_gs = larp_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])).ok();
        }
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => {
                let gs = *blake3::hash(gs).as_bytes();
                super::blobs::name("graphics rectangles", &root_blob, &[dxil(0), dxil(1), gs], &state)
            }
            None => super::blobs::name("graphics", &root_blob, &[dxil(0), dxil(1)], &state),
        };
        let primary_name = name(rect_gs.as_ref());
        let fallback_name = rect_gs.as_ref().map(|_| name(None));
        // Skip before looking up or creating a D3D12 root signature and
        // graphics PSO description only when every variant this pipeline can
        // need is on disk (for rectangle pipelines, both the GS variant and
        // its non-GS fallback; mixed states fall through to
        // `with_rect_fallback` and per-variant checks in `blobs::pipeline`).
        let early_skip = match fallback_name.as_deref() {
            Some(fallback) => super::blobs::skip_if_all_on_disk(&[&primary_name, fallback]),
            None => super::blobs::skip_if_on_disk(&primary_name),
        };
        if early_skip {
            return None;
        }
        let root = make_root()?;
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.host_rasterizer(),
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                if with_gs == rect_gs.is_some() {
                    make(&desc, &primary_name)
                } else {
                    make(&desc, fallback_name.as_deref().unwrap_or(&primary_name))
                }
            },
            super::blobs::passed_over,
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return None,
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                return None;
            }
        };
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            group: None,
            reflection: None,
            wait_after: None,
            hair: false,
            first_bind: AtomicBool::new(false),
                pass: pass(shaders),
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = &host().ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_NOINTERFACE))?.device10;
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(&mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(&mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.host_rasterizer()),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(&mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.host_rasterizer()),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(&mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// Root-descriptor flags for a non-tabled root parameter (upstream
/// larpcity/larp `6ba21c8a`, #5497, by hand):
/// - Provably read-only layer metadata root SRVs (`SLOT_STRIDES`, `SLOT_SHIFTS`)
///   use `DATA_STATIC_WHILE_SET_AT_EXECUTE` (their entries cannot mutate while an
///   executing command list reads them without racing the descriptor heap
///   itself), letting drivers (notably AMD `amdxc64`) cache metadata loads in
///   scalar cache without volatile coherence overhead.
/// - Title root CBVs (`D3D12_ROOT_PARAMETER_TYPE_CBV`) stay `DATA_VOLATILE`
///   because 256B-aligned title CBVs can bind GPU-owned `shadow.buffer` memory
///   written by compute or copies while graphics root CBVs stay bound across
///   `Sent` deduplication.
/// - `SLOT_MEMORY` stays `DATA_VOLATILE` because `memory.rs` mutates the shared
///   CPU-mapped directory buffer concurrently while earlier lists run.
/// - Title root SRVs, ray-tracing TLAS SRVs (`SLOT_RTAS + k`), and all UAVs stay
///   `DATA_VOLATILE`.
fn root_descriptor_flags(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    slot: u8,
) -> D3D12_ROOT_DESCRIPTOR_FLAGS {
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_SRV
            if matches!(
                slot,
                larp_shader::emit::SLOT_STRIDES | larp_shader::emit::SLOT_SHIFTS
            ) =>
        {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
        _ => D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    }
}

/// The serialized root signature of `params`, `samplers` and the flags of a
/// compute or graphics root, serialized once per layout: the title's
/// pipelines have far fewer layouts than pipelines. Keyed by every field
/// the serialization reads; a failure is not kept.
fn serialize_root_signature(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<Vec<u8>> {
    static SERIALIZED: LazyLock<RwLock<HashMap<Vec<u32>, Vec<u8>>>> = LazyLock::new(Default::default);
    let mut key = vec![u32::from(compute), params.len() as u32];
    for p in params {
        key.extend([p.ParameterType.0 as u32, p.ShaderVisibility.0 as u32]);
        // SAFETY: the union member the parameter's type names; a table's
        // ranges are live until the root signature is made.
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let c = p.Anonymous.Constants;
                    key.extend([c.ShaderRegister, c.RegisterSpace, c.Num32BitValues]);
                }
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    key.push(t.NumDescriptorRanges);
                    for r in std::slice::from_raw_parts(t.pDescriptorRanges, t.NumDescriptorRanges as usize) {
                        key.extend([
                            r.RangeType.0 as u32,
                            r.NumDescriptors,
                            r.BaseShaderRegister,
                            r.RegisterSpace,
                            r.Flags.0 as u32,
                            r.OffsetInDescriptorsFromTableStart,
                        ]);
                    }
                }
                // A root constant, shader resource or unordered access view.
                _ => {
                    let d = p.Anonymous.Descriptor;
                    key.extend([d.ShaderRegister, d.RegisterSpace, d.Flags.0 as u32]);
                }
            }
        }
    }
    for s in samplers {
        key.extend([
            s.Filter.0 as u32,
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
            s.MipLODBias.to_bits(),
            s.MaxAnisotropy,
            s.ComparisonFunc.0 as u32,
            s.BorderColor.0 as u32,
            s.MinLOD.to_bits(),
            s.MaxLOD.to_bits(),
            s.ShaderRegister,
            s.RegisterSpace,
            s.ShaderVisibility.0 as u32,
        ]);
    }
    if let Some(bytes) = SERIALIZED.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(bytes.clone());
    }
    let bytes = serialized(params, samplers, compute)?;
    SERIALIZED.write().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert_with(|| bytes.clone());
    Ok(bytes)
}

/// [`serialize_root_signature`], serialized now.
fn serialized(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<Vec<u8>> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok(bytes.to_vec())
    }
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per bytes: many title pipelines translate to the same few root
/// signatures, and the host makes each anew otherwise. A failure is not
/// kept. The host makes one device for the run (`crate::host::host`).
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    static ROOTS: OnceLock<RwLock<HashMap<Vec<u8>, SharedRoot>>> = OnceLock::new();
    // The first: those earlier runs made, in the order they made them
    // (`super::roots`), before any other, so that no other is made meanwhile.
    let roots = ROOTS.get_or_init(|| {
        RwLock::new(super::roots::listed(device).into_iter().map(|(k, v)| (k, SharedRoot(v))).collect())
    });
    if let Some(root) = roots.read().unwrap_or_else(|e| e.into_inner()).get(bytes) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = roots.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first, and the first lists it.
    match roots.entry(bytes.to_vec()) {
        std::collections::hash_map::Entry::Occupied(kept) => Ok(kept.get().0.clone()),
        std::collections::hash_map::Entry::Vacant(new) => {
            new.insert(SharedRoot(made.clone()));
            drop(roots);
            super::roots::append(bytes);
            Ok(made)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader::emit::{HostShader, UserData};

    #[test]
    fn a_stage_counts_all_it_takes_of_the_root_signature() {
        let user = |index| UserData { index, slot: 0, root: larp_shader::RootType::Constants, dword: index };
        let mut t = HostShader {
            stage: larp_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: (0..8).map(user).collect(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: vec![1],
            root_srvs: vec![2, larp_shader::emit::SLOT_TABLES],
            root_uavs: vec![3, larp_shader::emit::SLOT_FAULTS],
            half_views: Vec::new(),
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            flat_tables: Vec::new(),
            promo_cbvs: Vec::new(),
            static_views: Vec::new(),
            view_shifts: Vec::new(),
        };
        // Two for a root descriptor, one for a table.
        let heap = t.user_data_dwords() + 2 + (2 + 1) + (1 + 2);
        assert_eq!(root_dwords(&t), heap);
        t.flat_tables = vec![(4, 9)];
        t.promo_cbvs = vec![PromoCbv { table_slot: 4, entry_idx: 8, reg: 0, max_bytes: 64, raw: false }];
        let view = StaticView { reg: 0, table_slot: 4, entry_idx: 1, uav: false, shape: 2, comp_ty: 9, comp_count: 4 };
        t.static_views = vec![view, StaticView { uav: true, entry_idx: 2, ..view }];
        assert_eq!(root_dwords(&t), heap + 2 + 2 + 1);
    }
}
