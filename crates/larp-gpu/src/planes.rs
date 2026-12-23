//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! Here the window's back buffer is the screen: every plane is drawn over
//! all of it, stretched if it is of another size (a larger one area-filtered,
//! a smaller one sampled bilinearly), the base plane as it is
//! and each other one, in the order the title gives them, blended over what
//! is there by its alpha. The blend takes the plane's colours as already
//! weighted by its alpha (one, one minus alpha): that is what blending
//! interface elements into a cleared target leaves in it. A base plane with
//! one interface plane over it, on a back buffer of 8 or 10 bits a channel,
//! is drawn in one draw that does the blend's arithmetic itself
//! ([`record_composite`]).
//!
//! An HDR10 back buffer (`crate::hdr`) holds PQ in BT.2020, and the base
//! plane comes in that already. A blended plane holds display values: it is
//! encoded for that back buffer, its white at `crate::hdr::WHITE` nits, and
//! drawn on its own rather than in the one draw.
//!
//! Not read in the title: the blend its own one-plane path uses for the
//! same picture.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r#"
Texture2D<float4> plane : register(t0);
SamplerState stretch : register(s0);
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
// A plane larger than the window: each texel the window's pixel covers,
// weighted by the area it covers (at most 8 x 8), so that thin interface
// strokes are not lost between the bilinear samples. Of the window's size
// or smaller: the bilinear sample.
float4 fetch(Texture2D<float4> t, float2 uv) {
    uint w, h;
    t.GetDimensions(w, h);
    float2 size = float2(w, h);
    float2 step = float2(abs(ddx(uv.x)), abs(ddy(uv.y))) * size;
    float4 result = 0.0;
    [branch] if (step.x <= 1.01 && step.y <= 1.01) {
        result = t.SampleLevel(stretch, uv, 0.0);
    } else {
        float2 lo = uv * size - 0.5 * step;
        float2 hi = lo + step;
        int2 first = int2(floor(lo));
        int2 last = min(int2(ceil(hi)) - 1, first + 7);
        int2 most = int2(w, h) - 1;
        float4 sum = 0.0;
        float total = 0.0;
        [loop] for (int y = first.y; y <= last.y; ++y) {
            float wy = max(min(hi.y, y + 1.0) - max(lo.y, float(y)), 0.0);
            [loop] for (int x = first.x; x <= last.x; ++x) {
                float wx = max(min(hi.x, x + 1.0) - max(lo.x, float(x)), 0.0);
                float k = wx * wy;
                sum += k * t.Load(int3(clamp(int2(x, y), int2(0, 0), most), 0));
                total += k;
            }
        }
        result = sum / max(total, 1e-6);
    }
    return result;
}
float4 texel(Corner c) : SV_Target {
    return fetch(plane, c.uv);
}
// An interface plane over an HDR10 back buffer: its display values (gamma 2.2,
// BT.709) without the weight of their alpha, in BT.2020 and PQ with white at
// `crate::hdr::WHITE` nits, then weighted again for the blend.
float4 over_pq(Corner c) : SV_Target {
    float4 ui = fetch(plane, c.uv);
    float alpha = saturate(ui.a);
    float3 display = pow(saturate(ui.rgb / max(alpha, 1e-4)), 2.2);
    float3 wide = float3(
        dot(display, float3(0.6274039, 0.3292830, 0.0433131)),
        dot(display, float3(0.0690973, 0.9195404, 0.0113623)),
        dot(display, float3(0.0163914, 0.0880133, 0.8955953)));
    float3 p = pow(saturate(wide * 200.0 / 10000.0), 0.1593017578125);
    float3 pq = pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
    return float4(pq * alpha, alpha);
}
// The picture and one interface plane over it in one draw (`record_composite`),
// as the two would leave the target: the picture as it lands in it (each
// texel read as it is where the picture has the target's size, as a copy
// gives it; otherwise stretched and rounded to the target's levels, as the
// draw of it writes it), and the interface blended over it by the plain
// draw's blend (one, one minus alpha) after the clamp a blend makes of a
// colour for a target of these formats.
Texture2D<float4> interface_plane : register(t1);
float4 composite(Corner c, float4 levels) {
    uint w, h;
    plane.GetDimensions(w, h);
    uint2 target = uint2(round(1.0 / abs(float2(ddx(c.uv.x), ddy(c.uv.y)))));
    float4 picture = all(target == uint2(w, h)) ? plane.Load(int3(int2(c.at.xy), 0)) : fetch(plane, c.uv);
    picture = round(saturate(picture) * levels) / levels;
    float4 ui = saturate(fetch(interface_plane, c.uv));
    return ui + picture * (1.0 - ui.a);
}
float4 composite8(Corner c) : SV_Target {
    return composite(c, 255.0);
}
float4 composite10(Corner c) : SV_Target {
    return composite(c, float4(1023.0, 1023.0, 1023.0, 3.0));
}
"#;

/// Views of planes, in a heap of ours used as a ring: a view lasts until
/// its list has run, and a present records one for each plane it draws.
/// The heap has one more, so that the composite's second view after the
/// ring's last is in it (every table is two views; a draw of one plane
/// reads only the first).
const VIEWS: u32 = 64;

/// What a pipeline draws: one plane in place of the target, one blended
/// over it (also as PQ, for an HDR10 target), or the picture and an
/// interface plane over it in one draw.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plane,
    Over,
    OverPq,
    Composite,
}

/// What the planes are drawn with: the heap of their views, the root
/// signature, and a pipeline for each back buffer format and kind of draw
/// (`None`: the host refused), made from the vertex and pixel shader
/// compiled once for all of them (the composite's per format, the PQ one's
/// with its pipeline).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    made: Mutex<Vec<(i32, Kind, Option<ID3D12PipelineState>)>>,
    shaders: OnceLock<(Vec<u8>, Vec<u8>)>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "present planes: nothing to draw them with, only the first is shown, if it has the window's size");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 2,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        }];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameter, range and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS + 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                made: Mutex::default(),
                shaders: OnceLock::new(),
            })
        }
    }

    /// The pipeline that draws `kind` into a target of `format`.
    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT, kind: Kind) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (format.0, kind)) {
            return pipeline.clone();
        }
        let pipeline = match self.make(device, format, kind) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, "present planes: no pipeline to draw one, it is not shown");
                None
            }
        };
        made.push((format.0, kind, pipeline.clone()));
        pipeline
    }

    /// Called under `made`'s lock, so the shaders are compiled once (again
    /// at the next make if that failed).
    fn make(&self, device: &ID3D12Device, format: DXGI_FORMAT, kind: Kind) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let (vs, ps) = match self.shaders.get() {
            Some(shaders) => shaders,
            None => {
                let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
                let ps = crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1"))?;
                self.shaders.get_or_init(|| (vs, ps))
            }
        };
        let own;
        let ps = match kind {
            Kind::Composite => {
                let entry = if format == DXGI_FORMAT_R10G10B10A2_UNORM { s!("composite10") } else { s!("composite8") };
                own = crate::host::compile(SOURCE, entry, s!("ps_5_1"))?;
                &own
            }
            Kind::OverPq => {
                own = crate::host::compile(SOURCE, s!("over_pq"), s!("ps_5_1"))?;
                &own
            }
            _ => ps,
        };
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: matches!(kind, Kind::Over | Kind::OverPq).into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live data through the call.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let _creating = crate::bgidle::creating();
            device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// Records into `list`, a list of the layer's own, the draw of `plane`
/// over all of `back`: `back` a render target of `size` and `format`,
/// `plane` readable by pixel shaders and viewed as `viewed`; blended over
/// what `back` holds (`blend`) or in place of it. The draw sets the list's
/// descriptor heap, root signature, pipeline, target, viewport, scissor
/// and topology and puts none of them back. False if nothing was drawn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
) -> bool {
    record_at(host, list, back, [0, 0, size[0], size[1]], format, plane, viewed, blend)
}

/// [`record`] into the part `at` of `back` only (left, top, width, height,
/// inside it): the plane stretched over that part.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_at(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    at: [u32; 4],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
) -> bool {
    let kind = match blend {
        false => Kind::Plane,
        true if format == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::active() => Kind::OverPq,
        true => Kind::Over,
    };
    draw(host, list, back, at, format, &[(plane, viewed)], kind)
}

/// Whether [`record_composite`] draws into a back buffer of `format`: 8 or
/// 10 bits a channel, whose levels it rounds the picture to, and holding
/// display values as the interface does (HDR10 holds PQ).
pub(crate) fn composes(format: DXGI_FORMAT) -> bool {
    !crate::hdr::active()
        && matches!(format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM)
}

/// The picture `picture` (viewed as `format`) and the interface plane
/// `interface` over it in one draw over all of `back`, in place of the
/// picture's copy or draw and the interface's blended draw: the same
/// picture to within a level of rounding where the interface is partly
/// transparent (the blend's arithmetic done in the shader), and one
/// full-window pass less on the card. `format` is one that [`composes`];
/// the draw leaves the list as [`record`] does. False if nothing was drawn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_composite(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    picture: &ID3D12Resource,
    interface: &ID3D12Resource,
    viewed: DXGI_FORMAT,
) -> bool {
    draw(host, list, back, [0, 0, size[0], size[1]], format, &[(picture, format), (interface, viewed)], Kind::Composite)
}

/// The draw of `kind` from `planes` (one, or two for the composite, each
/// with the format it is read in) into the part `at` of `back`.
fn draw(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    at: [u32; 4],
    format: DXGI_FORMAT,
    planes: &[(&ID3D12Resource, DXGI_FORMAT)],
    kind: Kind,
) -> bool {
    let Some(pass) = pass(&host.device) else { return false };
    let Some(pipeline) = pass.pipeline(&host.device, format, kind) else { return false };
    let slot = pass.next.fetch_add(planes.len() as u32, Ordering::Relaxed) % VIEWS;
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
    let target = host.rtv(0, Some(back), None);
    // SAFETY: an open list; slots of our heap; live resources and objects
    // (the pass's own live as long as the process).
    unsafe {
        for (i, &(plane, viewed)) in planes.iter().enumerate() {
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: viewed,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + i as u32) * pass.step) as usize };
            host.device.CreateShaderResourceView(plane, Some(&view), cpu);
        }
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRootDescriptorTable(0, gpu);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: at[0] as f32,
            TopLeftY: at[1] as f32,
            Width: at[2] as f32,
            Height: at[3] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        let (right, bottom) = ((at[0] + at[2]) as i32, (at[1] + at[3]) as i32);
        list.RSSetScissorRects(&[RECT { left: at[0] as i32, top: at[1] as i32, right, bottom }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    true
}
