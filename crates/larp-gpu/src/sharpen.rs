// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Sharpening of DLSS's picture (the `dlss_sharpening` option): right after
//! an evaluation (`crate::dlss`), on the title's list, the output is copied
//! and written back through AMD's FidelityFX CAS (`cas/ffx_cas.h`, MIT:
//! `cas/LICENSE.txt`) at the output size. DLSS itself is given a sharpness
//! of 0 and has no sharpening of its own any more, and the title's own
//! sharpening belongs to its anti-aliasing, which does not run under DLSS.
//!
//! The title's picture there is linear and unbounded, which CAS is not made
//! for (its limiter takes colours in 0 to 1): a colour x is sharpened as
//! x / (1 + x) and taken back after.
//!
//! Off (the default) records nothing and holds nothing: the copy is made at
//! the first pass and let go when the option goes off.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;

const FFX_A: &str = include_str!("cas/ffx_a.h");
const FFX_CAS: &str = include_str!("cas/ffx_cas.h");

/// Pixels a side of what one group of the pass sharpens.
const TILE: u32 = 16;
/// The brightest colour kept apart from the ones above it.
const HDR_CEILING: f32 = 1023.0;
/// `cas0`, `cas1` and `last` of the pass's constants.
const WORDS: u32 = 10;
/// Views in the pass's heap, used as a ring: two a pass, and a pass a frame.
const VIEWS: u32 = 64;
const MIP0: [u32; 6] = [0; 6];

static STRENGTH: AtomicU32 = AtomicU32::new(0);

/// The strength of the sharpening from the next evaluation on, 0 (none) to
/// 1 (the layer's `dlss_sharpening` option).
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    STRENGTH.store(s.to_bits(), Relaxed);
    if s == 0.0
        && let Some(Some(pass)) = PASS.get()
        && let Some(copy) = pass.copy.lock().unwrap_or_else(|e| e.into_inner()).take()
    {
        crate::host::retire(copy);
    }
}

fn half(f: f32) -> u16 {
    let u = f.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let e = (u >> 23) & 0xff;
    let mantissa = u & 0x7f_ffff;
    let (base, shift) = match e {
        0..103 => (0, 24),
        103..113 => (0x400 >> (113 - e), 126 - e),
        113..143 => ((e - 112) << 10, 13),
        _ => (0x7bff, 24),
    };
    sign | (base + (mantissa >> shift)) as u16
}

/// The pass's constants for a picture of `width` x `height`: `CasSetup`'s
/// for no scaling, and the last pixel.
fn constants(sharpness: f32, width: u32, height: u32) -> [u32; WORDS as usize] {
    let s = sharpness.clamp(0.0, 1.0);
    let peak = -(1.0 / (5.0 * s + (-8.0 * s + 8.0)));
    [
        1f32.to_bits(),
        1f32.to_bits(),
        0f32.to_bits(),
        0f32.to_bits(),
        peak.to_bits(),
        u32::from(half(peak)),
        8f32.to_bits(),
        0,
        width.saturating_sub(1),
        height.saturating_sub(1),
    ]
}

fn source(hdr: bool) -> String {
    let top = HDR_CEILING / (HDR_CEILING + 1.0);
    let hooks = format!(
        r#"
cbuffer Constants : register(b0) {{ uint4 cas0; uint4 cas1; uint2 last; }};
Texture2D<float4> picture : register(t0);
RWTexture2D<float4> sharpened : register(u0);
float3 kv_read(int2 p) {{ return picture.Load(int3(clamp(p, int2(0, 0), int2(last)), 0)).rgb; }}
#if KV_CAS_HDR
AF3 CasLoad(ASU2 p) {{ AF3 c = max(kv_read(p), 0.0); return c / (1.0 + c); }}
AF3 kv_back(AF3 y) {{ y = clamp(y, 0.0, {top:?}); return y / (1.0 - y); }}
#else
AF3 CasLoad(ASU2 p) {{ return kv_read(p); }}
AF3 kv_back(AF3 y) {{ return y; }}
#endif
void CasInput(inout AF1 r, inout AF1 g, inout AF1 b) {{}}
"#
    );
    let entry = format!(
        r#"
void kv_filter(AU2 p) {{
    if (p.x > last.x || p.y > last.y) return;
    AF3 c;
    CasFilter(c.r, c.g, c.b, p, cas0, cas1, true);
    sharpened[p] = float4(kv_back(c), picture.Load(int3(p, 0)).a);
}}
[numthreads(64, 1, 1)]
void main(uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID) {{
    AU2 p = ARmp8x8(thread.x) + AU2(group.x * {TILE}u, group.y * {TILE}u);
    kv_filter(p);
    kv_filter(p + AU2(8u, 0u));
    kv_filter(p + AU2(8u, 8u));
    kv_filter(p + AU2(0u, 8u));
}}
"#
    );
    let exact = if hdr { "#define CAS_GO_SLOWER 1\n" } else { "" };
    format!("#define A_GPU 1\n#define A_HLSL 1\n#define KV_CAS_HDR {}\n{exact}{FFX_A}\n{hooks}\n{FFX_CAS}\n{entry}", u8::from(hdr))
}

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    /// For a bounded picture and for a linear one; `None`: the host refused.
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 2],
    /// The copy of the output the pass reads, of the output's size and
    /// format.
    copy: Mutex<Option<ID3D12Resource>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "sharpening: no heap or root signature for it; DLSS's picture is not sharpened");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
        let params = [
            crate::host::root_param_constants(0, WORDS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let root = crate::host::root_signature_from_params(device, &params)?;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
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
                pipelines: [const { OnceLock::new() }; 2],
                copy: Mutex::new(None),
            })
        }
    }

    fn pipeline(&self, device: &ID3D12Device, hdr: bool) -> Option<&ID3D12PipelineState> {
        self.pipelines[usize::from(hdr)]
            .get_or_init(|| match crate::host::compute_pipeline(device, &source(hdr), &self.root) {
                Ok(pipeline) => Some(pipeline),
                Err(e) => {
                    tracing::warn!(error = %e, hdr, "sharpening: no pipeline for it; DLSS's picture is not sharpened");
                    None
                }
            })
            .as_ref()
    }

    /// The copy for an output of `desc`, made anew when its size or format
    /// differ. `None` (said once) for an output the pass cannot take.
    fn copy_for(&self, device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
        static REFUSED: std::sync::Once = std::sync::Once::new();
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = copy.as_ref() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
                return Some(c.clone());
            }
        }
        let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.DepthOrArraySize == 1 && desc.SampleDesc.Count == 1;
        if !plain || !sampled_and_stored(device, desc.Format) {
            REFUSED.call_once(|| {
                tracing::warn!(
                    size = format_args!("{}x{}", desc.Width, desc.Height),
                    format = desc.Format.0,
                    "sharpening: DLSS's output is no plain 2D texture shaders can read and store; it is not sharpened"
                );
            });
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain committed texture of ours.
        let result = unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &made_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
        };
        let (Ok(()), Some(made)) = (&result, made) else {
            REFUSED.call_once(|| {
                tracing::warn!(
                    size = format_args!("{}x{}", desc.Width, desc.Height),
                    format = desc.Format.0,
                    "sharpening: no copy of DLSS's output ({result:?}); it is not sharpened"
                );
            });
            return None;
        };
        if let Some(old) = copy.replace(made.clone()) {
            crate::host::retire(old);
        }
        Some(made)
    }

    /// Records the copy of `output` and the pass back into it.
    fn encode(
        &self,
        device: &ID3D12Device,
        l: &ID3D12GraphicsCommandList,
        output: &ID3D12Resource,
        copy: &ID3D12Resource,
        desc: &D3D12_RESOURCE_DESC,
        pipeline: &ID3D12PipelineState,
        words: &[u32; WORDS as usize],
    ) {
        let slot = self.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + ((slot + at) * self.step) as usize };
        let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
        };
        // SAFETY: the location borrows `texture`, which outlives its use.
        let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // The output is handed to the upscaler for unordered access and
        // goes back so; the copy rests in the common layout, which shaders
        // read.
        let [output_there, output_back] = crate::barriers::around(output, MIP0, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
        let [copy_there, copy_back] = crate::barriers::around(copy, MIP0, LAYOUT_COMMON, ACCESS_COPY_DEST);
        // SAFETY: an open host list; live textures, views in our heap, our
        // root signature and pipeline.
        unsafe {
            device.CreateShaderResourceView(copy, Some(&read), cpu(0));
            device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
            crate::barriers::record_textures(l, &[output_there, copy_there]);
            l.CopyTextureRegion(&location(copy), 0, 0, 0, &location(output), None);
            crate::barriers::record_textures(l, &[output_back, copy_back]);
            l.SetDescriptorHeaps(&[Some(self.views.clone())]);
            l.SetComputeRootSignature(&self.root);
            l.SetPipelineState(pipeline);
            l.SetComputeRoot32BitConstants(0, WORDS, words.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + u64::from(slot * self.step) });
            l.Dispatch((desc.Width as u32).div_ceil(TILE), desc.Height.div_ceil(TILE), 1);
        }
    }
}

/// Whether shaders can read textures of `format` and store into them.
fn sampled_and_stored(device: &ID3D12Device, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: the structure the query names, ours.
    let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32) };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 != 0
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

/// Records the sharpening of `output`, the host texture DLSS just wrote
/// (in the unordered-access layout), into `list`; `hdr`: its colours are
/// linear and unbounded. True if something was recorded: the list's heaps,
/// compute root signature and pipeline are the pass's then.
pub(crate) fn record(list: &HostList, output: *mut c_void, hdr: bool) -> bool {
    let strength = f32::from_bits(STRENGTH.load(Relaxed));
    if strength <= 0.0 {
        return false;
    }
    // SAFETY: a live host resource, borrowed for the call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&output) }) else {
        return false;
    };
    let Some(host) = crate::host::host() else {
        return false;
    };
    let Some(pass) = pass(&host.device) else {
        return false;
    };
    let Some(pipeline) = pass.pipeline(&host.device, hdr) else {
        return false;
    };
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let Some(copy) = pass.copy_for(&host.device, &desc) else {
        return false;
    };
    let _pass = list.pass_own(crate::gpuprof::SHARPEN);
    let words = constants(strength, desc.Width as u32, desc.Height);
    pass.encode(&host.device, &list.list(), output, &copy, &desc, pipeline, &words);
    list.keep(&copy);
    list.keep(&pass.views);
    true
}
