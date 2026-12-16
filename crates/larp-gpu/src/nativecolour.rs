// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The frame's own colour in place of a DLSS evaluation that failed.
//!
//! An evaluation NGX refuses, or a feature it would not make, used to leave
//! the title's output as it was: a black or stale picture for as long as it
//! lasted (the title's first frames in a place, a change of sizes). The
//! frame's colour at the render size is then stretched to the output here
//! instead, on the title's list where the evaluation stood, and the next
//! evaluation starts its history anew (`crate::dlss`). Nothing is made
//! before the first failure.
//!
//! After `presentation/upscale/recovery.rs`, `recovery/pass.rs` and
//! `recovery/resolve.hlsl` of Kelvaroq 0.3.1-test.46.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::HostList;

const SOURCE: &str = r"
cbuffer Sizes : register(b0) {
    uint2 renderSize;
    uint2 outputSize;
};
Texture2D<float4> scene : register(t0);
RWTexture2D<float4> resolved : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= outputSize)) return;
    float2 pos = (float2(id.xy) + 0.5) * float2(renderSize) / float2(outputSize) - 0.5;
    pos = clamp(pos, 0.0, float2(renderSize - 1));
    uint2 a = uint2(pos);
    uint2 b = min(a + 1, renderSize - 1);
    float2 f = frac(pos);
    float4 top = lerp(scene[a], scene[uint2(b.x, a.y)], f.x);
    float4 bottom = lerp(scene[uint2(a.x, b.y)], scene[b], f.x);
    resolved[id.xy] = lerp(top, bottom, f.y);
}
";

/// Views in the pass's heap, used as a ring: two a pass.
const VIEWS: u32 = 16;

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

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
            crate::host::root_param_constants(0, 4),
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
        let pipeline = crate::host::compute_pipeline(device, SOURCE, &root)?;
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
                pipeline,
            })
        }
    }
}

/// The format a view of a plain 2D texture of `desc` that covers `size`
/// takes; `None` for any other texture.
fn view(desc: &D3D12_RESOURCE_DESC, [w, h]: [u32; 2]) -> Option<DXGI_FORMAT> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || w == 0
        || h == 0
        || u64::from(w) > desc.Width
        || h > desc.Height
    {
        return None;
    }
    Some(match desc.Format {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        _ => return None,
    })
}

/// Records `colour`'s first `render` pixels stretched over `output`'s first
/// `upscale` pixels into `list`: host textures, the colour in a layout
/// shaders read and the output in the unordered-access layout, as the
/// title hands them to its upscaler. True if something was recorded: the
/// list's heaps, compute root signature and pipeline are the pass's then.
pub(crate) fn record(list: &HostList, colour: *mut c_void, output: *mut c_void, render: [u32; 2], upscale: [u32; 2]) -> bool {
    if colour == output {
        return false;
    }
    // SAFETY: live host resources, borrowed for the call.
    let (Some(colour), Some(output)) =
        (unsafe { ID3D12Resource::from_raw_borrowed(&colour) }, unsafe { ID3D12Resource::from_raw_borrowed(&output) })
    else {
        return false;
    };
    let Some(host) = crate::host::host() else {
        return false;
    };
    let device = &host.device;
    // SAFETY: live resources.
    let (from, to) = unsafe { (colour.GetDesc(), output.GetDesc()) };
    let (Some(read), Some(write)) = (view(&from, render), view(&to, upscale)) else {
        return false;
    };
    if from.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        || !to.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        || !stored(device, write)
    {
        return false;
    }
    let pass = PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: no pass for the frame's own colour; a failed evaluation leaves the output as it was");
            None
        }
    });
    let Some(pass) = pass else {
        return false;
    };
    let slot = pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: read,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: write,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let words = [render[0], render[1], upscale[0], upscale[1]];
    let native = list.list();
    let l: &ID3D12GraphicsCommandList = &native;
    // SAFETY: an open host list; live textures, views in our heap, our root
    // signature and pipeline.
    unsafe {
        device.CreateShaderResourceView(colour, Some(&read), cpu(0));
        device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(upscale[0].div_ceil(8), upscale[1].div_ceil(8), 1);
    }
    list.keep(&pass.views);
    true
}

/// Whether shaders can store into textures of `format`.
fn stored(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: the structure the query names, ours.
    let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32) };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}
