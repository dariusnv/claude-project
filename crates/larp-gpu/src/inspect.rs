// Copyright (C) 2026 the experiment contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The frame's buffers written to files, for the test flights' picture checks
//! (`tools/inspect`). Only in a build with the `inspect` feature: a play build has none of it.
//!
//! A file `inspect\ask` beside the exe asks for the next [`BURST`] frames: its text names the
//! folder they go to, `inspect\<text>`. At each upscaler dispatch of those frames every texture
//! the upscaler was given, and its output, is copied out as `<frame>-<name>.raw` (four half
//! floats a pixel; the depth one float and a zero) with the dispatch's numbers in
//! `<frame>.json`, which is written last.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::HostList;

/// Frames a request takes: two to compare, and two more to tell a flicker from a change.
const BURST: u32 = 4;

const SOURCE: &str = r"
cbuffer C : register(b0) { uint2 size; uint pitch; uint whole; };
Texture2D<float4> from : register(t0);
RWByteAddressBuffer to : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    float4 v = from[id.xy];
    uint2 words = whole != 0 ? uint2(asuint(v.x), 0) : uint2(f32tof16(v.x) | f32tof16(v.y) << 16, f32tof16(v.z) | f32tof16(v.w) << 16);
    to.Store2(id.y * pitch + id.x * 8, words);
}
";

/// Views in the pass's heap, used as a ring.
const VIEWS: u32 = 256;

struct Pass {
    views: ID3D12DescriptorHeap,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            crate::host::root_param_constants(0, 4),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &raw const range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let root = crate::host::root_signature_from_params(device, &params)?;
        let pipeline = crate::host::compute_pipeline(device, SOURCE, &root)?;
        // SAFETY: plain heap creation.
        let views = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?
        };
        Ok(Pass { views, root, pipeline })
    }
}

/// The burst under way: its folder, its frames so far, and the pass's next view.
struct Burst {
    folder: PathBuf,
    frame: u32,
}

static BURSTING: Mutex<Option<Burst>> = Mutex::new(None);
static NEXT_VIEW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A texture's bytes, sent to the writing thread when the list that filled them is reset.
struct Landing {
    file: PathBuf,
    bytes: Vec<u8>,
}

impl Drop for Landing {
    fn drop(&mut self) {
        static WRITER: OnceLock<Mutex<Sender<(PathBuf, Vec<u8>)>>> = OnceLock::new();
        let writer = WRITER.get_or_init(|| {
            let (to, from) = channel::<(PathBuf, Vec<u8>)>();
            std::thread::spawn(move || {
                for (file, bytes) in from {
                    if let Err(e) = std::fs::write(&file, bytes) {
                        tracing::warn!(error = %e, "inspect: a file was not written");
                    }
                }
            });
            Mutex::new(to)
        });
        let sent = (std::mem::take(&mut self.file), std::mem::take(&mut self.bytes));
        let _ = writer.lock().unwrap_or_else(|e| e.into_inner()).send(sent);
    }
}

/// The format a shader reads a texture of `format` in.
fn readable(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        other => other,
    }
}

/// Whether this dispatch is one of a burst. Asked before anything else is made for [`record`].
pub(crate) fn wanted() -> bool {
    let mut burst = BURSTING.lock().unwrap_or_else(|e| e.into_inner());
    if burst.is_some() {
        return true;
    }
    let Some(folder) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("inspect"))) else { return false };
    let ask = folder.join("ask");
    let Ok(name) = std::fs::read_to_string(&ask) else { return false };
    let folder = folder.join(name.trim());
    if name.trim().is_empty() || std::fs::remove_file(&ask).is_err() || std::fs::create_dir_all(&folder).is_err() {
        return false;
    }
    *burst = Some(Burst { folder, frame: 0 });
    true
}

/// Records the copies of `textures` (a name, a host texture in a layout compute shaders read,
/// the size used of it) and of the output, which is in the unordered-access layout. `numbers`
/// is the inside of the frame's JSON object. The list's heaps, compute root signature and
/// pipeline are this pass's then.
pub(crate) fn record(list: &HostList, textures: &[(&str, *mut c_void, [u32; 2])], output: (*mut c_void, [u32; 2]), numbers: &str) {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(host) = crate::host::host() else { return };
    let device = &host.device;
    let pass = PASS.get_or_init(|| Pass::new(device).inspect_err(|e| tracing::warn!(error = %e, "inspect: no pass")).ok());
    let Some(pass) = pass else { return };
    let mut burst = BURSTING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(b) = burst.as_mut() else { return };
    let (folder, frame) = (b.folder.clone(), b.frame);
    b.frame += 1;
    if b.frame == BURST {
        *burst = None;
    }
    drop(burst);
    let native = list.list();
    let l: &ID3D12GraphicsCommandList = &native;
    let all = textures.iter().copied().map(|t| (t, false)).chain([(("output", output.0, output.1), true)]);
    for ((name, texture, [w, h]), written) in all {
        // SAFETY: a live host resource, borrowed for the call.
        let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&texture) }) else { continue };
        // SAFETY: as above.
        let desc = unsafe { texture.GetDesc() };
        let (w, h) = (w.min(desc.Width as u32), h.min(desc.Height));
        let pitch = (w * 8).next_multiple_of(256);
        let size = u64::from(pitch) * u64::from(h);
        let Some(back) = host.kept_read_back(size) else { continue };
        let buffer = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain committed buffer of ours.
        let result = unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
        };
        let (Ok(()), Some(made)) = (result, made) else { continue };
        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: readable(desc.Format),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let at = NEXT_VIEW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % VIEWS;
        let words = [w, h, pitch, u32::from(name == "depth")];
        let (reads, writes) = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // SAFETY: an open host list; live textures and buffers kept until it has run, a view in
        // our heap, our root signature and pipeline.
        unsafe {
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cpu = pass.views.GetCPUDescriptorHandleForHeapStart().ptr + (at * step) as usize;
            let gpu = pass.views.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(at * step);
            device.CreateShaderResourceView(texture, Some(&view), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu });
            if written {
                l.ResourceBarrier(&[crate::host::transition(texture, writes, reads)]);
            }
            l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            l.SetComputeRootSignature(&pass.root);
            l.SetPipelineState(&pass.pipeline);
            l.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            l.SetComputeRootUnorderedAccessView(2, made.GetGPUVirtualAddress());
            l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
            l.ResourceBarrier(&[crate::host::transition(&made, writes, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyBufferRegion(&*back.buffer, 0, &made, 0, size);
            if written {
                l.ResourceBarrier(&[crate::host::transition(texture, reads, writes)]);
            }
        }
        list.keep(&made);
        let mut landing = Landing { file: folder.join(format!("{frame}-{name}.raw")), bytes: vec![0; (w * 8 * h) as usize] };
        list.defer_read_back(back, landing.bytes.as_mut_ptr(), [(w * 8) as usize, h as usize, (w * 8) as usize]);
        list.hold(Box::new(landing));
    }
    list.keep(&pass.views);
    list.hold(Box::new(Landing { file: folder.join(format!("{frame}.json")), bytes: format!("{{{numbers}}}").into_bytes() }));
}
