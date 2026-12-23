// Adapted from LarpSandwich 0.1.7 experimental (GPL-3.0).
//! The reflection programs that read an extra user-data word in the translator's
//! by_hash/code.rs rules. Zero keeps the title's filter, 31 shifts its weight away.
//! Water takes a sample-table offset instead. Its pattern moves every eight frames.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Program {
    Filter,
    Distance,
    Budget,
    OpaqueRays,
    WaterRays,
    Opaque,
    Water,
    Glass,
}

impl Program {
    pub(crate) fn of(hash: &str, words: &[larp_shader::emit::UserData]) -> Option<Self> {
        let program = match hash {
            "63381c3250b287fa" | "ff6fdf23ce0b9048" | "dce085c07b9414b6" => Self::Filter,
            crate::rrhit::RESOLVE => Self::Distance,
            "03e3e26783a5799b" | "f0c91b4d2578f5bf" => Self::Budget,
            "7168dd781ca7efb9" | "fd8393c7f4e0e3da" => Self::OpaqueRays,
            "049459e0c78e0d50" | "11276d0c8bbe180a" => Self::WaterRays,
            "4031c6c05fa7ec48" => Self::Opaque,
            "441c0b3940ddfa2d" => Self::Water,
            "1069ceb574bc92ca" => Self::Glass,
            _ => return None,
        };
        let index = program.index();
        words.iter().any(|u| u.index == index && u.root == larp_shader::RootType::Constants
            && u.slot == 2 && u.dword == index - 6).then_some(program)
    }

    fn index(self) -> u32 {
        if matches!(self, Self::Filter | Self::Distance) { 6 } else { 7 }
    }

    pub(crate) fn write(self, values: &mut [u32]) {
        values[self.index() as usize] = if !active() {
            0
        } else if self == Self::WaterRays {
            ((crate::queue::presented() >> 3) & 31) as u32
        } else if self == Self::Filter || FULL_RES_REFLECTIONS.load(Relaxed) {
            31
        } else {
            0
        };
    }
}

// Bypass filtering only after NGX took a frame without resetting its history.
static HISTORY: AtomicBool = AtomicBool::new(false);

pub(crate) fn history(ready: bool) {
    HISTORY.store(ready, Relaxed);
}

fn active() -> bool {
    HISTORY.load(Relaxed) && answered_lately()
}

/// The title's frame reset: its targets are made again.
pub(crate) fn forget() {
    history(false);
    *held(&RAYS) = None;
}

// Adapted from larp-more-better v0.8.1, larp-gpu/rrraw (GPL-3.0). Beer raw reflections.
use crate::barriers;
use crate::descriptor::View;

pub(super) type Lookup<'a> = &'a dyn Fn((usize, u64)) -> Option<View>;
/// The opaque rays' words and the frame their pre-pass was recorded in. The
/// resolve takes them, so each pre-pass serves one resolve.
static RAYS: Mutex<Option<(u64, Input)>> = Mutex::new(None);

/// The pass over the opaque resolve.
fn energy() -> Option<&'static Pass> {
    static ENERGY: OnceLock<Option<Pass>> = OnceLock::new();
    ENERGY.get_or_init(|| {
        make_pass(concat!(include_str!("packing.hlsli"), include_str!("energy.hlsl")), 3, 6, 2).ok()
    }).as_ref()
}

/// The pass over the water's and the glass's resolves.
fn layer() -> Option<&'static Pass> {
    static LAYER: OnceLock<Option<Pass>> = OnceLock::new();
    LAYER.get_or_init(|| {
        make_pass(concat!(include_str!("packing.hlsli"), include_str!("layer.hlsl")), 3, 2, 2).ok()
    }).as_ref()
}

/// Only the ray pre-passes and the three direct resolves need their tables again.
impl Program {
    /// Makes the layer's passes that follow this program while its own pipeline
    /// is made, so that none is compiled in a frame.
    pub(crate) fn prepare(self) {
        match self {
            Self::Opaque => {
                let _ = pass();
                energy();
            }
            Self::Water | Self::Glass => {
                layer();
            }
            _ => {}
        }
    }

    pub(crate) fn follows(self) -> bool {
        matches!(self, Self::OpaqueRays | Self::WaterRays | Self::Opaque | Self::Water | Self::Glass)
            && FULL_RES_REFLECTIONS.load(Relaxed) && answered_lately()
    }

    /// The title has already written its result. Note the water's and the glass's
    /// views for the guides. Only replace pixels for which the pass can read a new
    /// ray. Return whether the list changed pipelines.
    pub(crate) fn resolved(self, list: &HostList, view: Lookup<'_>) -> Option<()> {
        let size = answering()?;
        layers::note(self, view, size);
        if !active() { return None; }
        let frame = crate::frame::current();
        match self {
            Self::OpaqueRays => {
                let rays = input(view((1, 136))?, size, Some(DXGI_FORMAT_R32_UINT));
                *held(&RAYS) = rays.map(|r| (frame, r));
                None
            }
            Self::Opaque => {
                let (_, rays) = held(&RAYS).take().filter(|(at, _)| frame.saturating_sub(*at) <= 1)?;
                let samples = input(view((1, 48))?, size, Some(DXGI_FORMAT_R11G11B10_FLOAT))?;
                let material = input(view((1, 96))?, size, None)?;
                let exposure = input(view((0, 688))?, [1, 1], None)?;
                let outputs = [output(view((1, 120))?, size)?, output(view((1, 136))?, size)?];
                let scales = constants(list, view((0, 176))?, 8)?;
                let frame = constants(list, view((0, 1032))?, 0x194)?;
                record(list, energy()?, size, &[samples, rays, material, exposure], &[scales, frame], outputs)
            }
            Self::Water | Self::Glass => {
                let samples = input(view((1, 72))?, size, None)?;
                if !matches!(samples.srv.Format, DXGI_FORMAT_R11G11B10_FLOAT | DXGI_FORMAT_R16G16B16A16_FLOAT
                    | DXGI_FORMAT_R32G32B32A32_FLOAT) {
                    return None;
                }
                let owners = input(view((1, 40))?, size, Some(DXGI_FORMAT_R32_UINT))?;
                // Only one of the linear and packed destinations may be bound.
                let outputs = match [80, 88].map(|at| output(view((1, at))?, size)) {
                    [Some(a), Some(b)] => [a, b],
                    [Some(a), None] | [None, Some(a)] => [a.clone(), a],
                    _ => return None,
                };
                record(list, layer()?, size, &[samples, owners], &[], outputs)
            }
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(super) struct Input {
    /// The title's texture.
    pub(super) title: usize,
    pub(super) copy: Arc<HostTexture>,
    pub(super) srv: D3D12_SHADER_RESOURCE_VIEW_DESC,
}

impl Input {
    pub(super) fn fits(&self, size: [u32; 2]) -> bool {
        // SAFETY: a live texture held here.
        fits(&unsafe { self.copy.texture.GetDesc() }, size)
    }
}

fn fits(d: &D3D12_RESOURCE_DESC, size: [u32; 2]) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1 && d.Width >= u64::from(size[0]) && d.Height >= size[1]
}

pub(super) fn input(view: View, size: [u32; 2], format: Option<DXGI_FORMAT>) -> Option<Input> {
    let (title, words) = match view {
        View::Shader(r, words) => (r as This, words),
        View::Unordered(r, 0, words) if format.is_some() => {
            if let Some(w) = words {
                // Texture2D UAV: mip and plane zero.
                if w[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 || w[2] != 0 || w[3] != 0 { return None; }
            }
            (r as This, None)
        }
        _ => return None,
    };
    let producer = crate::resource::alias_of(title).unwrap_or(title);
    let copy = crate::resource::host_copy_made(producer)?;
    // SAFETY: a live texture held by the binding.
    let desc = unsafe { copy.texture.GetDesc() };
    if !fits(&desc, size) || desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
        return None;
    }
    let mut srv = if let Some(words) = words {
        // SAFETY: the title's ten words hold one SRV description.
        let mut srv = unsafe { std::ptr::from_ref(&words).cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>().read_unaligned() };
        if srv.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D { return None; }
        let tex = unsafe { srv.Anonymous.Texture2D };
        if tex.MostDetailedMip != 0 || tex.PlaneSlice != 0 || tex.MipLevels == 0 { return None; }
        srv.Format = DXGI_FORMAT(crate::resource::pc_format(words[0]) as i32);
        srv.Anonymous.Texture2D.MipLevels = 1;
        srv
    } else {
        plain(desc.Format)
    };
    if let Some(format) = format {
        srv = plain(format);
    }
    let host = desc.Format.0 as u32;
    let read = srv.Format.0 as u32;
    let typeless = crate::resource::family(host) == host && crate::resource::family(host + 1) == host;
    if read != host && !copy.casts().contains(&read) && !(typeless && crate::resource::family(read) == host) {
        return None;
    }
    Some(Input { title: producer as usize, copy, srv })
}

fn output(view: View, size: [u32; 2]) -> Option<Arc<HostTexture>> {
    let View::Unordered(title, 0, words) = view else { return None };
    let title = title as This;
    if crate::resource::alias_of(title).is_some() { return None; }
    let copy = crate::resource::host_copy_made(title)?;
    // SAFETY: a live texture held by the binding.
    let desc = unsafe { copy.texture.GetDesc() };
    if !fits(&desc, size) || !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        return None;
    }
    if let Some(w) = words {
        // The title writes packed RGB9E5 through a view of unsigned words.
        if crate::resource::pc_format(w[0]) != DXGI_FORMAT_R32_UINT.0 as u32
            || w[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 || w[2] != 0 || w[3] != 0 {
            return None;
        }
    } else if desc.Format != DXGI_FORMAT_R32_UINT {
        return None;
    }
    Some(copy)
}

struct Buffer {
    resource: ID3D12Resource,
    offset: u64,
    len: u32,
}

/// Read constants where the resolve reads them, including deferred fills
/// and ranges the card owns. A CPU snapshot can precede the title's write.
fn constants(list: &HostList, view: View, required: u32) -> Option<Buffer> {
    let (address, len) = match view {
        View::Constant(address, len) => (address, u64::from(len)),
        _ => crate::descriptor::host::buffer_range(&view)?,
    };
    if address == 0 || len < u64::from(required) { return None; }
    let end = address.checked_add(len)?;
    let written = crate::host::flights_write(address as usize, end as usize);
    let (resource, offset) = if written || crate::regions::touches_taken(address as usize, len as usize)
        || crate::pieces::holds(address) || crate::heapfeed::holds(address, len) || !matches!(view, View::Constant(..)) {
        let shadow = crate::shadow::find(address, len)?;
        shadow.refresh(list, address, len);
        let desc = unsafe { shadow.buffer.GetDesc() };
        if (written && !shadow.writes_stay()) || desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
            let (buffer, at) = list.card_constants_at(&shadow, address, len)?;
            ((*buffer).clone(), at)
        } else {
            (shadow.buffer.clone(), shadow.offset_in(address)?)
        }
    } else {
        let (buffer, at) = list.table_fill(address as *const u8, len as usize)?;
        ((*buffer).clone(), at)
    };
    offset.is_multiple_of(4).then_some(Buffer { resource, offset, len: required })
}

const RED: &str = "
cbuffer Constants : register(b0) { uint2 size; };
Texture2D<float4> source : register(t0);
RWTexture2D<float> red : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (all(id.xy < size)) red[id.xy] = source[id.xy].r;
}
";

fn red() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| make_pass(RED, 2, 1, 1).ok()).as_ref()
}

/// Makes the pipeline of [`red_into`], on the thread of `crate::ahead`.
pub(crate) fn warm() {
    let _ = red();
}

/// Writes the red of the top-left `size` of the title's texture `copy` into `to`, an R16_FLOAT
/// texture of ours resting in the common layout, on `list`; both are kept by it. Some where that
/// bound the pass's pipeline.
pub(crate) fn red_into(list: &HostList, copy: &Arc<HostTexture>, to: &ID3D12Resource, size: [u32; 2]) -> Option<()> {
    let pass = red()?;
    let device = &crate::host::host()?.device;
    let mut moves = Moves::<2>::new();
    moves.add(list, copy, ACCESS_SHADER_RESOURCE)?;
    moves.transition(to, barriers::LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS)?;
    let slot = pass.next.fetch_add(1, Relaxed) % RING * 2;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let _pass = list.pass_own(crate::gpuprof::RECONSTRUCTION);
    list.keep(&copy.texture);
    list.keep(to);
    // SAFETY: an open host list; live textures kept by it, viewed in the pass's own ring.
    unsafe {
        device.CreateShaderResourceView(&copy.texture, Some(&plain(copy.texture.GetDesc().Format)), cpu(0));
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: HIT_FORMAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        device.CreateUnorderedAccessView(to, None::<&ID3D12Resource>, Some(&uav), cpu(1));
        let l = list.list();
        moves.enter(&l);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, 2, size.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        moves.leave(&l);
    }
    Some(())
}

/// Both passes write over the title's resolve on its own list. Finish all
/// checks before issuing a barrier or changing the pipeline.
fn record(
    list: &HostList,
    pass: &Pass,
    size: [u32; 2],
    inputs: &[Input],
    buffers: &[Buffer],
    outputs: [Arc<HostTexture>; 2],
) -> Option<()> {
    let opaque = !buffers.is_empty();
    let mut moves = Moves::<6>::new();
    for input in inputs {
        if outputs.iter().any(|out| out.texture == input.copy.texture) { return None; }
        moves.add(list, &input.copy, ACCESS_SHADER_RESOURCE)?;
    }
    let two = outputs[0].texture != outputs[1].texture;
    for out in &outputs[..1 + usize::from(two)] {
        let layout = list.first_layout_now(out)?;
        if barriers::holds(layout, ACCESS_UNORDERED_ACCESS) {
            // Order the two UAV writes even when the layout stays the same.
            moves.order(&out.texture, layout);
        } else if opaque {
            return None;
        } else {
            moves.transition(&out.texture, layout, ACCESS_UNORDERED_ACCESS)?;
        }
    }

    let device = &crate::host::host()?.device;
    let reads = (inputs.len() + buffers.len()) as u32;
    let slot = pass.next.fetch_add(1, Relaxed) % RING * (reads + 2);
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let constants = [size[0], size[1], u32::from(two)];
    let group = if opaque { 16 } else { 8 };
    let _pass = list.pass_own(crate::gpuprof::RECONSTRUCTION);
    // SAFETY: views of checked bindings kept by this list, in the pass's own ring.
    unsafe {
        for (i, input) in inputs.iter().enumerate() {
            list.keep(&input.copy.texture);
            device.CreateShaderResourceView(&input.copy.texture, Some(&input.srv), cpu(i as u32));
        }
        for (i, buffer) in buffers.iter().enumerate() {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: buffer.offset / 4,
                        NumElements: buffer.len / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            list.keep(&buffer.resource);
            device.CreateShaderResourceView(&buffer.resource, Some(&srv), cpu(inputs.len() as u32 + i as u32));
        }
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        for (i, out) in outputs.iter().enumerate() {
            list.keep(&out.texture);
            let texture = (i == 0 || two).then_some(&out.texture);
            device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&uav), cpu(reads + i as u32));
        }
        let l = list.list();
        moves.enter(&l);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(size[0].div_ceil(group), size[1].div_ceil(group), 1);
        moves.leave(&l);
    }
    Some(())
}
