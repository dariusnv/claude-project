//! Console wave64 compute programs folded for a host of 32-lane waves ([`crate::fold`]),
//! ported from Darner (`emit/folded_tests.rs`, `emit/folded_join_tests.rs`): raw GCN words,
//! folded and translated through the translation's own folding (`super::folded`), validated
//! by `dxil.dll` when present and run on the host GPU when it takes the program. Each result
//! is checked against the console's semantics, lane by lane, bit for bit.

use super::{HostShader, lower, validator};
use crate::fold::{Asm, Src, int, sgpr, vgpr};
use crate::gfx10::{self, Encoding};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC: u8 = 106;
const EXEC: u8 = 126;

fn op(e: Encoding, name: &str) -> u32 {
    u32::from(gfx10::opcode(e, name).unwrap_or_else(|| panic!("no opcode {name}")))
}

/// Console code being written, with labels for branches.
#[derive(Default)]
struct Code {
    a: Asm,
    labels: std::collections::HashMap<&'static str, usize>,
    jumps: Vec<(usize, &'static str)>,
}

impl Code {
    fn vop2(&mut self, name: &str, d: u8, s0: Src, s1: u8) {
        let (c, lit) = match s0 {
            Src::Code(c) => (u32::from(c), None),
            Src::Lit(l) => (255, Some(l)),
        };
        self.a.words.push(op(Encoding::Vop2, name) << 25 | u32::from(d) << 17 | u32::from(s1) << 9 | c);
        self.a.words.extend(lit);
    }

    fn vopc(&mut self, name: &str, s0: Src, s1: u8) {
        let Src::Code(c) = s0 else { panic!("literal") };
        self.a.words.push(0b011_1110 << 25 | op(Encoding::Vopc, name) << 17 | u32::from(s1) << 9 | u32::from(c));
    }

    /// `buffer_store_dword v<data>, v<addr>, s[8:11], 0 offen offset:<offset>`
    fn store(&mut self, data: u8, addr: u8, offset: u32) {
        self.a.words.push(0x38 << 26 | op(Encoding::Mubuf, "buffer_store_dword") << 18 | 1 << 12 | offset);
        self.a.words.push(0x80 << 24 | 2 << 16 | u32::from(data) << 8 | u32::from(addr));
    }

    fn ds(&mut self, name: &str, dst: u8, addr: u8, data: u8) {
        self.a.words.push(0b11_0110 << 26 | op(Encoding::Ds, name) << 18);
        self.a.words.push(u32::from(dst) << 24 | u32::from(data) << 8 | u32::from(addr));
    }

    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.a.words.len());
    }

    fn branch(&mut self, name: &str, to: &'static str) {
        self.jumps.push((self.a.words.len(), to));
        self.a.sopp(name, 0);
    }

    fn words(mut self) -> Vec<u32> {
        for (at, to) in self.jumps {
            let d = self.labels[to] as i64 - at as i64 - 1;
            self.a.words[at] |= u32::from(d as i16 as u16);
        }
        self.a.words
    }
}

/// A wave64 compute program of `threads` threads (thread index in v0) with 4 root
/// constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`; `lds` bytes of
/// LDS.
fn native(body: &[u32], threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | lds.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// An empty container: the folded programs of these tests have no name, no hash rule.
fn no_container() -> crate::dxbc::Container<'static> {
    crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] }
}

fn validated(shader: HostShader) -> HostShader {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// `native` through the translation's own folding (`super::folded`: its structure, its
/// wave-wide branches), as a title's program goes; validated.
fn folded(native: &NativeProgram) -> HostShader {
    let c = no_container();
    let (shader, wave) = super::folded(&c, native).unwrap_or_else(|e| panic!("folded translation: {e}"));
    assert_ne!(wave, Some(64), "a folded program needs no 64-lane waves");
    validated(shader)
}

/// [`folded`] (Darner tells its plain lowering and the translation's apart; larp's tests take
/// the translation's for both).
fn folded_as_translated(native: &NativeProgram) -> HostShader {
    folded(native)
}

/// The folded program `f` (its IR `p`, structured `st`) lowered as any wave32 program.
fn lowered(f: &NativeProgram, p: &crate::ir::Program, st: &structure::Structured) -> HostShader {
    let res = resource::track(p, &f.layout, f.stage, Some(st)).expect("resource::track");
    let io = io::raise(p, f).expect("io::raise");
    let l = lower::with_folded(|| {
        lower::lower(&lower::Parts {
            native: f,
            p,
            st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    })
    .expect("lower");
    assert_ne!(l.wave_size, Some(64), "a folded program needs no 64-lane waves");
    validated(HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: Vec::new(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
    })
}

/// The UAV (`dwords` dwords) after `shader` ran one group with root constants
/// `constants`; none without a hardware device that takes it.
fn run(shader: &HostShader, constants: &[u32], dwords: u32) -> Option<Vec<u32>> {
    let _one = gpu::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = match gpu::device() {
        Ok(host) => host,
        Err(e) => {
            eprintln!("no SM 6.6 hardware device ({e}); not run");
            return None;
        }
    };
    match gpu::run(&host, shader, constants, dwords) {
        Ok(out) => Some(out),
        Err(gpu::Refused(e)) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            None
        }
        Err(gpu::Failed(e)) => panic!("dispatch failed: {e}"),
    }
}

/// One dispatch on the hardware device, adapted from `buffer_tests` (larp has no
/// `Host::dispatch`).
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::HostShader;
    use super::super::host::Host;
    use crate::native::RootType;

    /// One GPU test at a time.
    pub(super) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(super) enum Error {
        /// The device does not take the pipeline.
        Refused(String),
        Failed(String),
    }
    pub(super) use Error::{Failed, Refused};

    pub(super) fn device() -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            if let Some(made) = &device
                && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                && let Ok(desc) = adapter.GetDesc1()
                && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
            {
                return Err("the default device is the software adapter".to_owned());
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// Runs `shader` as one group with `constants` in its root constants; the raw UAV of
    /// `dwords` dwords (zeroed first) at view heap slot 0, which the program's table names.
    pub(super) fn run(host: &Host, shader: &HostShader, constants: &[u32], dwords: u32) -> Result<Vec<u32>, Error> {
        let (root, pso) = host.compute_pipeline(shader).map_err(Refused)?;
        let device = &host.device;
        let f = |e: windows::core::Error| Failed(e.to_string());
        let bytes = u64::from(dwords.max(1)) * 4;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's
        // resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(f)?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(f)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(f)?;
            let target = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
            let zeros = buffer(device, bytes.max(1 << 16), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            zeros.Map(0, None, Some(&mut p)).map_err(f)?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, bytes.max(1 << 16) as usize);
            zeros.Unmap(0, None);
            let back = buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(f)?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: dwords.max(1),
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            list.CopyBufferRegion(&target, 0, &zeros, 0, bytes);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them: zeros (read) or scratch (written).
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(_, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => constants.get(u.dword as usize).copied().unwrap_or(0),
                    (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                    other => return Err(Failed(format!("unexpected user data {other:?}"))),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, bytes);
            list.Close().map_err(f)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(f)?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(f)?;
            queue.Signal(&fence, 1).map_err(f)?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(Failed(format!("device removed: {e}")));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err(Failed("the dispatch did not complete".to_owned()));
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(f)?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), dwords as usize).to_vec();
            back.Unmap(0, None);
            drop(scratch);
            Ok(out)
        }
    }
}

/// Compares lane `t`'s `k` dwords of `out` (lane-major) with `want`.
fn check(out: &[u32], lanes: usize, k: usize, want: impl Fn(usize, usize) -> u32, what: &[&str]) {
    for t in 0..lanes {
        for j in 0..k {
            assert_eq!(out[t * k + j], want(t, j), "lane {t}, {}", what[j]);
        }
    }
}

/// Ballots: compares into VCC and an SGPR pair, a mask AND, its bit count and first
/// bit, and `v_cndmask_b32` on both kinds of mask, for thresholds on both halves.
#[test]
fn compares_into_masks_are_the_consoles_64_lane_ballots() {
    let mut c = Code::default();
    c.vopc("v_cmp_gt_u32", sgpr(0), 0); // vcc = s0 > t
    c.a.sop1("s_mov_b64", 12, sgpr(VCC));
    c.a.sop1("s_bcnt1_i32_b64", 14, sgpr(VCC));
    c.a.vop3("v_cmp_lt_u32", 16, 0, &[sgpr(1), vgpr(0)]); // s[16:17] = s1 < t
    c.a.sop2("s_and_b64", 18, sgpr(16), sgpr(12));
    c.a.sop1("s_ff1_i32_b64", 20, sgpr(18));
    c.a.vop3("v_cndmask_b32", 1, 0, &[int(0), int(1), sgpr(18)]);
    c.a.vop1("v_mov_b32", 3, int(7));
    c.vop2("v_cndmask_b32", 2, int(5), 3); // vcc ? 7 : 5
    c.vop2("v_lshlrev_b32", 5, int(5), 0); // 32 t
    for (k, s) in [12u8, 13, 14, 20].into_iter().enumerate() {
        c.a.vop1("v_mov_b32", 4, sgpr(s));
        c.store(4, 5, 4 * k as u32);
    }
    c.store(1, 5, 16);
    c.store(2, 5, 20);
    let shader = folded(&native(&c.words(), 64, 0));
    for (s0, s1) in [(40u32, 3u32), (17, 9), (64, 31), (0, 0), (33, 32), (63, 62)] {
        let Some(out) = run(&shader, &[s0, s1], 64 * 8) else { return };
        let vcc: u64 = (0..64).filter(|&t| s0 > t).fold(0, |m, t| m | 1 << t);
        let above: u64 = (0..64).filter(|&t| s1 < t).fold(0, |m, t| m | 1 << t);
        let both = vcc & above;
        let ff1 = if both == 0 { u32::MAX } else { both.trailing_zeros() };
        check(
            &out,
            64,
            8,
            |t, j| match j {
                0 => vcc as u32,
                1 => (vcc >> 32) as u32,
                2 => vcc.count_ones(),
                3 => ff1,
                4 => u32::from(both >> t & 1 == 1),
                5 => if vcc >> t & 1 == 1 { 7 } else { 5 },
                _ => 0,
            },
            &["vcc lo", "vcc hi", "bcnt", "ff1", "cndmask mask", "cndmask vcc", "", ""],
        );
    }
}

/// `s_and_saveexec_b64` and `s_cbranch_execz`, nested, with the inner condition on one
/// half only for some constants (the other half's lanes all skip it).
#[test]
fn saveexec_branches_run_each_lane_as_the_console_does() {
    let mut c = Code::default();
    c.vop2("v_and_b32", 1, int(3), 0);
    c.vopc("v_cmp_eq_u32", int(1), 1); // t & 3 == 1
    c.a.vop1("v_mov_b32", 2, int(100));
    c.a.sop1("s_and_saveexec_b64", 12, sgpr(VCC));
    c.branch("s_cbranch_execz", "outer");
    c.vop2("v_mul_u32_u24", 2, int(3), 0);
    c.vopc("v_cmp_le_u32", sgpr(0), 0); // s0 <= t
    c.a.sop1("s_and_saveexec_b64", 14, sgpr(VCC));
    c.branch("s_cbranch_execz", "inner");
    c.vop2("v_add_nc_u32", 2, int(1000), 2);
    c.label("inner");
    c.a.sop2("s_or_b64", EXEC, sgpr(EXEC), sgpr(14));
    c.label("outer");
    c.a.sop2("s_or_b64", EXEC, sgpr(EXEC), sgpr(12));
    c.vop2("v_lshlrev_b32", 5, int(2), 0);
    c.store(2, 5, 0);
    let shader = folded(&native(&c.words(), 64, 0));
    for s0 in [40u32, 0, 64, 32, 7] {
        let Some(out) = run(&shader, &[s0], 64) else { return };
        check(
            &out,
            64,
            1,
            |t, _| match (t & 3 == 1, s0 as usize <= t) {
                (true, true) => 3 * t as u32 + 1000,
                (true, false) => 3 * t as u32,
                _ => 100,
            },
            &["v2"],
        );
    }
}

/// Lane reads and writes at constant and computed lanes of both halves, the first lane
/// of a partial EXEC, and `v_mbcnt` of EXEC and of every lane.
#[test]
fn lane_reads_writes_and_counts_name_the_consoles_lanes() {
    let mut c = Code::default();
    c.vop2("v_mul_u32_u24", 1, int(7), 0);
    c.vop2("v_add_nc_u32", 1, int(1), 1); // v1 = 7 t + 1
    c.a.vop3("v_readlane_b32", 12, 0, &[vgpr(1), int(5)]);
    c.a.vop3("v_readlane_b32", 13, 0, &[vgpr(1), int(40)]);
    c.a.vop3("v_readlane_b32", 14, 0, &[vgpr(1), sgpr(0)]);
    c.a.vop3("v_readlane_b32", 15, 0, &[vgpr(1), sgpr(1)]);
    c.a.vop1("v_mov_b32", 3, Src::Lit(0xDEAD));
    c.vopc("v_cmp_le_u32", sgpr(2), 0); // s2 <= t
    c.a.sop1("s_and_saveexec_b64", 16, sgpr(VCC));
    c.a.vop1("v_readfirstlane_b32", 18, vgpr(1));
    c.a.vop3("v_mbcnt_lo_u32_b32", 3, 0, &[sgpr(EXEC), int(0)]);
    c.a.vop3("v_mbcnt_hi_u32_b32", 3, 0, &[sgpr(EXEC + 1), vgpr(3)]);
    c.a.sop1("s_mov_b64", EXEC, sgpr(16));
    c.a.vop3("v_mbcnt_lo_u32_b32", 4, 0, &[int(-1), int(0)]);
    c.a.vop3("v_mbcnt_hi_u32_b32", 4, 0, &[int(-1), vgpr(4)]);
    c.a.vop3("v_writelane_b32", 1, 0, &[sgpr(12), int(45)]);
    c.a.vop3("v_writelane_b32", 1, 0, &[sgpr(13), sgpr(1)]);
    c.a.vop3("v_writelane_b32", 1, 0, &[sgpr(15), sgpr(3)]);
    c.vop2("v_lshlrev_b32", 5, int(5), 0);
    for (k, s) in [12u8, 13, 14, 15, 18].into_iter().enumerate() {
        c.a.vop1("v_mov_b32", 6, sgpr(s));
        c.store(6, 5, 4 * k as u32);
    }
    c.store(3, 5, 20);
    c.store(4, 5, 24);
    c.store(1, 5, 28);
    let shader = folded(&native(&c.words(), 64, 0));
    for [s0, s1, s2, s3] in [[50u32, 9, 20, 33], [3, 63, 40, 2], [32, 31, 0, 63], [99, 64 + 7, 63, 31]] {
        let Some(out) = run(&shader, &[s0, s1, s2, s3], 64 * 8) else { return };
        let v = |t: u32| 7 * t + 1;
        let (r12, r13, r14, r15) = (v(5), v(40), v(s0 & 63), v(s1 & 63));
        check(
            &out,
            64,
            8,
            |t, j| {
                let t32 = t as u32;
                match j {
                    0 => r12,
                    1 => r13,
                    2 => r14,
                    3 => r15,
                    4 => v(s2),
                    5 => if t32 >= s2 { t32 - s2 } else { 0xDEAD },
                    6 => t32,
                    _ => {
                        // the writes in order: lane 45, lane s1, lane s3
                        let mut x = v(t32);
                        for (lane, val) in [(45, r12), (s1 & 63, r13), (s3 & 63, r15)] {
                            if lane == t32 {
                                x = val;
                            }
                        }
                        x
                    }
                }
            },
            &["readlane 5", "readlane 40", "readlane s0", "readlane s1", "readfirstlane", "mbcnt exec", "mbcnt -1", "writelanes"],
        );
    }
}

/// Two console waves exchange through LDS across a group barrier: each thread writes
/// its value, then reads another wave's, and adds an LDS atomic's sum of all threads.
#[test]
fn lds_exchanges_across_a_barrier_see_every_console_lane() {
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 1, int(2), 0); // 4 t
    c.vop2("v_mul_u32_u24", 2, int(3), 0);
    c.vop2("v_add_nc_u32", 2, int(5), 2); // 3 t + 5
    c.ds("ds_write_b32", 0, 1, 2);
    c.a.vop1("v_mov_b32", 7, Src::Lit(512)); // the sum's dword (past the values)
    c.a.vop1("v_mov_b32", 8, int(0));
    c.ds("ds_write_b32", 0, 7, 8);
    c.a.sopp("s_barrier", 0);
    c.ds("ds_add_u32", 0, 7, 0); // += t
    c.vop2("v_sub_nc_u32", 3, int(127), 0); // 127 - t
    c.vop2("v_lshlrev_b32", 3, int(2), 3);
    c.ds("ds_read_b32", 4, 3, 0);
    c.a.sopp("s_barrier", 0);
    c.ds("ds_read_b32", 6, 7, 0);
    c.vop2("v_lshlrev_b32", 5, int(3), 0);
    c.store(4, 5, 0);
    c.store(6, 5, 4);
    let shader = folded(&native(&c.words(), 128, 1024));
    let Some(out) = run(&shader, &[], 128 * 2) else { return };
    let sum: u32 = (0..128).sum();
    check(&out, 128, 2, |t, j| if j == 0 { 3 * (127 - t as u32) + 5 } else { sum }, &["exchanged", "sum"]);
}

/// Loops whose lanes leave at different counts (the upper half later): one that tests at
/// the top and leaves through `s_cbranch_execz`, one that tests at the bottom and comes
/// back through `s_cbranch_execnz`.
#[test]
fn loops_with_divergent_exits_run_each_lanes_count() {
    let mut c = Code::default();
    c.vop2("v_and_b32", 1, int(7), 0);
    c.vop2("v_lshrrev_b32", 2, int(5), 0);
    c.vop2("v_mul_u32_u24", 2, sgpr(0), 2);
    c.vop2("v_add_nc_u32", 1, vgpr(1), 2); // limit = (t & 7) + s0 (t >> 5)
    c.a.vop1("v_mov_b32", 3, int(0));
    c.a.vop1("v_mov_b32", 4, int(0));
    c.a.sop1("s_mov_b64", 12, sgpr(EXEC));
    c.label("top");
    c.vopc("v_cmp_lt_u32", vgpr(3), 1); // i < limit
    c.a.sop2("s_and_b64", EXEC, sgpr(EXEC), sgpr(VCC));
    c.branch("s_cbranch_execz", "out");
    c.vop2("v_add_nc_u32", 4, vgpr(4), 3);
    c.vop2("v_add_nc_u32", 3, int(1), 3);
    c.branch("s_branch", "top");
    c.label("out");
    c.a.sop1("s_mov_b64", EXEC, sgpr(12));
    c.a.vop1("v_mov_b32", 6, int(0));
    c.a.vop1("v_mov_b32", 7, int(1));
    c.label("again");
    c.vop2("v_lshlrev_b32", 7, int(1), 7);
    c.vop2("v_add_nc_u32", 6, int(1), 6);
    c.vopc("v_cmp_ge_u32", vgpr(6), 1); // count >= limit
    c.a.sop2("s_andn2_b64", EXEC, sgpr(EXEC), sgpr(VCC));
    c.branch("s_cbranch_execnz", "again");
    c.a.sop1("s_mov_b64", EXEC, sgpr(12));
    c.vop2("v_lshlrev_b32", 5, int(4), 0);
    c.store(3, 5, 0);
    c.store(4, 5, 4);
    c.store(6, 5, 8);
    c.store(7, 5, 12);
    let shader = folded(&native(&c.words(), 64, 0));
    for s0 in [3u32, 0, 9] {
        let Some(out) = run(&shader, &[s0], 64 * 4) else { return };
        check(
            &out,
            64,
            4,
            |t, j| {
                let limit = (t as u32 & 7) + s0 * (t as u32 >> 5);
                let n = limit.max(1);
                match j {
                    0 => limit,
                    1 => (0..limit).sum(),
                    2 => n,
                    _ => 1u32.wrapping_shl(n),
                }
            },
            &["count", "sum", "do-while count", "do-while bits"],
        );
    }
}

/// Implicit VCC in every form: a 64-bit add (`v_add_co_u32` into VCC, `v_add_co_ci_u32` of
/// it), VOP2 `v_cndmask_b32` with a literal, and its DPP form (whose upper copy swaps
/// VCC's dwords around it).
#[test]
fn implicit_vcc_carries_and_selects_are_each_halfs_own() {
    let mut c = Code::default();
    // v[1:2] = 0xFFFF_FFF0 + t * 2^27 ... a low dword that carries for some lanes
    c.vop2("v_lshlrev_b32", 1, int(27), 0);
    c.vop2("v_add_nc_u32", 1, sgpr(0), 1); // s0 + (t << 27)
    c.a.vop1("v_mov_b32", 2, vgpr(0)); // high dword t
    c.a.vop3("v_add_co_u32", 3, VCC, &[vgpr(1), sgpr(1)]); // v3 = v1 + s1, carry into vcc
    c.vop2("v_add_co_ci_u32", 4, int(0), 2); // v4 = 0 + v2 + vcc
    c.a.vop1("v_mov_b32", 6, int(9));
    c.vopc("v_cmp_gt_u32", sgpr(2), 0); // vcc = s2 > t
    c.vop2("v_cndmask_b32", 5, Src::Lit(0x1234_5678), 6); // vcc ? 9 : 0x12345678
    // DPP (quad_perm identity) v_cndmask_b32 v7, v6, v0, vcc: vcc ? t : 9
    c.a.words.push((op(Encoding::Vop2, "v_cndmask_b32") << 25 | 7 << 17) | 0xFA);
    c.a.words.push(0xF << 28 | 0xF << 24 | 0xE4 << 8 | 6);
    c.vop2("v_lshlrev_b32", 8, int(4), 0);
    c.store(3, 8, 0);
    c.store(4, 8, 4);
    c.store(5, 8, 8);
    c.store(7, 8, 12);
    let shader = folded(&native(&c.words(), 64, 0));
    for [s0, s1, s2] in [[0xFFFF_FFF0u32, 0x20, 40], [7, 0xF000_0000, 5], [0, 0, 64]] {
        let Some(out) = run(&shader, &[s0, s1, s2], 64 * 4) else { return };
        check(
            &out,
            64,
            4,
            |t, j| {
                let lo = s0.wrapping_add((t as u32) << 27);
                let sum = u64::from(lo) + u64::from(s1);
                let gt = (s2 as usize) > t;
                match j {
                    0 => sum as u32,
                    1 => t as u32 + (sum >> 32) as u32,
                    2 => if gt { 9 } else { 0x1234_5678 },
                    _ => if gt { t as u32 } else { 9 },
                }
            },
            &["sum lo", "sum hi", "cndmask literal", "cndmask dpp"],
        );
    }
}

/// Thread ids of a two-dimensional group (8 x 16: two console waves of 8 x 8) and of a
/// group whose last console wave is half full (96 threads).
#[test]
fn thread_ids_are_the_consoles_in_two_dimensions_and_partial_groups() {
    // (x, y) stored at 8 dwords per thread of flat index y * 8 + x, with the console
    // wave's lane count
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 2, int(3), 1);
    c.vop2("v_add_nc_u32", 2, vgpr(0), 2); // flat
    c.vop2("v_lshlrev_b32", 3, int(4), 2);
    c.a.sop1("s_bcnt1_i32_b64", 12, sgpr(EXEC));
    c.a.vop1("v_mov_b32", 4, sgpr(12));
    c.store(0, 3, 0);
    c.store(1, 3, 4);
    c.store(4, 3, 8);
    c.store(2, 3, 12);
    let mut n = native(&c.words(), 8, 0);
    if let StageIo::Cs(cs) = &mut n.io {
        cs.threads = [8, 16, 1];
        cs.rsrc2 |= 1 << 11; // thread ids x and y
    }
    let shader = folded(&n);
    if let Some(out) = run(&shader, &[], 128 * 4) {
        check(&out, 128, 4, |t, j| [t as u32 % 8, t as u32 / 8, 64, t as u32][j], &["x", "y", "lanes", "flat"]);
    }
    // 96 threads in one dimension: the second console wave has lanes 0..31 only
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 3, int(4), 0);
    c.a.sop1("s_bcnt1_i32_b64", 12, sgpr(EXEC));
    c.a.vop1("v_mov_b32", 4, sgpr(12));
    c.a.vop3("v_mbcnt_lo_u32_b32", 5, 0, &[int(-1), int(0)]);
    c.a.vop3("v_mbcnt_hi_u32_b32", 5, 0, &[int(-1), vgpr(5)]);
    c.store(0, 3, 0);
    c.store(4, 3, 4);
    c.store(5, 3, 8);
    let shader = folded(&native(&c.words(), 96, 0));
    if let Some(out) = run(&shader, &[], 128 * 4) {
        check(
            &out,
            128,
            4,
            |t, j| match (t < 96, j) {
                (false, _) | (true, 3) => 0,
                (true, 0) => t as u32,
                (true, 1) => if t < 64 { 64 } else { 32 },
                (true, _) => t as u32 % 64,
            },
            &["x", "lanes", "lane", ""],
        );
    }
}


/// A group barrier inside a branch on EXEC (lanes t % 64 < 20: host lanes 20..31 have
/// neither half there): both console waves write LDS, meet, and read the other wave's.
/// The folded program takes such branches wave-wide so that the barrier waits for the group
/// (`emit/mod.rs` `folded`); here through the same lowering.
#[test]
fn a_barrier_inside_a_branch_on_exec_still_waits_for_the_group() {
    let mut c = Code::default();
    c.vop2("v_and_b32", 1, int(63), 0);
    c.a.vop1("v_mov_b32", 4, int(0));
    c.vopc("v_cmp_gt_u32", int(20), 1); // 20 > t % 64
    c.a.sop1("s_and_saveexec_b64", 12, sgpr(VCC));
    c.branch("s_cbranch_execz", "skip");
    c.vop2("v_lshlrev_b32", 2, int(2), 0);
    c.vop2("v_add_nc_u32", 3, Src::Lit(1000), 0);
    c.ds("ds_write_b32", 0, 2, 3);
    c.a.sopp("s_barrier", 0);
    c.vop2("v_add_nc_u32", 5, int(64), 0);
    c.vop2("v_and_b32", 5, Src::Lit(127), 5);
    c.vop2("v_lshlrev_b32", 5, int(2), 5);
    c.ds("ds_read_b32", 4, 5, 0);
    c.label("skip");
    c.a.sop2("s_or_b64", EXEC, sgpr(EXEC), sgpr(12));
    c.vop2("v_lshlrev_b32", 6, int(2), 0);
    c.store(4, 6, 0);
    let n = native(&c.words(), 128, 512);
    let (f, _) = crate::fold::fold(&n).expect("fold");
    let p = crate::spill::build(&f).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let wide = super::wave_wide_branches(&p, &st);
    assert!(!wide.is_empty(), "a branch on a lane mask");
    let st = structure::structure_wide(&p, &wide).expect("structure_wide");
    let shader = lowered(&f, &p, &st);
    for _ in 0..20 {
        let Some(out) = run(&shader, &[], 128) else { return };
        check(&out, 128, 1, |t, _| if t % 64 < 20 { 1000 + ((t as u32 + 64) & 127) } else { 0 }, &["other wave's"]);
    }
}


/// A mask holding lanes outside EXEC (the complement of a compare, in a group of 96 threads
/// whose second console wave has lanes 0..31 only) read as a number where every lane runs:
/// the console counts the lanes that do not exist too.
#[test]
fn a_mask_with_lanes_outside_exec_is_read_as_the_consoles_number() {
    let mut c = Code::default();
    c.vopc("v_cmp_gt_u32", sgpr(0), 0); // vcc = s0 > t
    c.a.sop1("s_not_b64", 12, sgpr(VCC));
    c.a.sop1("s_bcnt1_i32_b64", 14, sgpr(12));
    c.a.sop1("s_ff1_i32_b64", 15, sgpr(12));
    c.vop2("v_lshlrev_b32", 5, int(3), 0);
    c.a.vop1("v_mov_b32", 6, sgpr(14));
    c.a.vop1("v_mov_b32", 7, sgpr(15));
    c.store(6, 5, 0);
    c.store(7, 5, 4);
    let shader = folded(&native(&c.words(), 96, 0));
    for s0 in [0u32, 20, 70, 96] {
        let Some(out) = run(&shader, &[s0], 128 * 2) else { return };
        check(
            &out,
            128,
            2,
            |t, j| {
                if t >= 96 {
                    return 0;
                }
                let wave = t / 64 * 64;
                let not: u64 = (0..64).filter(|&l| !(wave + l < 96 && (s0 as usize) > wave + l)).fold(0, |m, l| m | 1 << l);
                if j == 0 { not.count_ones() } else if not == 0 { u32::MAX } else { not.trailing_zeros() }
            },
            &["bcnt", "ff1"],
        );
    }
}

/// A compare into an SGPR pair that reads the pair's low dword (`v_cmp_eq_u32 s[16:17],
/// s16, v0`, as the title's `CS_HairTileClassify` picks its first lane) and one that
/// reads the high dword: each half compares with the console's value, not with what the
/// other half's copy wrote.
#[test]
fn a_compare_reading_the_sgpr_it_writes_reads_the_consoles_value() {
    let mut c = Code::default();
    c.a.sop1("s_mov_b32", 16, sgpr(0));
    c.a.vop3("v_cmp_eq_u32", 16, 0, &[sgpr(16), vgpr(0)]); // s[16:17] = t == s0
    c.a.sop1("s_mov_b32", 19, sgpr(1));
    c.a.vop3("v_cmp_gt_u32", 18, 0, &[sgpr(19), vgpr(0)]); // s[18:19] = s1 > t
    c.a.vop3("v_cndmask_b32", 1, 0, &[int(0), int(1), sgpr(16)]);
    c.a.vop3("v_cndmask_b32", 2, 0, &[int(0), int(1), sgpr(18)]);
    c.vop2("v_lshlrev_b32", 5, int(4), 0); // 16 t
    for (k, s) in [16u8, 17].into_iter().enumerate() {
        c.a.vop1("v_mov_b32", 4, sgpr(s));
        c.store(4, 5, 4 * k as u32);
    }
    c.store(1, 5, 8);
    c.store(2, 5, 12);
    let shader = folded(&native(&c.words(), 64, 0));
    for (s0, s1) in [(5u32, 40u32), (37, 3), (0, 64), (63, 33), (64, 0)] {
        let Some(out) = run(&shader, &[s0, s1], 64 * 4) else { return };
        let eq: u64 = (0..64).filter(|&t| t == s0).fold(0, |m, t| m | 1 << t);
        let gt: u64 = (0..64).filter(|&t| s1 > t).fold(0, |m, t| m | 1 << t);
        check(
            &out,
            64,
            4,
            |t, j| match j {
                0 => eq as u32,
                1 => (eq >> 32) as u32,
                2 => u32::from(eq >> t & 1 == 1),
                _ => u32::from(gt >> t & 1 == 1),
            },
            &["eq lo", "eq hi", "eq lane", "gt lane"],
        );
    }
}

/// The wave OR of `CS_HairTileClassify` (its own words): lanes leave by a `v_cmpx`, the whole
/// wave comes back (`s_or_saveexec_b64 s[0:1], -1`), the lanes that left give 0
/// (`v_cndmask_b32 v2, 0, v1, s[0:1]`), then `dpp8`, `row_mirror`, `v_permlanex16_b32` and
/// the reads of lanes 32 and 0 take the OR over the console wave.
#[test]
fn a_wave_or_after_lanes_left_takes_only_the_lanes_that_stayed() {
    let mut c = Code::default();
    c.a.vop3("v_lshlrev_b32", 1, 0, &[vgpr(0), int(1)]); // v1 = 1 << (t & 31)
    c.vop2("v_lshlrev_b32", 5, int(3), 0); // 8 t
    c.vopc("v_cmpx_gt_u32", sgpr(0), 0); // lanes t < s0 stay
    c.a.words.extend_from_slice(&[
        0xBE80_25C1, // s_or_saveexec_b64 s[0:1], -1
        0xD501_0002, 0x0002_0280, // v_cndmask_b32 v2, 0, v1, s[0:1]
        0x3804_04E9, 0xDE54_C102, // v_or_b32 v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
        0x3804_04E9, 0x9360_1202, // dpp8:[2,2,0,0,6,6,4,4]
        0x3804_04E9, 0x0009_2402, // dpp8:[4,4,4,4,0,0,0,0]
        0x3804_04FA, 0xFF09_4002, // v_or_b32 v2, v2, v2 row_mirror bound_ctrl:1
        0xD778_0003, 0x0201_0102, // v_permlanex16_b32 v3, v2, 0, 0
        0x3804_0503, // v_or_b32 v2, v3, v2
        0xD760_0004, 0x0001_4102, // v_readlane_b32 s4, v2, 32
        0x3804_0404, // v_or_b32 v2, s4, v2
        0xD760_0005, 0x0001_0102, // v_readlane_b32 s5, v2, 0
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBEFE_04C1, // s_mov_b64 exec, -1
    ]);
    for (k, s) in [4u8, 5].into_iter().enumerate() {
        c.a.vop1("v_mov_b32", 4, sgpr(s));
        c.store(4, 5, 4 * k as u32);
    }
    let shader = folded(&native(&c.words(), 64, 0));
    for s0 in [64u32, 40, 33, 32, 20, 1, 0] {
        let Some(out) = run(&shader, &[s0], 64 * 2) else { return };
        let or = |from: u32, to: u32| (from..to.min(s0)).fold(0u32, |m, t| m | 1 << (t & 31));
        let (upper, all) = (or(32, 64), or(0, 64));
        check(&out, 64, 2, |_, j| if j == 0 { upper } else { all }, &["lane 32's OR (s4)", "the wave's OR (s5)"]);
    }
}

/// The title's `CS_HairTileClassify` (`bfad8c6743ac5977`, 0x1c..0x20c), its own words with each
/// memory access swapped for an instruction of the same length that makes its value from the
/// thread's place: an 8 x 8 group, lanes out of bounds or without hair leave, each half-tile
/// (x < 4, x >= 4) gets the OR of its lanes' classes, and the first lane left is picked.
#[test]
fn the_hair_tile_classifier_ors_each_half_tile_and_picks_the_first_lane() {
    let console: &[(usize, &[u32])] = &[
        (0x01c, &[0xBE90_0305]), // s_mov_b32 s16, s5
        (0x020, &[0xBE91_0380]), // s_mov_b32 s17, 0
        (0x024, &[0xD746_0005, 0x0405_0607]), // v_lshl_add_u32 v5, s7, 3, v1
        (0x02c, &[0xF408_0008, 0xFA00_0040]), // s_load_dwordx4 s[0:3], s[16:17], 0x000040
        (0x034, &[0xBF8C_C07F]), // s_waitcnt lgkmcnt(0)
        (0x038, &[0xF428_0000, 0xFA00_0000]), // s_buffer_load_dwordx4 s[0:3], s[0:3], null
        (0x040, &[0xBF8C_C07F]), // s_waitcnt lgkmcnt(0)
        (0x044, &[0x8F03_8306]), // s_lshl_b32 s3, s6, 3
        (0x048, &[0x4A08_0003]), // v_add_nc_u32 v4, s3, v0
        (0x04c, &[0x7D88_0800]), // v_cmp_gt_u32 vcc, s0, v4
        (0x050, &[0xD4C4_0000, 0x0002_0A01]), // v_cmp_gt_u32 s[0:1], s1, v5
        (0x058, &[0x8780_006A]), // s_and_b64 s[0:1], vcc, s[0:1]
        (0x05c, &[0xBE80_2400]), // s_and_saveexec_b64 s[0:1], s[0:1]
        (0x060, &[0xBF88_0091]), // s_cbranch_execz label_02A8
        (0x064, &[0xF40C_0208, 0xFA00_0000]), // s_load_dwordx8 s[8:15], s[16:17], null
        (0x06c, &[0xBF8C_C07F]), // s_waitcnt lgkmcnt(0)
        (0x070, &[0xF000_1308, 0x0002_0404]), // image_load v[4:5], v[4:5], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm
        (0x078, &[0xBF8C_3F70]), // s_waitcnt vmcnt(0)
        (0x07c, &[0x7DEA_0880]), // v_cmpx_ne_u64 exec, 0, v[4:5]
        (0x080, &[0xBF88_0089]), // s_cbranch_execz label_02A8
        (0x084, &[0xBE85_0380]), // s_mov_b32 s5, 0
        (0x088, &[0xD54E_0001, 0x026E_0905]), // v_alignbit_b32 v1, v5, v4, 27
        (0x090, &[0xF408_0202, 0xFA00_02A0]), // s_load_dwordx4 s[8:11], s[4:5], 0x0002a0
        (0x098, &[0xF408_0302, 0xFA00_0240]), // s_load_dwordx4 s[12:15], s[4:5], 0x000240
        (0x0a0, &[0xBE80_0380]), // s_mov_b32 s0, 0
        (0x0a4, &[0x3602_02FF, 0x0000_1FFF]), // v_and_b32 v1, lit(0x00001fff), v1
        (0x0ac, &[0xBF8C_C07F]), // s_waitcnt lgkmcnt(0)
        (0x0b0, &[0xE030_2058, 0x8002_0401]), // buffer_load_dword v4, v1, s[8:11], 0 idxen offset:88
        (0x0b8, &[0xE030_208C, 0x8002_0501]), // buffer_load_dword v5, v1, s[8:11], 0 idxen offset:140
        (0x0c0, &[0xE030_2138, 0x8002_0101]), // buffer_load_dword v1, v1, s[8:11], 0 idxen offset:312
        (0x0c8, &[0xBF8C_3F72]), // s_waitcnt vmcnt(2)
        (0x0cc, &[0xE030_2004, 0x8003_0404]), // buffer_load_dword v4, v4, s[12:15], 0 idxen offset:4
        (0x0d4, &[0xBF8C_3F72]), // s_waitcnt vmcnt(2)
        (0x0d8, &[0x7E0A_2505]), // v_cvt_f32_ubyte1 v5, v5
        (0x0dc, &[0xBF8C_3F71]), // s_waitcnt vmcnt(1)
        (0x0e0, &[0x7D8A_00F9, 0x8604_8001]), // v_cmp_ne_u32 s[0:1], v1, s0 src0_sel:WORD_0
        (0x0e8, &[0x0E0A_0AFF, 0x3B80_8081]), // v_mul_legacy_f32 v5, lit(0x3b808081), v5
        (0x0f0, &[0xD501_0007, 0x0001_0280]), // v_cndmask_b32 v7, 0, 1, s[0:1]
        (0x0f8, &[0x7C0A_0A80]), // v_cmp_lg_f32 vcc, 0, v5
        (0x0fc, &[0xD501_0005, 0x01A9_0880]), // v_cndmask_b32 v5, 0, 4, vcc
        (0x104, &[0xBF8C_3F70]), // s_waitcnt vmcnt(0)
        (0x108, &[0x7D8A_0880]), // v_cmp_ne_u32 vcc, 0, v4
        (0x10c, &[0xD501_0004, 0x01A9_0480]), // v_cndmask_b32 v4, 0, 2, vcc
        (0x114, &[0x7D88_0084]), // v_cmp_gt_u32 vcc, 4, v0
        (0x118, &[0xD772_0001, 0x0416_0F04]), // v_or3_b32 v1, v4, v7, v5
        (0x120, &[0xD76F_0000, 0x0205_0301]), // v_lshl_or_b32 v0, v1, 1, 1
        (0x128, &[0x0202_0080]), // v_cndmask_b32 v1, 0, v0, vcc
        (0x12c, &[0xD501_0000, 0x01A9_0100]), // v_cndmask_b32 v0, v0, 0, vcc
        (0x134, &[0xBE80_25C1]), // s_or_saveexec_b64 s[0:1], -1
        (0x138, &[0xD501_0002, 0x0002_0280]), // v_cndmask_b32 v2, 0, v1, s[0:1]
        (0x140, &[0x3804_04E9, 0xDE54_C102]), // v_or_b32 v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
        (0x148, &[0x3804_04E9, 0x9360_1202]), // v_or_b32 v2, v2, v2 dpp8:[2,2,0,0,6,6,4,4]
        (0x150, &[0x3804_04E9, 0x0009_2402]), // v_or_b32 v2, v2, v2 dpp8:[4,4,4,4,0,0,0,0]
        (0x158, &[0x3804_04FA, 0xFF09_4002]), // v_or_b32 v2, v2, v2 row_mirror bound_ctrl:1
        (0x160, &[0xD778_0003, 0x0201_0102]), // v_permlanex16_b32 v3, v2, 0, 0
        (0x168, &[0x3804_0503]), // v_or_b32 v2, v3, v2
        (0x16c, &[0xD760_0004, 0x0001_4102]), // v_readlane_b32 s4, v2, 32
        (0x174, &[0x3804_0404]), // v_or_b32 v2, s4, v2
        (0x178, &[0xD760_0005, 0x0001_0102]), // v_readlane_b32 s5, v2, 0
        (0x180, &[0xBEFE_0400]), // s_mov_b64 exec, s[0:1]
        (0x184, &[0xBE80_25C1]), // s_or_saveexec_b64 s[0:1], -1
        (0x188, &[0xD501_0002, 0x0002_0080]), // v_cndmask_b32 v2, 0, v0, s[0:1]
        (0x190, &[0x3804_04E9, 0xDE54_C102]), // v_or_b32 v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
        (0x198, &[0x3804_04E9, 0x9360_1202]), // v_or_b32 v2, v2, v2 dpp8:[2,2,0,0,6,6,4,4]
        (0x1a0, &[0x3804_04E9, 0x0009_2402]), // v_or_b32 v2, v2, v2 dpp8:[4,4,4,4,0,0,0,0]
        (0x1a8, &[0x3804_04FA, 0xFF09_4002]), // v_or_b32 v2, v2, v2 row_mirror bound_ctrl:1
        (0x1b0, &[0xD778_0003, 0x0201_0102]), // v_permlanex16_b32 v3, v2, 0, 0
        (0x1b8, &[0x3804_0503]), // v_or_b32 v2, v3, v2
        (0x1bc, &[0xD760_0004, 0x0001_4102]), // v_readlane_b32 s4, v2, 32
        (0x1c4, &[0x3804_0404]), // v_or_b32 v2, s4, v2
        (0x1c8, &[0xD760_0004, 0x0001_0102]), // v_readlane_b32 s4, v2, 0
        (0x1d0, &[0xBEFE_0400]), // s_mov_b64 exec, s[0:1]
        (0x1d4, &[0x8800_0504]), // s_or_b32 s0, s4, s5
        (0x1d8, &[0x7E00_0280]), // v_mov_b32 v0, 0
        (0x1dc, &[0xD4C2_006A, 0x0001_0000]), // v_cmp_eq_u32 vcc, s0, 0
        (0x1e4, &[0xBF87_0009]), // s_cbranch_vccnz label_020C
        (0x1e8, &[0xD765_0000, 0x0001_00C1]), // v_mbcnt_lo_u32_b32 v0, -1, 0
        (0x1f0, &[0xBE80_147E]), // s_ff1_i32_b64 s0, exec
        (0x1f4, &[0xD766_0000, 0x0002_00C1]), // v_mbcnt_hi_u32_b32 v0, -1, v0
        (0x1fc, &[0xD482_0000, 0x0002_0000]), // v_cmp_eq_i32 s[0:1], s0, v0
        (0x204, &[0xD501_0000, 0x0001_8280]), // v_cndmask_b32 v0, 0, -1, s[0:1]
    ];
    let mut body: Vec<u32> = Vec::new();
    for &(off, ws) in console {
        let mut r = Asm::default();
        match off {
            // v5 = 7 - y: the bound s1 > v5 keeps the lower rows
            0x024 => r.vop3("v_xor_b32", 5, 0, &[int(7), vgpr(1)]),
            // the constants' and descriptors' loads: s0..s3 are the root constants, s[8:11] the UAV
            0x02c | 0x038 | 0x064 | 0x090 | 0x098 => r.words.extend([0xBE94_03FF, 0]), // s_mov_b32 s20, lit(0)
            0x044 => r.sop1("s_mov_b32", 3, int(0)),
            // the hair image: bit x of s2 (with v5 = 0 after it)
            0x070 => r.vop3("v_bfe_u32", 4, 0, &[sgpr(2), vgpr(4), int(1)]),
            0x078 => r.vop1("v_mov_b32", 5, int(0)),
            // the material: x odd (2), bit 1 of x (1), x != 0 (4)
            0x0b0 => r.vop3("v_bfe_u32", 4, 0, &[vgpr(0), int(0), int(1)]),
            0x0b8 => r.vop3("v_lshlrev_b32", 5, 0, &[int(8), vgpr(0)]),
            0x0c0 => r.vop3("v_bfe_u32", 1, 0, &[vgpr(0), int(1), int(1)]),
            0x0cc => r.vop3("v_add_nc_u32", 4, 0, &[int(0), vgpr(4)]),
            _ => r.words.extend_from_slice(ws),
        }
        assert_eq!(r.words.len(), ws.len(), "the swap at {off:#x} keeps the length");
        body.extend(r.words);
    }
    // 0x20c: every lane stores v0 (the pick) and s4, s5 (the half-tiles' ORs) at 16 x its lane
    let mut c = Code::default();
    c.a.words = body;
    c.a.sop1("s_mov_b64", EXEC, int(-1));
    c.a.vop3("v_mbcnt_lo_u32_b32", 6, 0, &[int(-1), int(0)]);
    c.a.vop3("v_mbcnt_hi_u32_b32", 6, 0, &[int(-1), vgpr(6)]);
    c.vop2("v_lshlrev_b32", 7, int(4), 6);
    c.store(0, 7, 0);
    for (k, s) in [4u8, 5].into_iter().enumerate() {
        c.a.vop1("v_mov_b32", 3, sgpr(s));
        c.store(3, 7, 4 + 4 * k as u32);
    }
    // the branches to 0x2a8 (no lane left) land on the end
    while 0x1c + 4 * c.a.words.len() < 0x2a8 {
        c.a.words.push(0xBF80_0000); // s_nop 0
    }
    assert_eq!(0x1c + 4 * c.a.words.len(), 0x2a8);
    let mut n = native(&c.words(), 64, 0);
    // (the body starts after `native`'s 3 words: its branches are relative, the end is too)
    if let StageIo::Cs(cs) = &mut n.io {
        cs.threads = [8, 8, 1];
        cs.rsrc2 |= 1 << 11; // thread ids x and y
    }
    let shader = folded_as_translated(&n);
    for (s0, s1, s2) in [(8u32, 8u32, 0xFFu32), (8, 8, 0xAA), (3, 8, 0xFF), (8, 5, 0xF0), (8, 3, 0x81), (8, 8, 0x10), (8, 2, 0x0C), (0, 8, 0xFF)] {
        let Some(out) = run(&shader, &[s0, s1, s2], 64 * 4) else { return };
        let alive = |l: u32| {
            let (x, y) = (l % 8, l / 8);
            x < s0 && 7 - y < s1 && s2 >> x & 1 == 1
        };
        let value = |x: u32| ((x & 1) << 1 | (x >> 1 & 1) | u32::from(x != 0) << 2) << 1 | 1;
        let s5 = (0..64).filter(|&l| alive(l) && l % 8 < 4).fold(0, |m, l| m | value(l % 8));
        let s4 = (0..64).filter(|&l| alive(l) && l % 8 >= 4).fold(0, |m, l| m | value(l % 8));
        let first = (0..64).find(|&l| alive(l));
        let pick = |l: u32| match () {
            _ if !alive(l) => l % 8,
            _ if s4 | s5 != 0 && Some(l) == first => u32::MAX,
            _ => 0,
        };
        let any = (0..64).any(alive);
        check(
            &out,
            64,
            4,
            |t, j| match j {
                _ if !any => 0,
                0 => pick(t as u32),
                1 => s4,
                2 => s5,
                _ => 0,
            },
            &["pick", "OR of x >= 4 (s4)", "OR of x < 4 (s5)", ""],
        );
    }
}


/// An SDWA compare into EXEC (`v_cmpx_lt_u32 exec, v4, s20 src0_sel:WORD_0`, the title's
/// `CS_UpdateProjDecalTrailMeshIndices`): each half keeps its own lanes whose low half-word is
/// below the constant, as the console's 64-lane EXEC.
#[test]
fn an_sdwa_compare_into_exec_keeps_each_halfs_lanes() {
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 5, int(3), 0); // 8 t
    c.a.vop3("v_or_b32", 4, 0, &[Src::Lit(0xABCD_0000), vgpr(0)]); // t, with a high half-word
    c.a.sop1("s_mov_b32", 20, sgpr(0));
    c.a.words.extend_from_slice(&[0x7DA2_28F9, 0x8604_0004]); // v_cmpx_lt_u32 exec, v4, s20 src0_sel:WORD_0
    c.a.sop1("s_mov_b64", 12, sgpr(EXEC));
    c.a.sop1("s_mov_b64", EXEC, int(-1));
    c.a.vop1("v_mov_b32", 3, sgpr(12));
    c.store(3, 5, 0);
    c.a.vop1("v_mov_b32", 3, sgpr(13));
    c.store(3, 5, 4);
    let shader = folded_as_translated(&native(&c.words(), 64, 0));
    for s0 in [0u32, 1, 20, 32, 33, 50, 64] {
        let Some(out) = run(&shader, &[s0], 64 * 2) else { return };
        let exec: u64 = (0..64).filter(|&t| t < s0).fold(0, |m, t| m | 1 << t);
        check(&out, 64, 2, |_, j| if j == 0 { exec as u32 } else { (exec >> 32) as u32 }, &["exec lo", "exec hi"]);
    }
}

/// `v_permlanex16_b32 v3, v2, -1, -1` with OP_SEL 0b1001 (fetch-inactive, and the result's
/// bit, which selects nothing in a 32-bit operation; the title's `CS_Tree_BatchCull`): each lane
/// takes lane 15 of the other row of 16 in its half of the console wave.
#[test]
fn a_permlanex16_with_the_results_op_sel_reads_the_other_row() {
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 5, int(2), 0); // 4 t
    c.a.vop3("v_mul_u32_u24", 2, 0, &[vgpr(0), int(7)]);
    c.vop2("v_add_nc_u32", 2, int(1), 2); // 7 t + 1
    c.a.words.extend_from_slice(&[0xD778_4803, 0x0305_8302]); // v_permlanex16_b32 v3, v2, -1, -1 fi:1
    c.store(3, 5, 0);
    let shader = folded_as_translated(&native(&c.words(), 64, 0));
    let Some(out) = run(&shader, &[], 64) else { return };
    check(&out, 64, 1, |t, _| ((t as u32) & !15 ^ 16 | 15) * 7 + 1, &["permlanex16"]);
}

/// A folded program whose own LDS fills the host's 32 KiB (`CS_CollectTriangles_Meshlets`: 8,192
/// dwords, 1,024 threads) in a group of several host waves: no dword is left for the wave counter
/// (`ticket`), which a group in one dimension does without. The module validates (no more than
/// 32 KiB of group-shared memory), and each thread has its console lane and its LDS.
#[test]
fn a_folded_program_using_all_32_kib_of_lds_fits_without_the_wave_counter() {
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 5, int(2), 0); // 4 t
    c.vop2("v_sub_nc_u32", 6, Src::Lit(32764), 5); // the dword from the top: 32764 - 4 t
    c.ds("ds_write_b32", 0, 6, 0);
    c.a.sopp("s_barrier", 0);
    c.vop2("v_add_nc_u32", 7, Src::Lit(32764 - 4 * 127), 5); // thread 127 - t's
    c.ds("ds_read_b32", 2, 7, 0);
    c.a.vop3("v_mbcnt_lo_u32_b32", 1, 0, &[int(-1), int(0)]);
    c.a.vop3("v_mbcnt_hi_u32_b32", 1, 0, &[int(-1), vgpr(1)]);
    c.vop2("v_lshlrev_b32", 8, int(3), 0); // 8 t
    c.store(1, 8, 0);
    c.store(2, 8, 4);
    let shader = folded_as_translated(&native(&c.words(), 128, 32768));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Some(out) = run(&shader, &[], 128 * 2) else { return };
    check(&out, 128, 2, |t, j| if j == 0 { t as u32 % 64 } else { 127 - t as u32 }, &["console lane", "LDS of thread 127 - t"]);
}

/// The loop of [`first_lane_loop`] on the host: the header's EXEC
/// join takes a join of EXEC over the back edge, and the first lane's count must reach s2
/// (s3 above s0 keeps that lane in every iteration). With s1 at most 32 no lane of the upper
/// half ever runs: read as zero there, the lower half's EXEC dword sends the first-lane read
/// to the upper half's counters, which stay 0, and the loop runs to its limit without a store.
#[test]
fn a_folded_first_lane_loop_counts_through_a_mask_join_on_its_back_edge() {
    let native = first_lane_loop();
    for shader in [folded(&native), folded_as_translated(&native)] {
        for constants in [[0, 16, 4, 8], [0, 32, 7, 16], [8, 32, 6, 20], [32, 64, 4, 48], [0, 64, 5, 64]] {
            let Some(out) = run(&shader, &constants, 64) else { return };
            check(&out, 64, 1, |_, _| constants[2], &["first active lane's count"]);
        }
    }
}

/// A loop over the first active lane's counter (v1) of the lanes from s0 below s1: an
/// iteration whose count is odd narrows EXEC to those below s3, an even one keeps them all
/// (with s1 at most 32 the upper half never has a lane, as a wave of 32 sprites). The two ways
/// meet in a block of their own that only takes the back edge (SCC, live across it, keeps
/// the fold from settling EXEC there), so the loop header's EXEC join reads a join of EXEC
/// and nothing else reads that one. The first lane's count is s2 when the loop leaves; every
/// lane stores it.
fn first_lane_loop() -> NativeProgram {
    let mut c = Code::default();
    c.a.vop1("v_mov_b32", 1, int(0));
    c.vop2("v_lshlrev_b32", 5, int(2), 0);
    c.vopc("v_cmp_le_u32", sgpr(0), 0); // s0 <= t
    c.a.sop1("s_mov_b64", EXEC, sgpr(VCC));
    c.vopc("v_cmp_gt_u32", sgpr(1), 0); // s1 > t
    c.a.sop2("s_and_b64", EXEC, sgpr(EXEC), sgpr(VCC));
    c.a.sop1("s_mov_b64", 12, sgpr(EXEC));
    c.label("header");
    c.a.vop1("v_readfirstlane_b32", 16, vgpr(1));
    c.vop2("v_add_nc_u32", 1, int(1), 1);
    c.a.sop2("s_and_b32", 17, sgpr(16), int(1));
    c.a.sopc("s_cmp_eq_u32", sgpr(17), int(0));
    c.branch("s_cbranch_scc1", "wide");
    c.vopc("v_cmp_gt_u32", sgpr(3), 0); // s3 > t
    c.a.sop2("s_and_b64", EXEC, sgpr(12), sgpr(VCC));
    c.a.sopc("s_cmp_lt_u32", sgpr(16), sgpr(2));
    c.branch("s_branch", "join");
    c.label("wide");
    c.a.sop1("s_mov_b64", EXEC, sgpr(12));
    c.a.sopc("s_cmp_lt_u32", sgpr(16), sgpr(2));
    c.label("join");
    c.branch("s_cbranch_scc1", "header");
    c.a.sop1("s_mov_b64", EXEC, int(-1));
    c.a.vop1("v_mov_b32", 3, sgpr(16));
    c.store(3, 5, 0);
    native(&c.words(), 64, 0)
}

/// (Darner `emit/folded_join_tests.rs`) The fold reads EXEC as a number at the first-lane read, so the header's EXEC join is
/// read; the join of EXEC it takes over the back edge must be read with it. Left unread,
/// that join came out as zero in DXIL ("no lane in the lower half" from the second
/// iteration on: the read took a lane that does not count, and the loop ran to its limit).
#[test]
fn a_folded_loop_header_reads_the_mask_join_on_its_back_edge() {
    let native = first_lane_loop();
    let (f, _) = crate::fold::fold(&native).unwrap_or_else(|(at, why)| panic!("fold at {at:#x}: {why}"));
    let p = crate::spill::build(&f).expect("ir::build");
    let st = structure::structure(&p).expect("structure");

    let is_mask = |v: &crate::ir::Value| st.masks.contains_key(v) || st.highs.contains_key(v);
    let phi_of = |v: crate::ir::Value| {
        p.blocks.iter().enumerate().find_map(|(b, block)| block.phis.iter().any(|phi| phi.value == v).then_some(b))
    };
    let readers = |v: crate::ir::Value| {
        let by_phis = p.blocks.iter().flat_map(|b| &b.phis).filter(|phi| phi.args.contains(&v)).count();
        let by_insts = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.reads.iter().any(|r| r.1 == v)).count();
        by_phis + by_insts
    };
    let chain = p.blocks.iter().enumerate().any(|(h, header)| {
        header.preds.iter().enumerate().any(|(n, &latch)| {
            latch >= h
                && header.phis.iter().any(|phi| {
                    let arg = phi.args[n];
                    is_mask(&phi.value) && is_mask(&arg) && phi_of(arg) == Some(latch) && readers(arg) == 1
                })
        })
    });
    assert!(chain, "a loop header's mask join whose back edge brings a mask join only it reads");
    // (Darner also reads the lowered module's back-edge constants; larp has no such census:
    // `a_folded_first_lane_loop_counts_through_a_mask_join_on_its_back_edge` runs it.)
    let _ = lowered(&f, &p, &st);
}

/// larp keeps VGPRs below 256 ([`crate::ir::MAX_VGPRS`]): a program of 127 VGPRs folds (its
/// twins and the rewrite's two temporaries end at v255), one of 128 is left to the other
/// forms. (Darner names VGPRs up to 512 and folds 210.)
#[test]
fn programs_of_more_than_127_vgprs_are_left_to_the_other_forms() {
    let mut c = Code::default();
    c.a.vop1("v_mov_b32", 120, vgpr(0));
    c.vop2("v_add_nc_u32", 121, Src::Lit(1000), 120); // 1000 + t
    c.a.vop3("v_readlane_b32", 12, 0, &[vgpr(121), int(40)]); // 1040
    c.a.vop3("v_writelane_b32", 121, 0, &[sgpr(12), int(50)]); // lane 50 = 1040
    c.vop2("v_lshlrev_b32", 5, int(3), 0);
    c.a.vop1("v_mov_b32", 6, sgpr(12));
    c.store(121, 5, 0);
    c.store(6, 5, 4);
    let words = c.words();
    let mut n = native(&words, 64, 0);
    n.vgprs = 128;
    assert!(crate::fold::fold(&n).is_err(), "128 VGPRs: the twins would pass v255");
    n.vgprs = 127;
    let (f, _) = crate::fold::fold(&n).unwrap_or_else(|(at, why)| panic!("fold at {at:#x}: {why}"));
    assert_eq!(f.vgprs, 256);
    assert!(!crate::fold::vgpr_bases(&f.code).is_empty(), "the upper halves name their twins through bases");
    let shader = folded(&n);
    let Some(out) = run(&shader, &[], 64 * 2) else { return };
    check(&out, 64, 2, |t, j| if j == 0 { if t == 50 { 1040 } else { 1000 + t as u32 } } else { 1040 }, &["v121", "readlane 40"]);
}

/// `LARP_WAVE_FOLDED`, `LARP_EXACT_LDS`, and fold lists change what a program translates to:
/// the shader cache keys on them.
#[test]
fn the_fold_switches_are_part_of_the_translation() {
    for s in ["LARP_EXACT_LDS", "LARP_WAVE_FOLDED", "LARP_WAVE_FOLDED_ONLY", "LARP_WAVE_FOLDED_SKIP"] {
        assert!(crate::SWITCHES.contains(&s), "{s}");
    }
}

/// `lower::with_exact_lds` emits ordered LDS barriers (`lds_meetings`) on folded wave64
/// compute programs with LDS, while `super::folded` without `LARP_EXACT_LDS=1` leaves `[0, 0]`.
#[test]
fn folded_lds_with_exact_lds_emits_ordered_barriers() {
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 4, int(2), 0); // byte offset = lane * 4
    c.ds("ds_write_b32", 0, 4, 0);
    c.vop2("v_xor_b32", 5, int(1), 0);
    c.vop2("v_lshlrev_b32", 5, int(2), 5);
    c.ds("ds_read_b32", 6, 5, 0);
    c.store(6, 4, 0);
    let words = c.words();
    let n = native(&words, 64, 16);
    let (f, _) = crate::fold::fold(&n).expect("fold");
    let p = crate::spill::build(&f).expect("spill");
    let st = structure::structure(&p).expect("structure");
    let plain = lowered(&f, &p, &st);
    let exact = super::lower::with_exact_lds(|| lowered(&f, &p, &st));
    assert_eq!(plain.lds_meetings, [0, 0]);
    assert!(exact.lds_meetings[0] >= 4, "expected ordered LDS barriers, got {:?}", exact.lds_meetings);
}
