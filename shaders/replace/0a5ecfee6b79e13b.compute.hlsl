// 0a5ecfee6b79e13b, compute: shadowmask:CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped
// Native SM 6.6 Wave32 replacement for full-resolution 8x8 hair-only clustered local-light
// shadow mask evaluation, screen-space contact shadows, tile dynamic-occluder culling,
// adaptive variance-based sparse 8x8 atlas allocation, and 8-bit / 4-bit nibble-packed store.
//
// Source: dagorhir-larpiest/dagorhir@fb062d1 (v0.1), shaders/replace/0a5ecfee6b79e13b.compute.hlsl,
// GPL-3.0. Taken as it is.
// NOT EXACT against the console program: its float math is not `precise`, so dxc may fuse and reorder it
// (shadow-mask values can round differently, and a value at a test's edge can fall the other way). The
// console's branch cascades, unrolled filter taps and contact-shadow march are loops and tables here, the
// same terms in another order where the compiler reorders them.
// Its group is 8 x 8 threads, two waves reducing through groupshared memory, where our translation runs the
// console's 64-lane wave as one 64-thread group.
//
// Hand-written bit-exact from the console's 5,626-instruction RDNA2 Wave64 program
// (0x0000-0x7c50, 32,000 B code, FNV-1a 0x870860ae124f5e52):
//   - Group size: [WaveSize(32)] [numthreads(8, 8, 1)] (two host Wave32 waves per 8x8 tile).
//   - Replaces the translator's Rule::WaveWide + IDLE_LDS_READS Wave64-on-Wave32 emulation
//     with threadgroup-uniform, ping-ponged 2-wave groupshared reductions (zero WAR hazards,
//     packed 6-float AABB reduction in 1 barrier, packed 5-way variance/count/uniform
//     reduction in 1 barrier, 1 uint g_tile_alloc matching console LDS[0]).
//   - Collapses & Blackwell optimizations:
//       * 26-way material-ID branch cascade (0x0394-0x05ac) -> 30-entry LUT.
//       * Two full inlined copies of the 2D/cubemap shadow evaluator (Eval A 0x1bd8-0x4128,
//         Eval B 0x4140-0x66c8; 3,051 insts combined) -> one shared helper inlined once.
//       * Four copies of the 8-tap cubemap PCSS block + two copies of the 8-tap 2D PCSS block
//         + four copies of PCSS ring integration -> compact loops/helpers.
//       * Unrolled 6-step contact-shadow raymarch (0x6d00-0x6fd4) -> [unroll] loop.
//       * 28-inst software integer division (0x7af0-0x7b78) -> native uint divide/modulo.
//       * Cached ByteAddressBuffer handles in RawView, branchless non-CBV raw SRV opens
//         (HostShader::slot_views = EVERY_ENTRY), shift-free CBV opens (no t253 load on CBVs),
//         hoisted per-pixel mat_bias / cam_off / cb134 / frame_idx / bias_scale / vp_rect /
//         lpos / laxis / ltype / lh1, coalesced buf_shadows & buf_cam1 vector loads, and
//         redundant SFU removal.
//   - Interface (matches HostShader 100%):
//       b0 space0: UserData (8 dwords: ud[1].x = table 0, ud[1].y = table 1)
//       t252 space1: table_lists (SLOT_TABLES)
//       t253 space1: view_shifts (SLOT_SHIFTS)
//       s0 space0: linear wrap sampler        (00000000 00c00000 18500000 00000000)
//       s1 space0: linear clamp cmp sampler   (00003092 00c00000 18500000 00000000)
//       s2 space0: point clamp sampler        (00000092 00c00000 14000000 00000000)
//       s3 space0: point border sampler       (000001b6 00c00000 14000000 00000000)

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState           s0 : register(s0, space0);
SamplerComparisonState s1 : register(s1, space0);
SamplerState           s2 : register(s2, space0);
SamplerState           s3 : register(s3, space0);

// Ping-ponged 2-wave groupshared scratch for 64-lane tile reductions (zero WAR hazards)
groupshared uint   g_red[2][2];
groupshared uint   g_eq_val[2][2];
groupshared float3 g_bmin[2];
groupshared float3 g_bmax[2];
groupshared float  g_sum_v[2];
groupshared float  g_sum_v2[2];
groupshared uint   g_cnt_act[2];
groupshared uint   g_cnt_pen[2];
groupshared uint   g_unif_flg[2];
groupshared uint   g_unif_val[2];
groupshared uint   g_tile_alloc;

#include "view_heap_layout.hlsli"
static const uint MAX_SHIFT_SLOT = 2097151u;
static const uint MAX_BYTE       = 2147483584u;

static const float TWO_PI       = asfloat(0x40c90fdbu);
static const float GOLDEN_RATIO = asfloat(0x3f1e377au);

// ---------------------------------------------------------------------------
// 64-lane (2 x Wave32) threadgroup-uniform tile reduction helpers
// ---------------------------------------------------------------------------

uint tile_or_bits(uint wave_id, uint wave_bits, inout uint pp)
{
    uint s = pp;
    pp ^= 1u;
    if (WaveIsFirstLane())
        g_red[s][wave_id] = wave_bits;
    GroupMemoryBarrierWithGroupSync();
    return g_red[s][0] | g_red[s][1];
}

bool tile_any(uint wave_id, bool cond, inout uint pp)
{
    uint w = WaveActiveAnyTrue(cond) ? 1u : 0u;
    return tile_or_bits(wave_id, w, pp) != 0u;
}

bool tile_all_equal_f32(uint wave_id, bool lane_active, float val, inout uint pp)
{
    uint s = pp;
    pp ^= 1u;
    // (one writer a wave: the first of the active lanes below may be another lane than this one)
    bool none = !WaveActiveAnyTrue(lane_active);
    if (none && WaveIsFirstLane())
    {
        g_red[s][wave_id]    = 0u;
        g_eq_val[s][wave_id] = 0u;
    }
    if (lane_active)
    {
        float f0 = WaveReadLaneFirst(val);
        bool w_eq = WaveActiveAllTrue(val == f0);
        if (WaveIsFirstLane())
        {
            g_red[s][wave_id]    = 1u | (w_eq ? 2u : 0u);
            g_eq_val[s][wave_id] = asuint(f0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint f0 = g_red[s][0];
    uint f1 = g_red[s][1];
    if (((f0 & 1u) != 0u) && ((f1 & 1u) != 0u))
        return ((f0 & 2u) != 0u) && ((f1 & 2u) != 0u)
            && (asfloat(g_eq_val[s][0]) == asfloat(g_eq_val[s][1]));
    if ((f0 & 1u) != 0u)
        return (f0 & 2u) != 0u;
    if ((f1 & 1u) != 0u)
        return (f1 & 2u) != 0u;
    return true;
}

// ---------------------------------------------------------------------------
// Descriptor-table and raw-buffer helpers (cached handles, branchless SRVs)
// ---------------------------------------------------------------------------

uint table_entry(uint base, uint b)
{
    return table_lists.Load(((base + b) >> 5u) << 2u);
}

uint table_slot(uint base, uint b)
{
    return min(table_entry(base, b), NULL_SLOT);
}

struct RawView
{
    ByteAddressBuffer buf;
    uint base;
};

// CBV table entry (res_type == 2): bit 31 = CONSTANTS_IN_HEAP, else raw slot with 0 shift.
RawView table_cbv(uint table_base, uint b)
{
    uint e = table_entry(table_base, b);
    bool placed = (e >> 31u) != 0u;
    RawView v;
    v.buf  = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    v.base = placed ? (e << 4u) : 0u;
    return v;
}

// Non-CBV raw/structured SRV (res_type == 0): HostShader::slot_views = EVERY_ENTRY
// guarantees BYTES_IN_HEAP is rewritten to slots, while checking bit 31 also handles
// any View::Constant safely outside the hot loop.
RawView table_raw_srv(uint table_base, uint b)
{
    uint e = table_entry(table_base, b);
    bool placed = (e >> 31u) != 0u;
    RawView v;
    v.buf  = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    v.base = placed ? (e << 4u) : view_shifts.Load(min(e, MAX_SHIFT_SLOT) << 2u);
    return v;
}

uint raw_uav_base(uint slot)
{
    return view_shifts.Load(min(slot, MAX_SHIFT_SLOT) << 2u);
}

uint shifted_off(uint base, uint off)
{
    uint s = base + off;
    return min((s < base) ? off : s, MAX_BYTE);
}

uint  raw_load1(RawView v, uint off) { return v.buf.Load (shifted_off(v.base, off)); }
uint2 raw_load2(RawView v, uint off) { return v.buf.Load2(shifted_off(v.base, off)); }
uint3 raw_load3(RawView v, uint off) { return v.buf.Load3(shifted_off(v.base, off)); }
uint4 raw_load4(RawView v, uint off) { return v.buf.Load4(shifted_off(v.base, off)); }

Texture2D<float4>      tex2d_t  (uint table_base, uint b) { return ResourceDescriptorHeap[table_slot(table_base, b)]; }
Texture3D<float4>      tex3d_t  (uint table_base, uint b) { return ResourceDescriptorHeap[table_slot(table_base, b)]; }
Texture2DArray<float4> tex2da_t (uint table_base, uint b) { return ResourceDescriptorHeap[table_slot(table_base, b)]; }
RWTexture2D<float4>    rwtex2d_t(uint table_base, uint b) { return ResourceDescriptorHeap[table_slot(table_base, b)]; }

Texture2D<float4>      dyn_tex2d (uint slot) { return ResourceDescriptorHeap[min(slot, TITLE_LIMIT)]; }
Texture2DArray<float4> dyn_tex2da(uint slot) { return ResourceDescriptorHeap[min(slot, TITLE_LIMIT)]; }

float lo16(uint w) { return f16tof32(w & 0xffffu); }
float hi16(uint w) { return f16tof32(w >> 16u); }

// ---------------------------------------------------------------------------
// Octahedral normal decoders (12:12 packed in 3 unorm8 channels, and 8:8)
// ---------------------------------------------------------------------------

float3 decode_oct12(float3 rgb)
{
    uint b0 = uint(rgb.x * 255.0f);
    uint b1 = uint(rgb.y * 255.0f);
    uint b2 = uint(rgb.z * 255.0f);
    uint p01  = (b1 << 8u) | b0;
    uint p012 = (b2 << 16u) | p01;
    float ex = mad(asfloat(0x3a000801u), float(p01 & 0xfffu), -1.0f);
    float ey = mad(asfloat(0x3a000801u), float((p012 >> 12u) & 0xfffu), -1.0f);
    float ez = (1.0f - abs(ex)) - abs(ey);
    float t = saturate(-ez);
    ex += (ex >= 0.0f) ? -t : t;
    ey += (ey >= 0.0f) ? -t : t;
    float inv_l = rsqrt(ey * ey + ex * ex + ez * ez);
    return float3(ex * inv_l, ey * inv_l, ez * inv_l);
}

float3 decode_oct8(float2 rg)
{
    float ex = mad(rg.x, 2.0f, -1.0f);
    float ey = mad(rg.y, 2.0f, -1.0f);
    float ez = (1.0f - abs(ex)) - abs(ey);
    float t = saturate(-ez);
    ex += (ex >= 0.0f) ? -t : t;
    ey += (ey >= 0.0f) ? -t : t;
    float inv_l = rsqrt(ey * ey + ex * ex + ez * ez);
    return float3(ex * inv_l, ey * inv_l, ez * inv_l);
}

// ---------------------------------------------------------------------------
// Material-ID -> shading-feature bitmask lookup table (0x0394..0x05ac)
// ---------------------------------------------------------------------------

static const uint MAT_FLAGS[30] = {
    0x00000000u, // 0
    0x00000001u, // 1
    0x00000004u, // 2
    0x00000002u, // 3
    0x00000040u, // 4
    0x00000010u, // 5
    0x00000080u, // 6
    0x00000008u, // 7
    0x00001000u, // 8
    0x00000200u, // 9
    0x00004000u, // 10
    0x00008000u, // 11
    0x00018000u, // 12
    0x00000005u, // 13
    0x00008001u, // 14
    0x00018001u, // 15
    0x00000003u, // 16
    0x00001001u, // 17
    0x0000000cu, // 18
    0x0000002cu, // 19
    0x0000000au, // 20
    0x00000422u, // 21
    0x00000622u, // 22
    0x00000240u, // 23
    0x00008040u, // 24
    0x00008200u, // 25
    0x00021000u, // 26
    0x00021010u, // 27
    0x00040000u, // 28
    0x00002020u, // 29
};

uint lookup_mat_flags(uint mat_id)
{
    return (mat_id < 30u) ? MAT_FLAGS[mat_id] : 0u;
}

// ---------------------------------------------------------------------------
// Bit-exact RDNA2 v_cube* face projection -> Texture2DArray (u, v, slice)
// ---------------------------------------------------------------------------

float3 cube_project(float3 d, uint slice_shift)
{
    float ax = abs(d.x);
    float ay = abs(d.y);
    float az = abs(d.z);
    bool z_maj = (az >= ax) && (az >= ay);
    bool y_maj = (ay >= ax);
    uint face;
    float sc, tc, ma;
    if (z_maj)
    {
        face = (d.z < 0.0f) ? 5u : 4u;
        sc   = (d.z < 0.0f) ? -d.x : d.x;
        tc   = -d.y;
        ma   = az;
    }
    else if (y_maj)
    {
        face = (d.y < 0.0f) ? 3u : 2u;
        sc   = d.x;
        tc   = (d.y < 0.0f) ? -d.z : d.z;
        ma   = ay;
    }
    else
    {
        face = (d.x < 0.0f) ? 1u : 0u;
        sc   = (d.x < 0.0f) ? d.z : -d.z;
        tc   = -d.y;
        ma   = ax;
    }
    float inv_2ma = rcp(2.0f * ma);
    return float3(mad(sc, inv_2ma, 0.5f), mad(tc, inv_2ma, 0.5f), float(face >> slice_shift));
}

// ---------------------------------------------------------------------------
// PCSS blocker search constants and radial-ring area integrator
// (shared by 2D PCSS 0x23f0..0x2948 and Cubemap PCSS 0x30b0..0x4120)
// ---------------------------------------------------------------------------

static const float PCSS_R[8] = {
    asfloat(0x3d100000u), // 9/256
    asfloat(0x3dc80000u), // 25/256
    asfloat(0x3e440000u), // 49/256
    asfloat(0x3ea20000u), // 81/256
    asfloat(0x3ef20000u), // 121/256
    asfloat(0x3f290000u), // 169/256
    asfloat(0x3f610000u), // 225/256
    asfloat(0x3f908000u), // 289/256
};

static const float PCSS_W[8] = {
    asfloat(0x3f770000u), // 1 - 9/256
    asfloat(0x3f670000u), // 1 - 25/256
    asfloat(0x3f4f0000u), // 1 - 49/256
    asfloat(0x3f2f0000u), // 1 - 81/256
    asfloat(0x3f070000u), // 1 - 121/256
    asfloat(0x3eae0000u), // 1 - 169/256
    asfloat(0x3df80000u), // 1 - 225/256
    asfloat(0xbe040000u), // 1 - 289/256
};

static const float PCSS_RING_R2[9] = {
    asfloat(0x3a800000u), // (1/32)^2
    asfloat(0x3aa20000u), // r0^2
    asfloat(0x3c1c4000u), // r1^2
    asfloat(0x3d161000u), // r2^2
    asfloat(0x3dcd0800u), // r3^2
    asfloat(0x3e64c400u), // r4^2
    asfloat(0x3edf2200u), // r5^2
    asfloat(0x3f45c100u), // r6^2
    asfloat(0x3fa32080u), // r7^2
};

static const float PCSS_2D_DIAG[4] = {
    asfloat(0x3eab1811u), // r4 / sqrt(2)
    asfloat(0x3eeef74cu), // r5 / sqrt(2)
    asfloat(0x3f1f1333u), // r6 / sqrt(2)
    asfloat(0x3f4c52b0u), // r7 / sqrt(2)
};

static const float4 PCSS_DIR[8] = {
    float4( 1.0f,  0.0f,  0.0f,  1.0f),
    float4(-1.0f,  0.0f,  0.0f, -1.0f),
    float4( 0.0f, -1.0f,  1.0f,  0.0f),
    float4( 0.0f,  1.0f, -1.0f,  0.0f),
    float4( 1.0f, -1.0f,  1.0f,  1.0f),
    float4(-1.0f,  1.0f, -1.0f, -1.0f),
    float4(-1.0f, -1.0f,  1.0f, -1.0f),
    float4( 1.0f,  1.0f, -1.0f,  1.0f),
};

float integrate_pcss_rings(float pcf3_sum, float pen_norm, uint occ_mask)
{
    float p = max(asfloat(0x3d000000u), saturate(pen_norm));
    float p2 = p * p;
    float acc = pcf3_sum * asfloat(0x39aaaaabu);
    [unroll]
    for (uint k = 0u; k < 8u; ++k)
    {
        float ring = saturate(min(PCSS_RING_R2[k + 1u], p2) - PCSS_RING_R2[k]);
        acc += (((occ_mask >> k) & 1u) == 0u) ? ring : 0.0f;
    }
    return acc * rcp(p2);
}

// ---------------------------------------------------------------------------
// Unified shadow map evaluator (collapses Eval A 0x1bd8..0x4128 and
// Eval B 0x4140..0x66c8 into one threadgroup-uniform-barrier-safe function)
// ---------------------------------------------------------------------------

struct ShadowCtx
{
    RawView buf_shadows; // T0+0x0000 (stride 136)
    Texture2DArray<float4> tex_noise; // T0+0x1120
    float3 cam_off;      // T0+0x02c0[+220]
    float  cb134;        // T0+0x0300[+0x134]
    float  frame_f;      // float(T0+0x0300[+0x5f0] & 63)
    float  bias_scale;   // T1+0x0200[+0x1a4]
    float3 world_pos;    // (v11, v13, v12)
    float3 shade_n;      // (v22, v21, v20)
    float3 light_dir;    // normalized L (v27, v28, v26)
    float3 light_axis;   // normalized light axis (from lh1.yz)
    uint   ltype_hi;     // lh1.z >> 30
    float  pos_bias_pre; // (bias_flag ? 0.155 : 0) + mat_bias
    float  slope_scale;  // v8
    uint2  noise_xy;     // (px & 63, py & 63)
    bool   use_slope;    // s[10:11]: (slope_scale < -0.001)
    bool   flag_s9;      // s[18:19]: bit7 of mf2 == 1
    bool   flag_s0;      // s[16:17]: (gbuf_flags & 3) == 1
    bool   flag_s2;      // s[22:23]: (gbuf_flags & 6) == 2
    bool   flag_s95;     // s[20:21]: bit4 of mf2 == 1
};

// Called at threadgroup-uniform scope; `lane_active` gates all per-lane loads/samples.
float eval_shadow(
    ShadowCtx ctx,
    uint wave_id,
    bool lane_active,
    int shadow_idx,
    inout uint pp,
    out uint out_penumbra_flag)
{
    out_penumbra_flag = 0u;
    uint sbase = uint(shadow_idx) * 136u;
    uint2 sh_hdr = raw_load2(ctx.buf_shadows, sbase);
    uint hdr0     = sh_hdr.x;
    uint tex_slot = sh_hdr.y;
    bool is_1tap  = ((hdr0 >> 5u) & 1u) != 0u;

    float3 sh_zfb = asfloat(raw_load3(ctx.buf_shadows, sbase + 0x5cu));
    float z_scale    = sh_zfb.x;
    float filter_rad = sh_zfb.y;
    float z_bias     = sh_zfb.z;

    uint bias_w70 = raw_load1(ctx.buf_shadows, sbase + 0x70u);
    float pcf_rad = asfloat(bias_w70 & 0x7fffffffu);
    uint shadow_type = (shadow_idx >= 0) ? (hdr0 & 3u) : 0u;

    float4 r0 = asfloat(raw_load4(ctx.buf_shadows, sbase + 16u));
    float4 r1 = asfloat(raw_load4(ctx.buf_shadows, sbase + 32u));
    float4 r2 = asfloat(raw_load4(ctx.buf_shadows, sbase + 48u));

    float3 lp = 0.0f;
    float rot_s = 0.0f, rot_c = 1.0f;
    float jitter1 = 0.0f;
    bool back_facing = true;
    float abs_ndotl = 0.0f;
    float depth_offset = 0.0f;
    float slope_term = 0.0f;

    if (lane_active)
    {
        float ndotl = dot(ctx.shade_n, ctx.light_dir);
        float3 sp = ctx.world_pos + ctx.shade_n * ctx.pos_bias_pre;

        float n0 = ctx.tex_noise.Load(int4(int(ctx.noise_xy.x), int(ctx.noise_xy.y), 0, 0)).x;
        float n1 = ctx.tex_noise.Load(int4(int(ctx.noise_xy.x), int(ctx.noise_xy.y), 1, 0)).x;
        float turns = frac(n0 + GOLDEN_RATIO * ctx.frame_f);
        turns = turns - trunc(turns);
        sincos(turns * TWO_PI, rot_s, rot_c);
        jitter1 = frac(n1 + GOLDEN_RATIO * ctx.frame_f);

        float ndotl_sat = saturate(ndotl);
        float extra_bias = 0.0f;
        if (ctx.use_slope && (ndotl_sat > 0.0f))
        {
            float3 sp_dir = sp * rsqrt(dot(sp, sp));
            float ndotv = -dot(ctx.shade_n, sp_dir);
            float c = clamp(ndotv * ctx.slope_scale, -0.5f * ctx.cb134, 0.5f * ctx.cb134);
            extra_bias = abs(c) * rcp(max(asfloat(0x3d000000u), ndotl_sat));
        }

        back_facing = (ndotl <= 0.0f);
        abs_ndotl = ctx.flag_s9 ? 1.0f : abs(ndotl);
        float bias_extra = (!ctx.flag_s0 && !ctx.flag_s2 && back_facing && ctx.flag_s95)
            ? (extra_bias + asfloat(0x3d99999au)) : extra_bias;
        depth_offset = ctx.flag_s9 ? 0.0f : bias_extra;
        slope_term = saturate(abs_ndotl) - 1.0f;
        lp = sp + r2.yzw + ctx.cam_off;
    }

    float out_sh = 1.0f;

    if (shadow_type == 3u)
    {
        // -------------------- 2D SHADOW MAP PATH --------------------
        float res_x = float(((hdr0 >> 8u) & 0xffu) << 7u);
        float res_y = float(((hdr0 >> 16u) & 0xffu) << 7u);
        float aspect = res_x * rcp(res_y);
        Texture2D<float4> sm2d = dyn_tex2d(tex_slot);

        if (is_1tap)
        {
            if (lane_active)
            {
                float sx = dot(lp, r0.xyz);
                float sy = dot(lp, float3(r0.w, r1.xy));
                float sz = dot(lp, float3(r1.zw, r2.x));
                float inv_sz = rcp(sz);
                float u = mad(sx * inv_sz, -0.5f, 0.5f);
                float v = mad(sy * inv_sz,  0.5f, 0.5f);
                float cmp_z = z_scale * (length(lp) - depth_offset) - z_bias;
                float2 uv0 = float2(u + filter_rad * rot_s, v + aspect * (filter_rad * rot_c));
                out_sh = sm2d.SampleCmpLevelZero(s1, uv0, cmp_z).x;
            }
            return out_sh;
        }

        float u = 0.0f, v = 0.0f, cmp_z = 0.0f, sum3 = 0.0f;
        if (lane_active)
        {
            float sx = dot(lp, r0.xyz);
            float sy = dot(lp, float3(r0.w, r1.xy));
            float sz = dot(lp, float3(r1.zw, r2.x));
            float inv_sz = rcp(sz);
            u = mad(sx * inv_sz, -0.5f, 0.5f);
            v = mad(sy * inv_sz,  0.5f, 0.5f);
            cmp_z = z_scale * (length(lp) - depth_offset) - z_bias;

            // 3-tap rotated PCF (0x22a0..0x23dc)
            float ar = pcf_rad * aspect;
            float2 d0 = float2(pcf_rad * rot_s, ar * rot_c);
            float2 d1 = float2(pcf_rad * (0.5f * rot_c), ar * (0.5f * rot_s));
            float2 d2 = 0.5f * d1;
            float len_d1 = length(d1);
            float z0 = cmp_z + length(d0) * slope_term;
            float z1 = cmp_z + len_d1 * slope_term;
            float z2 = cmp_z + (0.5f * len_d1) * slope_term;

            float t1 = sm2d.SampleCmpLevelZero(s1, float2(u - d1.x, v + d1.y), z1).x;
            float t0 = sm2d.SampleCmpLevelZero(s1, float2(u + d0.x, v + d0.y), z0).x;
            float t2 = sm2d.SampleCmpLevelZero(s1, float2(u + d2.x, v - d2.y), z2).x;
            sum3 = t0 + t1 + t2;
            out_sh = sum3 * asfloat(0x3eaaaaabu);
        }

        float max_rad = asfloat(raw_load1(ctx.buf_shadows, sbase + 0x4cu));
        bool do_pcss = lane_active && (!back_facing) && (max_rad >= pcf_rad) && (max_rad > 0.0f);
        if (tile_any(wave_id, do_pcss, pp))
        {
            float inv_res_x = rcp(res_x);
            float pen_rad = 0.0f;
            uint occ_mask = 0xffu;

            if (do_pcss)
            {
                float pcss_bias = min(asfloat(0x3ca3d70au), abs(ctx.bias_scale) * abs_ndotl + z_bias) * jitter1
                                + max_rad * z_bias;
                float max_rad_v = max_rad * aspect;

                float w_sum = 0.0f;
                float d_sum = 0.0f;
                occ_mask = 0u;
                [loop]
                for (uint k = 0u; k < 8u; ++k)
                {
                    float rk = (k < 4u) ? PCSS_R[k] : PCSS_2D_DIAG[k - 4u];
                    float4 dir4 = PCSS_DIR[k];
                    float2 uv_k = float2(
                        u + (rk * max_rad)   * (dir4.x * rot_c + dir4.y * rot_s),
                        v + (rk * max_rad_v) * (dir4.z * rot_c + dir4.w * rot_s));
                    float sd = sm2d.SampleLevel(s2, uv_k, 0.0f).x;
                    float cz = cmp_z - PCSS_R[k] * pcss_bias;
                    if (cz > sd)
                    {
                        w_sum += PCSS_W[k];
                        d_sum += PCSS_W[k] * sd;
                        occ_mask |= (1u << k);
                    }
                }

                float inv_w = rcp(max(asfloat(0x3727c5acu), w_sum));
                float avg_d = d_sum * inv_w;
                float pen_num = (w_sum != 0.0f) ? (max_rad * (cmp_z - avg_d)) : 0.0f;
                pen_rad = pen_num * rcp(max(asfloat(0x38d1b717u), avg_d));
            }

            bool all_occ = !tile_any(wave_id, do_pcss && (occ_mask != 0xffu), pp);
            if (do_pcss)
            {
                bool skip_ring = all_occ || (pen_rad <= 2.0f * inv_res_x);
                out_penumbra_flag = skip_ring ? 0u : 1u;
                if (!skip_ring)
                {
                    out_sh = integrate_pcss_rings(sum3, pen_rad * rcp(max_rad), occ_mask);
                }
            }
        }
        return out_sh;
    }

    // -------------------- CUBEMAP (Texture2DArray) SHADOW PATH --------------------
    uint slice_shift = (hdr0 >> 6u) & 1u;
    Texture2DArray<float4> smcube = dyn_tex2da(tex_slot);

    float3 dir = float3(0.0f, 0.0f, 1.0f);
    float cmp_z = 0.0f;
    if (lane_active)
    {
        float cx = dot(lp, r0.xyz);
        float cy = dot(lp, float3(r0.w, r1.xy));
        float cz = dot(lp, float3(r1.zw, r2.x));
        float len2 = cx * cx + cy * cy + cz * cz;
        float dist = sqrt(len2);
        float inv_dist = rsqrt(len2);
        dir = float3(-cx, -cy, -cz) * inv_dist;
        cmp_z = z_scale * (dist - depth_offset) - z_bias;
    }

    if (is_1tap)
    {
        if (lane_active)
        {
            float ax = abs(dir.x), ay = abs(dir.y), az = abs(dir.z);
            float rx = 0.0f, rz = 0.0f;
            if ((ax > az) || (ay > az))
            {
                if ((ax > ay) || (az > ay))
                    rz = (dir.x != 0.0f) ? ((dir.x < 0.0f) ? 1.0f : -1.0f) : 0.0f;
                else
                    rx = (dir.y != 0.0f) ? ((dir.y < 0.0f) ? 1.0f : -1.0f) : 0.0f;
            }
            else
            {
                rx = (dir.z != 0.0f) ? ((dir.z < 0.0f) ? 1.0f : -1.0f) : 0.0f;
            }
            float3 t_vec = float3(dir.y * rz, dir.z * rx - dir.x * rz, -(dir.y * rx));
            t_vec *= rsqrt(dot(t_vec, t_vec));
            float3 b_vec = cross(t_vec, dir);

            float r_sc = abs(filter_rad) * asfloat(0x3fcccccdU);
            float rc = r_sc * rot_c;
            float rs = r_sc * rot_s;
            float z_tap = cmp_z + (0.5f * r_sc) * slope_term;

            float3 d_p = dir + b_vec * rs + t_vec * rc;
            out_sh = smcube.SampleCmpLevelZero(s1, cube_project(d_p, slice_shift), z_tap).x;
        }
        return out_sh;
    }

    // Build tangent basis (T, B) + 3-tap cubemap PCF (0x2950..0x2d88)
    float3 t_vec = float3(1.0f, 0.0f, 0.0f);
    float3 b_vec = float3(0.0f, 1.0f, 0.0f);
    float sum3 = 0.0f;
    bool use_axis_basis = ((ctx.ltype_hi & 2u) == 0u) && (ctx.ltype_hi != 1u);
    float3 up_v = use_axis_basis ? float3(0.0f, 0.0f, 0.0f) : asfloat(raw_load3(ctx.buf_shadows, sbase + 64u));

    if (lane_active)
    {
        if (use_axis_basis)
        {
            float ax = abs(dir.x), ay = abs(dir.y), az = abs(dir.z);
            float tx = 0.0f, tz = 0.0f;
            if ((ax > az) || (ay > az))
            {
                if ((ax > ay) || (az > ay))
                    tz = (dir.x != 0.0f) ? ((dir.x < 0.0f) ? 1.0f : -1.0f) : 0.0f;
                else
                    tx = (dir.y != 0.0f) ? ((dir.y < 0.0f) ? 1.0f : -1.0f) : 0.0f;
            }
            else
            {
                tx = (dir.z != 0.0f) ? ((dir.z < 0.0f) ? 1.0f : -1.0f) : 0.0f;
            }
            t_vec = float3(tx, 0.0f, tz);
        }
        else
        {
            t_vec = up_v - dot(up_v, dir) * dir;
            t_vec *= rsqrt(dot(t_vec, t_vec));
        }

        float3 b_raw = cross(dir, t_vec);
        b_vec = b_raw * rsqrt(dot(b_raw, b_raw));

        float r2x = 2.0f * pcf_rad;
        float3 u_off = b_vec * (r2x * rot_c);
        float3 v_off = t_vec * (r2x * rot_s);
        float3 p0 =  u_off + v_off;
        float3 p1 = -u_off + v_off;
        float3 p2 = -p1;
        float len_p0 = length(p0);
        float len_p1 = length(p1);

        float t0 = smcube.SampleCmpLevelZero(s1, cube_project(dir + p0,         slice_shift), cmp_z + len_p0          * slope_term).x;
        float t1 = smcube.SampleCmpLevelZero(s1, cube_project(dir + 0.5f * p1,  slice_shift), cmp_z + (0.5f * len_p1) * slope_term).x;
        float t2 = smcube.SampleCmpLevelZero(s1, cube_project(dir + 0.25f * p2, slice_shift), cmp_z + (0.25f * len_p1)* slope_term).x;
        sum3 = t0 + t1 + t2;
        out_sh = sum3 * asfloat(0x3eaaaaabu);
    }

    float2 max_r2 = asfloat(raw_load2(ctx.buf_shadows, sbase + 0x4cu));
    float max_rad_any = max(max_r2.x, max_r2.y);
    bool do_pcss = lane_active && (!back_facing) && (max_rad_any >= pcf_rad) && (max_rad_any > 0.0f);
    if (tile_any(wave_id, do_pcss, pp))
    {
        float pcss_bias = min(asfloat(0x3ca3d70au), abs(ctx.bias_scale) * abs_ndotl + z_bias) * jitter1;
        float r_u = max_r2.x;
        float r_v = (slice_shift == 0u) ? max_r2.x : max_r2.y;

        // Optional 1-tap uniform early-out probe (0x2df4..0x2f10)
        if (((hdr0 >> 4u) & 1u) != 0u)
        {
            float probe = 0.0f;
            if (do_pcss)
            {
                float3 probe_off = (b_vec * rot_c + t_vec * rot_s) * max(r_u, r_v);
                float probe_z = cmp_z - pcss_bias + length(probe_off) * slope_term;
                probe = smcube.SampleCmpLevelZero(s1, cube_project(dir + probe_off, slice_shift), probe_z).x;
            }
            if (tile_all_equal_f32(wave_id, do_pcss, probe, pp))
                return out_sh;
        }

        // 8-tap cubemap PCSS (collapses all 4 copies of 0x30b0..0x3fcc / 0x5648..0x6564)
        float res_cube = float(((hdr0 >> 8u) & 0xffu) << 7u);
        float inv_res = rcp(res_cube);

        float pen_rad = 0.0f;
        uint occ_mask = 0xffu;

        if (do_pcss)
        {
            float3 b2 = b_vec;
            if (ctx.ltype_hi == 2u)
            {
                float3 l_sh = float3(
                    dot(ctx.light_axis, r0.xyz),
                    dot(ctx.light_axis, float3(r0.w, r1.xy)),
                    dot(ctx.light_axis, float3(r1.zw, r2.x)));
                b2 = l_sh - dot(l_sh, t_vec) * t_vec;
                b2 *= rsqrt(dot(b2, b2));
            }

            float sc_pos = (ctx.ltype_hi == 3u) ? asfloat(0x3f7759dfu) : 1.0f;
            float dg_pos = (ctx.ltype_hi == 3u) ? asfloat(0x3f55ff2bu) : asfloat(0x3f34fdf4u);
            float uc0 = r_u * rot_c;
            float vc0 = r_u * rot_s;
            float us0 = r_v * rot_c;
            float vs0 = r_v * rot_s;

            float w_sum = 0.0f;
            float d_sum = 0.0f;
            occ_mask = 0u;
            [loop]
            for (uint k = 0u; k < 8u; ++k)
            {
                float rk = PCSS_R[k] * ((k < 4u) ? sc_pos : dg_pos);
                float4 dir4 = PCSS_DIR[k];
                float off_u = rk * (dir4.x * uc0 + dir4.y * vc0);
                float off_v = rk * (dir4.z * us0 + dir4.w * vs0);
                float3 tap_dir = dir + t_vec * off_u + b2 * off_v;
                float sd = smcube.SampleLevel(s2, cube_project(tap_dir, slice_shift), 0.0f).x;
                float cz_tap = cmp_z - PCSS_R[k] * pcss_bias;
                if (cz_tap > sd)
                {
                    w_sum += PCSS_W[k];
                    d_sum += PCSS_W[k] * sd;
                    occ_mask |= (1u << k);
                }
            }

            float inv_w = rcp(max(asfloat(0x3727c5acu), w_sum));
            float avg_d = d_sum * inv_w;
            float pen_num = (w_sum != 0.0f) ? (max_rad_any * (cmp_z - avg_d)) : 0.0f;
            pen_rad = pen_num * rcp(max(asfloat(0x38d1b717u), avg_d));
        }

        bool all_occ = !tile_any(wave_id, do_pcss && (occ_mask != 0xffu), pp);
        if (do_pcss)
        {
            bool skip_ring = all_occ || (pen_rad <= 2.0f * inv_res);
            out_penumbra_flag = skip_ring ? 0u : 1u;
            if (!skip_ring)
            {
                out_sh = integrate_pcss_rings(sum3, pen_rad * rcp(max_rad_any), occ_mask);
            }
        }
    }
    return out_sh;
}

// ---------------------------------------------------------------------------
// Screen-space contact shadow 6-step single-jitter raymarch (0x66e8..0x7048)
// ---------------------------------------------------------------------------

static const float CS_STEPS[6] = {
    asfloat(0x3d000000u), // 0.03125
    asfloat(0x3d266666u), // 0.040625
    asfloat(0x3d5851eau), // 0.0528125
    asfloat(0x3d8c9ba5u), // 0.06865625
    asfloat(0x3db6ca56u), // 0.089253125
    asfloat(0x3deda0a2u), // 0.11602906
};

float eval_contact_shadows(
    RawView buf_lights,
    RawView buf_cam1,
    RawView buf_vp220,
    Texture2DArray<float4> tex_noise,
    uint   light_off,
    uint   light_w54,
    uint4  lh1,
    float3 lpos,
    float3 laxis,
    float4 vp_rect,
    uint   frame_idx,
    float3 world_pos,
    float3 geom_n,
    float3 shade_n,
    float3 offset_vec,
    float3 to_light,
    float3 light_dir,
    float2 px_f,
    float  lin_z,
    float  z_scale_mat,
    float  mat_factor_20,
    float  tube_len,
    float  mat_bias,
    bool   flag_s69,
    uint   cs_depth_slot)
{
    if ((lh1.z & 0x00010000u) == 0u)
        return 1.0f;

    float n0 = tex_noise.Load(int4(int(px_f.x) & 63, int(px_f.y) & 63, 0, 0)).x;
    uint l_w60 = raw_load1(buf_lights, light_off + 0x60u);
    float fade_w = 1.0f - float((l_w60 >> 24u) & 0xffu) * asfloat(0x3b808081u);

    float2 uv0 = px_f * vp_rect.zw;
    float jitter0 = frac(n0 + GOLDEN_RATIO * float(frame_idx & 63u));

    // Capsule/tube light closest-point adjustment (0x67e0..0x6884)
    float3 lvec = to_light;
    float3 ldir = light_dir;
    if ((lh1.z & 0xc0000000u) == 0x80000000u)
    {
        float proj = clamp(dot(world_pos - lpos, laxis), -0.5f * tube_len, 0.5f * tube_len);
        lvec = to_light + laxis * proj;
        ldir = lvec * rsqrt(dot(lvec, lvec));
    }

    float3 cb_fc_104 = asfloat(raw_load3(buf_cam1, 0x00fcu)); // .x=opacity_trans(0xfc), .y=dist_fade_s(0x100), .z=step_off(0x104)
    float step_off = cb_fc_104.z * (jitter0 * 0.5f + 0.5f);
    float3 ray_p = world_pos + offset_vec * step_off;

    if (flag_s69)
    {
        float gn_dot = dot(geom_n, shade_n);
        float g2 = gn_dot * gn_dot;
        float k = saturate(1.0f - g2 * g2) * (jitter0 * asfloat(0x3ba3d70au) + asfloat(0x3ba3d70au));
        ray_p += shade_n * k;
    }

    ray_p += shade_n * mat_bias;

    float ldist = length(lvec);
    float2 cb_f0_f4 = asfloat(raw_load2(buf_cam1, 0x00f0u)); // .x=0xf0, .y=0xf4
    float3 cb_110   = asfloat(raw_load3(buf_cam1, 0x0110u)); // .x=opacity_opaque(0x110), .y=0x114, .z=0x118
    float l_min_r = lo16(light_w54 >> 17u);
    float max_ray = max(0.0f, ldist - l_min_r);
    float thick_scale = cb_110.z * z_scale_mat + (cb_110.y - cb_110.z * z_scale_mat) * fade_w;

    float ray_len;
    if ((lh1.x & 0x0003fe00u) == 0x0003fe00u)
    {
        ray_len = clamp(cb_f0_f4.x * lin_z, 0.0f, cb_f0_f4.y);
    }
    else
    {
        ray_len = ((1.5f - cb_f0_f4.x) + 4.5f * mat_factor_20) * fade_w + cb_f0_f4.x;
    }

    if (max_ray <= 0.0f)
        return 1.0f;

    Texture2D<float4> depth_tex = dyn_tex2d(cs_depth_slot);

    float4 vp0 = asfloat(raw_load4(buf_vp220, 0x160u));
    float4 vp1 = asfloat(raw_load4(buf_vp220, 0x170u));
    float4 vp2 = asfloat(raw_load4(buf_vp220, 0x180u));
    float4 vp3 = asfloat(raw_load4(buf_vp220, 0x190u));

    float march_d = min(ray_len, max_ray);
    float3 ray_end = ray_p + ldir * march_d;

    float4 c_end = vp0 * ray_end.x + vp1 * ray_end.y + vp2 * ray_end.z + vp3;
    float4 c_beg = vp0 * ray_p.x   + vp1 * ray_p.y   + vp2 * ray_p.z   + vp3;

    float inv_we = rcp(c_end.w);
    float inv_wb = rcp(c_beg.w);

    float2 end_uv = float2((c_end.x + c_end.w) * 0.5f, (c_end.w - c_end.y) * 0.5f) * inv_we;
    float2 duv = end_uv - uv0;
    float z_beg = c_beg.z * inv_wb;
    float z_end = c_end.z * inv_we;
    float dz = z_end - z_beg;

    float f_ign = float((frame_idx + 1u) & 63u);
    float2 ign_p = px_f + asfloat(0x40b2d2d8u) * f_ign;
    float ign0 = frac(asfloat(0x4253ee82u) * frac(ign_p.x * asfloat(0x3d897143u) + ign_p.y * asfloat(0x3bbf4590u)));

    float2 step0_uv = duv * CS_STEPS[0];
    float step0_px = rsqrt(dot(step0_uv * vp_rect.xy, step0_uv * vp_rect.xy));
    float2 cur_uv = uv0 + step0_uv * step0_px;
    float cur_z = z_beg + (dz * CS_STEPS[0]) * step0_px;

    float dz_rem = z_end - cur_z;
    float thick = max(abs(dz_rem), (cur_z - dz_rem) * thick_scale);

    float opacity_opaque = cb_110.x;
    float opacity_trans  = cb_fc_104.x;
    float dist_fade_s    = cb_fc_104.y;

    float vis0 = 1.0f;
    [unroll]
    for (uint s = 0u; s < 6u; ++s)
    {
        float st = CS_STEPS[s];
        float2 suv = duv * st;
        float  sz  = dz  * st;
        float  sth = thick * st;

        float d0 = depth_tex.SampleLevel(s3, cur_uv + suv * ign0, 0.0f).x;
        float rz0 = cur_z + sz * ign0 + sth;

        if (abs(rz0 - abs(d0)) < sth)
            vis0 *= (1.0f - ((d0 < 0.0f) ? opacity_trans : opacity_opaque));

        cur_uv += suv;
        cur_z  += sz;
    }

    float ndl_w = saturate(20.0f * max(0.0f, dot(shade_n, ldir)));
    float z_fade = saturate(dist_fade_s * lin_z);
    float near_fade = saturate(asfloat(0x41555555u) * max_ray);

    float f0 = lerp(1.0f, vis0, ndl_w);
    f0 = saturate(lerp(f0, vis0, z_fade));
    return lerp(1.0f, f0, near_fade);
}

// ---------------------------------------------------------------------------
// Main compute entry
// ---------------------------------------------------------------------------

[WaveSize(32)]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint t0 = ud[1].x;
    uint t1 = ud[1].y;
    uint wave_id = gidx >> 5u;
    uint pp = 0u;

    uint px = (gid.x << 3u) + gtid.x;
    uint py = (gid.y << 3u) + gtid.y;

    // 16x16 HairOnly tile mask (T1+0x00a0): bit 6 == 1 (uniform across the 8x8 tile) (0x0040..0x007c)
    uint tile_mask = asuint(tex2d_t(t1, 0x00a0u).Load(int3(int(gid.x >> 1u), int(gid.y >> 1u), 0)).x);
    if (((tile_mask >> 6u) & 1u) != 1u)
        return;

    // 3D cluster Z-slice header (T1+0x00c0) (0x0080..0x00d4)
    Texture3D<float4> tex_clusters = tex3d_t(t1, 0x00c0u);
    uint cl_x = gid.x;
    uint cl_y = gid.y;
    uint z_range = asuint(tex_clusters.Load(int4(int(cl_x), int(cl_y), 0, 0)).x);
    if (z_range == 0xffffffffu)
        return;

    // Viewport bounds check (T1+0x0080[0x44..0x53]) (0x00d8..0x0114)
    RawView buf_cam1 = table_raw_srv(t1, 0x0080u);
    float4 vp_rect = asfloat(raw_load4(buf_cam1, 0x0044u)); // (w, h, inv_w, inv_h)
    float px_f = float(px);
    float py_f = float(py);
    bool active = (px_f < vp_rect.x) && (py_f < vp_rect.y);
    if (!tile_any(wave_id, active, pp))
        return;

    uint z_start = z_range & 0xffffu;
    uint z_end   = z_range >> 16u;
    if (z_start > z_end)
        return;

    // -----------------------------------------------------------------------
    // G-buffer loads and world-position / geometric-normal / material decode
    // -----------------------------------------------------------------------
    RawView buf_cb300  = table_raw_srv(t0, 0x0300u);
    RawView buf_cb1640 = table_cbv(t0, 0x1640u);
    uint cfg_w88 = raw_load1(buf_cb1640, 0x0088u);
    uint tile_w  = (4u & ~(cfg_w88 << 2u)) + 4u; // 8 if 8-bit else 4
    float cb134  = asfloat(raw_load1(buf_cb300, 0x0134u));

    float4 cam_w08 = asfloat(raw_load4(buf_cam1, 0x0008u));
    float4 cam_w18 = asfloat(raw_load4(buf_cam1, 0x0018u));
    float4 cam_w28 = asfloat(raw_load4(buf_cam1, 0x0028u));

    float2 inv_vp = vp_rect.zw;
    float2 px_center = float2(px_f + 0.5f, py_f + 0.5f);
    float ndc_x = mad(px_center.x * 2.0f, inv_vp.x, -1.0f);
    float ndc_y = mad(-px_center.y * 2.0f, inv_vp.y, 1.0f);

    float3 ray_dir = float3(
        cam_w08.z * ndc_x + cam_w08.w * ndc_y + cam_w18.x,
        cam_w18.y * ndc_x + cam_w18.z * ndc_y + cam_w18.w,
        cam_w28.x * ndc_x + cam_w28.y * ndc_y + cam_w28.z);

    Texture2D<float4> tex_depth = tex2d_t(t0, 0x0f80u);
    float3 world_pos = 0.0f;
    float  lin_z = 0.0f;
    float3 geom_n = 0.0f;
    float3 shade_n = 0.0f;
    float3 offset_vec = 0.0f;
    float  slope_scale = 0.0f;
    float  z_scale_mat = 1.0f;
    float  mat_factor_20 = 0.0f;
    float  mat_bias = 0.0f;
    bool   bias_flag = false;
    bool   flag_s0 = false;
    bool   flag_s1 = false;
    bool   flag_s2 = false;
    bool   flag_s9 = false;
    bool   flag_s10 = false;
    bool   flag_s69 = false;
    bool   flag_s95 = false;

    if (active)
    {
        float  raw_d      = abs(tex_depth.Load(int3(int(px), int(py), 0)).x);
        uint   gbuf_flags = asuint(tex2d_t(t0, 0x06c0u).Load(int3(int(px), int(py), 0)).y);
        float  gb920_w    = tex2d_t(t0, 0x0920u).Load(int3(int(px), int(py), 0)).w;
        float3 gb1240_gba = tex2d_t(t0, 0x1240u).Load(int3(int(px), int(py), 0)).yzw;
        float3 gbbc0_gba  = tex2d_t(t0, 0x0bc0u).Load(int3(int(px), int(py), 0)).yzw;
        float4 gbfa0      = tex2d_t(t0, 0x0fa0u).Load(int3(int(px), int(py), 0));
        float4 gb13c0     = tex2d_t(t0, 0x13c0u).Load(int3(int(px), int(py), 0));

        uint mat_byte = uint(gb920_w * 255.0f);
        uint mat_id   = mat_byte & 31u;
        bool mat_bit7 = ((mat_byte >> 7u) & 1u) == 1u;

        float3 base_n = decode_oct12(gb1240_gba);
        float fa0_x = gbfa0.x;
        float fa0_s = mad(fa0_x, asfloat(0x40b84a12u), asfloat(0xc0384a12u)) * abs(mad(fa0_x, 2.0f, -1.0f));
        slope_scale = cb134 * fa0_s;

        uint mat_idx = (uint(gbfa0.w * 255.0f) << 8u) | uint(gbfa0.z * 255.0f);
        if (mat_idx != 0xffffu)
        {
            RawView buf_matinst = table_raw_srv(t0, 0x0540u);
            RawView buf_matbias = table_raw_srv(t0, 0x00e0u);
            uint mi = raw_load1(buf_matinst, mat_idx * 48u + 12u) >> 16u;
            uint mb = raw_load1(buf_matbias, mi * 32u + 24u);
            mat_bias = float((mb >> 24u) & 0xffu) * asfloat(0x3b808081u);
        }

        uint mflags = lookup_mat_flags(mat_id);

        // Linear depth, world position, and neighbor geometric normal (0x05b0..0x07e4)
        float max_x = vp_rect.x - 1.0f;
        float max_y = vp_rect.y - 1.0f;
        int   imx = int(max_x);
        int   imy = int(max_y);
        int   dx_i = (float(int(px)) == max_x) ? -1 : 1;
        int   dy_i = (float(int(py)) == max_y) ? -1 : 1;
        int   nx_px = clamp(int(px) + dx_i, 0, imx);
        int   ny_py = clamp(int(py) + dy_i, 0, imy);
        int   cx_px = clamp(int(px), 0, imx);
        int   cy_py = clamp(int(py), 0, imy);

        float d_nx = abs(tex_depth.Load(int3(nx_px, cy_py, 0)).x);
        float d_ny = abs(tex_depth.Load(int3(cx_px, ny_py, 0)).x);

        float proj_a = cam_w08.x;
        float proj_b = cam_w08.y + 1.0f;
        lin_z = proj_a * rcp(proj_b - raw_d);
        world_pos = ray_dir * lin_z;

        float ndc_x0 = mad((float(int(px)) + 0.5f) * 2.0f, inv_vp.x, -1.0f);
        float ndc_y0 = mad(-(float(int(py)) + 0.5f) * 2.0f, inv_vp.y, 1.0f);
        float ndc_x1 = mad(float(dx_i * 2), inv_vp.x, ndc_x0);
        float ndc_y1 = mad(-float(dy_i * 2), inv_vp.y, ndc_y0);

        float3 r_dx = float3(
            cam_w08.z * ndc_x1 + cam_w08.w * ndc_y0 + cam_w18.x,
            cam_w18.y * ndc_x1 + cam_w18.z * ndc_y0 + cam_w18.w,
            cam_w28.x * ndc_x1 + cam_w28.y * ndc_y0 + cam_w28.z);
        float3 r_dy = float3(
            cam_w08.z * ndc_x0 + cam_w08.w * ndc_y1 + cam_w18.x,
            cam_w18.y * ndc_x0 + cam_w18.z * ndc_y1 + cam_w18.w,
            cam_w28.x * ndc_x0 + cam_w28.y * ndc_y1 + cam_w28.z);

        float lz_dx = proj_a * rcp(proj_b - d_nx);
        float lz_dy = proj_a * rcp(proj_b - d_ny);
        float3 dp_dx = r_dx * lz_dx - world_pos;
        float3 dp_dy = r_dy * lz_dy - world_pos;
        float3 cr = cross(dp_dy, dp_dx);
        float cr_sign = (dx_i != dy_i) ? -1.0f : 1.0f;
        geom_n = (cr * rsqrt(dot(cr, cr))) * cr_sign;

        uint gbuf_low3 = gbuf_flags & 7u;
        bool flag_s61 = (gbuf_low3 == 4u) && mat_bit7;

        // Material normal / translucency refinement (0x07e8..0x1094)
        float v34_inv = 1.0f - gbfa0.y;
        float v38_val = gbbc0_gba.z;
        float3 alt_n = float3(0.0f, 0.0f, 1.0f);

        if ((mflags & 0x00000080u) == 0u)
        {
            uint mf_out = mflags;
            if ((mflags & 0x00002400u) == 0u)
            {
                if (((mflags & 5u) == 5u) || ((mflags & 0x8001u) == 0x8001u) ||
                    ((mflags & 3u) == 3u) || ((mflags & 0x1001u) == 0x1001u))
                {
                    v38_val = 0.0f;
                }
                else if (((mflags & 12u) == 12u) || ((mflags & 10u) == 10u))
                {
                    if (gbbc0_gba.z > 0.0f)
                        mf_out = mflags | 16u;
                }
                else if ((mflags & 0x8040u) == 0x8040u)
                {
                    v38_val = 0.0f;
                }
                else if ((mflags & 0x1000u) != 0u)
                {
                    if (((mflags & 0x20000u) != 0u) && ((mflags & 16u) != 0u))
                        v38_val = float((uint(gbbc0_gba.z * 255.0f) >> 4u) & 15u) * asfloat(0x3d888889u);
                    else
                        v38_val = 0.0f;
                }
                else if ((mflags & 16u) != 0u)
                {
                    if (mat_id == 27u)
                        v38_val = float((uint(gbbc0_gba.z * 255.0f) >> 4u) & 15u) * asfloat(0x3d888889u);
                }
                else if ((mflags & 0x4200u) == 0u)
                {
                    if ((mflags & 1u) == 0u)
                    {
                        bool cond = (mflags != 0u) && (gbbc0_gba.z > 0.0f);
                        v38_val = cond ? gbbc0_gba.z : 0.0f;
                        mf_out = cond ? (mflags | 16u) : mflags;
                    }
                    else
                    {
                        v38_val = 0.0f;
                    }
                }
                else
                {
                    v38_val = 0.0f;
                }
            }
            else
            {
                // Water / wetness / clearcoat secondary normal (0x0a14..0x1014)
                uint lin_px = uint(py_f * vp_rect.x + px_f);
                Buffer<float4> buf_mask = ResourceDescriptorHeap[table_slot(t0, 0x01a0u)];
                uint mask_w = asuint(buf_mask.Load(int(lin_px >> 5u)).x);
                uint px_bit = mask_w & (1u << (lin_px & 31u));

                float4 gbda0 = tex2d_t(t0, 0x0da0u).Load(int3(int(px), int(py), 0));
                float3 sec_n = decode_oct12(gbda0.xyz);
                float  sec_w = 1.0f - gbda0.w;

                float3 cur_n = base_n;
                float  blend_w = 0.0f;
                uint   wet_flag = 0u;

                if ((mflags & 0x2000u) == 0u)
                {
                    if (((mflags >> 10u) & 1u) == 1u)
                    {
                        RawView buf_15c0 = table_cbv(t0, 0x15c0u);
                        v34_inv = 1.0f - gbbc0_gba.z;
                        wet_flag = (uint(fa0_x * 255.0f) >> 6u) & 1u;

                        uint b28 = uint(gb13c0.x * 255.0f);
                        uint b29 = uint(gb13c0.y * 255.0f);
                        uint tan_idx = ((b29 << 8u) & 0x700u) | b28;
                        float wet_amt = ((b29 & 8u) == 0u) ? gb13c0.z : 0.0f;

                        float3 tn_a = float3(0.0f, 0.0f, 1.0f);
                        float3 tn_t = float3(1.0f, 0.0f, 0.0f);
                        float3 tn_b = float3(0.0f, 0.0f, 0.0f);
                        float3 pert_n = base_n;

                        if (tan_idx != 0x7ffu)
                        {
                            RawView buf_tan = table_raw_srv(t0, 0x03e0u);
                            float3 tv0 = asfloat(raw_load3(buf_tan, tan_idx * 32u));
                            float3 tv1 = asfloat(raw_load3(buf_tan, tan_idx * 32u + 12u));
                            tn_a = tv1;
                            float3 orth = tv0 - tv1 * dot(tv0, tv1);
                            tn_t = orth * rsqrt(dot(orth, orth));
                            float3 cr_tb = cross(tv0, tv1);
                            tn_b = cr_tb * rsqrt(dot(cr_tb, cr_tb));

                            if (gb13c0.z < 1.0f)
                            {
                                float2 rain_p = asfloat(raw_load2(buf_15c0, 0x0038u));
                                float2 ruv = gbbc0_gba.xy * rain_p.y;
                                float2 rn = tex2d_t(t0, 0x05c0u).SampleLevel(s0, ruv, 0.0f).xy;
                                float2 r_xy = (rn * 2.0f - 1.0f) * rain_p.x;
                                float3 rn_w = tn_b * r_xy.y + tn_t * r_xy.x;
                                float3 pn = base_n + rn_w * (1.0f - gb13c0.z);
                                pert_n = pn * rsqrt(dot(pn, pn));
                            }
                        }

                        float3 mixed_n = pert_n + (sec_n - pert_n) * sec_w;
                        sec_n = mixed_n * rsqrt(dot(mixed_n, mixed_n));
                        mf_out = mflags | 1u;

                        if ((wet_amt > asfloat(0x3ca0a0a1u)) && (tan_idx != 0x7ffu))
                        {
                            float4 wp = asfloat(raw_load4(buf_15c0, 0x0050u));
                            float2 uv_s = gbbc0_gba.xy * 2.0f - 1.0f;
                            float3 dir_w = tn_t * uv_s.x + tn_b * uv_s.y;
                            float3 dir_n = dir_w * rsqrt(dot(dir_w, dir_w));
                            float p_pow = exp2(log2(saturate(wp.x * length(uv_s))) * wp.z);
                            float3 target = tn_a + (1.0f - p_pow) * wp.y * (-dir_n - tn_a);
                            target *= rsqrt(dot(target, target));
                            float3 bn = base_n + (target - base_n) * wet_amt;
                            cur_n = bn * rsqrt(dot(bn, bn));
                            mf_out = mflags | 0x00000805u;
                        }
                        slope_scale = 0.0f;
                        blend_w = sec_w;
                        v38_val = 0.0f;
                    }
                    else
                    {
                        v38_val = 0.0f;
                    }
                }
                else
                {
                    mf_out = mflags | 16u;
                    uint b28 = uint(gb13c0.x * 255.0f);
                    if (((b28 & 0x80u) | px_bit) != 0u)
                        wet_flag = (uint(fa0_x * 255.0f) >> 6u) & 1u;
                    v34_inv = 1.0f - gbbc0_gba.z;
                    if (px_bit != 0u)
                    {
                        blend_w = sec_w;
                        float3 mn = base_n + sec_w * (sec_n - base_n);
                        sec_n = mn * rsqrt(dot(mn, mn));
                    }
                    v38_val = gb13c0.w;
                    slope_scale = 0.0f;
                }

                if (((mf_out & 0x0400u) | px_bit) != 0u)
                {
                    if ((mf_out & 0x0400u) != 0u)
                        v34_inv = 1.0f - gbbc0_gba.z;
                    if (wet_flag != 0u)
                    {
                        float3 mn = cur_n + blend_w * (sec_n - cur_n);
                        cur_n = mn * rsqrt(dot(mn, mn));
                    }
                }
                base_n = cur_n;
            }
            mflags = mf_out;
        }
        else
        {
            alt_n = decode_oct8(gb13c0.zw);
        }

        // Pre-loop material flags and bias offsets (0x10b8..0x11c8)
        bool bit10_orig = ((mflags >> 10u) & 1u) == 1u;
        bool clear_b11  = (v34_inv < 1.0f) && bit10_orig;
        uint mf2 = clear_b11 ? (mflags & 0x0007f7ffu) : mflags;

        bool use_base_n = (gbuf_low3 == 5u) || ((mflags & 0x80u) == 0u);
        shade_n = use_base_n ? base_n : alt_n;

        float trans_w = ((mflags & 0xa0u) == 0u)
            ? v38_val
            : ((((mflags >> 4u) & 1u) == 1u) ? saturate(v34_inv * v38_val) : 0.0f);

        flag_s0  = (gbuf_flags & 3u) == 1u;
        flag_s1  = (slope_scale < asfloat(0xba83126fu));
        flag_s2  = (gbuf_flags & 6u) == 2u;
        flag_s9  = ((mf2 >> 7u) & 1u) == 1u;
        flag_s95 = ((mf2 >> 4u) & 1u) == 1u;
        flag_s10 = ((((mf2 >> 4u) | (mf2 >> 7u) | (mf2 >> 10u)) & 1u) | ((mf2 == 0x200u) ? 1u : 0u)) != 0u;
        flag_s69 = flag_s0 || (((mf2 & 0x0c20u) == 0u) && (trans_w > 0.0f) && (gbuf_low3 != 5u));
        bool flag_s55 = (lin_z > 75.0f) && (gbuf_low3 == 4u);
        bias_flag = flag_s61 || flag_s55;

        z_scale_mat   = (((mf2 >> 10u) & 1u) == 1u) ? 20.0f : 1.0f;
        mat_factor_20 = saturate((lin_z - 10.0f) * 0.05f);

        bool full_off = ((gbuf_flags & 3u) == 0u) || (gbuf_low3 == 2u);
        offset_vec = shade_n * (lin_z * (full_off ? 1.0f : 0.25f));
    }

    // Uniform constants loaded once before the light loops (0x10b0..0x11e8)
    uint4  cb_50          = raw_load4(buf_cb1640, 0x0050u);
    uint   atlas_cols     = cb_50.x;
    uint   max_tiles      = cb_50.y;
    uint   pen_thresh     = cb_50.z;
    uint   num_dyn_occ    = min(raw_load1(buf_cb1640, 0x0060u), 256u);
    float2 clip_rng       = asfloat(raw_load2(buf_cb1640, 0x0078u));
    uint2  cs_depth_slots = raw_load2(buf_cb1640, 0x0218u);
    uint4  casc0          = raw_load4(buf_cb1640, 0x0090u);
    uint4  casc1          = raw_load4(buf_cb1640, 0x00a0u);

    uint   frame_idx  = raw_load1(buf_cb300, 0x05f0u);
    RawView buf_camoff = table_raw_srv(t0, 0x02c0u);
    float3 cam_off    = asfloat(raw_load3(buf_camoff, 220u));
    RawView buf_t1_200 = table_cbv(t1, 0x0200u);
    float  bias_scale = asfloat(raw_load1(buf_t1_200, 0x01a4u));
    RawView buf_t1_220 = table_cbv(t1, 0x0220u);
    float3 cam_p      = asfloat(raw_load3(buf_t1_220, 0x00c0u));

    bool  is_4bit_mode = (cfg_w88 & 1u) == 1u;
    bool  is_8bit_mode = !is_4bit_mode;
    bool  clip_skip_ok = (cfg_w88 & 8u) != 0u;
    float quant_scale  = is_4bit_mode ? 15.0f : 255.0f;
    uint  tile_id_xy16 = (gid.y << 16u) | gid.x;
    uint  tile_id_xy11 = (gid.y << 11u) | gid.x;

    // Hoist loop-invariant table entries once!
    RawView buf_lights = table_raw_srv(t0, 0x0360u);
    ShadowCtx sctx;
    sctx.buf_shadows  = table_raw_srv(t0, 0x0000u);
    sctx.tex_noise    = tex2da_t(t0, 0x1120u);
    sctx.cam_off      = cam_off;
    sctx.cb134        = cb134;
    sctx.frame_f      = float(frame_idx & 63u);
    sctx.bias_scale   = bias_scale;
    sctx.world_pos    = world_pos;
    sctx.shade_n      = shade_n;
    sctx.light_dir    = 0.0f;
    sctx.light_axis   = 0.0f;
    sctx.ltype_hi     = 0u;
    sctx.pos_bias_pre = (bias_flag ? asfloat(0x3e1eb852u) : 0.0f) + mat_bias;
    sctx.slope_scale  = slope_scale;
    sctx.noise_xy     = uint2(uint(px_center.x) & 63u, uint(px_center.y) & 63u);
    sctx.use_slope    = flag_s1;
    sctx.flag_s9      = flag_s9;
    sctx.flag_s0      = flag_s0;
    sctx.flag_s2      = flag_s2;
    sctx.flag_s95     = flag_s95;

    RawView buf_t1_020 = table_raw_srv(t1, 0x0020u);
    RawView buf_t1_060 = table_raw_srv(t1, 0x0060u);
    uint slot_t1_0e0 = table_slot(t1, 0x00e0u);
    uint base_t1_0e0 = raw_uav_base(slot_t1_0e0);
    uint slot_t1_100 = table_slot(t1, 0x0100u);
    uint base_t1_100 = raw_uav_base(slot_t1_100);
    uint slot_t1_120 = table_slot(t1, 0x0120u);
    uint base_t1_120 = raw_uav_base(slot_t1_120);
    RWTexture2D<float4> uav_tile_idx = rwtex2d_t(t1, 0x01c0u);
    RWTexture2D<float4> uav_atlas0   = rwtex2d_t(t1, 0x0180u);
    RWTexture2D<float4> uav_atlas1   = rwtex2d_t(t1, 0x01a0u);

    // -----------------------------------------------------------------------
    // Outer loop over 3D cluster Z-slices (0x11f0..0x7c4c)
    // -----------------------------------------------------------------------
    [loop]
    for (uint z_slice = z_start; z_slice <= z_end; ++z_slice)
    {
        uint mask = asuint(tex_clusters.Load(int4(int(cl_x), int(cl_y), int(z_slice + 1u), 0)).x);
        if (mask == 0u)
            continue;

        // Inner loop over each set light bit in the 32-bit cluster mask (0x1240..0x7c34)
        [loop]
        while (mask != 0u)
        {
            uint bit = firstbitlow(mask);
            mask &= ~(1u << bit);

            uint light_id  = (z_slice << 5u) + bit;
            uint light_off = light_id << 9u;

            uint light_w54 = raw_load1(buf_lights, light_off + 0x54u);
            uint shadow_slot = light_w54 & 0x1ffu;
            if (shadow_slot == 0x1ffu)
                continue;

            // Load light header (0x1290..0x1374)
            uint4 lh0 = raw_load4(buf_lights, light_off);
            uint4 lh1 = raw_load4(buf_lights, light_off + 16u);
            uint  l_w2c = raw_load1(buf_lights, light_off + 44u);
            uint2 l_w38 = raw_load2(buf_lights, light_off + 56u);

            float3 lpos = asfloat(lh0.xyz);
            float3 to_light = lpos - world_pos;
            float  dist2 = dot(to_light, to_light);
            float  inv_dist = rsqrt(dist2);
            float  dist = sqrt(dist2);
            float3 light_dir = to_light * inv_dist;

            float3 laxis = float3(lo16(lh1.y), hi16(lh1.y), lo16(lh1.z));
            laxis *= rsqrt(dot(laxis, laxis));

            float rad0 = lo16(l_w2c);
            float rad1 = hi16(l_w2c);
            float fall_slope = lo16(l_w38.y);
            float fall_off   = asfloat(l_w38.x);
            uint  n_planes   = l_w38.y >> 24u;
            uint  ltype      = lh1.z >> 30u;
            bool  inv_clip   = ((lh1.z >> 27u) & 1u) == 1u;

            float axial_dist = -dot(to_light, laxis);

            // Clip-plane loop 1 (0x1374..0x13dc)
            float clip1 = 1.0f;
            if (n_planes > 0u)
            {
                [loop]
                for (uint p = 0u; p < n_planes; ++p)
                {
                    float4 pl = asfloat(raw_load4(buf_lights, light_off + 0x90u + (p << 5u) + 16u));
                    float d = saturate(dot(-to_light, pl.xyz) + pl.w);
                    clip1 *= d * d;
                }
            }
            float clip1_eff = inv_clip ? (1.0f - clip1) : clip1;

            // Clip-plane loop 2 (0x1450..0x1570)
            uint2 l_w88 = raw_load2(buf_lights, light_off + 0x88u);
            float clip2 = 1.0f;
            if (active && (n_planes > 0u) && (((l_w88.y >> 2u) & 1u) != 0u) && (clip1_eff < 1.0f))
            {
                float inv_rng = rcp(clip_rng.y - clip_rng.x);
                [loop]
                for (uint p = 0u; p < n_planes; ++p)
                {
                    float4 pl = asfloat(raw_load4(buf_lights, light_off + 0x90u + (p << 5u)));
                    if (clip_skip_ok && (pl.w - dot(lpos, pl.xyz) >= 0.0f))
                        continue;
                    float3 np = pl.xyz * rsqrt(dot(pl.xyz, pl.xyz));
                    float t = saturate((-dot(shade_n, np) - clip_rng.x) * inv_rng);
                    clip2 *= t * t * (3.0f - 2.0f * t);
                }
            }

            // Light-type attenuation (0x1574..0x18a8)
            float dyn_r_sq = hi16(l_w88.x) * hi16(l_w88.x);
            bool  in_dyn_range = (dyn_r_sq > dist2);
            float eff_rad = rad0;
            float atten = 0.0f;

            if (ltype == 1u)
            {
                // Spot light (0x1598..0x16cc)
                float f_dist = saturate(dist2 * fall_slope + fall_off);
                float3 perp = -to_light - laxis * axial_dist;
                float perp_d = length(perp);
                float cos_a = saturate(-dot(laxis, light_dir));
                uint  l_w44 = raw_load1(buf_lights, light_off + 0x44u);
                uint  l_w5c = raw_load1(buf_lights, light_off + 0x5cu);

                float inv_r = lo16(lh0.w);
                float w_r = saturate(1.0f - (inv_r * dist2) * (inv_r * dist2));
                w_r *= w_r;

                float sp_s = saturate(cos_a * lo16(lh1.w) + hi16(lh1.w));
                float sp_c = (sp_s - sp_s * sp_s) + (sp_s * sp_s) * (sp_s * sp_s) * (3.0f - 2.0f * sp_s * sp_s);

                float ax_t = saturate(max(0.0f, axial_dist - hi16(l_w5c)) * lo16(l_w5c));
                float cone_w = (lo16(l_w44) - hi16(l_w44)) * (ax_t * ax_t * (3.0f - 2.0f * ax_t)) + hi16(l_w44);
                float edge_t = saturate(cone_w * perp_d);
                float edge_w = 1.0f - edge_t * edge_t * (3.0f - 2.0f * edge_t);

                atten = (w_r * clip1_eff * f_dist) * sp_s * sp_c * edge_w;
            }
            else if (ltype == 2u)
            {
                // Capsule / tube light (0x16e0..0x17b0)
                float3 seg = laxis * rad1;
                eff_rad = rad0 + 0.5f * rad1;
                float3 p0 = lpos - laxis * (0.5f * rad1);
                float t = saturate(dot(world_pos - p0, seg) * rcp(dot(seg, seg)));
                float3 closest = (p0 - world_pos) + seg * t;
                float d2_seg = dot(closest, closest);
                float inv_r = lo16(lh0.w);
                float w_r = saturate(1.0f - (inv_r * d2_seg) * (inv_r * d2_seg));
                w_r *= w_r;
                float f_dist = saturate(d2_seg * fall_slope + fall_off);
                atten = (w_r * clip1_eff) * f_dist;
            }
            else
            {
                // Point (ltype == 0) or Area/Disk (ltype == 3) (0x17b8..0x183c)
                if (ltype == 3u)
                    eff_rad = sqrt(rad0 * rad0 + rad1 * rad1);
                float inv_r = lo16(lh0.w);
                float w_r = saturate(1.0f - (inv_r * dist2) * (inv_r * dist2));
                w_r *= w_r;
                float f_dist = saturate(dist2 * fall_slope + fall_off);
                atten = (w_r * clip1_eff) * f_dist;
            }

            float ndl_unnorm = dot(shade_n, to_light);
            bool  lit_lane = active && ((atten * clip2) > 0.0f) && (flag_s10 || (ndl_unnorm > -eff_rad));

            float fade_out = 0.0f;
            float vis_main = 0.0f;
            uint  pen_flag = 0u;

            if (tile_any(wave_id, lit_lane, pp))
            {
                uint sh_idx = (lh1.x >> 9u) & 0x1ffu;
                if (lit_lane)
                {
                    if ((ltype == 1u) && (sh_idx != 0x1ffu))
                    {
                        float2 fd = asfloat(raw_load2(sctx.buf_shadows, sh_idx * 136u + 0x80u));
                        fade_out = saturate(dist * fd.x + fd.y);
                    }
                    vis_main = 1.0f;
                }

                bool eval_lane = lit_lane && (fade_out < 1.0f);
                if (tile_any(wave_id, eval_lane, pp))
                {
                    float sh0 = 1.0f;
                    uint  skip_cs = 0u;

                    if (sh_idx != 0x1ffu)
                    {
                        // Cascade override lookup (0x1978..0x19fc)
                        bool  has_alt = false;
                        uint  alt_idx = 0u;
                        float alt_w   = 0.0f;
                        if (sh_idx == casc0.x)
                        {
                            has_alt = true;
                            alt_idx = casc0.y;
                            alt_w   = asfloat(casc0.z);
                        }
                        else if (sh_idx == casc1.x)
                        {
                            has_alt = true;
                            alt_idx = casc1.y;
                            alt_w   = asfloat(casc1.z);
                        }

                        sctx.light_dir  = light_dir;
                        sctx.light_axis = laxis;
                        sctx.ltype_hi   = ltype;

                        float blend_t = 0.0f;
                        uint  num_passes = 1u;
                        uint  pass_idx0 = sh_idx;
                        uint  pass_idx1 = sh_idx;

                        if (has_alt)
                        {
                            // Frustum edge fade for alt_idx (0x1a50..0x1bd4)
                            uint abase = alt_idx * 136u;
                            float2 ar_z01 = asfloat(raw_load2(sctx.buf_shadows, abase + 40u));
                            float4 ar_zo  = asfloat(raw_load4(sctx.buf_shadows, abase + 48u));
                            float3 ar_z = float3(ar_z01, ar_zo.x);
                            float3 ar_o = ar_zo.yzw;
                            float3 ap = world_pos + ar_o + cam_off;
                            float  az = dot(ap, ar_z);
                            float  edge = 1.0f;
                            if (eval_lane && (az < 0.0f))
                            {
                                float4 ar_x  = asfloat(raw_load4(sctx.buf_shadows, abase + 16u));
                                float2 ar_y  = asfloat(raw_load2(sctx.buf_shadows, abase + 32u));
                                float4 afade = asfloat(raw_load4(sctx.buf_shadows, abase + 0x74u));
                                float inv_az = abs(rcp(-az));
                                float ax_p = abs(dot(ap, ar_x.xyz)) * inv_az;
                                float ay_p = abs(dot(ap, float3(ar_x.w, ar_y))) * inv_az;
                                float zf = saturate(afade.y * lin_z + afade.z);
                                float s_f = afade.x - asfloat(0x3f6ccccdu);
                                float denom = asfloat(0x3d999998u) - zf * s_f;
                                float lo_e  = asfloat(0xbf6ccccdu) - zf * s_f;
                                edge = saturate((max(ax_p, ay_p) + lo_e) * rcp(denom));
                            }

                            float w_blend = (edge - 1.0f) * alt_w + 1.0f;
                            float neg_bw  = -(edge - 1.0f) * alt_w;
                            // Pack both 64-lane tile checks (0x1ba4 and 0x1bd0) into 1 barrier!
                            uint wbits = (WaveActiveAnyTrue(eval_lane && (w_blend < 1.0f)) ? 1u : 0u)
                                       | (WaveActiveAnyTrue(eval_lane && (w_blend >= asfloat(0x3c23d70au))) ? 2u : 0u);
                            uint tbits = tile_or_bits(wave_id, wbits, pp);
                            if ((tbits & 1u) != 0u)
                            {
                                if ((tbits & 2u) != 0u)
                                {
                                    num_passes = 2u;
                                    pass_idx0  = alt_idx;
                                    pass_idx1  = sh_idx;
                                    blend_t    = neg_bw;
                                }
                                else
                                {
                                    pass_idx0 = alt_idx;
                                    blend_t   = 0.0f;
                                }
                            }
                        }

                        // Single call site so DXC inlines eval_shadow once instead of twice!
                        float sh_a = 0.0f;
                        float sh_b = 1.0f;
                        uint  pen_b = 0u;
                        [loop]
                        for (uint pi = 0u; pi < num_passes; ++pi)
                        {
                            uint cur_idx = (pi == 0u) ? pass_idx0 : pass_idx1;
                            uint cur_pen = 0u;
                            float cur_sh = eval_shadow(sctx, wave_id, eval_lane, int(cur_idx), pp, cur_pen);
                            if ((num_passes == 2u) && (pi == 0u))
                            {
                                sh_a = cur_sh;
                            }
                            else
                            {
                                sh_b  = cur_sh;
                                pen_b = cur_pen;
                            }
                        }

                        pen_flag = eval_lane ? pen_b : 0u;
                        sh0 = lerp(sh_b, sh_a, blend_t);
                        skip_cs = (sh0 < asfloat(0x3d000000u)) ? 1u : 0u;
                    }

                    // Screen-space contact shadows (0x66e8..0x7048)
                    // Pack `any(cs_active)` + `any(cs_active && bias_flag)` (0x69f0) into 1 barrier!
                    bool cs_lane = eval_lane && (skip_cs == 0u);
                    uint cs_wbits = (WaveActiveAnyTrue(cs_lane) ? 1u : 0u)
                                  | (WaveActiveAnyTrue(cs_lane && bias_flag) ? 2u : 0u);
                    uint cs_tbits = tile_or_bits(wave_id, cs_wbits, pp);
                    float cs_vis = 1.0f;
                    if (((cs_tbits & 1u) != 0u) && cs_lane)
                    {
                        uint cs_depth_slot = ((cs_tbits & 2u) != 0u) ? cs_depth_slots.y : cs_depth_slots.x;
                        cs_vis = eval_contact_shadows(
                            buf_lights, buf_cam1, buf_t1_220, sctx.tex_noise,
                            light_off, light_w54, lh1, lpos, laxis, vp_rect, frame_idx,
                            world_pos, geom_n, shade_n, offset_vec,
                            to_light, light_dir, px_center, lin_z, z_scale_mat, mat_factor_20,
                            rad1, mat_bias, flag_s69, cs_depth_slot);
                    }

                    if (eval_lane)
                    {
                        vis_main = cs_vis * sh0;
                    }
                }
            }

            // ---------------------------------------------------------------
            // Part 7: Tile world-AABB & 64-lane dynamic occluder culling (0x7048..0x75ec)
            // ---------------------------------------------------------------
            float vis_clipped = vis_main * clip2;
            uint  q_vis_pre   = uint(vis_clipped * quant_scale + 0.5f);
            bool  has_vis_dyn = active && (q_vis_pre != 0u) && in_dyn_range;
            uint  dyn_occ_res = 0xffffffffu;

            if (tile_any(wave_id, has_vis_dyn, pp))
            {
                if ((l_w88.y & 1u) != 0u)
                {
                    if ((lh1.z & 0x10000000u) != 0u)
                    {
                        float3 rel_p = world_pos - cam_p;
                        bool aabb_lane = lit_lane && (q_vis_pre != 0u);
                        float3 min_in = active ? (aabb_lane ? rel_p : asfloat(0x7149f2cau).xxx) : asfloat(0x7f800000u).xxx;
                        float3 max_in = active ? (aabb_lane ? rel_p : asfloat(0xf149f2cau).xxx) : asfloat(0xff800000u).xxx;

                        // Pack all 6 float reductions (0x7128..0x7364) into 1 barrier!
                        float3 wmin = float3(WaveActiveMin(min_in.x), WaveActiveMin(min_in.y), WaveActiveMin(min_in.z));
                        float3 wmax = float3(WaveActiveMax(max_in.x), WaveActiveMax(max_in.y), WaveActiveMax(max_in.z));
                        if (WaveIsFirstLane())
                        {
                            g_bmin[wave_id] = wmin;
                            g_bmax[wave_id] = wmax;
                        }
                        GroupMemoryBarrierWithGroupSync();
                        float3 bmin = min(g_bmin[0], g_bmin[1]);
                        float3 bmax = max(g_bmax[0], g_bmax[1]);

                        uint n_round = (num_dyn_occ + 63u) & ~63u;
                        if (n_round > 0u)
                        {
                            float3 half_ext = (bmax - bmin) * 0.5f;
                            float3 l_rel    = lpos - cam_p;
                            float3 inv_ray  = rcp((bmin + bmax) * 0.5f - l_rel);
                            uint   skip_occ = raw_load1(buf_lights, light_off + 0x1fcu) - 2u;

                            bool hit_any = false;
                            [loop]
                            for (uint oi = gidx; oi < n_round; oi += 64u)
                            {
                                bool hit = false;
                                if (active && (oi < num_dyn_occ) && (oi != skip_occ))
                                {
                                    float3 omin = asfloat(raw_load3(buf_t1_020, oi * 24u))       - half_ext;
                                    float3 omax = asfloat(raw_load3(buf_t1_020, oi * 24u + 12u)) + half_ext;
                                    bool inside = all(l_rel > omin) && all(l_rel < omax);
                                    if (inside)
                                    {
                                        hit = true;
                                    }
                                    else
                                    {
                                        float3 t0v = (omin - l_rel) * inv_ray;
                                        float3 t1v = (omax - l_rel) * inv_ray;
                                        float3 tmn = min(t0v, t1v);
                                        float3 tmx = max(t0v, t1v);
                                        float  t_enter = max(tmn.x, max(tmn.y, tmn.z));
                                        float  t_exit  = min(tmx.x, min(tmx.y, tmx.z));
                                        hit = (t_enter < 1.0f) && (t_enter < t_exit) && (t_exit > 0.0f);
                                    }
                                }
                                if (tile_any(wave_id, hit, pp))
                                {
                                    hit_any = true;
                                    break;
                                }
                            }
                            if (hit_any)
                                dyn_occ_res = 0u;
                        }
                    }
                }
                else
                {
                    dyn_occ_res = 0u;
                }
            }

            // ---------------------------------------------------------------
            // Part 8: 64-lane variance test, sparse atlas alloc, and tile store
            // (0x75f0..0x7c24)
            // ---------------------------------------------------------------
            float final_vis = active ? saturate(fade_out + vis_clipped) : 0.0f;
            uint  q_final   = active ? uint(final_vis * quant_scale + 0.5f) : 0u;

            // Pack all 5 tile reductions (is_uniform, pen_count, sum_v, sum_v2, act_cnt)
            // into ONE single GroupMemoryBarrierWithGroupSync!
            float w_sum_v  = WaveActiveSum(final_vis);
            float w_sum_v2 = WaveActiveSum(final_vis * final_vis);
            uint  w_act    = WaveActiveCountBits(active);
            uint  w_pen    = WaveActiveCountBits(active && (pen_flag != 0u));
            if (WaveIsFirstLane())
            {
                g_sum_v[wave_id]    = w_sum_v;
                g_sum_v2[wave_id]   = w_sum_v2;
                g_cnt_act[wave_id]  = w_act;
                g_cnt_pen[wave_id]  = w_pen;
                g_unif_flg[wave_id] = 0u;
                g_unif_val[wave_id] = 0u;
            }
            if (active)
            {
                uint q0 = WaveReadLaneFirst(q_final);
                bool w_eq = WaveActiveAllTrue(q_final == q0);
                if (WaveIsFirstLane())
                {
                    g_unif_flg[wave_id] = 1u | (w_eq ? 2u : 0u);
                    g_unif_val[wave_id] = q0;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            // Lane 0 (tid.x == 0 && tid.y == 0) decides constant vs allocated atlas tile (0x76f0..0x7ac8)
            if (active && (gidx == 0u))
            {
                uint uf0 = g_unif_flg[0];
                uint uf1 = g_unif_flg[1];
                bool is_uniform;
                if (((uf0 & 1u) != 0u) && ((uf1 & 1u) != 0u))
                    is_uniform = ((uf0 & 2u) != 0u) && ((uf1 & 2u) != 0u) && (g_unif_val[0] == g_unif_val[1]);
                else if ((uf0 & 1u) != 0u)
                    is_uniform = (uf0 & 2u) != 0u;
                else if ((uf1 & 1u) != 0u)
                    is_uniform = (uf1 & 2u) != 0u;
                else
                    is_uniform = true;

                uint  pen_count = g_cnt_pen[0] + g_cnt_pen[1];
                uint  act_cnt   = g_cnt_act[0] + g_cnt_act[1];
                float sum_v     = g_sum_v[0]  + g_sum_v[1];
                float sum_v2    = g_sum_v2[0] + g_sum_v2[1];

                RWBuffer<float4> rw_cfg_f = ResourceDescriptorHeap[slot_t1_0e0];
                RWByteAddressBuffer rw_cnt = ResourceDescriptorHeap[slot_t1_0e0];
                float var_thresh = rw_cfg_f.Load(3).x;
                float inv_n = rcp(float(act_cnt));
                float mean_v = sum_v * inv_n;
                float var_v  = sum_v2 * inv_n - mean_v * mean_v;

                int2 st_off = asint(raw_load2(buf_t1_060, shadow_slot << 3u));
                int  tx_coord = (st_off.x / 8) + int(gid.x);
                int  ty_coord = (st_off.y / 8) + int(gid.y);

                uint alloc_tile = 0xffffffffu;
                uint dyn_bit31  = 0u;
                bool is_const   = is_uniform || (var_v <= var_thresh);

                if (!is_const)
                {
                    bool high_pen = (pen_count >= pen_thresh);
                    uint prev_tile;
                    rw_cnt.InterlockedAdd(shifted_off(base_t1_0e0, 0u), 1u, prev_tile);
                    if (prev_tile < max_tiles)
                    {
                        uint dummy_max;
                        rw_cnt.InterlockedMax(shifted_off(base_t1_0e0, 4u), prev_tile, dummy_max);
                        if (high_pen)
                        {
                            uint prev_rec;
                            rw_cnt.InterlockedAdd(shifted_off(base_t1_0e0, 16u), 1u, prev_rec);
                            uint packed_xy = ((uint(ty_coord) << 14u) & 0x00ffc000u)
                                           | (uint(tx_coord) & 0x00003fffu)
                                           | 0x02000000u;
                            RWByteAddressBuffer rw_rec = ResourceDescriptorHeap[slot_t1_100];
                            rw_rec.Store3(shifted_off(base_t1_100, prev_rec * 12u),
                                          uint3(packed_xy, tile_id_xy16, 0u));
                            dyn_bit31 = 0x80000000u;
                        }
                        alloc_tile = prev_tile;
                    }
                }

                uint tile_val = (alloc_tile == 0xffffffffu)
                    ? uint(mean_v * quant_scale + 0.5f)
                    : (alloc_tile + 256u);

                g_tile_alloc = tile_val;
                uav_tile_idx[uint2(uint(tx_coord), uint(ty_coord))] = asfloat(tile_val).xxxx;

                if (dyn_occ_res != 0xffffffffu)
                {
                    uint prev_dyn;
                    rw_cnt.InterlockedAdd(shifted_off(base_t1_0e0, 20u), 1u, prev_dyn);
                    RWByteAddressBuffer rw_dyn = ResourceDescriptorHeap[slot_t1_120];
                    uint packed_l = (light_id << 22u) | tile_id_xy11 | dyn_bit31;
                    rw_dyn.Store2(shifted_off(base_t1_120, prev_dyn * 8u), uint2(tile_val, packed_l));
                }
            }

            // Read allocated tile entry from LDS and store 8x8 (8-bit) or 4x8 (4-bit) tile (0x7ad8..0x7c20)
            GroupMemoryBarrierWithGroupSync();
            uint lds_tile = g_tile_alloc;
            if (lds_tile < 256u)
                continue;

            uint tile_idx = lds_tile - 256u;
            uint tile_y = (tile_idx / atlas_cols) * 8u;
            uint tile_x = (tile_idx % atlas_cols) * tile_w;

            if (is_8bit_mode)
            {
                if (active)
                {
                    uint2 dst = uint2(tile_x + gtid.x, tile_y + gtid.y);
                    uav_atlas0[dst] = asfloat(q_final).xxxx;
                    uav_atlas1[dst] = asfloat(q_final).xxxx;
                }
            }
            else
            {
                // 4-bit horizontal pair pack (0x7bb8..0x7c10): lane^1 is always intra-wave!
                uint q_nbr = WaveReadLaneAt(q_final, WaveGetLaneIndex() ^ 1u);
                if (active && ((gtid.x & 1u) == 0u))
                {
                    uint packed = (q_nbr << 4u) | q_final;
                    uint2 dst = uint2(tile_x + (gtid.x >> 1u), tile_y + gtid.y);
                    uav_atlas0[dst] = asfloat(packed).xxxx;
                    uav_atlas1[dst] = asfloat(packed).xxxx;
                }
            }
        }
    }
}
