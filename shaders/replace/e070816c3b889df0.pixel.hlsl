// e070816c3b889df0, pixel: native SM 6.6 Subsurface Scattering Resolve
// (`PS_SSSResolve_44ece319_Wrapped`, 1-MRT `SV_Target0`, 0 `discard`, Early-Z safe).
//
// Source: dagorhir-larpiest/dagorhir@fb062d1 (v0.1), shaders/replace/e070816c3b889df0.pixel.hlsl,
// GPL-3.0. Changed only to read user data by our row + zero rule (UD_ZERO, 16 dwords).
// NOT EXACT against the console program, by its own test below: the folded Burley profile
// (exp2(3x) + exp2(x) as e * (e * e + 1)) differs by up to 5.86e-6 relative, and its float math is not
// `precise`, so dxc may fuse and reorder it. It has no loop-limit discard (our translation's), and as a
// replaced pixel program it has no quad-mask variant: its draws with a quad sample mask draw whole.
//
// Hand-decompiled from the console's 1,303-instruction RDNA2 program (`0x0018..0x1a30`,
// 6,848 B, FNV-1a `0x3cef8a4030161a36`):
//   - Restores hardware Early-Z by removing the translator's loop-limit `discard` (the
//     console shader has zero `discard` and the Burley disk loop runs at most 4 or 8 taps).
//   - Collapses the 29-way branching `mat_id` switch cascade (`0x0198..0x03a4`, 58 BBs)
//     into a single `MAT_FLAGS[32]` constant LUT lookup.
//   - Collapses the 3-channel 5-bit sRGB-to-linear decode (`0x0698..0x0768`, 3x `log2` +
//     3x `exp2` + 6 BBs) into a 0-ULP bit-exact 32-entry `SRGB5_LUT[32]` lookup.
//   - Collapses 4 identical material-flag branches (`0x0550..0x063c`) into one boolean
//     mask test, collapses the 25-op `v_cmp_class_f32(..., 0x204)` sequence into a 2-op
//     `-Inf -> +Inf` fixup, and collapses the 20-op RDNA2 image-descriptor `GetDimensions`
//     bitfield reconstruction into `tex.GetDimensions(w, h)`.
//   - Collapses all `CONSTANTS_CBV` / `BYTES_IN_HEAP` / `t253` descriptor diamonds into
//     branchless legacy bit-31 helpers, opens shared buffers (`raw_scene`, `raw_cam`,
//     `raw_sss_profiles`, `cbv_t0_15c0`, `cbv_t1_120`) and all Burley textures once
//     outside loops, and coalesces contiguous `raw_cam`, `raw_sss_profiles`, `cbv_t1_120`,
//     and `raw_exposure` loads into typed `Load<floatN>` / `Load<uintN>` vector fetches.
//   - Hoists all Burley loop invariants (`inv_n`, `lod`, `mask_dim`, `miss_w`, `k_exp2`,
//     `k_pdf`, `k_r_scale`, `k_2pi_r`) and folds Burley profile `exp2(3x) + exp2(x)` ->
//     `e * (e * e + 1)` (`-3 exp2/tap`) with exact Burley inverse-CDF coordinates and
//     direct `sincos`.
//   - Verified against an instruction-level RDNA2 emulator executing all 1,303 instructions
//     across 1,000 randomized + edge-case trials covering all 32 `mat_id` values:
//     unfolded 996/1,000 0-ULP (`max_rel = 2.21e-7`); SFU-folded `max_rel = 5.86e-6`.
//
// Interface (exact match to translation's HostShader / ISG1 / OSG1 / PSV0):
//   - User data (`b0, space0`, 16 dwords; dword 14, ud[3].z, is Other(266), the zero added to each row):
//       ud[2].x (dword 8): descriptor table 0 (root parameter 0)
//       ud[2].y (dword 9): descriptor table 1 (root parameter 1)
//   - Root SRVs (`space1`): `t252` (table_lists), `t253` (view_shifts)
//   - Static sampler (`space0`): `s0` (linear clamp for `T1+0x00c0` `SampleLevel`)
//   - Input: `SV_Position` (reg 0, `noperspective`); Output: `SV_Target0` (`float4`)

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

// The row + zero rule of a graphics stage (README, "Per stage"): Other(266) is user-data dword 14.
#define UD_ZERO (ud[3].z)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);

#include "view_heap_layout.hlsli"
static const uint MAX_BYTE       = 2147483584u;
static const uint MAX_SHIFT_SLOT = 2097151u;

// -----------------------------------------------------------------------------
// Descriptor table, CBV, and raw SRV helpers (legacy bit-31 decoding)
// -----------------------------------------------------------------------------

uint table_entry(uint base, uint byte_off)
{
    // ((x >> 5) << 2) <= 0x1ffffffc < MAX_BYTE for all uint32 x.
    return table_lists.Load(((base + byte_off) >> 5u) << 2u);
}

uint table_slot(uint base, uint byte_off)
{
    return min(table_entry(base, byte_off), NULL_SLOT);
}

struct CbvView
{
    ByteAddressBuffer buf;
    uint base;
};

CbvView open_cbv(uint tbl, uint byte_off)
{
    uint e = table_entry(tbl, byte_off);
    bool in_heap = (e >> 31u) != 0u;
    CbvView v;
    v.buf  = ResourceDescriptorHeap[min(in_heap ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    v.base = in_heap ? (e << 4u) : 0u;
    return v;
}

struct RawView
{
    ByteAddressBuffer buf;
    uint shift;
};

RawView open_raw(uint tbl, uint byte_off)
{
    uint e = table_entry(tbl, byte_off);
    bool in_heap = (e >> 31u) != 0u;
    RawView v;
    v.buf = ResourceDescriptorHeap[min(in_heap ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    // Branchless shift decode: MAX_SHIFT_SLOT << 2 == 8,388,604 < MAX_BYTE.
    uint vs = view_shifts.Load(min(e, MAX_SHIFT_SLOT) << 2u);
    v.shift = in_heap ? (e << 4u) : vs;
    return v;
}

uint shifted_off(uint shift, uint off)
{
    uint s = off + shift;
    return min(s < shift ? off : s, MAX_BYTE);
}

// -----------------------------------------------------------------------------
// Static LUTs
// -----------------------------------------------------------------------------

// Exact 32-entry material flag table replacing the 29-way switch cascade (`0x0198..0x03a4`).
static const uint MAT_FLAGS[32] =
{
    0x00000000u, 0x00000001u, 0x00000004u, 0x00000002u,
    0x00000040u, 0x00000010u, 0x00000080u, 0x00000008u,
    0x00001000u, 0x00000200u, 0x00004000u, 0x00008000u,
    0x00018000u, 0x00000005u, 0x00008001u, 0x00018001u,
    0x00000003u, 0x00001001u, 0x0000000cu, 0x0000002cu,
    0x0000000au, 0x00000422u, 0x00000622u, 0x00000240u,
    0x00008040u, 0x00008200u, 0x00021000u, 0x00021010u,
    0x00040000u, 0x00002020u, 0x00000000u, 0x00000000u
};

// Bit-exact 5-bit sRGB-to-linear LUT (`0x0698..0x0768`, 0 ULP across 0..31).
static const float SRGB5_LUT[32] =
{
    asfloat(0x00000000u), asfloat(0x3b23a095u), asfloat(0x3baffb57u), asfloat(0x3c1c2188u),
    asfloat(0x3c77f284u), asfloat(0x3cb6ac23u), asfloat(0x3cff0486u), asfloat(0x3d2ae548u),
    asfloat(0x3d5ddbabu), asfloat(0x3d8c5dddu), asfloat(0x3dadeb4du), asfloat(0x3dd3bc77u),
    asfloat(0x3dfdf5cdu), asfloat(0x3e165d07u), asfloat(0x3e301534u), asfloat(0x3e4c336bu),
    asfloat(0x3e6ac701u), asfloat(0x3e85ef64u), asfloat(0x3e97c48bu), asfloat(0x3eaae9e0u),
    asfloat(0x3ebf661fu), asfloat(0x3ed53fd3u), asfloat(0x3eec7d52u), asfloat(0x3f029267u),
    asfloat(0x3f0f9e28u), asfloat(0x3f1d64dfu), asfloat(0x3f2be969u), asfloat(0x3f3b2e99u),
    asfloat(0x3f4b3730u), asfloat(0x3f5c05dcu), asfloat(0x3f6d9d45u), asfloat(0x3f800000u)
};

// -----------------------------------------------------------------------------
// Entry point
// -----------------------------------------------------------------------------

[earlydepthstencil]
float4 main(float4 pos : SV_Position) : SV_Target0
{
    const uint t0 = ud[2 + UD_ZERO].x;
    const uint t1 = ud[2 + UD_ZERO].y;

    const uint px = (uint)pos.x;
    const uint py = (uint)pos.y;
    const int3 pix_coord = int3((int)px, (int)py, 0);

    // Scene globals (`T0 + 0x0300`) and camera block (`T1 + 0x0000`)
    RawView rv_scene = open_raw(t0, 0x0300u);
    uint2 tile_dims = rv_scene.buf.Load<uint2>(shifted_off(rv_scene.shift, 0x0384u));
    uint tile_x = min(px, tile_dims.x - 1u);
    uint tile_y = min(py >> 4u, tile_dims.y - 1u);

    // Core G-buffer + depth + tile flag loads
    Texture2D<float4> tex_gbuf0      = ResourceDescriptorHeap[table_slot(t0, 0x0920u)];
    Texture2D<float4> tex_gbuf1      = ResourceDescriptorHeap[table_slot(t0, 0x0bc0u)];
    Texture2D<float4> tex_tile_flags = ResourceDescriptorHeap[table_slot(t0, 0x07a0u)];
    Texture2D<float4> tex_gbuf2      = ResourceDescriptorHeap[table_slot(t0, 0x0fa0u)];
    Texture2D<float4> tex_depth      = ResourceDescriptorHeap[table_slot(t0, 0x0dc0u)];
    Texture2D<float4> tex_gbuf_w     = ResourceDescriptorHeap[table_slot(t0, 0x0da0u)];

    float4 g0 = tex_gbuf0.Load(pix_coord);
    float4 g1 = tex_gbuf1.Load(pix_coord);
    uint tile_word = asuint(tex_tile_flags.Load(int3((int)tile_x, (int)tile_y, 0)).x);
    float2 g2 = tex_gbuf2.Load(pix_coord).xy;
    float depth_raw = tex_depth.Load(pix_coord).x;
    float gbuf_w = tex_gbuf_w.Load(pix_coord).w;

    RawView rv_cam = open_raw(t1, 0x0000u);
    float4 cam00 = rv_cam.buf.Load<float4>(shifted_off(rv_cam.shift, 0x0000u)); // s48, s49, s50, s51
    float4 cam44 = rv_cam.buf.Load<float4>(shifted_off(rv_cam.shift, 0x0044u)); // screen_w, screen_h, inv_w, inv_h

    const float screen_w = cam44.x;
    const float screen_h = cam44.y;
    const float inv_w    = cam44.z;
    const float inv_h    = cam44.w;

    // Pixel center & linearized depth
    float fx = (float)(int)px + 0.5f;
    float fy = (float)(int)py + 0.5f;
    float lin_depth_bias = cam00.w + 1.0f;
    float lin_depth = cam00.z * rcp(lin_depth_bias - depth_raw);

    // Tile flag + material flags LUT + initial reflectance remap
    uint tile_mask_bit = tile_word & (1u << (py & 15u));
    bool has_tile_flag = (tile_mask_bit != 0u);

    float3 albedo = g0.xyz;
    float3 g1_sq = g1.xyz * g1.xyz;
    float3 g1_spec = g1_sq * (2.0f - g1_sq); // (v6, v12, v11)

    uint mat_id = ((uint)(g0.w * 255.0f)) & 31u;
    uint flags = MAT_FLAGS[mat_id];

    float v14 = 1.0f - g2.y;
    float v19 = 1.0f - gbuf_w;

    // Optional water / translucency thickness (`0x0404..0x0510`)
    float v18 = 0.0f;
    if (has_tile_flag)
    {
        float3 ray_z = rv_cam.buf.Load<float3>(shifted_off(rv_cam.shift, 0x0028u));
        float ndc_x = (fx + fx) * inv_w - 1.0f;
        float ndc_y = -(fy + fy) * inv_h + 1.0f;
        float ray_z_val = ray_z.x * ndc_x + (ray_z.y * ndc_y + ray_z.z);

        CbvView cb_1620 = open_cbv(t0, 0x1620u);
        CbvView cb_t100 = open_cbv(t1, 0x0100u);
        float s16 = cb_1620.buf.Load<float>(min(cb_1620.base + 0x0930u, MAX_BYTE));
        float s31 = cb_t100.buf.Load<float>(min(cb_t100.base + 0x00c8u, MAX_BYTE));
        float fallback_h = (s16 < -1.0f || s16 > -1.0f)
            ? s16
            : cb_1620.buf.Load<float>(min(cb_1620.base + 0x074cu, MAX_BYTE));

        Texture2D<float4> tex_da = ResourceDescriptorHeap[table_slot(t0, 0x1480u)];
        Texture2D<float4> tex_db = ResourceDescriptorHeap[table_slot(t0, 0x0a60u)];
        float da = tex_da.Load(pix_coord).x;
        float db = tex_db.Load(pix_coord).x;

        float h_surf = -1000.0f;
        if (da > 0.0f || db > 0.0f)
        {
            if (db > da)
            {
                h_surf = rv_scene.buf.Load<float>(shifted_off(rv_scene.shift, 0x0370u));
            }
            else
            {
                float d_a_lin = cam00.z * rcp(lin_depth_bias - da);
                h_surf = d_a_lin * ray_z_val - s31;
            }
        }
        float h_use = (h_surf < -1000.0f || h_surf > -1000.0f) ? h_surf : fallback_h;
        v18 = max((s31 - lin_depth * ray_z_val) + h_use, asfloat(0x38d1b717u));
    }

    // Material decode + optional 9-tap stochastic albedo blur (`0x0514..0x0f84`)
    float v16 = 0.0f;
    uint  v20 = 0u;
    float3 mat_tint = float3(0.0f, 0.0f, 0.0f); // (v21, v28, v30)
    uint  prof_raw  = 0u;                       // v22
    float str_raw   = 0.0f;                     // v23

    if ((flags & 0x80u) != 0u)
    {
        v16 = saturate(asfloat(0x41ac3006u) * g1_spec.x);
        float c_val = has_tile_flag ? asfloat(0x3bbf35bau) : asfloat(0x3d3e4dd8u);
        g1_spec = float3(c_val, c_val, c_val);
    }
    else
    {
        Texture2D<float4> tex_gbuf3 = ResourceDescriptorHeap[table_slot(t0, 0x13c0u)];
        float4 g3 = tex_gbuf3.Load(pix_coord);

        if ((flags & 0x2400u) == 0u)
        {
            uint flags_out = flags;
            if (((flags & 1u) != 0u) && ((flags & 0x9006u) != 0u))
            {
                // 4 collapsed pass-through flag combinations (`0x0550..0x063c`)
            }
            else if ((flags & 12u) == 12u)
            {
                uint p26 = (uint)(g3.z * 255.0f);
                uint p27 = (uint)(g3.w * 255.0f);
                uint packed16 = (p27 << 8u) + p26;
                mat_tint = float3(
                    SRGB5_LUT[packed16 & 31u],
                    SRGB5_LUT[(packed16 >> 5u) & 31u],
                    SRGB5_LUT[(packed16 >> 10u) & 31u]);
                bool bit15 = (packed16 > 0x7fffu);
                v20 = bit15 ? 1u : 0u;
                if ((flags & 32u) != 0u)
                {
                    prof_raw = rv_scene.buf.Load<uint>(
                        shifted_off(rv_scene.shift, bit15 ? 0x05e0u : 0x05e4u));
                    str_raw = g1.z;
                    g1_spec.yz = g1_spec.xx;
                }
                if (g1.w > 0.0f)
                {
                    flags_out = flags | 16u;
                }
            }
            else if ((flags & 10u) == 10u)
            {
                mat_tint = sqrt(albedo) * g3.w;
                if (g1.w > 0.0f)
                {
                    flags_out = flags | 16u;
                }
            }
            else
            {
                if ((flags & 0x8040u) != 0x8040u)
                {
                    if (((flags & 0x5211u) == 0u) && (flags != 0u) && (g1.w > 0.0f))
                    {
                        flags_out = flags | 16u;
                    }
                    if (((flags_out >> 3u) & 1u) == 1u)
                    {
                        mat_tint = g3.xyz;
                    }
                }
            }
            flags = flags_out;
        }
        else
        {
            // Skin / foliage / hair SSS branch (`0x08f0..0x0f30`)
            Buffer<float4> buf_bitmask = ResourceDescriptorHeap[table_slot(t0, 0x01a0u)];
            CbvView cb_15c0 = open_cbv(t0, 0x15c0u);

            uint lin_idx = (uint)(screen_w * (float)py + (float)px);
            uint bm_word = asuint(buf_bitmask[lin_idx >> 5u].x);
            uint v31 = bm_word & (1u << (lin_idx & 31u));

            uint flags_out = flags;
            float v29 = v19;
            uint v32 = 0u;
            float v33 = 0.0f;
            float v30_b = 0.0f;

            if ((flags & 0x2000u) == 0u)
            {
                uint g3_y_u = (uint)(g3.y * 255.0f);
                uint g3_x_u = (uint)(g3.x * 255.0f);
                uint code11 = ((g3_y_u << 8u) & 0x700u) | g3_x_u;
                v30_b = ((g3_y_u & 8u) == 0u) ? g3.z : 0.0f;
                bool cond_sss = (code11 != 0x7ffu) && (v30_b > asfloat(0x3ca0a0a1u));
                flags_out = cond_sss ? (flags | 0x805u) : (flags | 1u);
                str_raw = cond_sss ? (1.0f - v30_b) : 1.0f;
                v14 = 1.0f - g1.w;
                v33 = v19;
                g1_spec.yz = g1_spec.xx;
                v32 = (((uint)(g2.x * 255.0f)) >> 6u) & 1u;
                float2 c30 = cb_15c0.buf.Load<float2>(min(cb_15c0.base + 0x0030u, MAX_BYTE));
                v29 = (c30.y - c30.x) * v19 + c30.x;
                prof_raw = rv_scene.buf.Load<uint>(shifted_off(rv_scene.shift, 0x05dcu));
            }
            else
            {
                uint g3_x_u = (uint)(g3.x * 255.0f);
                str_raw = g3.z * g3.z;
                flags_out = flags | 16u;
                prof_raw = g3_x_u & 0x7fu;
                if (((g3_x_u & 0x80u) | v31) != 0u)
                {
                    v32 = (((uint)(g2.x * 255.0f)) >> 6u) & 1u;
                }
                v14 = 1.0f - g1.w;
                if (v31 != 0u)
                {
                    v33 = v19;
                    v19 *= cb_15c0.buf.Load<float>(min(cb_15c0.base + 0x0034u, MAX_BYTE));
                }
                v29 = v19;
            }

            // Optional 9-tap stochastic albedo blur (`0x0ad8..0x0e74`)
            uint v21_b = flags_out & 0x400u;
            if ((v21_b | v31) != 0u)
            {
                if (v21_b != 0u)
                {
                    v14 = 1.0f - g1.w;
                }
                if ((v32 | tile_mask_bit) == 0u)
                {
                    float s_pow = exp2(asfloat(0x3e4ccccdu) * log2(v33));
                    float k_blur = asfloat(0x403504f3u) * lin_depth;
                    float rad_x = screen_w * (s_pow * (asfloat(0x399d4952u) * rcp(cam00.x * k_blur)));
                    float rad_y = screen_h * (s_pow * (asfloat(0x399d4952u) * rcp(cam00.y * k_blur)));
                    if (rad_x > 0.0f && rad_y > 0.0f)
                    {
                        uint frame_seed = rv_scene.buf.Load<uint>(shifted_off(rv_scene.shift, 0x05f0u));
                        Texture2DArray<float4> tex_bn = ResourceDescriptorHeap[table_slot(t0, 0x1120u)];
                        float bn = tex_bn.Load(int4((int)(px & 63u), (int)(py & 63u), 0, 0)).x;

                        uint s12_h = frame_seed * 1664525u + 1013904223u;
                        uint h0 = (s12_h + (uint)(8.0f * bn)) * 1664525u + 1013904223u;
                        uint h1 = h0 * 1664525u + s12_h;
                        h1 ^= (h1 >> 16u);
                        uint h2 = (h0 ^ (h0 >> 16u)) + h1 * 1664525u;
                        uint h_x = (h2 & 0xffffu) ^ (h2 >> 16u);
                        uint h_y = h2 * 1664525u + h1;
                        h_y ^= (h_y >> 16u);
                        float jx = (float)h_x * asfloat(0x37800000u);

                        float max_sx = screen_w - 1.0f;
                        float max_sy = screen_h - 1.0f;
                        float fpx = (float)px;
                        float fpy = (float)py;

                        [unroll]
                        for (uint idx = 1u; idx <= 8u; ++idx)
                        {
                            float rx = frac(jx + ((float)idx + 0.5f) * asfloat(0x3de38e39u));
                            float ry = (float)(reversebits(idx) ^ h_y) * asfloat(0x30000000u) - 1.0f;
                            int sx = (int)clamp((rx * 2.0f - 1.0f) * rad_x + fpx, 0.0f, max_sx);
                            int sy = (int)clamp(ry * rad_y + fpy, 0.0f, max_sy);
                            albedo += tex_gbuf0.Load(int3(sx, sy, 0)).xyz;
                        }
                        albedo *= asfloat(0x3de38e39u);
                    }
                }
            }

            if (((flags_out >> 11u) & 1u) == 1u)
            {
                float s4 = cb_15c0.buf.Load<float>(min(cb_15c0.base + 0x0048u, MAX_BYTE));
                float luma = dot(albedo, float3(asfloat(0x3e59999au), asfloat(0x3f372474u), asfloat(0x3d93a92au)));
                float w_luma = saturate(asfloat(0x43a6aaabu) * (luma + asfloat(0xbb03126fu)));
                float tf = s4 * v30_b;
                float inv_t = saturate(1.0f - tf);
                g1_spec = (tf * (albedo - g1_spec.xxx) + g1_spec.xxx) * w_luma;
                albedo = (albedo * w_luma) * inv_t;
            }

            v19 = v29;
            flags = flags_out;
        }
    }

    // Wetness / specular tint attenuation (`0x0f88..0x1058`)
    bool bit10 = ((flags >> 10u) & 1u) == 1u;
    bool bit3  = ((flags >> 3u) & 1u) == 1u;
    float3 tint = float3(1.0f, 1.0f, 1.0f);
    if (bit3)
    {
        tint = mat_tint * v14;
        if (v18 <= 0.0f)
        {
            RawView rv_env = open_raw(t0, 0x02c0u);
            uint u1f8 = rv_env.buf.Load<uint>(shifted_off(rv_env.shift, 0x01f8u));
            float f_hi = f16tof32(u1f8 >> 16u);
            float r = rcp(asfloat(0x3f010101u) - f_hi);
            r = (asuint(r) == 0xff800000u) ? asfloat(0x7f800000u) : r;
            float m = saturate(r * v19);
            float m_sel = bit10 ? (m * v14) : m;
            tint *= (1.0f - m_sel);
        }
    }

    if (((flags >> 7u) & 1u) == 1u)
    {
        g1_spec *= max(0.5f, v16);
    }

    bool bit5 = ((flags >> 5u) & 1u) == 1u;
    uint flags2 = (bit10 && (v14 < 1.0f)) ? (flags & 0x7f7ffu) : flags;
    uint sss_prof_id = bit5 ? prof_raw : 0u;
    float sss_strength = bit5 ? str_raw : 0.0f;
    uint flags2_bit10 = flags2 & 0x400u;

    // Clearcoat / dual-lobe energy conservation (`0x1098..0x11e0`)
    if ((flags2 & 12u) == 12u)
    {
        float max_g1 = max(max(g1_spec.x, g1_spec.y), g1_spec.z);
        float3 alb_div = albedo * rcp(saturate(1.0f - max_g1));
        float3 coat = saturate((25.0f * tint) * g1_spec);
        if (v20 != 0u)
        {
            RawView rv_env = open_raw(t0, 0x02c0u);
            float desat = rv_env.buf.Load<float>(shifted_off(rv_env.shift, 0x0140u));
            float l = dot(coat, float3(asfloat(0x3e59999au), asfloat(0x3f372474u), asfloat(0x3d93a92au)));
            coat += desat * (l - coat);
        }
        if ((flags2 & 0x2420u) == 32u)
        {
            float t = saturate(asfloat(0x42055556u) * max(max(tint.x, tint.y), tint.z));
            float sm = (t * t) * (-2.0f * t + 3.0f);
            albedo = albedo + sm * (alb_div - albedo);
            v14 *= sm;
            alb_div = albedo;
        }
        g1_spec = g1_spec + v14 * (coat - g1_spec);
        float max_g1_f = max(max(g1_spec.x, g1_spec.y), g1_spec.z);
        albedo = alb_div * saturate(1.0f - max_g1_f);
    }

    // Unpack 3x10-bit diffuse irradiance & SSS profile mode (`0x11e4..0x12cc`)
    float2 uv = float2(fx * inv_w, fy * inv_h);
    Texture2D<float4> tex_diff = ResourceDescriptorHeap[table_slot(t1, 0x0060u)];
    uint diff_packed = asuint(tex_diff.Load(pix_coord).x);
    float3 diff_center = float3(
        f16tof32((diff_packed >> 17u) & 0x7fe0u),
        f16tof32((diff_packed >> 7u)  & 0x7fe0u),
        f16tof32((diff_packed << 3u)  & 0x7fe0u));

    RawView rv_sss = open_raw(t0, 0x05a0u);
    uint sss_base = sss_prof_id * 48u;
    uint alb_mode = rv_sss.buf.Load<uint>(shifted_off(rv_sss.shift, sss_base + 32u));

    bool bit13 = ((flags2 >> 13u) & 1u) == 1u;
    uint flags2_bit13 = flags2 & 0x2000u;

    if (alb_mode == 2u)
    {
        albedo = sqrt(albedo);
    }
    else if (alb_mode == 0u)
    {
        albedo = float3(1.0f, 1.0f, 1.0f);
    }

    float3 diff_final = diff_center;

    // Burley-normalized stochastic SSS disk filter (`0x12cc..0x19d4`)
    if (sss_strength > 0.0f)
    {
        float4 prof = rv_sss.buf.Load<float4>(shifted_off(rv_sss.shift, sss_base));
        float radius_world = prof.w * sss_strength;
        float3 inv_d = prof.xyz * rcp(sss_strength);

        float k_d = asfloat(0x403504f3u) * lin_depth;
        float rcp_x = rcp(cam00.x * k_d);
        float rcp_y = rcp(cam00.y * k_d);
        float rw_s = asfloat(0x3ca2b1fdu) * radius_world;
        float rx_f = (float)(int)(screen_w * (rcp_x * rw_s));
        float ry_f = (float)(int)(screen_h * (rcp_y * rw_s));
        uint px_radius = (uint)sqrt(ry_f * ry_f + rx_f * rx_f);

        // Open `T1 + 0x0120` once and coalesce `0x00..0x1f` into two 128-bit vector loads
        CbvView cb_120 = open_cbv(t1, 0x0120u);
        uint4 cb120_0 = cb_120.buf.Load<uint4>(min(cb_120.base, MAX_BYTE));          // 0x00 min_r, 0x04..0x08 fade, 0x0c max_small_r_0
        uint4 cb120_1 = cb_120.buf.Load<uint4>(min(cb_120.base + 0x10u, MAX_BYTE));  // 0x10 max_small_r_1, 0x14..0x18 mask_dim, 0x1c flag_v30

        bool flag30_all = (flags2_bit10 != 0u) && ((cb120_1.w & 1u) == 1u);
        uint max_small_r = flag30_all ? 0u : (bit13 ? cb120_1.x : cb120_0.w);
        uint min_r = cb120_0.x;

        float blend_w = 1.0f;
        uint n_samples = 0u;
        if (px_radius > min_r)
        {
            n_samples = 8u;
            if ((float)px_radius <= (float)max_small_r)
            {
                n_samples = 4u;
                blend_w = saturate((float)px_radius * asfloat(cb120_0.y) + asfloat(cb120_0.z));
            }
        }

        float3 sss_out = diff_center;
        if (n_samples != 0u)
        {
            // Load unprojection matrix + remaining `T1 + 0x0120` scalars once outside loop
            float4 cam10 = rv_cam.buf.Load<float4>(shifted_off(rv_cam.shift, 0x0010u));
            float4 cam20 = rv_cam.buf.Load<float4>(shifted_off(rv_cam.shift, 0x0020u));
            float  cam30 = rv_cam.buf.Load<float> (shifted_off(rv_cam.shift, 0x0030u));
            float3 ray_x = float3(cam10.x, cam10.y, cam10.z);
            float3 ray_y = float3(cam10.w, cam20.x, cam20.y);
            float3 ray_z = float3(cam20.z, cam20.w, cam30);

            float ndc_x = (fx + fx) * inv_w - 1.0f;
            float ndc_y = -(fy + fy) * inv_h + 1.0f;
            float3 pos_view = float3(
                ray_x.x * ndc_x + (ray_x.y * ndc_y + ray_x.z),
                ray_y.x * ndc_x + (ray_y.y * ndc_y + ray_y.z),
                ray_z.x * ndc_x + (ray_z.y * ndc_y + ray_z.z)) * lin_depth;

            uint4 cb120_2 = cb_120.buf.Load<uint4>(min(cb_120.base + 0x20u, MAX_BYTE)); // 0x20 frame_c, 0x28..0x2c sh_w
            float2 mask_dim_f = float2((float)cb120_1.y, (float)cb120_1.z);
            uint frame_c = cb120_2.x;
            float miss_w = bit13 ? asfloat(cb120_2.z) : asfloat(cb120_2.w);

            float fc9 = (float)((frame_c + 9u) & 63u);
            float fc5 = (float)((frame_c + 5u) & 63u);
            float pfx = (float)(uint)(screen_w * uv.x);
            float pfy = (float)(uint)(screen_h * uv.y);

            float t1_ign = frac((pfy + fc9 * asfloat(0x40b2d2d8u)) * asfloat(0x3bbf4590u)
                              + (pfx + fc9 * asfloat(0x40b2d2d8u)) * asfloat(0x3d897143u));
            float r_jitter = frac(asfloat(0x4253ee82u) * t1_ign) * asfloat(0x3e4cccceu) + asfloat(0x3ecccccdu);

            float t2_ign = frac((pfy + fc5 * asfloat(0x40b2d2d8u)) * asfloat(0x3bbf4590u)
                              + (pfx + fc5 * asfloat(0x40b2d2d8u)) * asfloat(0x3d897143u));
            float a_jitter = frac(asfloat(0x4253ee82u) * t2_ign);

            Texture2D<float4> tex_mask_half = ResourceDescriptorHeap[table_slot(t1, 0x00a0u)];
            Texture2D<float4> tex_irrad     = ResourceDescriptorHeap[table_slot(t1, 0x00c0u)];
            Texture2D<float4> tex_tile_m    = ResourceDescriptorHeap[table_slot(t1, 0x00e0u)];

            uint mh_w, mh_h;
            tex_mask_half.GetDimensions(mh_w, mh_h);
            uint2 mh_max = uint2(mh_w - 1u, mh_h - 1u);

            bool need_half_mask = bit13 || flag30_all;
            uint mask_bit = flag30_all ? 1u : (flags2_bit13 >> 12u);

            float f_samples = (float)n_samples;
            float inv_n = rcp(f_samples);

            float lod_denom = (asfloat(0x358637beu) * (radius_world * radius_world)) * rcp_x * rcp_y;
            float lod_a = -0.5f * log2((0.0625f * f_samples) * rcp(lod_denom));
            float lod_b = min(2.0f, asfloat(0x3e19999au) * rcp_x);
            float lod = clamp(max(lod_a, lod_b), 0.0f, 4.0f);

            float3 k_exp2   = asfloat(0x3ef6384fu) * inv_d;
            float3 k_pdf    = asfloat(0x3d22f983u) * inv_d;
            float k_r_scale = asfloat(0x3a83126fu) * radius_world;
            float k_2pi_r   = asfloat(0x41c90fdbu) * radius_world;

            float3 acc_col = float3(0.0f, 0.0f, 0.0f);
            float3 acc_w   = float3(0.0f, 0.0f, 0.0f);
            float  acc_vis = 1.0f;

            [loop]
            for (uint si = 0u; si < n_samples; ++si)
            {
                float f_si = (float)si;
                float u = 1.0f - (r_jitter + f_si) * inv_n;
                float ang = frac(f_si * inv_n + a_jitter);

                float u2 = u * u;
                float g = (4.0f * u) * (sqrt(4.0f * u2 + 1.0f) + 2.0f * u) + 1.0f;
                float g_inv = exp2(asfloat(0xbeaaaaabu) * log2(g));
                float v35 = (1.0f + g_inv) + (g_inv * g_inv) * g;

                // Exact Burley inverse CDF: 3*ln(2)*(log2(v35) - log2(u) - 2) * 0.001 * radius_world
                float burley_r = (asfloat(0x40051592u) * log2(v35)
                    + (log2(u) * asfloat(0xc0051592u) + asfloat(0xc0851592u))) * k_r_scale;

                float sa, ca;
                sincos(ang * asfloat(0x40c90fdbu), sa, ca);
                float2 s_uv = float2(
                    (ca * rcp_x) * burley_r + uv.x,
                    (sa * rcp_y) * burley_r + uv.y);

                uint2 m_px = (uint2)floor(s_uv * mask_dim_f);
                uint m_word = asuint(tex_tile_m.Load(int3((int)(m_px.x >> 2u), (int)(m_px.y >> 2u), 0)).x);
                uint m_bit = ((m_px.y & 3u) << 2u) | (m_px.x & 3u);
                if ((m_word & (1u << m_bit)) != 0u)
                {
                    float4 samp = tex_irrad.SampleLevel(s0, s_uv, lod);

                    uint half_hit = 0u;
                    if (need_half_mask)
                    {
                        uint2 h_px = (uint2)(s_uv * float2(screen_w, screen_h));
                        uint2 h_tc = min(h_px >> 1u, mh_max);
                        uint hm_word = asuint(tex_mask_half.Load(int3((int)h_tc.x, (int)h_tc.y, 0)).x);
                        uint hm_shift = ((h_px.y & 1u) << 2u) | ((h_px.x & 1u) << 1u);
                        half_hit = ((hm_word & (mask_bit << hm_shift)) != 0u) ? 1u : 0u;
                    }

                    float2 s_ndc = float2(s_uv.x * 2.0f - 1.0f, s_uv.y * -2.0f + 1.0f);
                    float3 s_ray = float3(
                        ray_x.x * s_ndc.x + (ray_x.y * s_ndc.y + ray_x.z),
                        ray_y.x * s_ndc.x + (ray_y.y * s_ndc.y + ray_y.z),
                        ray_z.x * s_ndc.x + (ray_z.y * s_ndc.y + ray_z.z));
                    float3 dp = s_ray * samp.w - pos_view;
                    float dist_neg_mm = -1000.0f * length(dp);

                    float v35_sq = v35 * v35;
                    float pdf_inv = (k_2pi_r * rcp((4.0f * u) * (v35_sq + 16.0f * u2))) * v35_sq * v35;

                    // Folded Burley profile: exp2(3x) + exp2(x) == e * (e*e + 1), saving 3 exp2/tap
                    float3 e = exp2(k_exp2 * dist_neg_mm);
                    float3 w_rgb = (samp.w > 0.0f)
                        ? ((k_pdf * pdf_inv) * (e * (e * e + 1.0f)))
                        : float3(0.0f, 0.0f, 0.0f);

                    acc_col += w_rgb * samp.xyz;
                    acc_w   += w_rgb;
                    acc_vis += (half_hit != 0u) ? miss_w : 1.0f;
                }
            }

            float vis_scale = acc_vis * rcp(1.0f + f_samples);
            sss_out.x = (acc_w.x == 0.0f) ? diff_center.x : (vis_scale * acc_col.x) * rcp(acc_w.x);
            sss_out.y = (acc_w.y == 0.0f) ? diff_center.y : (vis_scale * acc_col.y) * rcp(acc_w.y);
            sss_out.z = (acc_w.z == 0.0f) ? diff_center.z : (vis_scale * acc_col.z) * rcp(acc_w.z);
        }

        diff_final = diff_center + (sss_out - diff_center) * blend_w;
    }

    // Final albedo modulation + exposure scaling (`0x19d4..0x1a30`)
    RawView rv_exp = open_raw(t0, 0x02a0u);
    float2 exp_mul = rv_exp.buf.Load<float2>(shifted_off(rv_exp.shift, 0x0000u));
    float3 out_rgb = ((diff_final * albedo) * exp_mul.x) * exp_mul.y;
    return float4(out_rgb, 0.0f);
}
