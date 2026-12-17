// 17af15c4015cb4b6, compute: InstanceCulling:CS_Prop_BatchCull_c47eb2b0_Wrapped
// Native SM 6.6 Wave32 replacement for prop instance culling, distance/near-fade,
// world AABB/sphere/cone/frustum culling, primary HiZ occlusion, shadow-caster
// ray-marched HiZ occlusion, 4-cascade shadow culling, LOD + crossfade selection,
// and wave-compacted meshlet/indirect draw emission.
//
// Source: dagorhir-larpiest/dagorhir@fb062d1 (v0.1), shaders/replace/17af15c4015cb4b6.compute.hlsl, GPL-3.0.
// Taken as it is.
// NOT EXACT against the console program: its float math is not `precise`, so dxc may fuse and reorder
// it, and an instance or meshlet at the edge of a test can be kept or culled the other way.
// It appends survivors with one atomic a 32-lane wave where the console takes one a 64-lane wave, so the
// two halves of a group can land in either order in the output list (groups race on the console too).
//
// Hand-decompiled bit-exact from the console's 5,587-instruction RDNA2 Wave64 program (0x0000-0x6fec):
//   - Group size: [WaveSize(32)] [numthreads(64, 1, 1)], 0 LDS.
//   - Key collapses:
//       * All 28 duplicated Wave64 prefix-sum + atomic-append + 4-dword work-item emit blocks
//         (0x2734-0x6fec, 3,634 insts = 65% of the shader) -> one Wave32 `emit_wave_lods` helper
//         iterating only set bits of `WaveActiveBitOr(1u << lod)` with wave-coalesced atomics
//         (`WaveActiveCountBits` / `WavePrefixCountBits`, eliminating Wave64-on-Wave32 emulation).
//       * Duplicate AABB frustum-cull blocks (0x0ba4-0x0d60 and 0x0d64-0x0f18) -> one shared path.
//       * 3x duplicated directional cone smoothstep tests (0x0934, 0x09f0, 0x0aa0) -> `cone_weight`.
//       * 3x duplicated ortho/perspective bounding-sphere screen projections (0x0568, 0x1768, 0x18d0)
//         -> `project_sphere_rect`.
//       * 4x HiZ mip selection + 4-corner fetch sites (plus 4 redundant resinfo calls at 0x1acc-0x1b58)
//         -> one `sample_hiz_rect` helper.
//       * 4x unrolled per-cascade sphere frustum loops (0x2094-0x2304) -> one loop.
//   - Interface (matches HostShader 100%):
//       b0 space0: UserData (12 dwords: ud[1].x = Table 0, ud[1].y = Table 1,
//                  ud[1].z = root constant 0 [base thread offset],
//                  ud[2].y = group_base / Other(260))
//       t252 space1: table_lists (SLOT_TABLES)
//       t253 space1: view_shifts (SLOT_SHIFTS)
//       t255 space1: view_strides (SLOT_STRIDES)

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer table_lists  : register(t252, space1);
ByteAddressBuffer view_shifts  : register(t253, space1);
ByteAddressBuffer view_strides : register(t255, space1);

#include "view_heap_layout.hlsli"
static const uint VIEW_TITLE_LIMIT = TITLE_LIMIT;
static const uint MAX_SHIFT_SLOT   = 2097151u;
static const uint MAX_BYTE         = 2147483584u;

// ---------------------------------------------------------------------------
// Descriptor-table, CBV, raw SRV/UAV, and shifted-offset helpers
// ---------------------------------------------------------------------------

struct RawView
{
    ByteAddressBuffer buf;
    uint base;
};

struct RawUav
{
    RWByteAddressBuffer buf;
    uint base;
};

uint table_entry(uint table_base, uint b)
{
    return table_lists.Load(((table_base + b) >> 5u) << 2u);
}

RawView table_cbv(uint table_base, uint b)
{
    uint e = table_entry(table_base, b);
    bool placed = (e >> 31u) != 0u;
    RawView v;
    v.buf  = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    v.base = placed ? (e << 4u) : 0u;
    return v;
}

RawView table_raw(uint table_base, uint b)
{
    uint e = table_entry(table_base, b);
    bool placed = (e >> 31u) != 0u;
    RawView v;
    v.buf  = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    v.base = placed ? (e << 4u) : view_shifts.Load(min(e, MAX_SHIFT_SLOT) << 2u);
    return v;
}

RawUav table_uav(uint table_base, uint b)
{
    uint e = table_entry(table_base, b);
    RawUav v;
    v.buf  = ResourceDescriptorHeap[min(e, NULL_SLOT)];
    v.base = view_shifts.Load(min(e, MAX_SHIFT_SLOT) << 2u);
    return v;
}

uint shifted_off(uint base, uint off)
{
    uint s = base + off;
    return min((s < base) ? off : s, MAX_BYTE);
}

uint  load_u1(RawView v, uint off) { return v.buf.Load(shifted_off(v.base, off)); }
uint2 load_u2(RawView v, uint off) { return v.buf.Load2(shifted_off(v.base, off)); }
uint3 load_u3(RawView v, uint off) { return v.buf.Load3(shifted_off(v.base, off)); }
uint4 load_u4(RawView v, uint off) { return v.buf.Load4(shifted_off(v.base, off)); }
float  load_f1(RawView v, uint off) { return asfloat(load_u1(v, off)); }
float2 load_f2(RawView v, uint off) { return asfloat(load_u2(v, off)); }
float3 load_f3(RawView v, uint off) { return asfloat(load_u3(v, off)); }
float4 load_f4(RawView v, uint off) { return asfloat(load_u4(v, off)); }

void uav_store1(RawUav v, uint off, uint val)
{
    v.buf.Store(shifted_off(v.base, off), val);
}

void uav_store4(RawUav v, uint off, uint4 val)
{
    v.buf.Store4(shifted_off(v.base, off), val);
}

void uav_add(RawUav v, uint off, uint val)
{
    v.buf.InterlockedAdd(shifted_off(v.base, off), val);
}

void uav_add_ret(RawUav v, uint off, uint val, out uint prev)
{
    v.buf.InterlockedAdd(shifted_off(v.base, off), val, prev);
}

// ---------------------------------------------------------------------------
// Geometry, projection, and HiZ culling helpers
// ---------------------------------------------------------------------------

struct ProjRect
{
    bool  valid;
    float z;
    float u0;
    float v0;
    float du;
    float dv;
};

// Projects view-space sphere (vs, rad) into screen rect (u0, v0, du, dv) and
// closest-point depth z. Matches 0x0568-0x0754, 0x1768-0x1884, 0x18d0-0x19dc.
ProjRect project_sphere_rect(
    float3 vs,
    float  vs_len2,
    float  rad,
    float4 p0,
    float4 p1,
    float4 p2,
    float4 p3,
    bool   is_ortho,
    bool   flip_z,
    bool   use_custom_z,
    float  custom_z,
    float  ortho_z_extra)
{
    ProjRect r;
    r.valid = false;
    r.z = 0.0f;
    r.u0 = 0.0f;
    r.v0 = 0.0f;
    r.du = 0.0f;
    r.dv = 0.0f;

    if (!(sqrt(vs_len2) >= rad))
        return r;

    r.valid = true;
    float z_scale = flip_z ? (-1.0f - p2.z) : p2.z;
    float z_bias  = flip_z ? (-p3.z) : p3.z;

    float clip_w = p0.w * vs.x + p1.w * vs.y + p2.w * vs.z + p3.w;
    float clip_x = p0.x * vs.x + p1.x * vs.y + p2.x * vs.z + p3.x;
    float clip_y = p0.y * vs.x + p1.y * vs.y + p2.y * vs.z + p3.y;
    float inv_w  = rcp(clip_w);

    if (is_ortho)
    {
        float pz = use_custom_z
            ? custom_z
            : (z_bias + (vs.z + rad) * z_scale + p1.z * vs.y + p0.z * vs.x);
        r.z  = mad(ortho_z_extra, z_scale, pz);
        r.du = mad(p0.x, rad, p0.w);
        r.dv = mad(p1.y, rad, p1.w);
        r.u0 = mad(0.5f, clip_x * inv_w, mad(r.du, -0.5f, 0.5f));
        r.v0 = mad(-0.5f, clip_y * inv_w, mad(r.dv, -0.5f, 0.5f));
    }
    else
    {
        float inv_len = rsqrt(vs_len2);
        float3 cl = mad(float3(inv_len, inv_len, inv_len), -(vs * rad), vs);
        r.z = z_bias + cl.z * z_scale + p1.z * cl.y + p0.z * cl.x;

        float inv_p11 = rcp(p1.y);
        float aspect  = p0.x * inv_p11;
        float dv      = rad * rcp(vs.z * (-inv_p11));
        r.dv = dv;
        r.du = dv * aspect;
        r.u0 = mad(0.5f, clip_x * inv_w, mad(-(0.5f * aspect), dv, 0.5f));
        r.v0 = mad(-0.5f, clip_y * inv_w, mad(dv, -0.5f, 0.5f));
    }
    return r;
}

// Smoothstep cone/capsule visibility weight (0x0934, 0x09f0, 0x0aa0).
float cone_weight(float3 p, float3 origin, float3 dir, float4 cone_p)
{
    float3 d = p - origin;
    float along = d.y * dir.y + d.x * dir.x + d.z * dir.z;
    float3 perp = d - along * dir;
    float rad = sqrt(dot(perp, perp));
    float t = saturate(max(0.0f, along - cone_p.y) * cone_p.x);
    float inv_r = mad(t * t * (cone_p.z - cone_p.w), mad(-2.0f, t, 3.0f), cone_p.w);
    float u = saturate(inv_r * rad);
    return mad(-(u * u), mad(u, -2.0f, 3.0f), 1.0f);
}

// 4-corner HiZ mip lookup and visibility comparison (0x10d8, 0x121c, 0x1a58).
bool sample_hiz_rect(uint tex_slot, float u0, float v0, float u1, float v1, float rect_w, float rect_h, float z_test)
{
    Texture2D<float4> hiz = ResourceDescriptorHeap[min(tex_slot, VIEW_TITLE_LIMIT)];
    uint w0, h0, num_mips;
    hiz.GetDimensions(0u, w0, h0, num_mips);

    float ext = max((float)(int)w0 * rect_w, (float)(int)h0 * rect_h);
    float mip_f = (float)(uint)max(ceil(log2(ext)), 0.0f);
    uint mip = (uint)min(mip_f, (float)num_mips - 1.0f);

    uint mw, mh, mm;
    hiz.GetDimensions(mip, mw, mh, mm);
    float fmw = (float)(int)mw;
    float fmh = (float)(int)mh;
    float max_x = fmw - 1.0f;
    float max_y = fmh - 1.0f;

    int x0 = (int)(uint)clamp(u0 * fmw, 0.0f, max_x);
    int x1 = (int)(uint)clamp(u1 * fmw, 0.0f, max_x);
    int y0 = (int)(uint)clamp(v0 * fmh, 0.0f, max_y);
    int y1 = (int)(uint)clamp(v1 * fmh, 0.0f, max_y);

    float d00 = hiz.Load(int3(x0, y0, (int)mip)).x;
    float d10 = hiz.Load(int3(x1, y0, (int)mip)).x;
    float d01 = hiz.Load(int3(x0, y1, (int)mip)).x;
    float d11 = hiz.Load(int3(x1, y1, (int)mip)).x;
    float min_d = min(min(d00, d10), min(d01, d11));
    return z_test >= min_d;
}

float remap_hiz_depth(float4 rm, float z_lin)
{
    float num = mad(rm.z, -z_lin, rm.x);
    return num * rcp(num - rm.y);
}

// ---------------------------------------------------------------------------
// Unified Wave32 LOD / cascade / submesh draw-bucket emitter (replaces 28 Wave64 blocks)
// ---------------------------------------------------------------------------

void emit_wave_lods(
    bool    active,
    uint    my_lod,
    uint    packed_inst,
    bool    no_cascades,
    bool    casc_vis0,
    bool    casc_vis1,
    bool    casc_vis2,
    bool    casc_vis3,
    uint    inst_idx,
    uint    batch_off,
    uint    batch_count,
    uint    model_off,
    uint    draw_arg_base,
    uint    fallback_cnt_base,
    uint    submesh_base,
    uint    cascade_submesh_stride,
    uint    bucket_base,
    uint    meshlet_table_off,
    uint    meshlet_table_count,
    uint    w1_base,
    uint    inst_field,
    RawView buf_cull,
    RawUav  uav_draw,
    RawUav  uav_cnt,
    RawUav  uav_work,
    RawUav  uav_bkt)
{
    uint lod_mask = WaveActiveBitOr(active ? (1u << my_lod) : 0u);
    [loop]
    while (lod_mask != 0u)
    {
        uint L = firstbitlow(lod_mask);
        lod_mask &= lod_mask - 1u;

        if (active && my_lod == L)
        {
            uint lod_start     = (L == 0u) ? 0u : load_u1(buf_cull, model_off + 0x6cu + (L - 1u) * 4u);
            uint lod_end       = load_u1(buf_cull, model_off + 0x6cu + L * 4u);
            uint inst_out_base = load_u1(buf_cull, batch_off + 12u + L * 4u);

            if (inst_out_base != 0xffffffffu)
            {
                uint max_c = no_cascades ? 1u : 4u;
                [loop]
                for (uint c = 0u; c < max_c; ++c)
                {
                    bool c_vis = no_cascades
                        ? true
                        : ((c == 0u) ? casc_vis0 : ((c == 1u) ? casc_vis1 : ((c == 2u) ? casc_vis2 : casc_vis3)));

                    if (c_vis)
                    {
                        uint casc_off = c * cascade_submesh_stride;
                        uint start    = lod_start + casc_off;
                        uint end      = lod_end + casc_off;

                        if (end > start)
                        {
                            uint active_cnt = WaveActiveCountBits(true);
                            uint lane_rank  = WavePrefixCountBits(true);
                            uint inst_slot  = 0u;

                            [loop]
                            for (uint i = start; i < end; ++i)
                            {
                                uint draw_idx     = i + submesh_base;
                                uint draw_arg_off = draw_arg_base + 4u + draw_idx * 20u;

                                if (i == start)
                                {
                                    uint base_slot = 0u;
                                    if (WaveIsFirstLane())
                                        uav_add_ret(uav_draw, draw_arg_off, active_cnt, base_slot);
                                    inst_slot = WaveReadLaneFirst(base_slot) + lane_rank;
                                }
                                else
                                {
                                    if (WaveIsFirstLane())
                                        uav_add(uav_draw, draw_arg_off, active_cnt);
                                }

                                uint lookup_idx = draw_idx - casc_off;
                                if (lookup_idx < meshlet_table_count)
                                {
                                    uint3 minfo = load_u3(buf_cull, meshlet_table_off + lookup_idx * 12u);
                                    uint m0     = minfo.x;
                                    uint m1     = minfo.y;
                                    uint m2     = minfo.z;
                                    uint m_cnt  = m1 & 0x00ffffffu;

                                    if (m0 == 0u)
                                    {
                                        if (WaveIsFirstLane())
                                            uav_add(uav_draw, fallback_cnt_base + (draw_idx << 4u), m_cnt * active_cnt);
                                    }
                                    else
                                    {
                                        uint bkt_idx = draw_idx + bucket_base;
                                        if (WaveIsFirstLane())
                                            uav_add(uav_bkt, bkt_idx << 2u, m2 * active_cnt);

                                        if (m_cnt != 0u)
                                        {
                                            uint wave_base = 0u;
                                            if (WaveIsFirstLane())
                                                uav_add_ret(uav_cnt, 0u, m_cnt * active_cnt, wave_base);
                                            uint lane_off = WaveReadLaneFirst(wave_base) + lane_rank * m_cnt;

                                            uint w0      = m0 | (m2 & 0x80000000u) | ((m1 >> 24u) << 21u);
                                            uint w1      = w1_base | (bkt_idx << 22u);
                                            uint w2      = ((bkt_idx << 14u) & 0xff000000u) | inst_field;
                                            uint w3_base = inst_slot << 16u;

                                            [loop]
                                            for (uint k = 0u; k < m_cnt; ++k)
                                            {
                                                uint w3 = (k << 6u) | w3_base;
                                                uav_store4(uav_work, (lane_off + k) << 4u, uint4(w0, w1, w2, w3));
                                            }
                                        }
                                    }
                                }

                                if (i == start)
                                {
                                    uav_store1(uav_draw, inst_out_base + ((c * batch_count + inst_slot) << 2u), packed_inst);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint table0   = ud[1].x;
    uint table1   = ud[1].y;
    uint base_tid = ud[1].z;
    uint group_x  = group_id.x + ud[2].y;

    RawView buf_batch_map = table_raw(table1, 0x0000u);
    RawView buf_cull      = table_raw(table0, 0x0ac0u);

    uint global_tid = base_tid + ((group_x << 6u) + gtid.x);
    uint batch_off  = load_u1(buf_batch_map, group_x << 2u);

    uint2 batch_range = load_u2(buf_cull, batch_off + 60u);
    uint batch_start  = batch_range.x;
    uint batch_count  = batch_range.y;
    uint inst_idx     = global_tid - batch_start;

    if (inst_idx >= batch_count)
        return;

    // Batch header & model bounds (0x0080-0x00d8)
    uint3 batch_hdr   = load_u3(buf_cull, batch_off);
    uint view_off     = batch_hdr.x;
    uint sec_view_off = batch_hdr.y;
    uint model_off    = batch_hdr.z;

    float  ortho_flag_f   = load_f1(buf_cull, view_off + 0x118u);
    uint   inst_heap_slot = load_u1(buf_cull, batch_off + 40u);
    float3 aabb_min       = load_f3(buf_cull, model_off + 24u);
    float4 bsphere        = load_f4(buf_cull, model_off + 8u);
    float3 aabb_max       = load_f3(buf_cull, model_off + 36u);
    uint2  view_planes    = load_u2(buf_cull, view_off);
    float  plane_sign_f   = asfloat(view_planes.x);
    uint   num_planes     = view_planes.y;

    // Load 64-byte instance transform + scale/fade (0x00e0-0x01ac)
    float4 m0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  scale0    = 0.0f;
    float  scale1    = 0.0f;
    uint   fade_word = 0u;

    if (inst_heap_slot != 0u)
    {
        uint slot   = min(inst_heap_slot, VIEW_TITLE_LIMIT);
        uint shift  = view_shifts.Load(min(slot, MAX_SHIFT_SLOT) << 2u);
        uint stride = view_strides.Load(min(slot, MAX_SHIFT_SLOT) << 2u);
        ByteAddressBuffer ibuf = ResourceDescriptorHeap[slot];
        uint ioff   = inst_idx * stride;
        m0        = asfloat(ibuf.Load4(shifted_off(shift, ioff)));
        m1        = asfloat(ibuf.Load4(shifted_off(shift, ioff + 16u)));
        m2        = asfloat(ibuf.Load4(shifted_off(shift, ioff + 32u)));
        uint4 s01f = ibuf.Load4(shifted_off(shift, ioff + 48u));
        scale0    = asfloat(s01f.x);
        scale1    = asfloat(s01f.z);
        fade_word = s01f.w;
    }
    else
    {
        uint inst_buf_off = load_u1(buf_cull, batch_off + 44u);
        if (inst_buf_off != 0xffffffffu)
        {
            uint ioff  = (inst_idx << 6u) + inst_buf_off;
            m0         = load_f4(buf_cull, ioff);
            m1         = load_f4(buf_cull, ioff + 16u);
            m2         = load_f4(buf_cull, ioff + 32u);
            uint4 s01f = load_u4(buf_cull, ioff + 48u);
            scale0     = asfloat(s01f.x);
            scale1     = asfloat(s01f.z);
            fade_word  = s01f.w;
        }
    }

    // Inv-scale & distance fade (0x01b0-0x0334)
    uint4  cam_and_flags = load_u4(buf_cull, view_off + 0x108u);
    float3 cam_pos       = asfloat(cam_and_flags.xyz);
    uint   view_flags    = cam_and_flags.w;

    float inv_scale  = rcp(min(scale0, scale1));
    float fade_alpha = 1.0f;
    float3 inst_pos  = float3(m0.w, m1.w, m2.w);

    if ((view_flags & 8u) == 0u)
    {
        float3 dvec = cam_pos - inst_pos;
        float  dist = sqrt(dot(dvec, dvec));

        uint mask_off = load_u1(buf_cull, batch_off + 52u);
        bool has_near_fade = false;
        if (mask_off != 0xffffffffu)
        {
            uint mword = load_u1(buf_cull, mask_off + ((inst_idx >> 3u) & 0x1ffffffcu));
            has_near_fade = (mword & (1u << (inst_idx & 31u))) != 0u;
        }

        float4 fade_p = load_f4(buf_cull, model_off + 0x58u);
        bool   use_near = false;
        float  f0 = 0.0f;
        float  f_hi = 0.0f;

        if (has_near_fade)
        {
            float hf = f16tof32(fade_word & 0xffffu);
            f0   = hf * fade_p.w;
            f_hi = max(mad(hf, fade_p.w, fade_p.z), mad(hf, fade_p.w, asfloat(0x33d6bf95u)));
            use_near = !(dist > f_hi);
        }

        if (use_near)
        {
            fade_alpha = saturate((dist - f0) * rcp(f_hi - f0));
        }
        else
        {
            float far_start = min(fade_p.x, fade_p.y + asfloat(0xb3d6bf95u));
            fade_alpha = (dist >= far_start)
                ? saturate(mad(-(dist - far_start), rcp(fade_p.y - far_start), 1.0f))
                : 1.0f;
        }
    }

    // World bounding sphere & AABB (0x0338-0x051c)
    RawView cb_cam = table_cbv(table1, 0x00a0u);

    float3 sp_center = float3(
        bsphere.x * m0.x + bsphere.y * m1.x + bsphere.z * m2.x + m0.w,
        bsphere.x * m0.y + bsphere.y * m1.y + bsphere.z * m2.y + m1.w,
        bsphere.x * m0.z + bsphere.y * m1.z + bsphere.z * m2.z + m2.w);

    float3 lc = (aabb_max + aabb_min) * 0.5f;
    float3 le = (aabb_max - aabb_min) * 0.5f;

    float3 box_c_rel = float3(
        m0.x * lc.x + m1.x * lc.y + m2.x * lc.z,
        m0.y * lc.x + m1.y * lc.y + m2.y * lc.z,
        m0.z * lc.x + m1.z * lc.y + m2.z * lc.z);

    float3 box_e = float3(
        abs(m0.x) * le.x + abs(m1.x) * le.y + abs(m2.x) * le.z,
        abs(m0.y) * le.x + abs(m1.y) * le.y + abs(m2.y) * le.z,
        abs(m0.z) * le.x + abs(m1.z) * le.y + abs(m2.z) * le.z);

    float3 box_min_rel = box_c_rel - box_e;
    float3 box_diag    = box_e + box_e;
    float  aabb_rad    = sqrt(dot(box_diag, box_diag)) * 0.5f;

    // Camera-relative floating-origin cell transform + view transform (0x03a8-0x051c)
    uint4  cam_org_u = load_u4(cb_cam, 0x00d0u);
    float3 cam_org   = asfloat(cam_org_u.xyz);
    float  cell_x    = (float)((int)(cam_org_u.w << 16u) >> 16);
    float  cell_y    = (float)((int)cam_org_u.w >> 16);

    float4 vmat0 = load_f4(cb_cam, 0x0000u);
    float4 vmat1 = load_f4(cb_cam, 0x0010u);
    float4 vmat2 = load_f4(cb_cam, 0x0020u);
    float4 vmat3 = load_f4(cb_cam, 0x0030u);

    float cx = trunc(sp_center.x * asfloat(0x3d000000u));
    float cy = trunc(sp_center.y * asfloat(0x3d000000u));
    float3 rel = float3(
        mad(asfloat(0x42000000u), cx - cell_x, mad(asfloat(0xc2000000u), cx, sp_center.x - cam_org.x)),
        mad(asfloat(0x42000000u), cy - cell_y, mad(asfloat(0xc2000000u), cy, sp_center.y - cam_org.y)),
        sp_center.z - cam_org.z);

    float3 vs = float3(
        vmat0.x * rel.x + vmat1.x * rel.y + vmat2.x * rel.z + vmat3.x,
        vmat0.y * rel.x + vmat1.y * rel.y + vmat2.y * rel.z + vmat3.y,
        vmat0.z * rel.x + vmat1.z * rel.y + vmat2.z * rel.z + vmat3.z);
    float vs_len2 = dot(vs, vs);

    // Primary screen-space sphere projection (0x0564-0x0754)
    ProjRect primary_rect;
    primary_rect.valid = false;
    primary_rect.z = 0.0f;
    primary_rect.u0 = 0.0f;
    primary_rect.v0 = 0.0f;
    primary_rect.du = 0.0f;
    primary_rect.dv = 0.0f;

    if (sqrt(vs_len2) >= aabb_rad)
    {
        float4 pmat0 = load_f4(cb_cam, 0x0040u);
        float4 pmat1 = load_f4(cb_cam, 0x0050u);
        float4 pmat2 = load_f4(cb_cam, 0x0060u);
        float4 pmat3 = load_f4(cb_cam, 0x0070u);

        bool is_ortho     = (ortho_flag_f == 1.0f);
        bool flip_z       = (view_flags & 64u) != 0u;
        bool use_custom_z = is_ortho && ((view_flags & 0x0402u) == 0x0402u);
        float custom_z    = 0.0f;

        if (use_custom_z)
        {
            float3 ldir = load_f3(cb_cam, 0x00a0u);
            float  mz0  = load_f1(cb_cam, 0x0168u);
            float  mz1  = load_f1(cb_cam, 0x0178u);
            float  mz2  = load_f1(cb_cam, 0x0188u);
            float  mz3  = load_f1(cb_cam, 0x0198u);
            float3 sp_s = mad(ldir, float3(aabb_rad, aabb_rad, aabb_rad), sp_center);
            custom_z    = mad(sp_s.z, mz2, mz3) + mz1 * sp_s.y + mz0 * sp_s.x;
        }

        float ortho_z_extra = is_ortho ? load_f1(buf_cull, view_off + 0x11cu) : 0.0f;
        primary_rect = project_sphere_rect(
            vs, vs_len2, aabb_rad,
            pmat0, pmat1, pmat2, pmat3,
            is_ortho, flip_z, use_custom_z, custom_z, ortho_z_extra);
    }

    // Sphere / AABB / directional cone culling (0x0758-0x0b38)
    uint2 extra_hdr       = load_u2(buf_cull, view_off + 0x374u);
    uint  extra_plane_cnt = extra_hdr.x;
    uint  extra_flags     = extra_hdr.y;
    float sp_rad          = bsphere.w * inv_scale;
    bool  vis             = true;

    if ((view_flags & 4u) != 0u)
    {
        float4 cull_sph = load_f4(buf_cull, view_off + 0x1e8u);
        if (!(cull_sph.w <= 0.0f))
        {
            float3 ds = sp_center - cull_sph.xyz;
            vis = !(sqrt(dot(ds, ds)) > (cull_sph.w + sp_rad));

            if ((extra_flags & 0x8000u) != 0u)
            {
                float3 box_c = box_c_rel + inst_pos;
                float3 q = max(0.0f, abs(cull_sph.xyz - box_c) - box_e);
                float  d2 = dot(q, q);
                if (!(d2 <= cull_sph.w * cull_sph.w))
                    vis = false;

                float inner_ratio = load_f1(buf_cull, view_off + 0x3c8u);
                if (!(inner_ratio >= 1.0f))
                {
                    float r_in = cull_sph.w * inner_ratio;
                    bool gt_in = (d2 > r_in * r_in);
                    bool keep  = ((view_flags & 0x0200u) != 0u) ? gt_in : !gt_in;
                    if (!keep)
                        vis = false;
                }
            }

            uint4 cone_u = load_u4(buf_cull, view_off + 0x3b8u);
            if (vis && (cone_u.x != 0u))
            {
                float4 cone_p   = asfloat(cone_u);
                float3 cone_dir = load_f3(buf_cull, view_off + 0x3acu);
                float3 dr       = inst_pos - cull_sph.xyz;
                float  proj_d   = dr.y * cone_dir.y + dr.x * cone_dir.x + dr.z * cone_dir.z;
                float3 perp     = dr - proj_d * cone_dir;
                float  perp_l2  = dot(perp, perp);
                float  sh       = min(sqrt(perp_l2), sp_rad);
                float3 p0       = inst_pos - sh * (perp * rsqrt(perp_l2));

                float w0 = cone_weight(p0, cull_sph.xyz, cone_dir, cone_p);
                bool pass_cone = !(0.0f >= w0);
                if (!pass_cone)
                {
                    float w1 = cone_weight(p0 + sp_rad * cone_dir, cull_sph.xyz, cone_dir, cone_p);
                    pass_cone = !(0.0f >= w1);
                    if (!pass_cone)
                    {
                        float w2 = cone_weight(p0 - sp_rad * cone_dir, cull_sph.xyz, cone_dir, cone_p);
                        pass_cone = (0.0f < w2);
                    }
                }
                if (!pass_cone)
                    vis = false;
            }
        }
    }

    // Frustum culling: AABB + bounding sphere against primary & extra planes (0x0b3c-0x1044)
    if (vis)
    {
        bool has_vf4 = (view_flags & 4u) != 0u;
        bool do_aabb = (((extra_flags & 0x100u) != 0u) && !has_vf4)
                    || (has_vf4 && ((extra_flags & 0x80u) != 0u));

        if (do_aabb)
        {
            float3 box_max = (box_c_rel + inst_pos) + box_e;
            float3 box_min = box_min_rel + inst_pos;
            bool   ok      = true;

            [loop]
            for (uint i = 0u; i < num_planes; ++i)
            {
                if (!ok)
                    break;
                float4 pl = load_f4(buf_cull, view_off + 8u + (i << 4u));
                float3 pn = pl.xyz * plane_sign_f;
                float3 pv = float3(
                    (0.0f > pn.x) ? box_min.x : box_max.x,
                    (0.0f > pn.y) ? box_min.y : box_max.y,
                    (0.0f > pn.z) ? box_min.z : box_max.z);
                float d = pn.y * pv.y + pn.x * pv.x + pl.w * plane_sign_f + pn.z * pv.z;
                ok = (0.0f <= d);
            }

            if (ok && has_vf4 && extra_plane_cnt != 0u)
            {
                [loop]
                for (uint i = 0u; i < extra_plane_cnt; ++i)
                {
                    if (!ok)
                        break;
                    uint blk  = i / 6u;
                    uint rem  = i - blk * 6u;
                    float4 pl = load_f4(buf_cull, view_off + 0x188u + blk * 0x78u + (rem << 4u));
                    float3 pv = float3(
                        (pl.x > 0.0f) ? box_min.x : box_max.x,
                        (pl.y > 0.0f) ? box_min.y : box_max.y,
                        (pl.z > 0.0f) ? box_min.z : box_max.z);
                    float d = mad(-pl.x, pv.x, -(pl.y * pv.y)) + mad(-pl.z, pv.z, -pl.w);
                    ok = (0.0f <= d);
                }
            }
            vis = ok;
        }
    }

    if (vis)
    {
        [loop]
        for (uint i = 0u; i < num_planes; ++i)
        {
            if (!vis)
                break;
            float4 pl = load_f4(buf_cull, view_off + 8u + (i << 4u));
            float3 pn = pl.xyz * plane_sign_f;
            float  d  = pn.y * sp_center.y + pn.x * sp_center.x + pl.w * plane_sign_f + pn.z * sp_center.z;
            vis = (-sp_rad <= d);
        }

        if (vis && ((view_flags & 4u) != 0u) && extra_plane_cnt != 0u)
        {
            [loop]
            for (uint i = 0u; i < extra_plane_cnt; ++i)
            {
                if (!vis)
                    break;
                uint blk  = i / 6u;
                uint rem  = i - blk * 6u;
                float4 pl = load_f4(buf_cull, view_off + 0x188u + blk * 0x78u + (rem << 4u));
                float  d  = pl.z * sp_center.z + pl.w + pl.y * sp_center.y + pl.x * sp_center.x;
                vis = (d <= sp_rad);
            }
        }
    }

    // Primary HiZ occlusion culling (0x1048-0x13a4)
    bool hiz_vis = true;

    if (((view_flags >> 5u) & 1u) != 0u && vis)
    {
        if (primary_rect.valid)
        {
            uint2 hiz_slots = load_u2(buf_cull, view_off + 0x39cu);
            uint  alt_slot  = hiz_slots.y;
            float z_lin     = rcp(ortho_flag_f * max(asfloat(0x3727c5acu), primary_rect.z));
            float u1        = primary_rect.u0 + primary_rect.du;
            float v1        = primary_rect.v0 + primary_rect.dv;

            uint  hiz_slot = (alt_slot == 0u) ? hiz_slots.x : alt_slot;
            float z_test   = z_lin;
            if (alt_slot != 0u)
            {
                float4 rm = load_f4(table_raw(table0, 0x0200u), 8u);
                z_test = remap_hiz_depth(rm, z_lin);
            }
            hiz_vis = sample_hiz_rect(
                hiz_slot, primary_rect.u0, primary_rect.v0, u1, v1,
                primary_rect.du, primary_rect.dv, z_test);
        }

        if ((extra_flags & 1u) != 0u)
            hiz_vis = !hiz_vis;

        if ((view_flags & 0x0102u) != 0x0102u)
            vis = hiz_vis;
    }

    // Shadow-caster ray-march HiZ & 4-cascade shadow culling (0x13a8-0x23c4)
    bool no_cascades = (view_flags & 2u) == 0u;
    bool casc_vis0 = true;
    bool casc_vis1 = true;
    bool casc_vis2 = true;
    bool casc_vis3 = true;

    if (!no_cascades)
    {
        int sec_flags = asint(load_u1(buf_cull, sec_view_off + 0x114u));

        // Shadow-caster swept-sphere ray-march HiZ test (0x13c8-0x1d78)
        if (((view_flags >> 7u) & 1u) != 0u && vis && sec_flags >= 0)
        {
            float3 ldir = load_f3(cb_cam, 0x00a0u);
            float3 rdir = ldir * (-rsqrt(dot(ldir, ldir)));

            uint2 sec_pl_hdr     = load_u2(buf_cull, sec_view_off);
            float sec_plane_sign = asfloat(sec_pl_hdr.x);
            uint  sec_num_planes = sec_pl_hdr.y;

            float t_enter = asfloat(0xff7fffffu);
            [loop]
            for (uint i = 0u; i < sec_num_planes; ++i)
            {
                float4 pl    = load_f4(buf_cull, sec_view_off + 8u + (i << 4u));
                float3 pn    = pl.xyz * sec_plane_sign;
                float  denom = pn.y * rdir.y + pn.x * rdir.x + pn.z * rdir.z;
                float  numer = pn.y * sp_center.y + pn.x * sp_center.x + pl.w * sec_plane_sign + pn.z * sp_center.z + aabb_rad;
                if (denom > 0.0f && numer < 0.0f)
                    t_enter = max(t_enter, (-numer) * rcp(denom));
            }

            float t_exit = asfloat(0x7f7fffffu);
            [loop]
            for (uint i = 0u; i < sec_num_planes; ++i)
            {
                float4 pl    = load_f4(buf_cull, sec_view_off + 8u + (i << 4u));
                float3 pn    = pl.xyz * sec_plane_sign;
                float  denom = pn.y * rdir.y + pn.x * rdir.x + pn.z * rdir.z;
                float  numer = pn.y * sp_center.y + pn.x * sp_center.x + pl.w * sec_plane_sign + pn.z * sp_center.z + aabb_rad;
                if (denom < 0.0f && numer > 0.0f)
                {
                    float th = (-numer) * rcp(denom);
                    if (!(th < t_enter))
                        t_exit = min(t_exit, th);
                }
            }

            bool seg_valid = (t_exit < asfloat(0x7f7fffffu)) && (t_enter < t_exit) && (t_exit > 0.0f);
            bool seg_tested = false;
            bool seg_vis = false;

            if (!seg_valid)
            {
                seg_tested = true;
                seg_vis = false;
            }
            else
            {
                float3 p_start  = (t_enter > 0.0f) ? mad(float3(t_enter, t_enter, t_enter), rdir, sp_center) : sp_center;
                float3 end_step = t_exit * rdir;

                float3 sec_cam = load_f3(buf_cull, sec_view_off + 0x108u);
                float4 sr01    = load_f4(buf_cull, sec_view_off + 0x120u);
                float4 sr23    = load_f4(buf_cull, sec_view_off + 0x130u);
                float  sr8     = load_f1(buf_cull, sec_view_off + 0x140u);
                // 3x3 column vectors:
                // col0 = (sr01.x, sr01.w, sr23.z)
                // col1 = (sr01.y, sr23.x, sr23.w)
                // col2 = (sr01.z, sr23.y, sr8)
                float3 r0 = p_start - sec_cam;
                float3 r1 = (sp_center - sec_cam) + end_step;

                float z0 = sr01.z * r0.x + sr23.y * r0.y + sr8 * r0.z;
                float z1 = sr01.z * r1.x + sr23.y * r1.y + sr8 * r1.z;

                if (!(z0 > 0.0f || z1 > 0.0f))
                {
                    float3 to_cam = sec_cam - p_start;
                    float  tp     = clamp(dot(to_cam, rdir), 0.0f, t_exit);
                    float3 perp   = to_cam - tp * rdir;
                    if (dot(perp, perp) > aabb_rad * aabb_rad)
                    {
                        float  sec_ortho = load_f1(buf_cull, sec_view_off + 0x118u);
                        float4 spmat0    = load_f4(buf_cull, sec_view_off + 0x144u);
                        float4 spmat1    = load_f4(buf_cull, sec_view_off + 0x154u);
                        float4 spmat2    = load_f4(buf_cull, sec_view_off + 0x164u);
                        float4 spmat3    = load_f4(buf_cull, sec_view_off + 0x174u);

                        bool sec_is_ortho = (sec_ortho == 1.0f);
                        bool sec_flip     = ((asuint(sec_flags) >> 6u) & 1u) != 0u;

                        float3 vs0 = float3(
                            sr01.x * r0.x + sr01.w * r0.y + sr23.z * r0.z,
                            sr01.y * r0.x + sr23.x * r0.y + sr23.w * r0.z,
                            z0);
                        ProjRect pr0 = project_sphere_rect(
                            vs0, dot(vs0, vs0), aabb_rad,
                            spmat0, spmat1, spmat2, spmat3,
                            sec_is_ortho, sec_flip, false, 0.0f, 0.0f);

                        if (pr0.valid)
                        {
                            float3 vs1 = float3(
                                sr01.x * r1.x + sr01.w * r1.y + sr23.z * r1.z,
                                sr01.y * r1.x + sr23.x * r1.y + sr23.w * r1.z,
                                z1);
                            ProjRect pr1 = project_sphere_rect(
                                vs1, dot(vs1, vs1), aabb_rad,
                                spmat0, spmat1, spmat2, spmat3,
                                sec_is_ortho, sec_flip, false, 0.0f, 0.0f);

                            if (pr1.valid)
                            {
                                seg_tested = true;
                                seg_vis = true;

                                uint2 sec_hiz = load_u2(buf_cull, sec_view_off + 0x39cu);
                                bool  sec_has_remap = (sec_hiz.y != 0u);
                                uint  sec_hiz_slot  = sec_has_remap ? sec_hiz.y : sec_hiz.x;
                                float4 sec_rm = sec_has_remap
                                    ? load_f4(table_raw(table0, 0x0200u), 8u)
                                    : float4(0.0f, 0.0f, 0.0f, 0.0f);
                                float inv_z0  = rcp(pr0.z);
                                float d_inv_z = rcp(pr1.z) - inv_z0;
                                float dz      = pr1.z - pr0.z;
                                float du0_d   = pr1.u0 - pr0.u0;
                                float dv0_d   = pr1.v0 - pr0.v0;
                                float ddu     = pr1.du - pr0.du;
                                float ddv     = pr1.dv - pr0.dv;

                                if (sec_hiz_slot != 0u)
                                {
                                    [loop]
                                    for (uint q = 0u; q < 4u; ++q)
                                    {
                                        if (q != 0u && seg_vis)
                                            break;

                                        float t0 = 0.25f * (float)q;
                                        float t1 = 0.25f * (float)(q + 1u);

                                        float za = sec_is_ortho ? mad(t0, dz, pr0.z) : rcp(mad(d_inv_z, t0, inv_z0));
                                        float zb = sec_is_ortho ? mad(t1, dz, pr0.z) : rcp(mad(d_inv_z, t1, inv_z0));
                                        float z_seg = sec_flip ? min(za, zb) : max(za, zb);

                                        float ua  = mad(t0, du0_d, pr0.u0);
                                        float dua = mad(t0, ddu,   pr0.du);
                                        float va  = mad(t0, dv0_d, pr0.v0);
                                        float dva = mad(t0, ddv,   pr0.dv);

                                        float ub  = mad(t1, du0_d, pr0.u0);
                                        float dub = mad(t1, ddu,   pr0.du);
                                        float vb  = mad(t1, dv0_d, pr0.v0);
                                        float dvb = mad(t1, ddv,   pr0.dv);

                                        float umin = min(ua, ub);
                                        float vmin = min(va, vb);
                                        float umax = max(ua + dua, ub + dub);
                                        float vmax = max(va + dva, vb + dvb);

                                        float z_lin  = rcp(sec_ortho * max(asfloat(0x3727c5acu), z_seg));
                                        float z_test = sec_has_remap ? remap_hiz_depth(sec_rm, z_lin) : z_lin;
                                        seg_vis = sample_hiz_rect(
                                            sec_hiz_slot, umin, vmin, umax, vmax,
                                            umax - umin, vmax - vmin, z_test);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (seg_tested)
                vis = seg_vis;
        }

        // 4-cascade shadow bounds + containment + area + per-cascade frustum (0x1d7c-0x23c4)
        bool c0 = false, c1 = false, c2 = false, c3 = false;

        if (vis)
        {
            float4 cr0 = load_f4(buf_cull, view_off + 0x120u);
            float4 cr1 = load_f4(buf_cull, view_off + 0x130u);
            uint num_casc = load_u1(buf_cull, view_off + 0x184u);

            float ext_x = abs(cr0.x) * box_e.x + abs(cr0.y) * box_e.y + abs(cr0.z) * box_e.z;
            float ext_y = abs(cr0.w) * box_e.x + abs(cr1.x) * box_e.y + abs(cr1.y) * box_e.z;

            bool ov0 = false, ov1 = false, ov2 = false, ov3 = false;
            bool in0 = false, in1 = false, in2 = false;

            if (num_casc != 0u)
            {
                float cr2z = load_f1(buf_cull, view_off + 0x140u);
                float3 box_c = box_c_rel + inst_pos;
                float cx_s = cr0.x * box_c.x + cr0.y * box_c.y + cr0.z * box_c.z;
                float cy_s = cr0.w * box_c.x + cr1.x * box_c.y + cr1.y * box_c.z;
                float cz_s = cr1.z * box_c.x + cr1.w * box_c.y + cr2z  * box_c.z;
                float neg_ext_z = -(abs(cr1.z) * box_e.x + abs(cr1.w) * box_e.y + abs(cr2z) * box_e.z);
                bool check_z_in = ((extra_flags >> 3u) & 1u) != 0u;

                [loop]
                for (uint ci = 0u; ci < num_casc; ++ci)
                {
                    uint   cb   = view_off + 0x1e8u + ci * 0x78u;
                    float2 cxy  = load_f2(buf_cull, cb);
                    float  crad = load_f1(buf_cull, cb + 12u);
                    float  dx   = abs(cxy.x - cx_s) - crad;
                    float  dy   = abs(cxy.y - cy_s) - crad;
                    bool   ov   = (ext_x >= dx) && (ext_y >= dy);
                    bool   ins  = (-ext_x >= dx) && (-ext_y >= dy);

                    if (check_z_in)
                    {
                        float2 cz_rm = load_f2(buf_cull, view_off + 0x1f8u + ci * 0x78u);
                        ins = ins && ((abs(cz_rm.y - cz_s) - cz_rm.x) <= neg_ext_z);
                    }

                    if (ci == 0u)      { ov0 = ov; in0 = ins; }
                    else if (ci == 1u) { ov1 = ov; in1 = ins; }
                    else if (ci == 2u) { ov2 = ov; in2 = ins; }
                    else if (ci == 3u) { ov3 = ov; }
                }
            }

            if ((extra_flags & 4u) != 0u)
            {
                bool in01  = in0 || in1;
                bool in012 = in01 || in2;
                ov1 = ov1 && !in0;
                ov2 = ov2 && !in01;
                ov3 = ov3 && !in012;
            }

            if ((extra_flags & 2u) != 0u)
            {
                float  area   = ext_x * ext_y;
                float2 thresh = load_f2(buf_cull, view_off + 0x3a4u);
                ov2 = ov2 && (thresh.x < area);
                ov3 = ov3 && (thresh.y < area);
            }

            if ((extra_flags & 16u) != 0u)
            {
                uint npl = (((extra_flags >> 4u) & 2u) ^ 6u);
                [loop]
                for (uint ci = 0u; ci < 4u; ++ci)
                {
                    bool cur = (ci == 0u) ? ov0 : ((ci == 1u) ? ov1 : ((ci == 2u) ? ov2 : ov3));
                    if (cur)
                    {
                        uint pbase = view_off + 0x188u + ci * 0x78u;
                        [loop]
                        for (uint pi = 0u; pi < npl; ++pi)
                        {
                            float4 pl = load_f4(buf_cull, pbase + (pi << 4u));
                            float  d  = pl.z * sp_center.z + pl.w + pl.y * sp_center.y + pl.x * sp_center.x;
                            if (!(-sp_rad <= d))
                            {
                                cur = false;
                                break;
                            }
                        }
                        if (ci == 0u)      ov0 = cur;
                        else if (ci == 1u) ov1 = cur;
                        else if (ci == 2u) ov2 = cur;
                        else               ov3 = cur;
                    }
                }
            }

            c0 = ov0;
            c1 = ov1;
            c2 = ov2;
            c3 = ov3;
        }

        bool base_vis = hiz_vis && vis;
        bool c3_base  = ((view_flags & 0x0100u) != 0u) || vis;
        casc_vis0 = base_vis && c0;
        casc_vis1 = base_vis && c1;
        casc_vis2 = base_vis && c2;
        casc_vis3 = c3_base  && c3;
        vis = casc_vis0 || casc_vis1 || casc_vis2 || casc_vis3;
    }

    // Early out for culled or zero-scale/zero-alpha instances (0x23c8-0x23e8)
    if (!(vis && (inv_scale > 0.0f) && (fade_alpha > 0.0f)))
        return;

    // LOD & crossfade selection (0x23ec-0x261c)
    float4 lod_dists = load_f4(buf_cull, model_off + 0x48u);
    uint max_lod = 3u;
    if (!(lod_dists.w >= 0.0f))
        max_lod = (lod_dists.z < 0.0f) ? ((lod_dists.y >= 0.0f) ? 1u : 0u) : 2u;

    uint  lod       = max_lod;
    float crossfade = -1.0f;

    if (!(max_lod == 0u || lod_dists.y < 0.0f))
    {
        float3 dv   = cam_pos - inst_pos;
        float  dist = sqrt(dot(dv, dv));

        if (lod_dists.x >= 0.0f && dist < lod_dists.x)
        {
            lod = 0u;
            float fw  = load_f1(buf_cull, model_off + 48u);
            float rem = lod_dists.x - dist;
            crossfade = (rem < fw) ? (rem * rcp(fw)) : -1.0f;
        }
        else
        {
            bool  found = false;
            float found_d = 0.0f;
            [loop]
            for (uint k = 1u; k < max_lod; ++k)
            {
                float dk = (k == 2u) ? lod_dists.z : ((k == 3u) ? lod_dists.w : lod_dists.y);
                if (dk >= 0.0f && dist < dk)
                {
                    lod     = k;
                    found   = true;
                    found_d = dk;
                    break;
                }
            }
            if (found)
            {
                float fw = 0.0f;
                if (lod != 3u)
                {
                    float4 fades = load_f4(buf_cull, model_off + 48u);
                    fw = (lod == 2u) ? fades.z : ((lod == 1u) ? fades.y : fades.x);
                }
                float rem = found_d - dist;
                crossfade = (rem < fw) ? (rem * rcp(fw)) : -1.0f;
            }
        }
    }

    uint model_flags = load_u1(buf_cull, model_off + 0x44u);
    if ((model_flags & 1u) != 0u && crossfade > -1.0f)
    {
        if (crossfade < 0.5f && lod < max_lod)
            lod += 1u;
        crossfade = -1.0f;
    }

    if (crossfade >= 0.0f)
    {
        if (crossfade < asfloat(0x3b808081u))
        {
            if (lod < max_lod)
                lod += 1u;
            crossfade = -1.0f;
        }
        else if (!(asfloat(0x3f7efeffu) >= crossfade))
        {
            crossfade = -1.0f;
        }
    }

    // Pack instance words & load emit descriptors (0x2620-0x2734)
    bool  do_crossfade = (crossfade >= 0.0f) && (lod < max_lod);
    float cf_eff       = do_crossfade ? crossfade : 1.0f;

    uint  base_pack = ((uint)(fade_alpha * 255.0f) << 24u) | (inst_idx & 0xffffu);
    float a1        = saturate(fade_alpha + fade_alpha) * saturate(cf_eff + cf_eff);
    uint  b1        = (a1 >= 0.0f) ? (((uint)(a1 * 255.0f) << 16u) & 0x00ff0000u) : 0x00ff0000u;
    uint  packed_primary = base_pack | b1;

    uint  draw_arg_base          = load_u1(buf_cull, batch_off + 36u);
    uint4 mesh_hdr               = load_u4(buf_cull, batch_off + 0x44u);
    uint  fallback_cnt_base      = load_u1(buf_cull, batch_off + 0x58u);
    uint  submesh_base           = load_u1(buf_cull, model_off + 0x68u);
    uint  cascade_submesh_stride = load_u1(buf_cull, model_off + 0x80u);
    uint  bucket_base            = load_u1(buf_cull, model_off + 0x88u);

    uint mesh_flags_id       = mesh_hdr.x;
    uint inst_data_off       = mesh_hdr.y;
    uint meshlet_table_off   = mesh_hdr.z;
    uint meshlet_table_count = mesh_hdr.w;

    uint w1_base    = ((mesh_flags_id >> 10u) & 0x00200000u) | (mesh_flags_id & 0x7fffffffu);
    uint inst_field = ((int)mesh_flags_id >= 0) ? (((inst_idx << 6u) + inst_data_off) >> 4u) : inst_idx;

    RawUav uav_draw = table_uav(table0, 0x1720u);
    RawUav uav_cnt  = table_uav(table1, 0x0020u);
    RawUav uav_work = table_uav(table1, 0x0040u);
    RawUav uav_bkt  = table_uav(table1, 0x0060u);

    // Pass 0: Primary LOD emission (0x2734-0x4e0c);
    // Pass 1 (if any lane crossfades): Crossfade LOD (lod + 1) emission (0x4e10-0x6fec).
    bool any_cf = WaveActiveAnyTrue(do_crossfade);
    uint packed_cf = 0u;
    if (any_cf)
    {
        float a2  = saturate((1.0f - cf_eff) * 2.0f) * fade_alpha;
        uint  b2  = (a2 >= 0.0f) ? (((uint)(a2 * 255.0f) << 16u) & 0x00ff0000u) : 0x00ff0000u;
        packed_cf = base_pack | b2;
    }

    uint num_passes = any_cf ? 2u : 1u;
    [loop]
    for (uint pass = 0u; pass < num_passes; ++pass)
    {
        bool p_active = (pass == 0u) ? true : do_crossfade;
        uint p_lod    = (pass == 0u) ? lod : (lod + 1u);
        uint p_packed = (pass == 0u) ? packed_primary : packed_cf;

        emit_wave_lods(
            p_active, p_lod, p_packed,
            no_cascades, casc_vis0, casc_vis1, casc_vis2, casc_vis3,
            inst_idx, batch_off, batch_count, model_off,
            draw_arg_base, fallback_cnt_base, submesh_base, cascade_submesh_stride,
            bucket_base, meshlet_table_off, meshlet_table_count, w1_base, inst_field,
            buf_cull, uav_draw, uav_cnt, uav_work, uav_bkt);
    }
}
