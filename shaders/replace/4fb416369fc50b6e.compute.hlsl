// 4fb416369fc50b6e, compute: BatchCullMeshlets (16-byte work-item variant)
// Per-meshlet floating-origin 32m-tile camera-relative transform, backface normal-cone
// culling (perspective and directional/ortho), 4-plane view-frustum sphere culling,
// 4x4 Reverse-Z Hi-Z depth-pyramid occlusion culling, and Wave32-coalesced indirect append.
//
// Source: dagorhir-larpiest/dagorhir@fb062d1 (v0.1), shaders/replace/4fb416369fc50b6e.compute.hlsl, GPL-3.0.
// Taken as it is.
// NOT EXACT against the console program: its float math is not `precise`, so dxc may fuse and reorder
// it, and an instance or meshlet at the edge of a test can be kept or culled the other way.
// It appends survivors with one atomic a wave where the console takes one a lane, so they can land in
// another order in the output list (the console's order is not fixed either: its lanes race).
// Its Hi-Z test loads only the texels its footprint covers (the console loads all 16 of its 4 x 4 block).
//
// Hand-decompiled bit-exact from the console's 1,901-instruction RDNA2 program
// (9,856 B, FNV-1a 0xf21f9b1dd81cb5d2, 0 loops, 0 LDS):
//   - Group size: [WaveSize(32)] [numthreads(64, 1, 1)]. Zero LDS, zero cross-wave ops.
//   - Interface (subset of HostShader, exact PSV0 match):
//       b0 space0: 12 dwords (UserData)
//         ud[1].x (dword 4): Table 0 (root param 0)
//         ud[1].y (dword 5): Constants dword 0 (base work-item index)
//         ud[1].z (dword 6): Constants dword 1 ([25:0] counter stride, bit 26 ortho cone flag)
//         ud[2].y (dword 9): Other(260) (USER_GROUP_BASE added to SV_GroupID.x)
//       t252 space1: table_lists  (SLOT_TABLES)
//       t253 space1: raw_shifts   (SLOT_SHIFTS)
//       t255 space1: view_strides (SLOT_STRIDES, for ResourceHeap transform CBV vs SRV)
//   - Table 0 (ud[1].x):
//       +0x00: Buffer<float4>        -> bucket base table (0xFFFFFFFF -> overflow +64 counter)
//       +0x20: ByteAddressBuffer     -> viewport/Hi-Z dimensions at [0x44..0x4B]
//       +0x40: ByteAddressBuffer     -> 16-byte work-item buffer indexed by work_idx << 4
//       +0x60: Texture2D<float4>     -> Reverse-Z Hi-Z depth pyramid (explicit-mip Load)
//       +0x80: RWBuffer<float4>      -> surviving meshlet list: (inst_upper << 16) | meshlet_idx
//       +0xA0: RWByteAddressBuffer   -> per-bucket meshlet counters (InterlockedAdd)
//       +0xC0: CBV (b0)              -> view [0x00..0x3F], proj [0x40..0x7F],
//                                       ortho cone dir [0xA0..0xAB], camera origin+tile [0xD0..0xDF],
//                                       view-proj [0x160..0x19F]
//   - Optimizations vs baseline translation:
//       * Collapses all 4 duplicated 350-inst Hi-Z blocks and both duplicated frustum blocks.
//       * Collapses 4x GetDimensions + 16x TextureLoad per Hi-Z site -> 1x GetDimensions +
//         tight nx*ny loop skipping unmasked texels.
//       * Coalesces 4 scalar work-item loads -> 1x Load4, 2 per-lane meshlet loads -> 1x Load4,
//         and 12 scalar transform loads -> 3x Load4 (with 3-row CBV fallback via t255).
//       * Defers transform & CBV opens until after bounds check and (cull_flags & 7) != 0,
//         hoists CBV b0 open once, drops all BYTES_IN_HEAP / ULDC branch diamonds, and removes
//         redundant WaveReadLaneFirst.
//       * Coalesces per-thread InterlockedAdd into 1 Wave32 atomic per surviving wave (and
//         1 atomic of +64 per group on the out_base_raw == 0xFFFFFFFF early-out path).

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer table_lists  : register(t252, space1);
ByteAddressBuffer raw_shifts   : register(t253, space1);
ByteAddressBuffer view_strides : register(t255, space1);

struct RawCB
{
    float4 row[4096];
};

#include "view_heap_layout.hlsli"
static const uint MAX_SHIFT_IDX  = 2097151u;
static const uint MAX_BYTE_OFF   = 2147483584u;
static const uint MAX_ELEMENT    = 134217727u;

uint table0_entry(uint byteOff)
{
    return table_lists.Load(((ud[1].x + byteOff) >> 5u) << 2u);
}

uint add_shift(uint off, uint shift)
{
    uint biased = off + shift;
    uint res = (biased < shift) ? off : biased;
    return min(res, MAX_BYTE_OFF);
}

// Non-CBV raw SRVs in Table 0 (HostShader::slot_views = EVERY_ENTRY guarantees bit 31 = 0).
ByteAddressBuffer open_table_srv(uint byteOff, out uint shift)
{
    uint e = table0_entry(byteOff);
    shift = raw_shifts.Load(min(e, MAX_SHIFT_IDX) << 2u);
    ByteAddressBuffer b = ResourceDescriptorHeap[min(e, NULL_SLOT)];
    return b;
}

// CBV in Table 0 (+0xC0): legacy bit-31 placed-in-heap ABI (host rewrites CONSTANTS_CBV).
ByteAddressBuffer open_table_cbv(uint byteOff, out uint baseOff)
{
    uint e = table0_entry(byteOff);
    bool placed = (e >> 31u) != 0u;
    baseOff = placed ? (e << 4u) : 0u;
    ByteAddressBuffer b = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT)];
    return b;
}

float4 cb_load4f(ByteAddressBuffer cb, uint baseOff, uint off)
{
    return cb.Load<float4>(min(baseOff + off, MAX_BYTE_OFF));
}

float3 cb_load3f(ByteAddressBuffer cb, uint baseOff, uint off)
{
    return cb.Load<float3>(min(baseOff + off, MAX_BYTE_OFF));
}

uint4 cb_load4u(ByteAddressBuffer cb, uint baseOff, uint off)
{
    return cb.Load4(min(baseOff + off, MAX_BYTE_OFF));
}

bool frustum_cull(ByteAddressBuffer cb0, uint cb0_base, float3 world_pos, float rad)
{
    if (!(0.0f < rad))
        return false;

    // View matrix rows at cb0[0x00..0x3F] (.xyz only)
    float3 v0 = cb_load3f(cb0, cb0_base, 0x00u);
    float3 v1 = cb_load3f(cb0, cb0_base, 0x10u);
    float3 v2 = cb_load3f(cb0, cb0_base, 0x20u);
    float3 v3 = cb_load3f(cb0, cb0_base, 0x30u);

    float vx = mad(world_pos.z, v2.x, mad(world_pos.y, v1.x, world_pos.x * v0.x)) + v3.x;
    float vy = mad(world_pos.z, v2.y, mad(world_pos.y, v1.y, world_pos.x * v0.y)) + v3.y;
    float vz = mad(world_pos.z, v2.z, mad(world_pos.y, v1.z, world_pos.x * v0.z)) + v3.z;

    // Projection matrix rows at cb0[0x40..0x7F]
    float4 p0 = cb_load4f(cb0, cb0_base, 0x40u);
    float4 p1 = cb_load4f(cb0, cb0_base, 0x50u);
    float4 p2 = cb_load4f(cb0, cb0_base, 0x60u);
    float4 p3 = cb_load4f(cb0, cb0_base, 0x70u);

    float4 colW = float4(p0.w, p1.w, p2.w, p3.w);
    float4 colX = float4(p0.x, p1.x, p2.x, p3.x);
    float4 colY = float4(p0.y, p1.y, p2.y, p3.y);

    // Plane 0: W + X (0x04e4..0x0568)
    {
        float4 p = colW + colX;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        if (!(d >= -rad))
            return false;
    }
    // Plane 1: W - X (0x0574..0x05cc)
    {
        float4 p = colW - colX;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        if (!(-rad <= d))
            return false;
    }
    // Plane 2: W - Y (0x05d8..0x0630)
    {
        float4 p = colW - colY;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        if (!(-rad <= d))
            return false;
    }
    // Plane 3: W + Y (0x063c..0x0694)
    {
        float4 p = colW + colY;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        return (-rad <= d);
    }
}

bool hiz_cull(ByteAddressBuffer cb0, uint cb0_base, float3 world_pos, float rad)
{
    // View-projection matrix at cb0[0x160..0x19F]
    float4 vp0 = cb_load4f(cb0, cb0_base, 0x160u);
    float4 vp1 = cb_load4f(cb0, cb0_base, 0x170u);
    float4 vp2 = cb_load4f(cb0, cb0_base, 0x180u);
    float4 vp3 = cb_load4f(cb0, cb0_base, 0x190u);

    float3 bmin = world_pos - rad;
    float3 bmax = world_pos + rad;

    // Pass 1: Z and W only for the 8 AABB corners (keeps VGPRs low and early-outs on near plane)
    float2 px0zw = bmin.x * vp0.zw;
    float2 px1zw = bmax.x * vp0.zw;
    float2 py0zw = bmin.y * vp1.zw;
    float2 py1zw = bmax.y * vp1.zw;
    float2 pz0zw = mad(bmin.z, vp2.zw, vp3.zw);
    float2 pz1zw = mad(bmax.z, vp2.zw, vp3.zw);

    float2 xy00zw = px0zw + py0zw;
    float2 xy10zw = px1zw + py0zw;
    float2 xy01zw = px0zw + py1zw;
    float2 xy11zw = px1zw + py1zw;

    float2 c0zw = xy00zw + pz0zw;
    float2 c1zw = xy10zw + pz0zw;
    float2 c2zw = xy01zw + pz0zw;
    float2 c3zw = xy11zw + pz0zw;
    float2 c4zw = xy00zw + pz1zw;
    float2 c5zw = xy10zw + pz1zw;
    float2 c6zw = xy01zw + pz1zw;
    float2 c7zw = xy11zw + pz1zw;

    float iw0 = rcp(c0zw.y);
    float iw1 = rcp(c1zw.y);
    float iw2 = rcp(c2zw.y);
    float iw3 = rcp(c3zw.y);
    float iw4 = rcp(c4zw.y);
    float iw5 = rcp(c5zw.y);
    float iw6 = rcp(c6zw.y);
    float iw7 = rcp(c7zw.y);

    float nz0 = (c0zw.x <= c0zw.y) ? (c0zw.x * iw0) : 1.0f;
    float nz1 = (c1zw.x <= c1zw.y) ? (c1zw.x * iw1) : 1.0f;
    float nz2 = (c2zw.x <= c2zw.y) ? (c2zw.x * iw2) : 1.0f;
    float nz3 = (c3zw.x <= c3zw.y) ? (c3zw.x * iw3) : 1.0f;
    float nz4 = (c4zw.x <= c4zw.y) ? (c4zw.x * iw4) : 1.0f;
    float nz5 = (c5zw.x <= c5zw.y) ? (c5zw.x * iw5) : 1.0f;
    float nz6 = (c6zw.x <= c6zw.y) ? (c6zw.x * iw6) : 1.0f;
    float nz7 = (c7zw.x <= c7zw.y) ? (c7zw.x * iw7) : 1.0f;

    float maxZ = max(max(max(-1.0f, nz0), max(nz1, nz2)), max(max(nz3, nz4), max(max(nz5, nz6), nz7)));
    if (!(1.0f > maxZ))
        return true;

    // Pass 2: X and Y NDC bounds for the 8 AABB corners
    float2 px0xy = bmin.x * vp0.xy;
    float2 px1xy = bmax.x * vp0.xy;
    float2 py0xy = bmin.y * vp1.xy;
    float2 py1xy = bmax.y * vp1.xy;
    float2 pz0xy = mad(bmin.z, vp2.xy, vp3.xy);
    float2 pz1xy = mad(bmax.z, vp2.xy, vp3.xy);

    float2 xy00xy = px0xy + py0xy;
    float2 xy10xy = px1xy + py0xy;
    float2 xy01xy = px0xy + py1xy;
    float2 xy11xy = px1xy + py1xy;

    float2 n0 = (xy00xy + pz0xy) * iw0;
    float2 n1 = (xy10xy + pz0xy) * iw1;
    float2 n2 = (xy01xy + pz0xy) * iw2;
    float2 n3 = (xy11xy + pz0xy) * iw3;
    float2 n4 = (xy00xy + pz1xy) * iw4;
    float2 n5 = (xy10xy + pz1xy) * iw5;
    float2 n6 = (xy01xy + pz1xy) * iw6;
    float2 n7 = (xy11xy + pz1xy) * iw7;

    float2 minN = min(min(min(float2(1.0f, 1.0f), n0), min(n1, n2)), min(min(n3, n4), min(min(n5, n6), n7)));
    float2 maxN = max(max(max(float2(-1.0f, -1.0f), n0), max(n1, n2)), max(max(n3, n4), max(max(n5, n6), n7)));

    float u0 = mad(minN.x,  0.5f, 0.5f);
    float u1 = mad(maxN.x,  0.5f, 0.5f);
    float v0 = mad(maxN.y, -0.5f, 0.5f);
    float v1 = mad(minN.y, -0.5f, 0.5f);

    uint sh_view;
    ByteAddressBuffer buf_view = open_table_srv(0x20u, sh_view);
    float2 vp_size = buf_view.Load<float2>(add_shift(0x44u, sh_view));

    float hiz_w = exp2(floor(log2(vp_size.x * 0.5f)));
    float hiz_h = exp2(floor(log2(vp_size.y * 0.5f)));

    float rx0 = floor(hiz_w * u0);
    float rx1 = ceil(hiz_w * u1);
    float ry0 = floor(hiz_h * v0);
    float ry1 = ceil(hiz_h * v1);

    float span = max(rx1 - rx0, ry1 - ry0);
    float mip_hi = max(0.0f, ceil(log2(span)) - 1.0f);
    float mip_f = max(0.0f, mip_hi - 1.0f);
    float inv_pow = exp2(-mip_f);

    int ix0 = (int)floor(inv_pow * rx0);
    int iy0 = (int)floor(inv_pow * ry0);
    int tw = (int)ceil(inv_pow * rx1) - ix0;
    int th = (int)ceil(inv_pow * ry1) - iy0;

    if (tw > 4 || th > 4)
    {
        inv_pow = exp2(-mip_hi);
        mip_f = mip_hi;
        ix0 = (int)floor(inv_pow * rx0);
        iy0 = (int)floor(inv_pow * ry0);
        tw = (int)ceil(inv_pow * rx1) - ix0;
        th = (int)ceil(inv_pow * ry1) - iy0;
    }

    float minD = 1.0f;
    if (tw > 0 && th > 0)
    {
        float mw = floor(inv_pow * hiz_w);
        float mh = floor(inv_pow * hiz_h);
        float u_c = ((float)ix0 + 0.5f) * rcp(mw);
        float v_c = ((float)iy0 + 0.5f) * rcp(mh);

        Texture2D<float4> hiz_tex = ResourceDescriptorHeap[min(table0_entry(0x60u), NULL_SLOT)];
        uint mip = (uint)round(max(mip_f, 0.0f));
        uint texW, texH, numLevels;
        hiz_tex.GetDimensions(mip, texW, texH, numLevels);

        float lastX = (float)texW - 1.0f;
        float lastY = (float)texH - 1.0f;
        float fx0 = floor(mad(u_c, (float)texW, -0.5f));
        float fy0 = floor(mad(v_c, (float)texH, -0.5f));

        int nx = min(tw, 4);
        int ny = min(th, 4);
        int dy = 0;
        [loop]
        do
        {
            int sy = (int)min(max(fy0 + (float)dy, 0.0f), lastY);
            int dx = 0;
            [loop]
            do
            {
                int sx = (int)min(max(fx0 + (float)dx, 0.0f), lastX);
                minD = min(minD, hiz_tex.Load(int3(sx, sy, (int)mip)).x);
                ++dx;
            } while (dx < nx);
            ++dy;
        } while (dy < ny);
    }

    return (maxZ >= minD);
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint work_idx = ud[1].y + (gid.x + ud[2].y);

    // Load 16-byte work item (Table 0 + 0x40) in a single Load4 (0x0038..0x00b8)
    uint sh_work;
    ByteAddressBuffer buf_work = open_table_srv(0x40u, sh_work);
    uint4 wi = buf_work.Load4(add_shift(work_idx << 4u, sh_work));
    uint w0 = wi.x;
    uint w1 = wi.y;
    uint w2 = wi.z;
    uint w3 = wi.w;

    uint bucket_idx = ((w2 >> 24u) << 10u) | (w1 >> 22u);

    // Lookup bucket output base (Table 0 + 0x00, wave-uniform) (0x0060..0x0094)
    Buffer<float4> buf_bucket = ResourceDescriptorHeap[min(table0_entry(0x00u), NULL_SLOT)];
    uint out_base_raw = asuint(buf_bucket.Load(min(bucket_idx, MAX_ELEMENT)).x);
    if (out_base_raw == 0xFFFFFFFFu)
    {
        // All 64 lanes of this threadgroup share out_base_raw == -1; coalesce 64x +1 -> 1x +64 (0x00f0..0x0108)
        if (gtid.x == 0u)
        {
            uint cnt_entry = table0_entry(0xA0u);
            RWByteAddressBuffer out_counters = ResourceDescriptorHeap[min(cnt_entry, NULL_SLOT)];
            uint cnt_shift = raw_shifts.Load(min(cnt_entry, MAX_SHIFT_IDX) << 2u);
            uint cnt_byte = bucket_idx * (ud[1].z & 0x03FFFFFFu);
            uint dummy;
            out_counters.InterlockedAdd(add_shift(cnt_byte, cnt_shift), 64u, dummy);
        }
        return;
    }

    // Meshlet geometry buffer header & early bounds check (0x012c..0x0180)
    uint slot_geom = min(w0 & 0x001FFFFFu, TITLE_LIMIT);
    uint sh_geom = raw_shifts.Load(slot_geom << 2u);
    ByteAddressBuffer buf_geom = ResourceDescriptorHeap[slot_geom];
    uint hdr0 = buf_geom.Load(add_shift(0u, sh_geom));
    uint meshlet_idx = (w3 & 0x0000FFFFu) + gtid.x;
    if (meshlet_idx >= (hdr0 & 0x0001FFFFu))
        return;

    uint cull_flags = w0 >> 21u;
    bool visible = true;

    if ((cull_flags & 7u) != 0u)
    {
        // Load instance 3x4 transform from ResourceHeap slot (SRV or CBV via t255) (0x00a8..0x0124)
        uint slot_xform = min(w1 & 0x001FFFFFu, TITLE_LIMIT);
        uint xform_idx = w2 & 0x00FFFFFFu;
        uint xform_off = ((w1 & 0x00200000u) == 0u) ? (xform_idx << 4u) : (xform_idx << 6u);

        // (t255: 0x3fffffff marks a constant buffer view, 0 no buffer: README.md)
        float4 r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        uint stride_x = view_strides.Load(slot_xform << 2u) & 0x3FFFFFFFu;
        if (stride_x != 0u && stride_x != 0x3FFFFFFFu)
        {
            uint sh_x = raw_shifts.Load(slot_xform << 2u);
            ByteAddressBuffer buf_x = ResourceDescriptorHeap[slot_xform];
            r0 = buf_x.Load<float4>(add_shift(xform_off +  0u, sh_x));
            r1 = buf_x.Load<float4>(add_shift(xform_off + 16u, sh_x));
            r2 = buf_x.Load<float4>(add_shift(xform_off + 32u, sh_x));
        }
        else if (stride_x != 0u)
        {
            ConstantBuffer<RawCB> cb_x = ResourceDescriptorHeap[slot_xform];
            uint row0 = xform_off >> 4u;
            r0 = cb_x.row[row0 + 0u];
            r1 = cb_x.row[row0 + 1u];
            r2 = cb_x.row[row0 + 2u];
        }

        // Open CBV b0 (Table 0 + 0xC0) once for all cull stages
        uint cb0_base;
        ByteAddressBuffer cb0 = open_table_cbv(0xC0u, cb0_base);

        // Floating-origin 32m-tile camera-relative translation (0x019c..0x03b8)
        uint4 cam_pack = cb_load4u(cb0, cb0_base, 0xD0u);
        float3 cam_orig = asfloat(cam_pack.xyz);
        int cam_tile_x = (int(cam_pack.w) << 16) >> 16;
        int cam_tile_y = int(cam_pack.w) >> 16;

        float qx = trunc(asfloat(0x3D000000u) * r0.w);
        float qy = trunc(asfloat(0x3D000000u) * r1.w);
        float3 tr = float3(
            mad(asfloat(0x42000000u), qx - (float)cam_tile_x, mad(qx, -asfloat(0x42000000u), r0.w - cam_orig.x)),
            mad(asfloat(0x42000000u), qy - (float)cam_tile_y, mad(qy, -asfloat(0x42000000u), r1.w - cam_orig.y)),
            r2.w - cam_orig.z
        );

        float3 c0 = r0.xyz;
        float3 c1 = r1.xyz;
        float3 c2 = r2.xyz;

        // Per-meshlet radius + quantized bounds + normal cone in one Load4 (+12..+27) (0x01c4..0x01cc)
        uint4 mdata = buf_geom.Load4(add_shift((meshlet_idx << 4u) + 12u, sh_geom));
        uint meshlet_w0 = mdata.x;
        uint2 bnd = mdata.zw;

        bool has_cone = false;
        float3 cone_axis = float3(0.0f, 0.0f, 0.0f);
        float cone_cutoff = 0.0f;
        uint cone_pack = bnd.y >> 14u;
        if (cone_pack != 0u)
        {
            float fx = mad(asfloat(0x3D020821u), (float)(cone_pack & 63u), -1.0f);
            float fy = mad(asfloat(0x3D020821u), (float)((bnd.y >> 20u) & 63u), -1.0f);
            float fz = (1.0f - abs(fx)) - abs(fy);
            float t = saturate(-fz);
            float nx = fx + ((fx >= 0.0f) ? -t : t);
            float ny = fy + ((fy >= 0.0f) ? -t : t);
            float inv_l = rsqrt(mad(fz, fz, mad(nx, nx, ny * ny)));
            cone_axis = float3(nx * inv_l, ny * inv_l, fz * inv_l);
            cone_cutoff = mad(asfloat(0x3D020821u), (float)(bnd.y >> 26u), -1.0f);
            has_cone = true;
        }

        float scale_q = (float)(1u << (((bnd.x >> 28u) + 7u) & 31u));
        float step_q = asfloat(0x3A000801u) * scale_q;
        float lx = mad(step_q, (float)(bnd.x & 0xFFFu), -scale_q);
        float ly = mad(step_q, (float)((bnd.x >> 12u) & 0xFFFu), -scale_q);
        float lz = mad(step_q, (float)(bnd.y & 0xFFFu), -scale_q);

        float3 world_pos = mad(lz, c2, mad(ly, c1, lx * c0)) + tr;
        float max_scale = max(
            max(sqrt(mad(c0.z, c0.z, mad(c0.y, c0.y, c0.x * c0.x))),
                sqrt(mad(c1.z, c1.z, mad(c1.y, c1.y, c1.x * c1.x)))),
            sqrt(mad(c2.z, c2.z, mad(c2.y, c2.y, c2.x * c2.x)))
        );
        float rad = max_scale * f16tof32(meshlet_w0 >> 16u);

        // Stage 1: Backface normal-cone cull (0x0434..0x04b8, 0x0de0..0x0e18)
        if ((cull_flags & 1u) != 0u && has_cone)
        {
            float3 wa = mad(cone_axis.z, c2, mad(cone_axis.y, c1, cone_axis.x * c0));
            float inv_wa = rsqrt(mad(wa.z, wa.z, mad(wa.x, wa.x, wa.y * wa.y)));
            float3 wn = wa * inv_wa;

            if (((cull_flags | (ud[1].z >> 23u)) & 8u) == 0u)
            {
                float dist = sqrt(mad(world_pos.z, world_pos.z, mad(world_pos.y, world_pos.y, world_pos.x * world_pos.x)));
                float dp = mad(world_pos.z, wn.z, mad(world_pos.x, wn.x, world_pos.y * wn.y));
                float thresh = mad(cone_cutoff, -dist, rad);
                visible = (dp < thresh);
            }
            else
            {
                float3 dir_cone = cb_load3f(cb0, cb0_base, 0xA0u);
                float dp = mad(dir_cone.z, wn.z, mad(dir_cone.x, wn.x, dir_cone.y * wn.y));
                visible = (dp > cone_cutoff);
            }
        }

        // Stage 2: 4-plane view-frustum sphere cull (0x04bc..0x06ac, 0x1c74..0x1e64)
        if (visible && (cull_flags & 2u) != 0u)
        {
            visible = frustum_cull(cb0, cb0_base, world_pos, rad);
        }

        // Stage 3: 4x4 Hi-Z occlusion cull (0x06bc..0x0dd8, 0x0e34..0x154c, 0x1550..0x1c70, 0x1e74..0x2594)
        if (visible && (cull_flags & 4u) != 0u)
        {
            visible = hiz_cull(cb0, cb0_base, world_pos, rad);
        }
    }

    // Wave32-compacted surviving meshlet append (0x2598..0x25e4)
    if (visible)
    {
        uint active_count = WaveActiveCountBits(true);
        uint lane_offset = WavePrefixCountBits(true);
        uint base_idx = 0u;
        if (WaveIsFirstLane())
        {
            uint cnt_entry = table0_entry(0xA0u);
            RWByteAddressBuffer out_counters = ResourceDescriptorHeap[min(cnt_entry, NULL_SLOT)];
            uint cnt_shift = raw_shifts.Load(min(cnt_entry, MAX_SHIFT_IDX) << 2u);
            uint cnt_byte = bucket_idx * (ud[1].z & 0x03FFFFFFu);
            out_counters.InterlockedAdd(add_shift(cnt_byte, cnt_shift), active_count, base_idx);
        }
        base_idx = WaveReadLaneFirst(base_idx);

        uint out_base = (out_base_raw << 4u) & 0x0007FFF0u;
        RWBuffer<float4> out_list = ResourceDescriptorHeap[min(table0_entry(0x80u), NULL_SLOT)];
        uint packed = (w3 & 0xFFFF0000u) | meshlet_idx;
        out_list[min(out_base + base_idx + lane_offset, MAX_ELEMENT)] = asfloat(packed).xxxx;
    }
}
