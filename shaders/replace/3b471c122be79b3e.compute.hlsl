// 3b471c122be79b3e, compute: BatchCullMeshlets — per-meshlet camera-relative transform,
// optional bone matrix composition, backface normal-cone culling, 4-plane view-frustum
// sphere culling, 4x4 Hi-Z depth pyramid occlusion culling, and wave-compacted indirect
// append.
//
// Source: dagorhir-larpiest/dagorhir@fb062d1 (v0.1), shaders/replace/3b471c122be79b3e.compute.hlsl, GPL-3.0.
// Taken as it is.
// NOT EXACT against the console program: its float math is not `precise`, so dxc may fuse and reorder
// it, and an instance or meshlet at the edge of a test can be kept or culled the other way.
// It appends survivors with one atomic a wave where the console takes one a lane, so they can land in
// another order in the output list (the console's order is not fixed either: its lanes race).
// Its Hi-Z test loads only the texels its footprint covers (the console loads all 16 of its 4 x 4 block).
//
// Reverse-engineered from the console's 2,113-instruction Wave64 RDNA2 disassembly
// (offsets 0x0000-0x298c, 0 loops, 0 LDS, 0 cross-lane ops) and verified bit-exact
// against the translator's DXIL IR:
//   - Group size: [WaveSize(32)] [numthreads(64, 1, 1)]. Zero LDS, zero cross-wave ops.
//   - Interface (subset of HostShader):
//       b0 space0: 12 dwords
//         ud[1].x (dword 4): Table 0 (root param 0)
//         ud[1].y (dword 5): Constants dword 0 (counter stride in bits [25:0])
//         ud[1].z (dword 6): Constants dword 1 (ResourceHeap slot for scene/batch buffer)
//         ud[2].x (dword 8): Other(260) (USER_GROUP_BASE added to SV_GroupID.x)
//       t252 space1: table_lists (SLOT_TABLES)
//       t253 space1: raw_shifts  (SLOT_SHIFTS)
//   - Table 0 (ud[1].x):
//       +0x00: SRV raw buffer -> viewport/Hi-Z dimensions at [0x44..0x4b]
//       +0x20: SRV raw buffer -> batch base [0x00], static transform base [0x04],
//                                view matrix [0x0c..0x4b], proj matrix [0x4c..0x8b],
//                                view-proj matrix [0x8c..0xcb], camera origin + tile [0xcc..0xdb],
//                                ortho cone dir [0xdc..0xeb], persp cone cam [0xe8..0xf7]
//       +0x40: SRV Texture2D  -> Reverse-Z Hi-Z depth pyramid (explicit-mip Texture2D.Load)
//       +0x60: UAV RWBuffer<float4> -> surviving meshlet list: (inst_upper << 16) | meshlet_idx
//       +0x80: UAV RWByteAddressBuffer -> per-bucket meshlet counters (InterlockedAdd)
//   - ResourceHeap views (clamped to TITLE_LIMIT = 606782):
//       ud[1].z:       scene/batch buffer (24-byte batch records, instance/bone transforms)
//       w0 & 0xFFFFFF: meshlet geometry buffer (header, optional bone indices, 16-byte bounds)
//   - Eliminates the console compiler's 4x duplication of the 350-instruction Hi-Z block and
//     2x duplication of the 105-instruction frustum block, cuts Hi-Z GetDimensions from 4 to 1
//     and skips unmasked Hi-Z texel loads, eliminates Wave64 emulation, and compacts the
//     per-thread InterlockedAdd into a single Wave32 atomic per surviving wave.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer raw_shifts  : register(t253, space1);

#include "view_heap_layout.hlsli"
static const uint MAX_SHIFT_IDX  = 2097151u;
static const uint MAX_BYTE_OFF   = 2147483584u;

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

ByteAddressBuffer open_table_buf(uint byteOff, out uint baseOff)
{
    uint w = table0_entry(byteOff);
    bool inHeap = (w >> 31u) != 0u;
    uint slot = min(inHeap ? HEAP_VIEW_SLOT : w, NULL_SLOT);
    uint shift = raw_shifts.Load(min(w, MAX_SHIFT_IDX) << 2u);
    baseOff = inHeap ? (w << 4u) : shift;
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    return b;
}

ByteAddressBuffer open_heap_buf(uint rawSlot, out uint shift)
{
    uint slot = min(rawSlot, TITLE_LIMIT);
    shift = raw_shifts.Load(min(slot, MAX_SHIFT_IDX) << 2u);
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    return b;
}

float mul_legacy(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

bool frustum_cull(ByteAddressBuffer buf_cull, uint sh_cull, float3 world_pos, float rad)
{
    if (!(0.0f < rad))
        return false;

    // View matrix rows at 0x0c..0x4b
    float4 r0 = asfloat(buf_cull.Load4(add_shift(0x0Cu, sh_cull)));
    float4 r1 = asfloat(buf_cull.Load4(add_shift(0x1Cu, sh_cull)));
    float4 r2 = asfloat(buf_cull.Load4(add_shift(0x2Cu, sh_cull)));
    float4 r3 = asfloat(buf_cull.Load4(add_shift(0x3Cu, sh_cull)));

    float vx = mad(world_pos.z, r2.x, mad(world_pos.y, r1.x, world_pos.x * r0.x)) + r3.x;
    float vy = mad(world_pos.z, r2.y, mad(world_pos.y, r1.y, world_pos.x * r0.y)) + r3.y;
    float vz = mad(world_pos.z, r2.z, mad(world_pos.y, r1.z, world_pos.x * r0.z)) + r3.z;

    // Projection matrix columns X, Y, W from 0x4c..0x8b
    float2 p0xy = asfloat(buf_cull.Load2(add_shift(0x4Cu, sh_cull)));
    float4 p0w_p1xyz = asfloat(buf_cull.Load4(add_shift(0x58u, sh_cull)));
    float4 p1w_p2xyz = asfloat(buf_cull.Load4(add_shift(0x68u, sh_cull)));
    float4 p2w_p3xyz = asfloat(buf_cull.Load4(add_shift(0x78u, sh_cull)));
    float p3w = asfloat(buf_cull.Load(add_shift(0x88u, sh_cull)));

    float4 colW = float4(p0w_p1xyz.x, p1w_p2xyz.x, p2w_p3xyz.x, p3w);
    float4 colX = float4(p0xy.x, p0w_p1xyz.y, p1w_p2xyz.y, p2w_p3xyz.y);
    float4 colY = float4(p0xy.y, p0w_p1xyz.z, p1w_p2xyz.z, p2w_p3xyz.z);

    // Plane 0: W + X (0x0888..0x091c)
    {
        float4 p = colW + colX;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        if (!(d >= -rad))
            return false;
    }
    // Plane 1: W - X (0x0920..0x0980)
    {
        float4 p = colW - colX;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        if (!(-rad <= d))
            return false;
    }
    // Plane 2: W - Y (0x0984..0x09e4)
    {
        float4 p = colW - colY;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        if (!(-rad <= d))
            return false;
    }
    // Plane 3: W + Y (0x09e8..0x0a40)
    {
        float4 p = colW + colY;
        float inv = rsqrt(mad(p.z, p.z, mad(p.w, p.w, mad(p.x, p.x, p.y * p.y))));
        float d = mad(vz, p.z * inv, mad(inv, p.w, mad(vx, p.x * inv, vy * (p.y * inv))));
        return (-rad <= d);
    }
}

bool hiz_cull(ByteAddressBuffer buf_cull, uint sh_cull, float3 world_pos, float rad)
{
    // View-projection matrix at 0x8c..0xcb
    float4 vp0 = asfloat(buf_cull.Load4(add_shift(0x8Cu, sh_cull)));
    float4 vp1 = asfloat(buf_cull.Load4(add_shift(0x9Cu, sh_cull)));
    float4 vp2 = asfloat(buf_cull.Load4(add_shift(0xACu, sh_cull)));
    float4 vp3 = asfloat(buf_cull.Load4(add_shift(0xBCu, sh_cull)));

    float3 bmin = world_pos - rad;
    float3 bmax = world_pos + rad;

    // Precompute partial products for the 8 AABB corners
    float4 px0 = bmin.x * vp0;
    float4 px1 = bmax.x * vp0;
    float4 py0 = bmin.y * vp1;
    float4 py1 = bmax.y * vp1;
    float4 pz0 = mad(bmin.z, vp2, vp3);
    float4 pz1 = mad(bmax.z, vp2, vp3);

    float4 xy00 = px0 + py0;
    float4 xy10 = px1 + py0;
    float4 xy01 = px0 + py1;
    float4 xy11 = px1 + py1;

    float4 c0 = xy00 + pz0;
    float4 c1 = xy10 + pz0;
    float4 c2 = xy01 + pz0;
    float4 c3 = xy11 + pz0;
    float4 c4 = xy00 + pz1;
    float4 c5 = xy10 + pz1;
    float4 c6 = xy01 + pz1;
    float4 c7 = xy11 + pz1;

    float iw0 = rcp(c0.w);
    float iw1 = rcp(c1.w);
    float iw2 = rcp(c2.w);
    float iw3 = rcp(c3.w);
    float iw4 = rcp(c4.w);
    float iw5 = rcp(c5.w);
    float iw6 = rcp(c6.w);
    float iw7 = rcp(c7.w);

    float nz0 = (c0.z <= c0.w) ? mul_legacy(c0.z, iw0) : 1.0f;
    float nz1 = (c1.z <= c1.w) ? mul_legacy(c1.z, iw1) : 1.0f;
    float nz2 = (c2.z <= c2.w) ? mul_legacy(c2.z, iw2) : 1.0f;
    float nz3 = (c3.z <= c3.w) ? mul_legacy(c3.z, iw3) : 1.0f;
    float nz4 = (c4.z <= c4.w) ? mul_legacy(c4.z, iw4) : 1.0f;
    float nz5 = (c5.z <= c5.w) ? mul_legacy(c5.z, iw5) : 1.0f;
    float nz6 = (c6.z <= c6.w) ? mul_legacy(c6.z, iw6) : 1.0f;
    float nz7 = (c7.z <= c7.w) ? mul_legacy(c7.z, iw7) : 1.0f;

    float maxZ = max(max(max(-1.0f, nz0), max(nz1, nz2)), max(max(nz3, nz4), max(max(nz5, nz6), nz7)));
    if (!(1.0f > maxZ))
        return true;

    float2 n0 = float2(mul_legacy(c0.x, iw0), mul_legacy(c0.y, iw0));
    float2 n1 = float2(mul_legacy(c1.x, iw1), mul_legacy(c1.y, iw1));
    float2 n2 = float2(mul_legacy(c2.x, iw2), mul_legacy(c2.y, iw2));
    float2 n3 = float2(mul_legacy(c3.x, iw3), mul_legacy(c3.y, iw3));
    float2 n4 = float2(mul_legacy(c4.x, iw4), mul_legacy(c4.y, iw4));
    float2 n5 = float2(mul_legacy(c5.x, iw5), mul_legacy(c5.y, iw5));
    float2 n6 = float2(mul_legacy(c6.x, iw6), mul_legacy(c6.y, iw6));
    float2 n7 = float2(mul_legacy(c7.x, iw7), mul_legacy(c7.y, iw7));

    float2 minN = min(min(min(float2(1.0f, 1.0f), n0), min(n1, n2)), min(min(n3, n4), min(min(n5, n6), n7)));
    float2 maxN = max(max(max(float2(-1.0f, -1.0f), n0), max(n1, n2)), max(max(n3, n4), max(max(n5, n6), n7)));

    float u0 = mad(minN.x,  0.5f, 0.5f);
    float u1 = mad(maxN.x,  0.5f, 0.5f);
    float v0 = mad(maxN.y, -0.5f, 0.5f);
    float v1 = mad(minN.y, -0.5f, 0.5f);

    uint sh_view;
    ByteAddressBuffer buf_view = open_table_buf(0x00u, sh_view);
    float2 vp_size = asfloat(buf_view.Load2(add_shift(0x44u, sh_view)));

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

        Texture2D<float4> hiz_tex = ResourceDescriptorHeap[min(table0_entry(0x40u), NULL_SLOT)];
        uint mip = (uint)round(max(mip_f, 0.0f));
        uint texW, texH, numLevels;
        hiz_tex.GetDimensions(mip, texW, texH, numLevels);

        float lastX = (float)texW - 1.0f;
        float lastY = (float)texH - 1.0f;
        float fx0 = floor(u_c * (float)texW - 0.5f);
        float fy0 = floor(v_c * (float)texH - 0.5f);

        int nx = min(tw, 4);
        int ny = min(th, 4);
        for (int dy = 0; dy < ny; ++dy)
        {
            int sy = (int)min(max(fy0 + (float)dy, 0.0f), lastY);
            for (int dx = 0; dx < nx; ++dx)
            {
                int sx = (int)min(max(fx0 + (float)dx, 0.0f), lastX);
                minD = min(minD, hiz_tex.Load(int3(sx, sy, (int)mip)).x);
            }
        }
    }

    return (maxZ >= minD);
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint group_x = gid.x + ud[2].x;
    uint tid = gtid.x;

    uint sh_cull;
    ByteAddressBuffer buf_cull = open_table_buf(0x20u, sh_cull);

    uint sh_scene;
    ByteAddressBuffer buf_scene = open_heap_buf(ud[1].z & 0x07FFFFFFu, sh_scene);

    // 24-byte batch record at buf_cull[0x00] + group_x * 24 (0x0048..0x00fc)
    uint batch_off = buf_cull.Load(add_shift(0x00u, sh_cull)) + group_x * 24u;
    uint4 b03 = buf_scene.Load4(add_shift(batch_off, sh_scene));
    uint w0 = b03.x;
    uint w1 = b03.y;
    uint w2 = b03.z;
    uint w3 = b03.w;
    uint2 b45 = buf_scene.Load2(add_shift(batch_off + 16u, sh_scene));
    uint w4 = b45.x;

    bool flag_w4_pos = (int(w4) > -1);
    uint ind_stride = 0u;
    uint ind_mask = 0u;
    uint bone_map_off = 0u;
    uint bone_map_base = 0u;

    if (flag_w4_pos)
    {
        uint sh_mask = 24u & ~(w2 >> 27u);
        ind_stride = (w2 >> 22u) & 0xFCu;
        ind_mask = 0xFFFFFFFFu >> (sh_mask & 31u);
    }
    else
    {
        uint w5 = b45.y;
        bone_map_off = (w5 << 4u) & 0x0FFFFFF0u;
        bone_map_base = ((w5 >> 24u) << 8u) | (w2 >> 24u);
    }

    uint mesh_slot = w0 & 0x00FFFFFFu;
    uint cull_flags = w0 >> 24u;
    uint xform_idx = w1 & 0x00FFFFFFu;
    uint xform_stride = (w1 >> 22u) & 0xFCu;
    uint bone_table_off = (w2 << 4u) & 0x0FFFFFF0u;
    uint inst_upper = w3 >> 16u;
    uint meshlet_idx = (w3 & 0xFFFFu) + tid;
    uint out_base = w4 & 0x000FFFFFu;
    uint counter_idx = (w4 >> 20u) & 0x3FFu;

    // Early bounds check against meshlet header count (0x02d8..0x031c)
    uint sh_mesh;
    ByteAddressBuffer buf_mesh = open_heap_buf(mesh_slot, sh_mesh);
    uint hdr0 = buf_mesh.Load(add_shift(0x00u, sh_mesh));
    if (meshlet_idx >= (hdr0 & 0x0001FFFFu))
        return;

    // Load instance 3x4 camera-relative transform (0x0128..0x02d4)
    float3 c0, c1, c2, tr;
    if (((w1 >> 30u) & 1u) == 0u)
    {
        uint xoff = buf_cull.Load(add_shift(0x04u, sh_cull)) + xform_idx * 48u;
        float4 r0 = asfloat(buf_scene.Load4(add_shift(xoff +  0u, sh_scene)));
        float4 r1 = asfloat(buf_scene.Load4(add_shift(xoff + 16u, sh_scene)));
        float4 r2 = asfloat(buf_scene.Load4(add_shift(xoff + 32u, sh_scene)));
        c0 = r0.xyz;
        c1 = r1.xyz;
        c2 = r2.xyz;
        tr = float3(r0.w, r1.w, r2.w);
    }
    else
    {
        uint inst_i = inst_upper;
        if (ind_stride != 0u)
        {
            inst_i = buf_scene.Load(add_shift(bone_table_off + inst_i * ind_stride, sh_scene)) & ind_mask;
        }
        uint xoff = inst_i * xform_stride + (xform_idx << 4u);
        uint4 cam_pack = buf_cull.Load4(add_shift(0xCCu, sh_cull));
        float3 cam_orig = asfloat(cam_pack.xyz);
        int cam_tile_x = (int(cam_pack.w) << 16) >> 16;
        int cam_tile_y = int(cam_pack.w) >> 16;

        float4 r0 = asfloat(buf_scene.Load4(add_shift(xoff +  0u, sh_scene)));
        float4 r1 = asfloat(buf_scene.Load4(add_shift(xoff + 16u, sh_scene)));
        float4 r2 = asfloat(buf_scene.Load4(add_shift(xoff + 32u, sh_scene)));

        float tx = r0.w - cam_orig.x;
        float ty = r1.w - cam_orig.y;
        float tz = r2.w - cam_orig.z;

        if ((w1 & 0x80000000u) == 0u)
        {
            float qx = trunc(asfloat(0x3D000000u) * r0.w);
            float qy = trunc(asfloat(0x3D000000u) * r1.w);
            tx = mad(asfloat(0xC2000000u), qx, tx);
            ty = mad(asfloat(0xC2000000u), qy, ty);
            tx = mad(asfloat(0x42000000u), qx - (float)cam_tile_x, tx);
            ty = mad(asfloat(0x42000000u), qy - (float)cam_tile_y, ty);
        }
        else
        {
            uint obj_tile = buf_scene.Load(add_shift(xoff + 0x64u, sh_scene));
            int obj_tile_x = (int(obj_tile) << 16) >> 16;
            int obj_tile_y = int(obj_tile) >> 16;
            tx += (float)((obj_tile_x - cam_tile_x) << 5);
            ty += (float)((obj_tile_y - cam_tile_y) << 5);
        }

        c0 = r0.xyz;
        c1 = r1.xyz;
        c2 = r2.xyz;
        tr = float3(tx, ty, tz);
    }

    uint meshlet_off = (meshlet_idx << 4u) | 12u;
    uint meshlet_w0 = buf_mesh.Load(add_shift(meshlet_off, sh_mesh));

    // Optional per-meshlet bone matrix composition (0x0328..0x0548)
    bool force_emit = false;
    if (!flag_w4_pos)
    {
        uint4 hdr = buf_mesh.Load4(add_shift(0x00u, sh_mesh));
        int bone_idx;
        if ((hdr.x & 0x20000000u) != 0u)
        {
            bone_idx = int((hdr.x >> 17u) & 0xFFFu);
        }
        else
        {
            uint off_bones = (((hdr.x << 4u) & 0x001FFFF0u) | 12u) + (hdr.z << 1u) + (hdr.y << 2u);
            uint bpos = off_bones + (meshlet_idx << 1u);
            uint bword = buf_mesh.Load(add_shift(bpos & ~3u, sh_mesh));
            uint shifted_w = (((bpos >> 1u) & 1u) != 0u) ? bword : (bword << 16u);
            bone_idx = int(shifted_w) >> 16;
        }

        if (bone_idx < 0)
        {
            force_emit = true;
        }
        else
        {
            uint slot_idx = uint(bone_idx);
            if (bone_map_off != 0u)
            {
                uint b = bone_map_base + slot_idx;
                uint woff = bone_map_off + ((b >> 2u) & 0x000003FCu);
                uint bmask = 1u << (b & 15u);
                uint high_bits = b & 0xFFFFF000u;
                uint entry = buf_scene.Load(add_shift(woff, sh_scene));
                uint lo16 = entry & 0xFFFFu;
                if ((lo16 & bmask) != 0u)
                {
                    slot_idx = high_bits | ((entry >> 16u) + countbits(lo16 & (bmask - 1u)) + 1u);
                }
                else
                {
                    slot_idx = high_bits;
                }
            }

            uint boff = bone_table_off + slot_idx * 48u;
            float4 b0 = asfloat(buf_scene.Load4(add_shift(boff +  0u, sh_scene)));
            float4 b1 = asfloat(buf_scene.Load4(add_shift(boff + 16u, sh_scene)));
            float4 b2 = asfloat(buf_scene.Load4(add_shift(boff + 32u, sh_scene)));

            float3 nc0 = mad(b2.x, c2, mad(b1.x, c1, b0.x * c0));
            float3 nc1 = mad(b2.y, c2, mad(b1.y, c1, b0.y * c0));
            float3 nc2 = mad(b2.z, c2, mad(b1.z, c1, b0.z * c0));
            float3 ntr = mad(b2.w, c2, mad(b1.w, c1, b0.w * c0)) + tr;
            c0 = nc0;
            c1 = nc1;
            c2 = nc2;
            tr = ntr;
        }
    }

    bool visible = true;
    if (!force_emit && (cull_flags & 7u) != 0u)
    {
        // Unpack bounding sphere & normal cone (0x05c8..0x0764)
        uint2 bnd = buf_mesh.Load2(add_shift(meshlet_off + 8u, sh_mesh));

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
        float max_scale = max(sqrt(dot(c0, c0)), max(sqrt(dot(c1, c1)), sqrt(dot(c2, c2))));
        float rad = max_scale * f16tof32(meshlet_w0 >> 16u);

        // Stage 1: Backface normal-cone cull (0x078c..0x0828, 0x1178..0x11a0)
        if ((cull_flags & 1u) != 0u && has_cone)
        {
            float3 wa = mad(cone_axis.z, c2, mad(cone_axis.y, c1, cone_axis.x * c0));
            float inv_wa = rsqrt(mad(wa.z, wa.z, mad(wa.x, wa.x, wa.y * wa.y)));
            float3 wn = wa * inv_wa;

            if ((cull_flags & 8u) == 0u)
            {
                float3 cam_cone = asfloat(buf_cull.Load3(add_shift(0xE8u, sh_cull)));
                float3 d = world_pos - cam_cone;
                float dist = sqrt(mad(d.z, d.z, mad(d.y, d.y, d.x * d.x)));
                float dp = mad(d.z, wn.z, mad(d.x, wn.x, d.y * wn.y));
                float thresh = mad(cone_cutoff, -dist, rad);
                visible = (dp < thresh);
            }
            else
            {
                float3 dir_cone = asfloat(buf_cull.Load3(add_shift(0xDCu, sh_cull)));
                float dp = mad(dir_cone.z, wn.z, mad(dir_cone.x, wn.x, dir_cone.y * wn.y));
                visible = (dp > cone_cutoff);
            }
        }

        // Stage 2: 4-plane view-frustum sphere cull (0x082c..0x0a48)
        if (visible && (cull_flags & 2u) != 0u)
        {
            visible = frustum_cull(buf_cull, sh_cull, world_pos, rad);
        }

        // Stage 3: 4x4 Hi-Z occlusion cull (0x0a68..0x115c)
        if (visible && (cull_flags & 4u) != 0u)
        {
            visible = hiz_cull(buf_cull, sh_cull, world_pos, rad);
        }
    }

    // Wave32-compacted output append (0x0558..0x05ac, 0x2938..0x298c)
    if (visible)
    {
        uint active_count = WaveActiveCountBits(true);
        uint lane_offset = WavePrefixCountBits(true);
        uint cnt_entry = table0_entry(0x80u);
        uint base_idx = 0u;
        if (WaveIsFirstLane())
        {
            RWByteAddressBuffer out_counters = ResourceDescriptorHeap[min(cnt_entry, NULL_SLOT)];
            uint cnt_shift = raw_shifts.Load(min(cnt_entry, MAX_SHIFT_IDX) << 2u);
            uint cnt_byte = counter_idx * (ud[1].y & 0x03FFFFFFu);
            out_counters.InterlockedAdd(add_shift(cnt_byte, cnt_shift), active_count, base_idx);
        }
        base_idx = WaveReadLaneFirst(base_idx);

        RWBuffer<float4> out_list = ResourceDescriptorHeap[min(table0_entry(0x60u), NULL_SLOT)];
        uint packed = (inst_upper << 16u) | meshlet_idx;
        out_list[out_base + base_idx + lane_offset] = asfloat(packed).xxxx;
    }
}
