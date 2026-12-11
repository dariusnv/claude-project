// 5e7cd6d3557a6c35, compute: CS_Tiling_Generate_Water_4daa67a3_Wrapped, water reflection tile generator.
// Each group of 64 threads (8 x 8) covers a 16 x 16 full-res block (one thread per 2 x 2 pixel block via
// GatherRed on the water mask at table 1 + 0).
//
// Why this file exists:
// Under Wave64 on AMD RDNA 3 (tested on RX 7600, Adrenalin 32.0.32029.2010), the translator emits the
// single-wave @lds[0] water-present flag without dx.op.barrier synchronization (lane 0 stores 0, any
// water-hit lane stores 1, then all lanes load @lds[0]) and emits float4 UAV writes to UINT bitmask/meta
// textures (table 1 + 384, + 416, + 448). Without a group memory barrier in DXIL, the host compiler can
// reorder or forward lane 0's 0 store over other lanes' 1 stores, dropping active water reflection tiles
// and clearing them to 0xFFFFFFFF (-NaN).
//
// This replacement reproduces every read, write, atomic counter, bitmask update, and clear of the console
// shader while replacing the barrier-less @lds[0] flag with InterlockedOr + two
// GroupMemoryBarrierWithGroupSync() calls and typed RWTexture2D<uint> UAV accesses, using no wave ballot
// ops (safe on both Wave32 and Wave64).
//
// Bindings: user data b0 space0 (8 dwords; table 0 at dword 4, table 1 at dword 5), table lists (t252),
// view shifts (t253), and immediate sampler s0, matching the translation.

#include "view_heap_layout.hlsli"

static const uint MAX_BYTE    = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
SamplerState      s0          : register(s0, space0);

groupshared uint s_has_water;

uint tbl_entry(uint table_base, uint byte_off)
{
    uint idx = min(((table_base + byte_off) >> 5u) << 2u, MAX_BYTE);
    return table_lists.Load(idx);
}

uint tbl0(uint b) { return tbl_entry(ud[1].x, b); }
uint tbl1(uint b) { return tbl_entry(ud[1].y, b); }

struct Cbv { uint slot; uint base; };

Cbv make_cbv(uint e)
{
    Cbv c;
    bool placed = (e >> 31u) != 0u;
    c.slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    c.base = placed ? (e << 4u) : 0u;
    return c;
}

uint4 cbv_load4_u(Cbv c, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[c.slot];
    return b.Load4((min(c.base + off, MAX_BYTE) >> 2u) << 2u);
}

struct Raw { uint slot; uint shift; };

Raw make_raw(uint e)
{
    Raw r;
    bool placed = (e >> 31u) != 0u;
    r.slot  = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    r.shift = placed ? (e << 4u) : view_shifts.Load(min(min(e, 2097151u) << 2u, MAX_BYTE));
    return r;
}

uint raw_at(Raw r, uint off)
{
    uint a = off + r.shift;
    return (min((a < r.shift) ? off : a, MAX_BYTE) >> 2u) << 2u;
}

uint raw_add(Raw r, uint off, uint delta)
{
    RWByteAddressBuffer b = ResourceDescriptorHeap[r.slot];
    uint prev;
    b.InterlockedAdd(raw_at(r, off), delta, prev);
    return prev;
}

void raw_store(Raw r, uint off, uint val)
{
    RWByteAddressBuffer b = ResourceDescriptorHeap[r.slot];
    b.Store(raw_at(r, off), val);
}

float lmul(float a, float b)
{
    precise float r = a * b;
    return (a == 0.0f || b == 0.0f) ? 0.0f : r;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    uint lx = gtid & 7u;
    uint ly = (gtid >> 3u) & 7u;
    bool is_lane0 = ((lx | ly) == 0u);

    if (is_lane0)
    {
        s_has_water = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint tile_x = (gid.x << 3u) + lx;
    uint tile_y = (gid.y << 3u) + ly;
    uint px2    = tile_x << 1u;
    uint py2    = tile_y << 1u;

    Cbv c0 = make_cbv(tbl0(4128u));
    float4 r80 = asfloat(cbv_load4_u(c0, 80u));
    uint w_u = uint(r80.x);
    uint h_u = uint(r80.y);
    bool in_bounds = (w_u > px2) && (h_u > py2);

    if (in_bounds)
    {
        float u = lmul(float(tile_x) + 0.5f, r80.z + r80.z);
        float v = lmul(float(tile_y) + 0.5f, r80.w + r80.w);
        Texture2D<float4> mask_tex = ResourceDescriptorHeap[min(tbl1(0u), NULL_SLOT)];
        float4 g = mask_tex.GatherRed(s0, float2(u, v));
        if ((g.x > 0.0f) || (g.y > 0.0f) || (g.z > 0.0f) || (g.w > 0.0f))
        {
            InterlockedOr(s_has_water, 1u);
        }
    }

    GroupMemoryBarrierWithGroupSync();
    bool has_water = (s_has_water != 0u);

    if (has_water)
    {
        if (is_lane0)
        {
            float r32_x = asfloat(cbv_load4_u(c0, 32u).x);
            uint packed_full = (tile_y << 17u) | px2;
            Raw r128 = make_raw(tbl1(128u));

            if (!(r32_x >= r80.x))
            {
                uint packed_half = (tile_y << 16u) | tile_x;
                uint slot_idx = raw_add(r128, 64u, 1u);
                raw_add(r128, 96u, 2u);
                RWBuffer<float4> buf256 = ResourceDescriptorHeap[min(tbl1(256u), NULL_SLOT)];
                float pf = asfloat(packed_half);
                buf256[min(slot_idx, MAX_ELEMENT)] = float4(pf, pf, pf, pf);
            }

            uint base = raw_add(r128, 0u, 4u);
            raw_add(r128, 32u, 8u);
            RWBuffer<float4> buf352 = ResourceDescriptorHeap[min(tbl1(352u), NULL_SLOT)];
            float pff = asfloat(packed_full);
            buf352[min(base >> 2u, MAX_ELEMENT)] = float4(pff, pff, pff, pff);

            uint bit1 = ((tile_y >> 3u) & 24u) | ((tile_x >> 6u) & 7u);
            uint x1   = min((tile_x >> 9u) & 4194303u, MAX_BYTE);
            uint y1   = (tile_y >> 8u) & 8388607u;
            RWTexture2D<uint> tex416 = ResourceDescriptorHeap[min(tbl1(416u), NULL_SLOT)];
            InterlockedOr(tex416[uint2(x1, y1)], 1u << (bit1 & 31u));

            uint bit2 = (tile_y & 24u) | ((tile_x >> 3u) & 7u);
            uint x2   = min((tile_x >> 6u) & 33554431u, MAX_BYTE);
            uint y2   = (tile_y >> 5u) & 67108863u;
            RWTexture2D<uint> tex384 = ResourceDescriptorHeap[min(tbl1(384u), NULL_SLOT)];
            InterlockedOr(tex384[uint2(x2, y2)], 1u << (bit2 & 31u));

            Raw r64 = make_raw(tbl1(64u));
            raw_store(r64, 4u, 1u);
        }
    }
    else if (in_bounds)
    {
        float r32_x = asfloat(cbv_load4_u(c0, 32u).x);
        RWTexture2D<uint> tex448 = ResourceDescriptorHeap[min(tbl1(448u), NULL_SLOT)];

        if ((r32_x < r80.x) || (r32_x > r80.x))
        {
            tex448[uint2(tile_x, tile_y)] = 0xFFFFFFFFu;
        }
        else
        {
            tex448[uint2(px2,      py2     )] = 0xFFFFFFFFu;
            tex448[uint2(px2 | 1u, py2     )] = 0xFFFFFFFFu;
            tex448[uint2(px2 | 1u, py2 | 1u)] = 0xFFFFFFFFu;
            tex448[uint2(px2,      py2 | 1u)] = 0xFFFFFFFFu;
        }
    }

    uint limit = cbv_load4_u(c0, 816u).z;
    uint flat  = (w_u >> 1u) * tile_y + tile_x;
    if (limit > flat)
    {
        RWBuffer<float4> buf192 = ResourceDescriptorHeap[min(tbl1(192u), NULL_SLOT)];
        buf192[min(flat, MAX_ELEMENT)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
