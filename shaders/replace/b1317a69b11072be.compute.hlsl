// b1317a69b11072be, compute: one pass of a radix sort by the top 8 bits. 256 threads, one group: the count of
// elements is the typed element (dword 6 of the user data) of table 0 +0x40; thread t takes the elements t,
// t + 256, ... below the count of table 0 +0x0, counts them by the top byte of their .x bits into 256
// group-shared buckets, the buckets are made exclusive sums, and each element is written to table 0 +0x20
// at its bucket's next place (an atomic add, so the order inside a bucket is the order the threads come in,
// as on the console and in the translation).
//
// Why replaced: the translation makes the exclusive sums as the console does, by a scan over each wave of 64
// (lane pairs on a 32-lane host) and a serial sum of the eight waves by thread 0, with five barriers over
// all memory, and asks for the list words and both views again at every element. Here the sums are made in
// two levels of 16 in group-shared memory with no wave operation, the views are taken once, and the four
// barriers are over group-shared memory alone (the stores to the output come after the last of them, and
// the input and the count are only read).
//
// Kept from the translation: its bound of 4096 turns of each thread's loops, as a bound on the count
// (1,048,576 elements, the same elements the translation reaches); the single group (the program clears and
// sums the buckets of group 0 alone: `SV_GroupID.x` and dword 10 of the user data are in its interface only
// because it numbers its threads over the dispatch), so another group does nothing; the element clamps; the
// typed views as the translation types them (float4, .x read, the value written to all four).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[1].y table 0 (dword 5), ud[1].z the count's element (dword 6), ud[2].z Other(260) (dword 10)
};

ByteAddressBuffer table_lists : register(t252, space1);

static const uint MAX_ELEMENT = 134217727u;
static const uint MAX_COUNT = 1048576u;       // 4096 turns of 256

groupshared uint hist[256];
groupshared uint block_sum[16];

uint table_slot(uint table_base, uint byte_off)
{
    return min(table_lists.Load(((table_base + byte_off) >> 5u) << 2u), NULL_SLOT);
}

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint table0    = ud[1].y;
    uint count_idx = ud[1].z;
    uint group     = gid.x + ud[2].z;

    if (group != 0u)
        return;

    RWBuffer<float4> bufCount = ResourceDescriptorHeap[table_slot(table0, 64u)];
    uint count = min(asuint(bufCount[min(count_idx, MAX_ELEMENT)].x), MAX_COUNT);
    if (count == 0u)
        return;

    Buffer<float4>   bufIn  = ResourceDescriptorHeap[table_slot(table0, 0u)];
    RWBuffer<float4> bufOut = ResourceDescriptorHeap[table_slot(table0, 32u)];

    // The buckets, cleared.
    hist[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // Each element counted in the bucket of its top byte.
    for (uint i = tid; i < count; i += 256u)
    {
        uint val = asuint(bufIn[min(i, MAX_ELEMENT)].x);
        InterlockedAdd(hist[val >> 24u], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    // Exclusive sums: inside each block of 16 buckets, then the blocks before it added.
    if (tid < 16u)
    {
        uint base = tid << 4u;
        uint sum  = 0u;
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
        {
            uint c = hist[base + j];
            hist[base + j] = sum;
            sum += c;
        }
        block_sum[tid] = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    uint blk = tid >> 4u;
    uint blk_prefix = 0u;
    [loop]
    for (uint b = 0u; b < blk; ++b)
        blk_prefix += block_sum[b];
    hist[tid] += blk_prefix;
    GroupMemoryBarrierWithGroupSync();

    // Each element to its bucket's next place.
    for (uint i = tid; i < count; i += 256u)
    {
        float vf = bufIn[min(i, MAX_ELEMENT)].x;
        uint key = asuint(vf) >> 24u;
        uint pos;
        InterlockedAdd(hist[key], 1u, pos);
        bufOut[min(pos, MAX_ELEMENT)] = float4(vf, vf, vf, vf);
    }
}
