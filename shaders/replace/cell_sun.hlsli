// Each cache cell stores half its visible share of the sun. The first
// sample is at the centre, the others are fixed across frames so a moving
// branch only changes the share it covers. Untraced cells keep the value 1.
// The shader translator (cell_sun.rs) doubles and saturates traced samples.
//
// b0 dwords 4 and 5 are the tables, 6 selects the list, and 12 is the
// starting group for this part of the dispatch. The near and far structures
// are table 1 at +0x80 and +0x60. Offsets below refer to f607780aa8e502d0.

cbuffer UserData : register(b0, space0) { uint4 ud[4]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
RaytracingAccelerationStructure near_scene : register(t248, space1);
#ifdef CELL_SUN_FAR
RaytracingAccelerationStructure far_scene : register(t249, space1);
#endif

static const uint CELL_SUN_RAYS = 16u;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;
static const uint RAY_MASK = 0x40u;

uint table_entry(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }

ByteAddressBuffer cbv_view(uint e) { return ResourceDescriptorHeap[min((e >> 31u) != 0u ? HEAP_VIEW_SLOT : e, NULL_SLOT)]; }
uint cbv_base(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }

// Four dwords at byte `off` of the title's view with heap slot `e`, through its raw view.
uint4 view_load4(uint e, uint off)
{
    ByteAddressBuffer v = ResourceDescriptorHeap[min(e, NULL_SLOT)];
    return v.Load4(min(off + view_shifts.Load(min(e, 2097151u) << 2u), MAX_BYTE));
}

bool near_blocked(float3 from, float3 dir, float t_max)
{
    RayDesc r;
    r.Origin = from;
    r.TMin = 0.0f;
    r.Direction = dir;
    r.TMax = t_max;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(near_scene, RAY_FLAG_NONE, RAY_MASK, r);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

#ifdef CELL_SUN_FAR
bool far_blocked(float3 from, float3 dir, float t_max)
{
    RayDesc r;
    r.Origin = from;
    r.TMin = 0.0f;
    r.Direction = dir;
    r.TMax = t_max;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(far_scene, RAY_FLAG_NONE, RAY_MASK, r);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
#endif

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint globals = ud[1].x;
    uint table = ud[1].y;
    uint which = ud[1].z;                                                       // s6
    uint thread = ((group.x + ud[3].x) << 5u) + tid.x;                          // 0x30

    Buffer<float4> counts = ResourceDescriptorHeap[min(table_entry(table, 0x40u), NULL_SLOT)];
    if (asuint(counts[min(which, MAX_ELEMENT)].x) <= thread)                    // 0x3c, 0x48
        return;

    uint ce = table_entry(table, 0xe0u);
    ByteAddressBuffer constants = cbv_view(ce);
    uint cb = cbv_base(ce);
    uint cells = constants.Load(min(cb + 0x14u, MAX_BYTE));                     // 0x9c, 0x1344: of one level

    // The cell: its level and its number there.
    uint level, cell;
    if (which == 16u)                                                           // 0x7c
    {
        // Active cells without a probe, by their number over all levels.
        Buffer<float4> asked = ResourceDescriptorHeap[min(table_entry(table, 0xa0u), NULL_SLOT)];
        uint n = asuint(asked[min(thread, MAX_ELEMENT)].x);                     // 0x90
        level = n / max(cells, 1u);                                             // 0xa8-0x108
        cell = n - level * cells;
    }
    else
    {
        // The probes shaded this frame.
        Buffer<float4> probes = ResourceDescriptorHeap[min(table_entry(table, 0x0u), NULL_SLOT)];
        uint n = asuint(probes[min(thread, MAX_ELEMENT)].x);                    // 0x120
        level = n >> 29u;                                                       // 0x134
        cell = n & 0x0fffffffu;                                                 // 0x12c
    }

    uint fe = table_entry(globals, 0x280u);
    uint2 dims = view_load4(fe, 0x58cu).xy;                                     // 0x13c: across, up

#ifdef CELL_SUN_FAR
    float reach = 0.7f * asfloat(view_load4(fe, 0x7c8u).x);                     // 0x144, 0x168
#endif
    float4 box = asfloat(view_load4(fe, 1428u + level * 16u));                  // 0x14c: middle, half width
    float half_height = asfloat(view_load4(fe, 1520u + level * 16u).x);         // 0x154

    uint across = max(dims.x, 1u), up = max(dims.y, 1u);
    uint3 at = uint3(cell / (across * up), (cell / up) % across, cell % up);    // 0x160-0x2c4
    float3 half_size = float3(box.ww, half_height);
    float3 count = float3(across, across, up);
    float3 middle = half_size * ((float3(at) + 0.5f) / count * 2.0f - 1.0f) + box.xyz;   // 0x2c8-0x2f4
    float3 size = 2.0f * half_size / count;

    float3 sun = -asfloat(view_load4(table_entry(table, 0x20u), 0x110u).xyz);   // 0x36c, 0x3d4-0x3e4
    float t_max = asfloat(constants.Load(min(cb + 0x44u, MAX_BYTE)));           // 0x374

    uint lit = 0u;
    [loop]
    for (uint i = 0u; i < CELL_SUN_RAYS; ++i)
    {
        // Points of the R3 sequence (the generalised golden ratio): evenly spread for any
        // number of them, the first one the middle.
        float3 from = middle + (frac(0.5f + float(i) * float3(0.8191725134f, 0.6710436067f, 0.5497004779f)) - 0.5f) * size;
        bool blocked = near_blocked(from, sun, t_max);
#ifdef CELL_SUN_FAR
        if (!blocked)
        {
            float skip = 0.0f;                                                  // 0x348
            float inside = reach * reach - dot(from, from);                     // 0x2fc-0x318
            if (inside > 0.0f)
            {
                float along = dot(from, sun);                                   // 0x320-0x32c
                skip = max(sqrt(inside + along * along) - along, 0.0f);         // 0x334-0x340
            }
            if (t_max - skip > 0.0f)                                            // 0xb3c-0xb50
                blocked = far_blocked(from + sun * skip, sun, t_max - skip);    // 0xba4-0xbb4
        }
#endif
        lit += blocked ? 0u : 1u;
    }

    RWBuffer<float4> sun_of_cell = ResourceDescriptorHeap[min(table_entry(table, 0xc0u), NULL_SLOT)];
    sun_of_cell[min(cells * level + cell, MAX_ELEMENT)] = (0.5f * float(lit) / float(CELL_SUN_RAYS)).xxxx;   // 0x1350-0x1374
}
