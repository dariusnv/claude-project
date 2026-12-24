// Sun ray cutouts for the twenty RTShadowTrace32HQ / RTShadowTrace32TemporalHQ
// replacements. Read the same 116-byte records and packed UV data as the first
// material test in trace_shadow_rays.hlsli. Each candidate body's second path
// (record +4 bit 5 clear) hands leafCommits the console's own decision: commit
// the whole triangle where record & 7 == 3, else reject.
// - Class 3 (leaf cards): commits only where the triangle's alpha passes.
// - Other classes (fences, gratings), which the console's sun code rejects:
//   commit where their alpha passes, counted as the game's own alpha pass
//   (GatherAlphaVBuffer) counts them: never with record bit 9, and a back-face
//   hit only where the material is two-sided (bit 8). A one-sided road decal,
//   whose back the sun's ray from the road meets, casts no shadow.
//   Class 1 stays rejected, as on the console: a character's cut-out clothes drew
//   a hard dark band on the skin under them.
// A record with no cutoff in (0, 1], other material flags (0x3c000) or a slot
// outside the title's range keeps the console's decision. The UV is wrapped
// into 0..1 as the local lights' repeating sampler would; the body's sampler
// and mip 0 are used.

// The face of the candidate the walk is testing, noted by leafFront() in the
// loop's test before the body runs.
static bool leafFrontFace = true;

bool leafFront(bool front)
{
    leafFrontFace = front;
    return true;
}

uint leafWord(uint slot, uint offset)
{
    uint bias = view_shifts.Load<uint>(slot * 4u);
    uint pos = bias + offset;
    return heap_ByteAddressBuffer(NonUniformResourceIndex(slot)).Load<uint>(min(pos < bias ? offset : pos, 0x7fffffc0u) & ~3u);
}

uint leafCorner(uint indices, uint pos)
{
    uint word = leafWord(indices, pos);
    return (word >> ((pos & 2u) * 8u)) & 0xffffu;
}

float2 leafUV(uint vertices, uint header, uint corner)
{
    uint offset = ((header >> 7u) & 0x01fffffcu) + corner * ((header >> 3u) & 60u);
    uint a = leafWord(vertices, offset);
    if ((header & 15u) == 2u)
        return asfloat(uint2(a, leafWord(vertices, offset + 4u)));
    int2 packed = int2(asint(a << 16) >> 16, asint(a) >> 16);
    return max(float2(packed) / 32767.0f, -1.0f) * asfloat(leafWord(vertices, 124u));
}

bool leafCommits(bool whole, uint records, uint addr, uint prim, float2 bary, SamplerState samp)
{
    ByteAddressBuffer rec = heap_ByteAddressBuffer(records);
    float cutoff = asfloat(rec.Load<uint>(addr + 84u));
    if (!(cutoff > 0.0f && cutoff <= 1.0f))
        return whole;
    uint flags = rec.Load<uint>(addr);
    if ((flags & 0x3c000u) != 0u)
        return whole;
    if (!whole && ((flags & 0x200u) != 0u || (!leafFrontFace && (flags & 0x100u) == 0u)))
        return false;
    if (!whole && (flags & 7u) == 1u)
        return false;
    uint indices = rec.Load<uint>(addr + 12u) & 0x07ffffffu;
    uint vertices = rec.Load<uint>(addr + 16u) & 0x07ffffffu;
    uint tex = rec.Load<uint>(addr + 52u) & 0x07ffffffu;
    if (min(indices, min(vertices, tex)) == 0u || max(indices, max(vertices, tex)) > TITLE_LIMIT)
        return whole;
    uint triStart = ((leafWord(indices, 0u) << 4u) & 0x1ffff0u) | 12u;
    uint triCount = leafWord(indices, 4u);
    if (prim >= triCount)
        return whole;
    uint packedTri = leafWord(indices, triStart + prim * 4u);
    uint cluster = 12u + ((packedTri >> 17u) & 0x7ff0u);
    uint listOffset = ((leafWord(indices, cluster) << 2u) & 65536u)
                    | (leafWord(indices, cluster + 4u) & 0xffffu);
    uint base = triStart + triCount * 4u + listOffset * 2u;
    uint i0 = leafCorner(indices, base + ((packedTri << 1u) & 254u));
    uint i1 = leafCorner(indices, base + ((packedTri >> 6u) & 254u));
    uint i2 = leafCorner(indices, base + ((packedTri >> 13u) & 254u));
    bool flip = (rec.Load<uint>(addr + 4u) & 64u) != 0u;
    uint header = leafWord(vertices, 12u);
    if (((header >> 3u) & 60u) == 0u)
        return whole;
    float2 uv = (1.0f - bary.x - bary.y) * leafUV(vertices, header, flip ? i2 : i0)
              + bary.x * leafUV(vertices, header, i1)
              + bary.y * leafUV(vertices, header, flip ? i0 : i2);
    float4 st = asfloat(rec.Load4(addr + 68u));
    uv = uv * st.xy + st.zw;
    if (!all(isfinite(uv)))
        return whole;
    return heap_Texture2D_float4(NonUniformResourceIndex(tex)).SampleLevel(samp, frac(uv), 0.0f).a >= cutoff;
}
