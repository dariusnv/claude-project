// From dagorhir-larpiest/dagorhir@2a22c23 shaders/replace/lighting_raw_loads.hlsli (GPL-3.0), used by
// 915ed81ea580a276 and 2fe078146e7045ff.
#ifndef LARP_LIGHTING_RAW_LOADS_INCLUDED
#define LARP_LIGHTING_RAW_LOADS_INCLUDED

// Each vector lane names the same dword as the corresponding scalar load.
uint2 larp_raw_load2(uint slot, uint dword)
{
    ByteAddressBuffer raw = ResourceDescriptorHeap[slot];
    return uint2(raw.Load(dword << 2u), raw.Load((dword + 1u) << 2u));
}

uint3 larp_raw_load3(uint slot, uint dword)
{
    ByteAddressBuffer raw = ResourceDescriptorHeap[slot];
    return uint3(raw.Load(dword << 2u), raw.Load((dword + 1u) << 2u), raw.Load((dword + 2u) << 2u));
}

uint4 larp_raw_load4(uint slot, uint dword)
{
    ByteAddressBuffer raw = ResourceDescriptorHeap[slot];
    return uint4(raw.Load(dword << 2u), raw.Load((dword + 1u) << 2u), raw.Load((dword + 2u) << 2u), raw.Load((dword + 3u) << 2u));
}

#endif
