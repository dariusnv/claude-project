// Adapted from larp-more-better v0.8.1, larp-gpu/rrraw (GPL-3.0). Beer raw reflections.

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(width, height))) return;
    // The title resolves first. Keep its fill where this pixel traced no ray.
    uint word = rays[id.xy];
    if (word == 0xffffffffu || (word & (1u << 29u)) != 0u) return;

    float3 color = samples[id.xy].rgb;
    // Keep sun glints and lamps up to the largest RGB9E5 value.
    if (any(color > 65408.0)) return;
    store_sample(id.xy, color);
}
