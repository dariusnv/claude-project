// Adapted from larp-more-better v0.8.1, larp-gpu/rrraw (GPL-3.0). Beer raw reflections.

cbuffer Set : register(b0) {
    uint width;
    uint height;
    uint two_outputs;
};
Texture2D<float4> samples : register(t0);
Texture2D<uint> rays : register(t1);
RWTexture2D<uint> lit : register(u0);
RWTexture2D<uint> second_lit : register(u1);

uint pack_title_rgb9e5(float3 color) {
    color = float3(color.r > 0.0 ? min(color.r, 65408.0) : 0.0,
                   color.g > 0.0 ? min(color.g, 65408.0) : 0.0,
                   color.b > 0.0 ? min(color.b, 65408.0) : 0.0);
    float peak = max(asfloat(0x37800000u), max(color.r, max(color.g, color.b)));
    uint bias_bits = (asuint(peak) + 0x07804000u) & 0x7f800000u;
    precise float3 mantissa = color + asfloat(bias_bits);
    uint3 m = asuint(mantissa) & 511u;
    uint exponent = (bias_bits << 4u) + 0x10000000u;
    return m.r | (m.g << 9u) | (m.b << 18u) | exponent;
}

void store_sample(uint2 p, float3 rgb) {
    if (!all(isfinite(rgb)) || any(rgb < 0.0)) return;
    uint word = pack_title_rgb9e5(rgb);
    lit[p] = word;
    if (two_outputs) second_lit[p] = word;
}
