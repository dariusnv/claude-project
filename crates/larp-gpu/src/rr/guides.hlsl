// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Compiled at first use by D3DCompile, as the layer's other passes; never part of the title's
// shaders nor of the shader cache's key. From Kelvaroq 0.3.1-test.46 (rr/guides.hlsl), without its
// view of a guide over the picture and its output for FSR.
//
// The G-buffer's encodings, as the title's decal resolve reads and writes them
// (shaders/replace/c4183d3cbee28e8e.compute.hlsl, its targets at table 1 +352, +320 and +224):
// - target 0: diffuse albedo in sRGB, the material in alpha (its five low bits a shading model);
// - target 1: gloss in red; green, blue and alpha a 24-bit word, green its low byte, holding two
//   12-bit octahedral coordinates of the world normal (x the low 12 bits);
// - target 2: the specular reflectance at normal incidence F0, stored as sqrt(1 - sqrt(1 - F0)).
// Shading models 21 and 22 (left out of the decals' blending, skin) keep other values in target 2:
// their reflectance is taken as skin's, 0.028.
//
// The specular albedo is F0 integrated over the lobe for the pixel's view angle with NVIDIA's
// EnvBRDFApprox2 (DLSS-RR programming guide 4.2.1, Streamline 2.14.16, MIT; its fit is from Ray
// Tracing Gems, chapter 32), at alpha = roughness^2, roughness = 1 - gloss.

cbuffer Constants : register(b0)
{
    // The render size (the pixels written).
    uint2 size;
    // Bit 0: target 0's view decodes sRGB itself. Bit 1: the normals are in view space.
    uint flags;
    uint unused;
    // The camera's right axis times the half width of the view at distance 1, and 2 / width.
    float4 right_w;
    // The camera's up axis times the half height of the view at distance 1, and 2 / height.
    float4 up_h;
    // The camera's forward axis.
    float4 forward;
};

static const uint SRGB_VIEW = 1u;
static const uint NORMALS_IN_VIEW = 2u;
// Bit 3: a pixel whose three targets are still clear gets neutral guides.
static const uint UNWRITTEN_NEUTRAL = 8u;
static const float SKIN_F0 = 0.028;


Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normal_in : register(t1);
Texture2D<float4> specular_in : register(t2);
RWTexture2D<float4> diffuse_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);

float3 to_linear(float3 c)
{
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

// Octahedral decode of x, y in [-1, 1], normalised: the title's own (the decal resolve's).
float3 octahedral(float x, float y)
{
    float z = 1.0 - abs(x) - abs(y);
    float t = saturate(-z);
    x += x >= 0.0 ? -t : t;
    y += y >= 0.0 ? -t : t;
    return normalize(float3(x, y, z));
}

// NVIDIA's fit, n_dot_v taken whole: a shading normal turned away from the eye (a normal map at a
// grazing angle) is weighed by its distance from the edge, not set to the edge, where the fit's
// bias is at its largest (bright stipple in a fine grid on such surfaces otherwise).
float3 env_brdf_approx2(float3 specular_color, float alpha, float n_dot_v)
{
    n_dot_v = saturate(abs(n_dot_v));
    float4 x;
    x.x = 1.0;
    x.y = n_dot_v;
    x.z = n_dot_v * n_dot_v;
    x.w = n_dot_v * x.z;
    float4 y;
    y.x = 1.0;
    y.y = alpha;
    y.z = alpha * alpha;
    y.w = alpha * y.z;
    float2x2 m1 = float2x2(0.99044, -1.28514, 1.29678, -0.755907);
    float3x3 m2 = float3x3(1.0, 2.92338, 59.4188, 20.3225, -27.0302, 222.592, 121.563, 626.13, 316.627);
    float2x2 m3 = float2x2(0.0365463, 3.32707, 9.0632, -9.04756);
    float3x3 m4 = float3x3(1.0, 3.59685, -1.36772, 9.04401, -16.3174, 9.22949, 5.56589, 19.7886, -20.2123);
    float bias = dot(mul(m1, x.xy), y.xy) * rcp(dot(mul(m2, x.xyw), y.xyw));
    float scale = dot(mul(m3, x.xy), y.xy) * rcp(dot(mul(m4, x.xzw), y.xyw));
    // A reflectance of 0 keeps no bias.
    bias *= saturate(specular_color.g * 50.0);
    return mad(specular_color, max(0.0, scale), max(0.0, bias));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= size.x || id.y >= size.y)
        return;
    int3 at = int3(id.xy, 0);

    float4 a = albedo_in.Load(at);
    float3 diffuse = (flags & SRGB_VIEW) != 0u ? a.rgb : to_linear(a.rgb);
    uint model = uint(a.a * 255.0 + 0.5) & 31u;

    float4 g = normal_in.Load(at);
    uint3 bytes = uint3(g.gba * 255.0 + 0.5);
    uint word = bytes.x | (bytes.y << 8) | (bytes.z << 16);
    float3 n = octahedral(float(word & 0xfffu) * (2.0 / 4095.0) - 1.0, float((word >> 12) & 0xfffu) * (2.0 / 4095.0) - 1.0);
    float roughness = saturate(1.0 - g.r);

    float3 s = specular_in.Load(at).rgb;
    // No geometry wrote this pixel (the sky, the far background): no surface to describe. A mid grey
    // albedo, no specular reflectance and a zero normal and roughness, not what decoding zeros gives.
    if ((flags & UNWRITTEN_NEUTRAL) != 0u && !any(a.rgb) && !any(g) && !any(s))
    {
        diffuse_out[id.xy] = float4(0.5, 0.5, 0.5, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float3 kept = 1.0 - s * s;
    float3 f0 = (model == 21u || model == 22u) ? SKIN_F0.xxx : 1.0 - kept * kept;

    float2 ndc = float2((float(id.x) + 0.5) * right_w.w - 1.0, 1.0 - (float(id.y) + 0.5) * up_h.w);
    float3 ray;
    if ((flags & NORMALS_IN_VIEW) != 0u)
        ray = normalize(float3(ndc.x * length(right_w.xyz), ndc.y * length(up_h.xyz), -1.0));
    else
        ray = normalize(forward.xyz + ndc.x * right_w.xyz + ndc.y * up_h.xyz);
    // Its sign kept: env_brdf_approx2 takes its magnitude.
    float n_dot_v = dot(n, -ray);

    diffuse_out[id.xy] = float4(diffuse, 1.0);
    specular_out[id.xy] = float4(env_brdf_approx2(f0, roughness * roughness, n_dot_v), 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
