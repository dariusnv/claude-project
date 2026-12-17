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
//
// The hit distance (after GimzzyLarp V5's rrdecode.rs, which has the fill from rickestrickster/larp's
// `DLSSD.SpecularHitDistance`, GPL-3.0): rough surfaces (roughness 0.48 and up) hold a steady 64 m, so
// wide rays shimmer no history away; glossy ones take a 5x5 harmonic mean of the reflections' own hit
// distance around them (hit_in, signed metres in red, at the reflections' size), neighbours at another
// depth left out (a step of over 4 % in linear depth), faded in from 0.48 to 0.36.
//
// The specular motion vectors (after VODKA PRO, GCSC666/VODKA-PRO@0ea416a dlssrr.rs UNPACK_HLSL,
// GPL-3.0): each reflection's virtual point, the hit distance on along the view ray past the surface
// (a direction only where the reflection is of the sky, a hit of 9000 m and over), is taken to the
// previous frame with the matrix the title traced with (from a point relative to this frame's
// camera to the previous frame's clip space, jitter and all). Its move there from the surface's is
// added to the surface's own motion vector: whole up to roughness 0.30, none from 0.55. Elsewhere
// the surface's motion vector.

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
    // The size of the hit distance's capture, and the camera's planes.
    uint2 hit_size;
    float near_plane;
    float far_plane;
    // What turns a motion vector into pixels (the upscaler's scale).
    float2 mv_scale;
    float2 unused2;
    // The rows of the matrix from a point relative to the camera to the previous frame's clip space.
    float4 prev_m0;
    float4 prev_m1;
    float4 prev_m2;
    float4 prev_m3;
};

static const uint SRGB_VIEW = 1u;
static const uint NORMALS_IN_VIEW = 2u;
// Bit 3: a pixel whose three targets are still clear gets neutral guides.
static const uint UNWRITTEN_NEUTRAL = 8u;
// Bit 4: hit_in is bound. Bit 5: the depth is 1 at the near plane. Bit 6: depth_in is bound.
static const uint HIT_BOUND = 16u;
static const uint DEPTH_INVERTED = 32u;
static const uint DEPTH_BOUND = 64u;
// Bit 7: motion_in is bound and the specular motion vectors are written.
static const uint SPEC_MOTION = 128u;
static const float SKIN_F0 = 0.028;
static const float HIT_FAR = 64.0;
// A reflection's hit of this distance and over is of the sky.
static const float HIT_SKY = 9000.0;


Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normal_in : register(t1);
Texture2D<float4> specular_in : register(t2);
Texture2D<float4> hit_in : register(t3);
Texture2D<float> depth_in : register(t4);
Texture2D<float2> motion_in : register(t5);
RWTexture2D<float4> diffuse_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<float2> spec_motion_out : register(u4);

// The distance from the camera of depth d; 0 for none (the far plane, a number that is none).
float linear_depth(float d)
{
    float rz = (flags & DEPTH_INVERTED) != 0u ? d : 1.0 - d;
    if (!(rz > 1e-6) || !isfinite(rz))
        return 0.0;
    return (near_plane * far_plane) / (near_plane + rz * (far_plane - near_plane));
}

// The reflections' hit distance around pixel (zc its linear depth, 0 for none): x the guide's, y the
// distance the specular motion vectors take its reflection's virtual point at (0 for none, HIT_SKY
// for the sky).
float2 hit_distance(uint2 pixel, float roughness, float zc)
{
    bool motion = (flags & SPEC_MOTION) != 0u && roughness < 0.55;
    if ((flags & HIT_BOUND) == 0u || (roughness >= 0.48 && !motion) || hit_size.x == 0u || hit_size.y == 0u)
        return float2(HIT_FAR, 0.0);
    int2 hit_max = int2(hit_size) - 1;
    int2 full_max = int2(size) - 1;
    float2 uv = (float2(pixel) + 0.5) / float2(size);
    int2 hc = clamp(int2(floor(uv * float2(hit_size))), int2(0, 0), hit_max);
    float eps = max(zc * 0.04, 0.08);
    float inv_sum = 0.0;
    float w_sum = 0.0;
    // The hits on geometry (their weights over distance, and their weight) and the sky's weight.
    float geo_inv = 0.0;
    float geo_w = 0.0;
    float sky_w = 0.0;
    [unroll] for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll] for (int dx = -2; dx <= 2; ++dx)
        {
            int2 q = clamp(hc + int2(dx, dy), int2(0, 0), hit_max);
            float raw = hit_in.Load(int3(q, 0)).x;
            float d = abs(raw);
            if (!isfinite(raw) || d <= 0.001)
                continue;
            float w = (dx == 0 && dy == 0) ? 3.0 : 1.0 / (1.0 + 0.5 * float(dx * dx + dy * dy));
            if (zc > 0.0 && (dx != 0 || dy != 0))
            {
                // The pixel at the middle of texel q.
                int2 dq = clamp(int2(((2u * uint2(q) + 1u) * size - 1u) / (2u * hit_size)), int2(0, 0), full_max);
                float zq = linear_depth(depth_in.Load(int3(dq, 0)));
                if (zq <= 0.0 || abs(zq - zc) > eps)
                    continue;
            }
            inv_sum += w / clamp(d, 0.12, HIT_FAR);
            w_sum += w;
            if (d >= HIT_SKY)
                sky_w += w;
            else
            {
                geo_inv += w / max(d, 0.12);
                geo_w += w;
            }
        }
    }
    float guide = HIT_FAR;
    if (inv_sum > 0.0 && roughness < 0.48)
        guide = lerp(HIT_FAR, clamp(w_sum / inv_sum, 0.12, HIT_FAR), saturate((0.48 - roughness) / 0.12));
    float reflected = 0.0;
    if (motion && geo_w > 0.0 && geo_w >= sky_w)
        reflected = geo_w / geo_inv;
    else if (motion && sky_w > 0.0)
        reflected = HIT_SKY;
    return float2(guide, reflected);
}

// The specular motion vector of pixel, at linear depth z (0 for none), whose view ray is ray (of
// length 1 along the camera's forward axis), of roughness roughness and reflection distance hit_d
// (hit_distance's y); flat_weight scales the reflection's share.
float2 specular_motion(uint2 pixel, float z, float3 ray, float roughness, float hit_d, float flat_weight)
{
    float2 surface = motion_in.Load(int3(pixel, 0));
    if (!all(isfinite(surface)))
        surface = float2(0.0, 0.0);
    if (z <= 0.0 || hit_d <= 0.001 || roughness >= 0.55)
        return surface;
    float3 rel = z * ray;
    float4 prev_surface = rel.x * prev_m0 + rel.y * prev_m1 + rel.z * prev_m2 + prev_m3;
    float3 dir = normalize(ray);
    float4 along = dir.x * prev_m0 + dir.y * prev_m1 + dir.z * prev_m2;
    // The sky's is a direction: the camera's move does not shift it.
    float4 prev_virtual = hit_d >= HIT_SKY ? along : prev_surface + hit_d * along;
    if (prev_surface.w <= 1e-4 || prev_virtual.w <= 1e-4)
        return surface;
    float2 delta = (prev_virtual.xy / prev_virtual.w - prev_surface.xy / prev_surface.w) * float2(0.5, -0.5) * float2(size);
    float limit = float(size.x) * 0.35;
    if (!all(isfinite(delta)) || dot(delta, delta) > limit * limit)
        return surface;
    float w = saturate((0.55 - roughness) / 0.25) * flat_weight;
    return surface + delta * w / mv_scale;
}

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
        hit_out[id.xy] = HIT_FAR;
        if ((flags & SPEC_MOTION) != 0u)
            spec_motion_out[id.xy] = specular_motion(id.xy, 0.0, float3(0.0, 0.0, 0.0), 1.0, 0.0, 0.0);
        return;
    }
    float3 kept = 1.0 - s * s;
    float3 f0 = (model == 21u || model == 22u) ? SKIN_F0.xxx : 1.0 - kept * kept;

    float2 ndc = float2((float(id.x) + 0.5) * right_w.w - 1.0, 1.0 - (float(id.y) + 0.5) * up_h.w);
    // The view ray in the world, of length 1 along the camera's forward axis.
    float3 world_ray = forward.xyz + ndc.x * right_w.xyz + ndc.y * up_h.xyz;
    float3 ray;
    if ((flags & NORMALS_IN_VIEW) != 0u)
        ray = normalize(float3(ndc.x * length(right_w.xyz), ndc.y * length(up_h.xyz), -1.0));
    else
        ray = normalize(world_ray);
    // Its sign kept: env_brdf_approx2 takes its magnitude.
    float n_dot_v = dot(n, -ray);
    float z = (flags & DEPTH_BOUND) != 0u ? linear_depth(depth_in.Load(at)) : 0.0;

    float2 hits = hit_distance(id.xy, roughness, z);
    diffuse_out[id.xy] = float4(diffuse, 1.0);
    specular_out[id.xy] = float4(env_brdf_approx2(f0, roughness * roughness, n_dot_v), 1.0);
    normals_out[id.xy] = float4(n, roughness);
    hit_out[id.xy] = hits.x;
    if ((flags & SPEC_MOTION) != 0u)
        spec_motion_out[id.xy] = specular_motion(id.xy, z, world_ray, roughness, hits.y, 1.0);
}
