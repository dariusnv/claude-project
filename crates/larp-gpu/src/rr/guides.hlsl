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
// depth left out, faded in from 0.48 to 0.36.
//
// Where the reflections are traced at the render size, the capture holds the depth along the view of
// their mirror images instead (hit_in, HIT_MIRROR): the distance is what is left of it past the
// surface, along the pixel's ray.
//
// Water and glass (after larp-nerr's rrdecode.rs, GPL-3.0, from beer 0.13.0): the title draws both
// after the G-buffer, which there holds the bed or the room behind. Where one stands in front of the
// G-buffer's surface, the pixel's normal, roughness, reflectance (F0 0.02 for water, 0.04 for glass),
// depth and reflection distance are its own, and behind glass the diffuse albedo is darkened by how
// much the pane reflects, so Ray Reconstruction rebuilds less of the room over the reflection
// (DLSS-RR Integration Guide 3.4). A pane's specular motion starts from the pane's own.
//
// The normals and roughness are steadied over each pixel's 3x3 (after VODKA PRO, GCSC666/VODKA-PRO@0ea416a
// dlssrr.rs UNPACK_HLSL, GPL-3.0): the neighbours on the pixel's own plane (their distance from it
// along its normal under 1.5 % of its depth) and facing near its way are averaged with it, and the
// average's shortening (the spread of the normals under the pixel) is turned into roughness
// (Toksvig). Taken at grazing angles and where the normals spread, so a fine normal map that the
// jitter aliases from frame to frame gives Ray Reconstruction the same steady guides; mirrors and
// edges keep their own. How flat the 3x3 is also scales the reflections' share of the specular motion
// vectors. The hit distance's neighbours are tested the same way: on the pixel's plane, of a normal
// within 0.9 and a roughness within 0.12 of its own.
//
// The responsivity mask (after VODKA PRO, dlssrr.rs transparency_responsivity): how much the
// transparents drawn after the G-buffer (glass, smoke, rain, particles) changed each pixel, from the
// scene's colour before them (before_in) and after them (after_in, the colour evaluated), so Ray
// Reconstruction follows them there instead of the surface the G-buffer describes behind them. A spark
// (after VODKA PRO, rr/convert.rs), a pixel of a brightness over 4 and well over its neighbours', has
// at least the share its brightness and its contrast give it.
//
// The specular motion vectors (after VODKA PRO, GCSC666/VODKA-PRO@0ea416a dlssrr.rs UNPACK_HLSL,
// GPL-3.0): each reflection's virtual point, the hit distance on along the view ray past the surface
// (a direction only where the reflection is of the sky, a hit of 9000 m and over; between the two,
// the mean of the 5x5's inverse distances from the eye, the sky's zero, so an edge against the sky
// has no step: after VODKA PRO@8bfd279 rr/motion.hlsl), is taken to the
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
    // Added to the water's roughness.
    float water_bias;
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
    // The jitter in the matrix below, in normalised device coordinates.
    float2 prev_jitter;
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
// Bit 8: before_in and after_in are bound and the responsivity mask is written.
static const uint TRANSPARENCY = 256u;
// Bit 9: hit_in holds the mirror images' depth. Bit 10: the water's textures are bound. Bit 11: the
// glass's.
static const uint HIT_MIRROR = 512u;
static const uint WATER = 1024u;
static const uint GLASS = 2048u;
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
Texture2D<float4> before_in : register(t6);
Texture2D<float4> after_in : register(t7);
// The water: its surface (an octahedral normal, the roughness in alpha's low six bits), its depth,
// its rays' distances in x and their words.
Texture2D<float4> water_in : register(t8);
Texture2D<float> water_depth_in : register(t9);
Texture2D<float2> water_hit_in : register(t10);
Texture2D<uint> water_rays_in : register(t11);
// The glass: its layer (normal and roughness, depth), its rays' distances in x and their words.
Texture2D<uint2> glass_in : register(t12);
Texture2D<float2> glass_hit_in : register(t13);
Texture2D<uint> glass_rays_in : register(t14);
RWTexture2D<float4> diffuse_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<float2> spec_motion_out : register(u4);
RWTexture2D<float> mask_out : register(u5);

// The distance from the camera of depth d; 0 for none (the far plane, a number that is none).
float linear_depth(float d)
{
    float rz = (flags & DEPTH_INVERTED) != 0u ? d : 1.0 - d;
    if (!(rz > 1e-6) || !isfinite(rz))
        return 0.0;
    return (near_plane * far_plane) / (near_plane + rz * (far_plane - near_plane));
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

// The normal in the low 24 bits of word.
float3 normal_of(uint word)
{
    return octahedral(float(word & 0xfffu) * (2.0 / 4095.0) - 1.0, float((word >> 12) & 0xfffu) * (2.0 / 4095.0) - 1.0);
}

// The 24 bits of three bytes read as fractions, the first the low one.
uint word_of(float3 fractions)
{
    uint3 bytes = uint3(fractions * 255.0 + 0.5);
    return bytes.x | (bytes.y << 8) | (bytes.z << 16);
}

// The world normal and the roughness the G-buffer holds at pixel q.
void surface_at(int2 q, out float3 n, out float roughness)
{
    float4 g = normal_in.Load(int3(q, 0));
    n = normal_of(word_of(g.gba));
    roughness = saturate(1.0 - g.r);
}

// The point of pixel q at linear depth z, relative to the camera, in the world.
float3 position_at(int2 q, float z)
{
    float2 ndc = float2((float(q.x) + 0.5) * right_w.w - 1.0, 1.0 - (float(q.y) + 0.5) * up_h.w);
    return z * (forward.xyz + ndc.x * right_w.xyz + ndc.y * up_h.xyz);
}

// How far pixel q at linear depth z lies off the plane through center with normal n.
float plane_distance(int2 q, float z, float3 center, float3 n)
{
    return abs(dot(n, position_at(q, z) - center));
}

// The reflections' hit distance around pixel (zc its linear depth, 0 for none; center its point, n
// and material_roughness its G-buffer's normal and roughness, roughness the one given): x the
// guide's, y the inverse of the distance from the eye the specular motion vectors take its
// reflection's virtual point at (0 for the sky, below 0 for none).
float2 hit_distance(uint2 pixel, float roughness, float zc, float3 center, float3 n, float material_roughness)
{
    bool motion = (flags & SPEC_MOTION) != 0u && roughness < 0.55;
    if ((flags & HIT_BOUND) == 0u || (roughness >= 0.48 && !motion) || hit_size.x == 0u || hit_size.y == 0u)
        return float2(HIT_FAR, -1.0);
    int2 hit_max = int2(hit_size) - 1;
    int2 full_max = int2(size) - 1;
    float2 uv = (float2(pixel) + 0.5) / float2(size);
    int2 hc = clamp(int2(floor(uv * float2(hit_size))), int2(0, 0), hit_max);
    float eps = max(zc * 0.015, 0.025);
    float inv_sum = 0.0;
    float w_sum = 0.0;
    float eye = length(center);
    float virtual_sum = 0.0;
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
            // The pixel at the middle of texel q.
            int2 dq = clamp(int2(((2u * uint2(q) + 1u) * size - 1u) / (2u * hit_size)), int2(0, 0), full_max);
            float zq = linear_depth(depth_in.Load(int3(dq, 0)));
            if ((flags & HIT_MIRROR) != 0u)
            {
                d = zq > 0.0 ? (d - zq) * length(position_at(dq, 1.0)) : 0.0;
                if (d <= 0.001)
                    continue;
            }
            if (zc > 0.0 && (dx != 0 || dy != 0))
            {
                if (zq <= 0.0 || plane_distance(dq, zq, center, n) > eps)
                    continue;
                float3 nq;
                float rq;
                surface_at(dq, nq, rq);
                if (dot(nq, n) < 0.9 || abs(rq - material_roughness) > 0.12)
                    continue;
            }
            inv_sum += w / clamp(d, 0.12, HIT_FAR);
            w_sum += w;
            if (d < HIT_SKY)
                virtual_sum += w / (eye + max(d, 0.12));
        }
    }
    float guide = HIT_FAR;
    if (inv_sum > 0.0 && roughness < 0.48)
        guide = lerp(HIT_FAR, clamp(w_sum / inv_sum, 0.12, HIT_FAR), saturate((0.48 - roughness) / 0.12));
    return float2(guide, motion && w_sum > 0.0 ? virtual_sum / w_sum : -1.0);
}

// Water or glass in front of the G-buffer's surface.
struct Layer
{
    bool on;
    bool glass;
    // Its linear depth.
    float z;
    float3 normal;
    float roughness;
    float f0;
};

// The layer at pixel p in front of the G-buffer's surface at linear depth z (0 for the sky), the
// nearer of the two.
Layer layer_at(int2 p, float z)
{
    Layer l;
    l.on = false;
    l.glass = false;
    l.z = z > 0.0 ? z * 1.001 : 3.4e38;
    l.normal = float3(0.0, 0.0, 1.0);
    l.roughness = 1.0;
    l.f0 = 0.0;
    [branch] if ((flags & WATER) != 0u)
    {
        float4 w = water_in.Load(int3(p, 0));
        uint rough = uint(w.a * 255.0 + 0.5) & 63u;
        float zw = linear_depth(water_depth_in.Load(int3(p, 0)));
        if (any(w.rgb) && rough != 0u && zw > 0.0 && zw <= l.z)
        {
            l.on = true;
            l.z = zw;
            l.normal = normal_of(word_of(w.rgb));
            l.roughness = saturate(float(rough) / 63.0 + water_bias);
            l.f0 = 0.02;
        }
    }
    [branch] if ((flags & GLASS) != 0u)
    {
        uint2 g = glass_in.Load(int3(p, 0));
        float zg = linear_depth(asfloat(g.y));
        if ((g.x & 0xffffffu) != 0u && zg > 0.0 && zg <= l.z)
        {
            l.on = true;
            l.glass = true;
            l.z = zg;
            l.normal = normal_of(g.x);
            l.roughness = float((g.x >> 24) & 31u) / 31.0;
            l.f0 = 0.04;
        }
    }
    return l;
}

// The distance of the layer's ray at pixel p; 0 where none was traced this frame.
float layer_ray(int2 p, bool glass)
{
    uint word;
    float d;
    [branch] if (glass)
    {
        word = glass_rays_in.Load(int3(p, 0));
        d = (word & 0x80000000u) != 0u ? glass_hit_in.Load(int3(p, 0)).x : 0.0;
    }
    else
    {
        word = water_rays_in.Load(int3(p, 0));
        d = word != 0xffffffffu ? water_hit_in.Load(int3(p, 0)).x : 0.0;
    }
    return (word & 0x20000000u) == 0u && isfinite(d) ? d : 0.0;
}

// The 24 pixels around one, nearest first.
static const int2 AROUND[24] = {
    int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
    int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1),
    int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2),
    int2(-2, -1), int2(-2, 1), int2(2, -1), int2(2, 1),
    int2(-1, -2), int2(1, -2), int2(-1, 2), int2(1, 2),
    int2(-2, -2), int2(2, -2), int2(-2, 2), int2(2, 2)
};

// The distance of the reflection of layer l at pixel p: its own ray's, else the nearest one's of the
// 24 around it that is on the layer (on glass, facing its way); below 0 for a ray that left the
// scene, 0 for none.
float layer_distance(int2 p, Layer l)
{
    float d = layer_ray(p, l.glass);
    [loop] for (uint i = 0u; i < 24u && d == 0.0; ++i)
    {
        int2 q = p + AROUND[i];
        if (any(q < 0) || any(q >= int2(size)))
            continue;
        bool same;
        [branch] if (l.glass)
        {
            uint word = glass_in.Load(int3(q, 0)).x & 0xffffffu;
            same = word != 0u && dot(l.normal, normal_of(word)) > 0.95;
        }
        else
        {
            float4 w = water_in.Load(int3(q, 0));
            same = any(w.rgb) && (uint(w.a * 255.0 + 0.5) & 63u) != 0u;
        }
        if (same)
            d = layer_ray(q, l.glass);
    }
    return d;
}

// The specular motion vector of pixel, at linear depth z (0 for none), whose view ray is ray (of
// length 1 along the camera's forward axis), of roughness roughness and inverse distance of the
// reflection's virtual point inv_virtual (hit_distance's y); flat_weight scales the reflection's
// share. For a pane of glass the motion vector there is that of the room behind it: the pane's own is
// taken for the surface's, that of a point that stays where it is.
float2 specular_motion(uint2 pixel, float z, float3 ray, float roughness, float inv_virtual, float flat_weight, bool pane)
{
    float2 surface = motion_in.Load(int3(pixel, 0));
    if (!all(isfinite(surface)))
        surface = float2(0.0, 0.0);
    float3 rel = z * ray;
    float4 prev_surface = rel.x * prev_m0 + rel.y * prev_m1 + rel.z * prev_m2 + prev_m3;
    if (z <= 0.0 || prev_surface.w <= 1e-4)
        return surface;
    if (pane)
    {
        float2 was = ((prev_surface.xy / prev_surface.w - prev_jitter) * float2(0.5, -0.5) + 0.5) * float2(size);
        float2 moved = (was - (float2(pixel) + 0.5)) / mv_scale;
        if (all(isfinite(moved)))
            surface = moved;
    }
    if (inv_virtual < 0.0 || roughness >= 0.55)
        return surface;
    float3 dir = normalize(ray);
    // The virtual point over its distance: the sky's is a direction, which the camera's move does not
    // shift.
    float4 prev_virtual = dir.x * prev_m0 + dir.y * prev_m1 + dir.z * prev_m2 + inv_virtual * prev_m3;
    if (prev_virtual.w <= 1e-4)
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

// How much the transparents changed pixel at: 0 for no more than 3 % of its brightest channel.
float responsivity(int3 at)
{
    float3 before = before_in.Load(at).rgb;
    float3 after = after_in.Load(at).rgb;
    if (!all(isfinite(before)) || !all(isfinite(after)))
        return 0.0;
    float3 delta = abs(after - before);
    float3 peak = max(abs(before), abs(after));
    float change = max(delta.x, max(delta.y, delta.z)) / (max(peak.x, max(peak.y, peak.z)) + 0.05);
    return saturate((change - 0.03) * 1.6);
}

// The brightness of the colour after the transparents at pixel q, each channel from 0 to 65000.
float light_at(int2 q)
{
    float3 c = after_in.Load(int3(q, 0)).rgb;
    return dot(isfinite(c) ? clamp(c, 0.0, 65000.0) : float3(0.0, 0.0, 0.0), float3(0.2126, 0.7152, 0.0722));
}

// How much pixel p is a spark: 0 up to a brightness of 4 or 2.5 times its neighbours' mean, 0.85 at
// most.
float spark(int2 p)
{
    float here = light_at(p);
    if (here <= 4.0)
        return 0.0;
    float sum = 0.0;
    float count = 0.0;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = p + int2(dx, dy);
            if ((dx == 0 && dy == 0) || any(q < 0) || any(q >= int2(size)))
                continue;
            sum += light_at(q);
            count += 1.0;
        }
    }
    float contrast = saturate((here / max(sum / max(count, 1.0), 0.25) - 2.5) / 1.5);
    return saturate((here - 4.0) / 12.0) * 0.85 * contrast;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= size.x || id.y >= size.y)
        return;
    int3 at = int3(id.xy, 0);
    if ((flags & TRANSPARENCY) != 0u)
        mask_out[id.xy] = max(responsivity(at), spark(at.xy));

    float4 a = albedo_in.Load(at);
    float3 diffuse = (flags & SRGB_VIEW) != 0u ? a.rgb : to_linear(a.rgb);
    uint model = uint(a.a * 255.0 + 0.5) & 31u;

    float4 g = normal_in.Load(at);
    float3 n;
    float roughness;
    surface_at(at.xy, n, roughness);

    float3 s = specular_in.Load(at).rgb;
    float z = (flags & DEPTH_BOUND) != 0u ? linear_depth(depth_in.Load(at)) : 0.0;
    Layer layer = layer_at(at.xy, z);
    bool unwritten = !any(a.rgb) && !any(g.gba) && !any(s);
    // No geometry wrote this pixel (the sky, the far background): no surface to describe. A mid grey
    // albedo, no specular reflectance, a zero normal and roughness and the largest hit distance a
    // half float holds, not what decoding zeros gives: NVIDIA's defaults for sky pixels (DLSS-RR
    // Integration Guide, August 2026, 3.4.1 to 3.4.4 and 3.4.9).
    if ((flags & UNWRITTEN_NEUTRAL) != 0u && unwritten && !layer.on)
    {
        diffuse_out[id.xy] = float4(0.5, 0.5, 0.5, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        hit_out[id.xy] = 65504.0;
        if ((flags & SPEC_MOTION) != 0u)
            spec_motion_out[id.xy] = specular_motion(id.xy, 0.0, float3(0.0, 0.0, 0.0), 1.0, -1.0, 0.0, false);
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
    if (layer.on)
    {
        // (The sky behind it: the albedo of a sky pixel.)
        if (unwritten)
            diffuse = float3(0.5, 0.5, 0.5);
        float3 specular = env_brdf_approx2(layer.f0.xxx, layer.roughness * layer.roughness, dot(layer.normal, -ray));
        if (layer.glass)
            diffuse *= saturate(1.0 - saturate(specular.r * 2.5 + 0.35 * (1.0 - layer.roughness)));
        float d = layer_distance(at.xy, layer);
        diffuse_out[id.xy] = float4(diffuse, 1.0);
        specular_out[id.xy] = float4(specular, 1.0);
        normals_out[id.xy] = float4(layer.normal, layer.roughness);
        hit_out[id.xy] = d < 0.0 ? 65504.0 : d;
        if ((flags & SPEC_MOTION) != 0u)
        {
            float inv_virtual = d < 0.0 || d >= HIT_SKY ? 0.0 : 1.0 / (layer.z * length(world_ray) + max(d, 0.12));
            spec_motion_out[id.xy] = specular_motion(
                id.xy, layer.z, world_ray, layer.roughness, d == 0.0 ? -1.0 : inv_virtual, 1.0, layer.glass);
        }
        return;
    }
    float3 center = z * world_ray;

    // The 3x3 on this pixel's plane, the pixel itself weighed 2.
    float3 n_out = n;
    float r_out = roughness;
    float flat_weight = 1.0;
    if (z > 0.0)
    {
        float eps = max(z * 0.015, 0.025);
        float3 n_sum = n * 2.0;
        float r_sum = roughness * 2.0;
        float w_sum = 2.0;
        int2 full_max = int2(size) - 1;
        [unroll] for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll] for (int dx = -1; dx <= 1; ++dx)
            {
                if (dx == 0 && dy == 0)
                    continue;
                int2 q = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), full_max);
                float zq = linear_depth(depth_in.Load(int3(q, 0)));
                if (zq <= 0.0)
                    continue;
                float dz = plane_distance(q, zq, center, n);
                if (dz >= eps)
                    continue;
                float3 nq;
                float rq;
                surface_at(q, nq, rq);
                float n_dot = dot(n, nq);
                if (n_dot <= 0.72)
                    continue;
                float w = (1.0 - dz / eps) * saturate((n_dot - 0.72) / 0.28) * ((dx == 0 || dy == 0) ? 1.0 : 0.707);
                n_sum += nq * w;
                r_sum += rq * w;
                w_sum += w;
            }
        }
        float3 n_avg = n_sum / w_sum;
        float n_len = length(n_avg);
        float3 n_filtered = n_len > 1e-4 ? n_avg / n_len : n;
        float r_filtered = r_sum / w_sum;
        float toksvig = saturate((1.0 - n_len) / max(n_len, 0.25));
        float r_toksvig = sqrt(saturate(r_filtered * r_filtered + toksvig * 0.65));
        float grazing = saturate((0.75 - saturate(dot(n_filtered, -ray))) / 0.45);
        float filter_w = saturate(max(grazing * 0.85, saturate(toksvig * 12.0) * 0.75));
        n_out = normalize(lerp(n, n_filtered, filter_w));
        r_out = lerp(roughness, r_toksvig, filter_w);
        flat_weight = saturate((n_len - 0.92) / 0.07);
    }
    // Its sign kept: env_brdf_approx2 takes its magnitude.
    float n_dot_v = dot(n_out, -ray);

    float2 hits = hit_distance(id.xy, r_out, z, center, n, roughness);
    diffuse_out[id.xy] = float4(diffuse, 1.0);
    specular_out[id.xy] = float4(env_brdf_approx2(f0, r_out * r_out, n_dot_v), 1.0);
    normals_out[id.xy] = float4(n_out, r_out);
    hit_out[id.xy] = hits.x;
    if ((flags & SPEC_MOTION) != 0u)
        spec_motion_out[id.xy] = specular_motion(id.xy, z, world_ray, r_out, hits.y, flat_weight, false);
}
