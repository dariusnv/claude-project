// bff8660bf8e29c26, pixel: PS_LinearDepth_1b4b70ba_Wrapped
// (paired with mesh shader 910b4be059bfb28f, alpha-tested linear omni-shadow depth pass exporting SV_Depth).
//
// Source: dagorhir-larpiest/dagorhir@fb062d1 (v0.1), shaders/replace/bff8660bf8e29c26.pixel.hlsl,
// GPL-3.0. Changed only to read user data by our row + zero rule (UD_ZERO, 20 dwords).
// NOT EXACT against the console program: its float math is not `precise`, so dxc may fuse and reorder it
// (the depth and noise can round differently); the inv_range multiply is a plain one where the console's
// v_mul_legacy_f32 gives 0 for 0 times infinity or NaN; and it reads the quad's depths for the slope from
// all four pixels, where the console (and our translation) reads them inside the kept pixels' branch, so a
// quad with a dithered or alpha-tested pixel can get another slope. As a replaced pixel program it has no
// quad-mask variant: its draws with a quad sample mask draw whole.
//
// Hand-decompiled bit-exact native SM 6.6 HLSL from the 83-instruction Wave64 Xbox Series X
// RDNA2 program (offsets 0x0000-0x01c4, FNV-1a 0x8b21b9d4a07b0a47):
//   1. Resolves CBV at Table 1 (`ud[2].y`) + 0x160 (`b21`) once (eliminating both duplicate
//      `CONSTANTS_CBV` branch diamonds and redundant heap handles) and loads `inv_range`
//      (`cb[0x19c]`) + aligned `float4 params` (`cb[0x1a0..0x1ac]`).
//   2. Evaluates Interleaved Gradient Noise (IGN) from `SV_Position.xy` using exact IEEE
//      constants (`0x42492d33`, `0x3d897143`, `0x3bbf4590`, `0x4253ee82`) and compares
//      dither threshold `thresh = saturate(params.w + params.w)` against `ign` (`!(thresh < ign)`).
//      Because `SV_Position.xy >= 0`, both `frac` inputs are strictly positive so plain `frac`
//      is strictly `< 1.0` and bit-exact to RDNA2 `v_fract_f32` without extra clamp selects.
//   3. When `!(params.z <= 0.0f)` (uniform alpha-test enable):
//        - Resolves raw SRV Table 0 (`ud[2].x`) + 0xac0 (`t11`) via `t252`/`t253` (no `BYTES_IN_HEAP`
//          branch diamond since replacement shaders enforce `HostShader::slot_views = EVERY_ENTRY`),
//          loads the bindless texture slot at byte offset `ud[3].z` (`s14`) with u32 wrap/bound
//          preservation, masks to 27 bits (`& 0x07ffffffu`, matching `s_lshl_b32 ..., 5`), and clamps
//          to `TITLE_VIEW_LIMIT` (`606782u`).
//        - Resolves raw SRV Table 1 (`ud[2].y`) + 0x20 (`t15`) via `t252`/`t253` and loads
//          `alpha_scale` at offset 0.
//        - Samples `Texture2D<float4>.a` with `SamplerDescriptorHeap[82]` at `TEXCOORD1.xy` in
//          uniform control flow and tests `mad(alpha_scale, tex_alpha, -params.z) > 0.0f`.
//   4. Computes linear distance depth from perspective-interpolated `TEXCOORD0.xyz`:
//      `d = inv_range * (params.x + sqrt(mad(v.z, v.z, mad(v.y, v.y, v.x * v.x))))`.
//   5. Evaluates coarse quad-derivative slope-scaled depth bias unconditionally in uniform
//      control flow via `QuadReadLaneAt(d, 0/1/2)` (matching RDNA2 WQM `ds_swizzle_b32`
//      `0x8000`/`0x8055`/`0x80aa` without divergent quad ops or branching):
//      `biased = saturate(mad(max(abs(d1 - d0), abs(d2 - d0)), abs(params.y), d))`.
//   6. Selects `keep ? biased : 1.0f` and exports `SV_Depth`.
//
// Interface matches HostShader exactly:
//   - b0 space0: UserData (20 dwords; ud[2].x = Table 0, ud[2].y = Table 1, ud[3].z = root const 4:1,
//     ud[4].y = Other(266), the zero added to each row)
//   - t252 space1: view table slot lists (SLOT_TABLES)
//   - t253 space1: raw buffer view byte shifts (SLOT_SHIFTS)
//   - ResourceDescriptorHeap + SamplerDescriptorHeap[82]
//   - ISG1: SV_Position (xyzw, noperspective, rw xy), TEXCOORD0 (xyz, linear, rw xyz), TEXCOORD1 (xy, linear, rw xy)
//   - OSG1: SV_Depth (float)

cbuffer UserData : register(b0, space0)
{
    uint4 ud[5];
};

// The row + zero rule of a graphics stage (README, "Per stage"): Other(266) is user-data dword 17.
#define UD_ZERO (ud[4].y)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer raw_shifts  : register(t253, space1);

#include "view_heap_layout.hlsli"
static const uint TITLE_VIEW_LIMIT = TITLE_LIMIT;
static const uint NULL_VIEW_SLOT   = NULL_SLOT;
static const uint SHIFT_MASK_MAX   = 2097151u;
static const uint MAX_RAW_OFFSET   = 2147483584u;

struct PSInput
{
    noperspective float4 pos : SV_Position;
    float3 world_rel         : TEXCOORD0;
    float2 uv                : TEXCOORD1;
};

float main(PSInput input) : SV_Depth
{
    // Resolve CBV descriptor at Table 1 (ud[2].y) + 0x160 once (0x0024..0x0034).
    uint cb_word = table_lists.Load(((ud[2 + UD_ZERO].y + 0x160u) >> 5u) << 2u);
    bool cb_in_heap = (cb_word >> 31u) != 0u;
    ByteAddressBuffer cb = ResourceDescriptorHeap[min(cb_in_heap ? HEAP_VIEW_SLOT : cb_word, NULL_VIEW_SLOT)];
    uint cb_base = cb_in_heap ? (cb_word << 4u) : 0u;

    // Load inv_range (0x19c) and aligned float4 params (0x1a0..0x1ac) (0x0080, 0x012c).
    float  inv_range = asfloat(cb.Load(cb_base + 0x19cu));
    float4 params    = asfloat(cb.Load4(cb_base + 0x1a0u));

    // Interleaved Gradient Noise from SV_Position.xy (0x002c..0x0088).
    float2 p   = input.pos.xy + asfloat(0x42492d33u);
    float  ign = frac(asfloat(0x4253ee82u) * frac(mad(asfloat(0x3bbf4590u), p.y, asfloat(0x3d897143u) * p.x)));

    // Dither threshold test: keep_dither when !(saturate(params.w + params.w) < ign) (0x0090..0x00a4).
    float thresh      = saturate(params.w + params.w);
    bool  keep_dither = !(thresh < ign);

    // Uniform alpha-test path when !(params.z <= 0.0f) (0x0098..0x0124).
    // Computed independently of per-pixel keep_dither so tex.Sample stays strictly in
    // uniform control flow (matching RDNA2 WQM implicit 2x2 quad derivatives).
    bool alpha_pass = true;
    if (!(params.z <= 0.0f))
    {
        // Table 0 + 0xac0 (t11): bindless texture slot at byte offset ud[3].z (0x00bc, 0x00d4).
        uint idx_slot  = table_lists.Load(((ud[2 + UD_ZERO].x + 0xac0u) >> 5u) << 2u);
        uint idx_shift = raw_shifts.Load(min(idx_slot, SHIFT_MASK_MAX) << 2u);
        uint idx_off   = ud[3 + UD_ZERO].z + idx_shift;
        idx_off        = min((idx_off < idx_shift) ? ud[3 + UD_ZERO].z : idx_off, MAX_RAW_OFFSET);
        ByteAddressBuffer idx_buf = ResourceDescriptorHeap[min(idx_slot, NULL_VIEW_SLOT)];
        uint tex_idx   = idx_buf.Load(idx_off);

        // Table 1 + 0x20 (t15): material alpha scale at byte offset 0 (0x00c4, 0x00f4).
        uint scale_slot  = table_lists.Load(((ud[2 + UD_ZERO].y + 0x20u) >> 5u) << 2u);
        uint scale_shift = raw_shifts.Load(min(scale_slot, SHIFT_MASK_MAX) << 2u);
        ByteAddressBuffer scale_buf = ResourceDescriptorHeap[min(scale_slot, NULL_VIEW_SLOT)];
        float alpha_scale = asfloat(scale_buf.Load(scale_shift));

        // Bindless Texture2D<float4> (27-bit index from s_lshl_b32 ..., 5) + SamplerDescriptorHeap[82] (0x00e0..0x0100).
        Texture2D<float4> tex  = ResourceDescriptorHeap[min(tex_idx & 0x07ffffffu, TITLE_VIEW_LIMIT)];
        SamplerState      samp = SamplerDescriptorHeap[82u];
        float tex_alpha = tex.Sample(samp, input.uv).a;

        // Alpha cutoff test: alpha_scale * tex_alpha - params.z > 0.0f (0x0110..0x0124).
        float alpha_diff = mad(alpha_scale, tex_alpha, -params.z);
        alpha_pass = (alpha_diff > 0.0f);
    }

    bool keep = keep_dither && alpha_pass;

    // Linear depth: d = inv_range * (params.x + length(world_rel)) (0x0134..0x016c).
    float3 v       = input.world_rel;
    float  dist_sq = mad(v.z, v.z, mad(v.y, v.y, v.x * v.x));
    float  d       = inv_range * (params.x + sqrt(dist_sq));

    // Coarse quad slope-scaled depth bias (0x0178..0x01b0), hoisted to uniform control flow
    // to match RDNA2 WQM ds_swizzle_b32 (0x8000, 0x8055, 0x80aa) branchlessly.
    float d0     = QuadReadLaneAt(d, 0u);
    float d1     = QuadReadLaneAt(d, 1u);
    float d2     = QuadReadLaneAt(d, 2u);
    float slope  = max(abs(d1 - d0), abs(d2 - d0));
    float biased = saturate(mad(slope, abs(params.y), d));

    // Export biased depth when keep is true, else 1.0f (0x0140, 0x0170..0x01bc).
    return keep ? biased : 1.0f;
}
