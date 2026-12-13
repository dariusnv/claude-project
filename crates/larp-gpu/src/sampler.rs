//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The host's anisotropy for a sampler with D3D12 filter `filter` that the
/// title gave `title`: 16 for every anisotropic filter (with or without a
/// comparison or reduction), where the title asks 1 to 16, for sharper
/// textures at grazing angles; `title` for every other filter. Game samplers
/// ([`console`]) and the translation's static samplers
/// (`crate::pipeline::samplers`, the host root signatures) all take it.
pub(crate) fn max_anisotropy(filter: u32, title: u32) -> u32 {
    if filter & 0x7f == 0x55 { 16 } else { title }
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// The title's anisotropy ratio (word 13).
    anisotropy: u32,
    /// The console's address modes ([`address_mode`]).
    address: [u32; 3],
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        // The title's point samplers come as anisotropic point both ways
        // at a ratio of 1: one tap of one texel. The host's anisotropic
        // filter blends texels and levels there (and at 16x since
        // [`max_anisotropy`]), so that one is the point filter, with the
        // mip filter the title names.
        let one_tap = self.mag == 2 && self.min == 2 && self.anisotropy <= 1;
        let aniso = !one_tap && (self.mag >= 2 || self.min >= 2);
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        // A bound that is no number is no bound (the least: level 0); an
        // infinite one is the host's largest number, and the greatest
        // level is never under the least.
        let lod = |v: f32, or: f32| if v.is_nan() { or } else { v.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX) };
        let min_lod = lod(self.min_lod, 0.0);
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: self.bias,
            MaxAnisotropy: max_anisotropy(filter, 1),
            // Read by a comparison sampler only; never, for the others,
            // whatever the word holds.
            ComparisonFunc: if compares { D3D12_COMPARISON_FUNC(self.compare as i32) } else { D3D12_COMPARISON_FUNC_NEVER },
            BorderColor: self.border.map(|c| if c.is_nan() { 0.0 } else { c }),
            MinLOD: min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 { min_lod } else { lod(self.max_lod, min_lod).max(min_lod) },
        }
    }
}

/// The host's address mode for the console's: 1 to 5 are the host's own
/// (wrap, mirror, clamp, border, mirror once). The console has three more,
/// which are no host mode at all and take the nearest: 6 (clamp to half
/// the border) the border, which is the same wherever the coordinate is
/// inside the texture (the edge texel blended with the border, up to half
/// of each at the edge); 7 and 8 (mirror once, then the border or half of
/// it) mirror once. Anything else clamps.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        6 => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        7 | 8 => D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// The host's level bias for the console description's two, its LOD bias
/// (word 11) and its secondary LOD bias (word 12): their sum, within what
/// the host takes.
///
/// The console's sampler has both: `LOD_BIAS` (bits 0-13 of word 2, signed
/// 5.8) and `LOD_BIAS_SEC` (bits 14-19, signed 1.4), each added to the
/// computed level. The second holds no more than -2 to 1.9375, so a larger
/// one stops there as the hardware's field does. A word that is no number
/// is no bias.
///
/// The second is where the title puts the bias of its upscaler. When that
/// bias changes (`log2` of the render size over the output's, less one:
/// -1.58 at the console's own two thirds, -2 at half), the title makes its
/// samplers again, those it marks for the bias with the value in this word
/// and nothing in the first (read in its code: +0x12B96B0 stores its one
/// bias at +0x30 of the description). Left out, every texture is sampled
/// as the render size would sample it, not the output's, and the upscaler
/// has a level or two less to work with.
fn level_bias(first: f32, second: f32) -> f32 {
    /// `LOD_BIAS_SEC`'s range: six bits, four of them fraction.
    const SECOND: (f32, f32) = (-2.0, 31.0 / 16.0);
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    let sum = number(first) + number(second).clamp(SECOND.0, SECOND.1);
    sum.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words. The
/// anisotropy (word 13) only tells a single point tap from an anisotropic
/// filter: [`max_anisotropy`] sets the host's.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        anisotropy: words[13],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: level_bias(f(11), f(12)),
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

