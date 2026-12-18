//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// The host's anisotropy for a sampler with D3D12 filter `filter` that the
/// title gave `title`: 16 for every anisotropic filter (with or without a
/// comparison or reduction), where the title asks 1 to 16, for sharper
/// textures at grazing angles; `title` for every other filter. Game samplers
/// ([`world`]) and the translation's static samplers
/// (`crate::pipeline::samplers`, the host root signatures) all take it.
pub(crate) fn max_anisotropy(filter: u32, title: u32) -> u32 {
    if filter & 0x7f == 0x55 { 16 } else { title }
}

/// The host's filtering for a sampler the title makes in a heap (its own
/// D3D12 description or the console's, [`console`]): a plain trilinear
/// sampler with mips that wraps or mirrors on U or V (the world's surfaces)
/// becomes anisotropic, and every anisotropic one takes
/// [`max_anisotropy`]. Comparison and minimum/maximum samplers, point and
/// bilinear ones, and trilinear ones without mips or clamped on both axes
/// (screen passes, interface, lookup tables) stay as the title made them.
/// The translation's static samplers are not changed.
pub(crate) fn world(desc: &mut D3D12_SAMPLER_DESC) {
    let repeats = |m: D3D12_TEXTURE_ADDRESS_MODE| {
        m == D3D12_TEXTURE_ADDRESS_MODE_WRAP || m == D3D12_TEXTURE_ADDRESS_MODE_MIRROR
    };
    if desc.Filter == D3D12_FILTER_MIN_MAG_MIP_LINEAR
        && desc.MaxLOD > desc.MinLOD
        && (repeats(desc.AddressU) || repeats(desc.AddressV))
    {
        desc.Filter = D3D12_FILTER_ANISOTROPIC;
    }
    desc.MaxAnisotropy = max_anisotropy(desc.Filter.0 as u32, desc.MaxAnisotropy);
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
        let mut desc = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: self.bias,
            MaxAnisotropy: 1,
            // Read by a comparison sampler only; never, for the others,
            // whatever the word holds.
            ComparisonFunc: if compares { D3D12_COMPARISON_FUNC(self.compare as i32) } else { D3D12_COMPARISON_FUNC_NEVER },
            BorderColor: self.border.map(|c| if c.is_nan() { 0.0 } else { c }),
            MinLOD: min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 { min_lod } else { lod(self.max_lod, min_lod).max(min_lod) },
        };
        world(&mut desc);
        desc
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
///
/// A negative second is eased toward none by `offset` levels, never past
/// it ([`ask_bias_offset`]).
fn level_bias(first: f32, second: f32, offset: f32) -> f32 {
    /// `LOD_BIAS_SEC`'s range: six bits, four of them fraction.
    const SECOND: (f32, f32) = (-2.0, 31.0 / 16.0);
    let number = |v: f32| if v.is_finite() { v } else { 0.0 };
    let second = number(second).clamp(SECOND.0, SECOND.1);
    let second = if second < 0.0 { (second + offset_for(second, offset)).min(0.0) } else { second };
    let sum = number(first) + second;
    sum.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// What the upscaler's bias is eased by ([`ask_bias_offset`]): 0 none (the
/// title's own, the default), negative by the render scale, else levels.
static OFFSET_BITS: AtomicU32 = AtomicU32::new(0);
/// The title's sampler slots that hold an upscaler's bias (a negative second
/// bias), made again when the offset changes.
static MARKED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

/// The levels `second` (negative) is eased by at `offset`. By the render
/// scale (`offset` negative): the title's second is the scale's levels and
/// one more, `log2(scale) - 1`; eased by the scale's levels up to one, a
/// quarter of a level for each 0.585 beyond, and at least 0.58, the
/// quality mode's, so that native and ultra quality sample no sharper than
/// quality (GimzzyLarp V5's `auto_offset_for_scale`).
fn offset_for(second: f32, offset: f32) -> f32 {
    if offset >= 0.0 {
        return offset;
    }
    let x = (-(second + 1.0)).max(0.0);
    let v = if x <= 1.0 { x } else { 1.0 + (x - 1.0) * (0.25 / 0.585) };
    ((v * 100.0).round() / 100.0).max(0.58)
}

/// Eases the title's texture bias for its upscaler by `offset` levels (0
/// to 2), or by the render scale where `offset` is negative; 0 keeps the
/// title's. The title's samplers that hold that bias are made again at once.
pub fn ask_bias_offset(offset: f32) {
    let v = if !offset.is_finite() { 0.0 } else if offset < 0.0 { -1.0 } else { offset.min(2.0) };
    if OFFSET_BITS.swap(v.to_bits(), Relaxed) == v.to_bits() {
        return;
    }
    let handles: Vec<u64> = MARKED.lock().unwrap_or_else(|e| e.into_inner()).iter().flatten().copied().collect();
    for handle in handles {
        crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
    }
}

/// The title wrote the console sampler `words` at `handle`: noted if it
/// holds an upscaler's bias, forgotten if the slot held one before.
pub(crate) fn written(handle: u64, words: &[u32; 27]) {
    let second = f32::from_bits(words[12]);
    let marked = second.is_finite() && second < 0.0;
    let mut m = MARKED.lock().unwrap_or_else(|e| e.into_inner());
    if marked {
        m.get_or_insert_with(HashSet::new).insert(handle);
    } else if let Some(m) = m.as_mut() {
        m.remove(&handle);
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words. The
/// anisotropy (word 13) only tells a single point tap from an anisotropic
/// filter: [`world`] sets the host's.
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
        bias: level_bias(f(11), f(12), f32::from_bits(OFFSET_BITS.load(Relaxed))),
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_world_s_trilinear_samplers_become_anisotropic() {
        let base = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxAnisotropy: 1,
            MaxLOD: 13.0,
            ..Default::default()
        };
        let made = |d: D3D12_SAMPLER_DESC| {
            let mut d = d;
            world(&mut d);
            (d.Filter, d.MaxAnisotropy)
        };
        assert_eq!(made(base), (D3D12_FILTER_ANISOTROPIC, 16));
        let mirrored = D3D12_SAMPLER_DESC { AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, AddressV: D3D12_TEXTURE_ADDRESS_MODE_MIRROR, ..base };
        assert_eq!(made(mirrored), (D3D12_FILTER_ANISOTROPIC, 16));
        let clamped = D3D12_SAMPLER_DESC { AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, ..base };
        assert_eq!(made(clamped), (D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1));
        let no_mips = D3D12_SAMPLER_DESC { MaxLOD: 0.0, ..base };
        assert_eq!(made(no_mips), (D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1));
        for kept in [D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR, D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR] {
            assert_eq!(made(D3D12_SAMPLER_DESC { Filter: kept, ..base }), (kept, 1));
        }
        assert_eq!(made(D3D12_SAMPLER_DESC { Filter: D3D12_FILTER_COMPARISON_ANISOTROPIC, MaxAnisotropy: 4, ..base }), (D3D12_FILTER_COMPARISON_ANISOTROPIC, 16));
    }
}
