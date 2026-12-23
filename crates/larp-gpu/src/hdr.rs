//! HDR10 presentation and the title's display luminance query (GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_HDR_METADATA_HDR10, DXGI_HDR_METADATA_TYPE_HDR10,
    IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::core::Interface;

static HDR_ACTIVE: AtomicBool = AtomicBool::new(false);

const PEAK: f32 = 450.0;
/// White of the game's picture, of its interface and of the layer's panels, in nits
/// (`planes.rs`'s `over_pq` has it as a number).
const WHITE: f32 = 200.0;

/// An 8-bit display colour (gamma 2.2, BT.709) as a texel of the HDR10 back buffer: PQ in
/// BT.2020 at ten bits a channel, opaque, white at [`WHITE`] nits.
pub(crate) fn pq_word(rgb: [u8; 3]) -> u32 {
    let display = rgb.map(|c| (f64::from(c) / 255.0).powf(2.2));
    let code = |row: [f64; 3]| {
        let nits = f64::from(WHITE) * (row[0] * display[0] + row[1] * display[1] + row[2] * display[2]);
        let p = (nits / 10000.0).powf(0.1593017578125);
        (((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p)).powf(78.84375) * 1023.0).round() as u32
    };
    let r = code([0.6274039, 0.3292830, 0.0433131]);
    let g = code([0.0690973, 0.9195404, 0.0113623]);
    let b = code([0.0163914, 0.0880133, 0.8955953]);
    r | g << 10 | b << 20 | 3 << 30
}

/// The light of a PQ value, in nits.
pub(crate) fn pq_nits(value: f32) -> f32 {
    let p = value.powf(1.0 / 78.84375);
    10000.0 * ((p - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * p)).powf(1.0 / 0.15930176)
}

/// A BT.2020 colour in nits as an 8-bit display colour (gamma 2.2, BT.709). Up to 0.6 of
/// [`WHITE`] it is as bright as it was beside the interface's white; from there the brightest
/// channel bends over to reach full at [`PEAK`], the hue kept.
pub(crate) fn to_sdr(nits: [f32; 3]) -> [u8; 3] {
    const KNEE: f32 = 0.6;
    const TOP: f32 = (PEAK / WHITE - KNEE) / (1.0 - KNEE);
    let rows = [[1.660491, -0.5876411, -0.0728499], [-0.1245505, 1.1328999, -0.0083494], [-0.0181508, -0.1005789, 1.1187297]];
    let colour = rows.map(|r: [f32; 3]| ((r[0] * nits[0] + r[1] * nits[1] + r[2] * nits[2]) / WHITE).max(0.0));
    let most = colour[0].max(colour[1]).max(colour[2]);
    let scale = if most > KNEE {
        let over = (most - KNEE) / (1.0 - KNEE);
        (KNEE + (1.0 - KNEE) * over * (1.0 + over / (TOP * TOP)) / (1.0 + over)) / most
    } else {
        1.0
    };
    colour.map(|c| ((c * scale).min(1.0).powf(1.0 / 2.2) * 255.0).round() as u8)
}

/// Eight rows at b13 space50, in RenoDXConfig order (shaders/hdr/join.hlsl).
pub(crate) fn constants() -> [u32; larp_shader::emit::LAYER_CONSTANTS_BYTES as usize / 4] {
    let mut values = [
        6.0, PEAK, WHITE, 0.0, // PsychoV-22, peak, game white, heap slot
        1.0, 1.0, 1.0, 1.0,   // exposure, highlights, shadows, contrast
        1.0, 1.0, 0.0, 0.0,   // saturation, highlight saturation, blowout, flare
        1.0, 1.0, 1.0, 1.0,   // hue, grade, vignette (handled by the program), enabled
        100.0, 0.0, 0.0, 0.0, // white clip, gamma, hue processor, per-channel
        0.0, 1.0, 0.0, 1.0,   // neutral grade corrections, RenoDX upgrade
        1.0, 0.0, 0.0, 0.0,   // PQ dither
        0.0, 0.0, 0.0, 0.0,
    ].map(f32::to_bits);
    values[3] = larp_shader::emit::heap_view_slot();
    values
}

/// Windows HDR at launch determines the display mode for this run.
pub fn display_info() -> Option<[f32; 3]> {
    static INFO: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *INFO.get_or_init(|| {
        // SAFETY: DXGI calls on the factory and its live outputs.
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            for a in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(a) else { break };
                for o in 0.. {
                    let Ok(output) = adapter.EnumOutputs(o) else { break };
                    let d = output.cast::<IDXGIOutput6>().ok()?.GetDesc1().ok()?;
                    if d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
                        let min = if d.MinLuminance > 0.0 { d.MinLuminance } else { 0.001 };
                        let full = if d.MaxFullFrameLuminance > 100.0 { d.MaxFullFrameLuminance.min(PEAK) } else { PEAK };
                        return Some([min, PEAK, full]);
                    }
                }
            }
        }
        None
    })
}

pub fn active() -> bool {
    HDR_ACTIVE.load(Ordering::Relaxed)
}

/// BT.2020 primaries and D65, with the same peak as the game's display query.
fn metadata([min, max, max_full]: [f32; 3]) -> DXGI_HDR_METADATA_HDR10 {
    // Chromaticities in units of 0.00002.
    let xy = |x: f64, y: f64| [(x * 50000.0).round() as u16, (y * 50000.0).round() as u16];
    let nits = |n: f32| n.clamp(0.0, 10000.0).round() as u16;
    DXGI_HDR_METADATA_HDR10 {
        RedPrimary: xy(0.708, 0.292),
        GreenPrimary: xy(0.170, 0.797),
        BluePrimary: xy(0.131, 0.046),
        WhitePoint: xy(0.3127, 0.3290),
        MaxMasteringLuminance: max.clamp(0.0, 10000.0).round() as u32,
        // In units of 0.0001 nits.
        MinMasteringLuminance: (min.clamp(0.0, 1.0) * 10000.0).round() as u32,
        MaxContentLightLevel: nits(max),
        MaxFrameAverageLightLevel: nits(max_full),
    }
}

/// Puts a ten-bit chain in PQ and BT.2020. Nothing is asked of a chain while Windows HDR is off.
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let Some(info) = display_info() else { return };
    let pq = format == DXGI_FORMAT_R10G10B10A2_UNORM;
    let space = if pq { DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 } else { DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 };
    // SAFETY: our live swap chain and the metadata's own bytes (plain integers).
    unsafe {
        let active = swap_chain.SetColorSpace1(space).is_ok() && pq;
        HDR_ACTIVE.store(active, Ordering::Relaxed);
        if active && let Ok(chain) = swap_chain.cast::<IDXGISwapChain4>() {
            let m = metadata(info);
            let bytes = std::slice::from_raw_parts(std::ptr::from_ref(&m).cast(), std::mem::size_of_val(&m));
            let _ = chain.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, Some(bytes));
        }
    }
}
