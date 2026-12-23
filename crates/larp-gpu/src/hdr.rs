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
