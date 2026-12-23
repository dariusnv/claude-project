// Adapted from larp-nerr (GPL-3.0), larp-gpu/rr_layers.rs, after beer 0.13.0's rr/guides/{water,glass}.
//! The water and the glass in front of the G-buffer's surfaces, for the guides.
//!
//! The title draws both after its G-buffer, whose texels there describe a lake's bed or the room
//! behind a window. The programs of their reflections bind what the guides need of the surface in
//! front, at the render size where the reflections are traced at it:
//!
//! - The water's ray pre-pass reads the surface at table 1 +72 (an octahedral normal of two 12-bit
//!   coordinates over red, green and blue, x the low one; the roughness in alpha's low six bits over
//!   63, plus the frame constants' float at byte 0x264) and its depth at +24, and writes its rays'
//!   distances at +120. The water's resolve reads the rays' words at +40.
//! - The glass's resolve reads its layer at table 0 +936 (the normal in the first word's low 24 bits,
//!   the roughness over 31 in its top byte's low five; the depth in the second word), its rays'
//!   distances at table 1 +16 and their words at +40.
//!
//! A distance is below 0 for a ray that left the scene and 0 for none. The views are noted where the
//! programs run and read at the upscaler's dispatches of that frame and the next, since the lists of
//! one frame need not be recorded in their order; the card reads the textures in that order.

use super::raw::{Input, Lookup, Program, input};
use super::*;
use crate::descriptor::View;

#[derive(Clone)]
pub(super) struct Water {
    pub(super) surface: Input,
    pub(super) depth: Input,
    pub(super) distance: Input,
    /// Added to the surface's roughness.
    pub(super) bias: f32,
}

#[derive(Clone)]
pub(super) struct Glass {
    pub(super) layer: Input,
    pub(super) distance: Input,
    pub(super) rays: Input,
}

/// What the programs bound, each with the frame it was noted in.
struct Notes {
    water: Option<(u64, Water)>,
    water_rays: Option<(u64, Input)>,
    glass: Option<(u64, Glass)>,
}

static NOTES: Mutex<Notes> = Mutex::new(Notes { water: None, water_rays: None, glass: None });

/// `program` ran on views `view` gives, with reflections traced at `size`.
pub(super) fn note(program: Program, view: Lookup<'_>, size: [u32; 2]) {
    let frame = crate::frame::current();
    let read = |at, format| input(view(at)?, size, Some(format));
    match program {
        Program::WaterRays => {
            let water = || {
                Some(Water {
                    surface: read((1, 72), DXGI_FORMAT_R8G8B8A8_UNORM)?,
                    depth: depth(view((1, 24))?, size)?,
                    distance: read((1, 120), DXGI_FORMAT_R16G16_FLOAT)?,
                    bias: bias(view((0, 1032))),
                })
            };
            held(&NOTES).water = water().map(|w| (frame, w));
        }
        Program::Water => held(&NOTES).water_rays = read((1, 40), DXGI_FORMAT_R32_UINT).map(|r| (frame, r)),
        Program::Glass => {
            let glass = || {
                Some(Glass {
                    layer: read((0, 936), DXGI_FORMAT_R32G32_UINT)?,
                    distance: read((1, 16), DXGI_FORMAT_R16G16_FLOAT)?,
                    rays: read((1, 40), DXGI_FORMAT_R32_UINT)?,
                })
            };
            held(&NOTES).glass = glass().map(|g| (frame, g));
        }
        _ => {}
    }
}

/// The water with its rays' words, and the glass, as noted in this frame or the last.
pub(super) fn newest(size: [u32; 2]) -> (Option<(Water, Input)>, Option<Glass>) {
    let mut notes = held(&NOTES);
    let water = recent(&mut notes.water).filter(|w| w.surface.fits(size));
    let rays = recent(&mut notes.water_rays).filter(|r| r.fits(size));
    let glass = recent(&mut notes.glass).filter(|g| g.layer.fits(size));
    (water.zip(rays), glass)
}

/// A note of this frame or the last; an older one is dropped.
fn recent<T: Clone>(note: &mut Option<(u64, T)>) -> Option<T> {
    let now = crate::frame::current();
    if note.as_ref().is_some_and(|(at, _)| now.saturating_sub(*at) > 1) {
        *note = None;
    }
    note.as_ref().map(|(_, noted)| noted.clone())
}

/// The title's frame reset: its targets are made again.
pub(super) fn forget() {
    *held(&NOTES) = Notes { water: None, water_rays: None, glass: None };
}

/// The water's depth target, read in its first plane.
fn depth(view: View, size: [u32; 2]) -> Option<Input> {
    let View::Shader(title, _) = view else { return None };
    let title = title as This;
    let copy = crate::resource::host_copy_made(crate::resource::alias_of(title).unwrap_or(title))?;
    // SAFETY: a live texture held by the binding.
    let format = depth_read_format(unsafe { copy.texture.GetDesc() }.Format)?;
    Some(Input { title: title as usize, copy, srv: plain(format) }).filter(|i| i.fits(size))
}

/// The roughness bias in the frame's constants; 0 where the card owns them.
fn bias(view: Option<View>) -> f32 {
    const AT: u64 = 0x264;
    let Some(View::Constant(address, len)) = view else { return 0.0 };
    crate::rrhit::read_bytes::<4>(address + AT, u64::from(len).saturating_sub(AT))
        .map(f32::from_le_bytes)
        .filter(|b| b.abs() <= 1.0)
        .unwrap_or(0.0)
}
