// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! NVIDIA DLSS Ray Reconstruction in place of DLSS Super Resolution (the
//! `dlss_ray_reconstruction` option, on unless asked otherwise).
//!
//! Ray Reconstruction is NGX's feature 13: one model that denoises what the
//! title's rays lit and upscales the picture, where Super Resolution only
//! upscales what the title's own denoisers left. It takes what Super
//! Resolution takes and, besides, what the surface in each pixel is: its
//! diffuse and specular albedo, its normal and roughness, and the camera's
//! matrices, and how far each reflection's ray went (`crate::rrhit`, filled in by the same
//! pass), or in its place where the title's camera for its reflections was read, the motion of
//! each reflection (the specular motion vectors). The title has the first of these in its G-buffer, which this module finds
//! by its shape (six targets of known formats and a depth target, noted as
//! the title sets them: [`targets_set`]) and turns into the three guides
//! with one compute pass on the title's list right before the evaluation
//! ([`ready`], `rr/guides.hlsl`).
//!
//! It answers a dispatch only while all of this holds: the option is on,
//! NGX offers the feature (its model `nvngx_dlssd.dll` in DLSS's model
//! folder), the title traces rays ([`crate::rt::lately`]), its upscaler
//! context is HDR, the title's camera is read and
//! agrees with the dispatch, and the G-buffer was drawn again since the
//! last dispatch and is in a layout shaders read at this one. A dispatch
//! without fresh guides takes the last ones for up to [`STALE_MOST`]
//! dispatches, then Super Resolution answers for [`PAUSE_FRAMES`] frames
//! (`crate::dlss` keeps that feature beside this one). A guides pass that
//! cannot be made, or a creation or evaluation NGX refuses, ends it for the
//! run. Off, or where NGX does not offer it, the title's setting of its
//! targets pays one test of a flag and nothing else runs.
//!
//! After `presentation/upscale/rr.rs`, `rr/camera.rs`, `rr/guides.rs` and
//! `rr/guides.hlsl` of Kelvaroq 0.3.1-test.46. Not taken: its guides made at
//! the submission of the dispatch's list or before a shared alias pool
//! hands the G-buffer's pages on (the guides are made at the dispatch, from
//! the layouts the list has the targets in), its view of a guide over the
//! picture, and its report for a menu.

mod layers;
pub(crate) mod raw;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, SYNC_ALL, WHOLE};
use crate::dlssfg::Camera;
use crate::host::HostList;
use crate::object::This;
use crate::resource::HostTexture;

/// `NVSDK_NGX_Feature_RayReconstruction`.
pub(crate) const FEATURE: i32 = 13;
/// `NVSDK_NGX_DLSS_Denoise_Mode_DLUnified`.
pub(crate) const DENOISE_MODE_UNIFIED: i32 = 1;
/// `NVSDK_NGX_DLSS_Roughness_Mode_Packed`: in the normals' alpha.
pub(crate) const ROUGHNESS_PACKED: u32 = 1;
/// `NVSDK_NGX_DLSS_Depth_Type_HW`.
pub(crate) const DEPTH_HARDWARE: u32 = 1;
/// The preset asked for ([`ask_preset`]): 0 the layer's choice (F), else NGX's number of
/// the preset (4 D, 5 E, 6 F).
static PRESET_ASKED: AtomicU32 = AtomicU32::new(0);
/// `NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F`: the second-generation transformer model
/// (DLSS 4.5 Ray Reconstruction, NGX 310.9), NVIDIA's default.
const PRESET_F: u32 = 6;

/// Asks for a preset of the model: 4 (D), 5 (E) or 6 (F); any other number for the layer's
/// choice (F). The feature is made again with it at the next dispatch.
pub fn ask_preset(preset: u32) {
    PRESET_ASKED.store(if matches!(preset, 4..=6) { preset } else { 0 }, Relaxed);
}

/// What was asked ([`ask_preset`]): a feature made for another is made again.
pub(crate) fn preset_asked() -> u32 {
    PRESET_ASKED.load(Relaxed)
}

/// The preset hints a feature is made with for what was asked (`asked`): the layer's choice is F
/// at every mode. E is the first-generation transformer (D with the depth of field guide), which
/// loses texture detail under a moving camera and sharpens only once the camera stops; F keeps
/// more of it in motion, ghosts less, and is the only preset that reads the responsivity mask
/// (DLSS-RR Integration Guide 3.4.14, 3.13).
pub(crate) fn preset_hints(asked: u32) -> [(&'static std::ffi::CStr, u32); 6] {
    let preset = if asked == 0 { PRESET_F } else { asked };
    [
        (c"RayReconstruction.Hint.Render.Preset.DLAA", preset),
        (c"RayReconstruction.Hint.Render.Preset.UltraQuality", preset),
        (c"RayReconstruction.Hint.Render.Preset.Quality", preset),
        (c"RayReconstruction.Hint.Render.Preset.Balanced", preset),
        (c"RayReconstruction.Hint.Render.Preset.Performance", preset),
        (c"RayReconstruction.Hint.Render.Preset.UltraPerformance", preset),
    ]
}

pub(crate) static FULL_RES_REFLECTIONS: AtomicBool = AtomicBool::new(false);

/// The title sets its reflection size at the renderer reset.
pub fn set_full_res_reflections(full: bool) {
    FULL_RES_REFLECTIONS.store(full, Relaxed);
    raw::history(false);
}

static ASKED: AtomicBool = AtomicBool::new(true);
static OFFERED: AtomicBool = AtomicBool::new(false);
static ENDED: AtomicBool = AtomicBool::new(false);
/// Asked for, offered and not ended: the G-buffer is looked for.
static WATCH: AtomicBool = AtomicBool::new(false);

fn watch_update() {
    WATCH.store(ASKED.load(Relaxed) && OFFERED.load(Relaxed) && !ENDED.load(Relaxed), Relaxed);
}

/// Whether Ray Reconstruction answers where it can (the layer's
/// `dlss_ray_reconstruction` option). Taken up by the next dispatch.
pub fn ask(on: bool) {
    if !on { raw::history(false); }
    if !ASKED.swap(on, Relaxed) && on {
        *held(&FOLLOW) = Follow::default();
    }
    watch_update();
}

/// What NGX's capability parameters say of the feature
/// (`SuperSamplingDenoising.Available`, `.NeedsUpdatedDriver`), read once
/// as NGX is made ready.
pub(crate) fn probed(available: Option<i32>, needs_driver: Option<i32>, model_folder: Option<&str>) {
    let offered = available == Some(1) && needs_driver.is_none_or(|v| v == 0);
    OFFERED.store(offered, Relaxed);
    watch_update();
    if offered {
        tracing::info!("DLSS Ray Reconstruction: offered by NGX");
    } else {
        tracing::info!(
            "DLSS Ray Reconstruction: not offered by NGX (SuperSamplingDenoising.Available {available:?}, NeedsUpdatedDriver \
             {needs_driver:?}; its model nvngx_dlssd.dll is looked for in {}); DLSS Super Resolution answers",
            model_folder.unwrap_or("no model folder")
        );
    }
}

/// Off for the rest of the run, `why` said once.
fn end_for_the_run(why: std::fmt::Arguments) {
    if !ENDED.swap(true, Relaxed) {
        tracing::warn!("DLSS Ray Reconstruction: {why}; off for this run, DLSS Super Resolution answers");
    }
    watch_update();
}

fn held<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// The title's G-buffer.

/// The formats of the six targets the title draws its G-buffer into
/// (`DXGI_FORMAT`s: R8G8B8A8_UNORM_SRGB, three R8G8B8A8_UNORM, R16G16_FLOAT,
/// R8G8B8A8_UNORM). The first three are the albedo, the gloss and normal,
/// and the specular reflectance.
const GBUFFER_FORMATS: [i32; 6] = [29, 28, 28, 28, 34, 28];
/// Frames a G-buffer seen bound stays a candidate.
const RECENT: u64 = 3;
const SEEN_MOST: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Candidate {
    depth: usize,
    size: [u32; 2],
    frame: u64,
    epoch: u64,
}

struct Seen {
    candidate: Candidate,
    /// [`BOUND`] when it was last set.
    bound: u64,
    targets: [usize; 3],
    copies: [Arc<HostTexture>; 3],
}

static SEEN: Mutex<Vec<Seen>> = Mutex::new(Vec::new());
/// Raised where what was seen before no longer counts (a frame reset, a
/// camera cut).
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// How often a G-buffer was set so far, and that count at the last dispatch:
/// guides are made only of one drawn again since.
static BOUND: AtomicU64 = AtomicU64::new(0);
static BOUND_AT_DISPATCH: AtomicU64 = AtomicU64::new(0);

/// The title set `views` and `depth` as its targets on `list`: noted if they are its
/// G-buffer, the colour copied if it is the scene's before its transparents
/// ([`transparency_snapshot`]).
pub(crate) fn targets_set(list: &HostList, views: &[crate::descriptor::RtvRecord], depth: Option<&crate::descriptor::RtvRecord>) {
    if !WATCH.load(Relaxed) {
        return;
    }
    let Some(depth) = depth else { return };
    if let [color] = views {
        if color.desc().is_some_and(|d| d.Format == DXGI_FORMAT_R16G16B16A16_FLOAT) {
            transparency_snapshot(list, color.resource, depth.resource);
        }
        return;
    }
    if views.len() != GBUFFER_FORMATS.len() {
        return;
    }
    if !views.iter().zip(GBUFFER_FORMATS).all(|(v, format)| v.desc().is_some_and(|d| d.Format.0 == format)) {
        return;
    }
    let targets = [views[0].resource, views[1].resource, views[2].resource];
    let [Some(c0), Some(c1), Some(c2)] = targets.map(crate::resource::host_copy_made) else { return };
    // SAFETY: a live host texture.
    let desc = unsafe { c0.texture.GetDesc() };
    let candidate = Candidate {
        depth: depth.resource as usize,
        size: [desc.Width as u32, desc.Height],
        frame: crate::frame::current(),
        epoch: EPOCH.load(Relaxed),
    };
    let targets = targets.map(|t| t as usize);
    // (counted under the lock: a count a dispatch reads there has its candidate seen)
    let mut seen = held(&SEEN);
    let bound = BOUND.fetch_add(1, Relaxed) + 1;
    if let Some(s) = seen.iter_mut().find(|s| s.targets == targets && s.candidate.depth == candidate.depth) {
        s.candidate = candidate;
        s.bound = bound;
        return;
    }
    if seen.len() >= SEEN_MOST
        && let Some(oldest) = seen.iter().enumerate().min_by_key(|(_, s)| s.candidate.frame).map(|(i, _)| i)
    {
        seen.swap_remove(oldest);
    }
    seen.push(Seen { candidate, bound, targets, copies: [c0, c1, c2] });
}

/// Whether title texture `resource` is a guide target of a G-buffer seen, while the G-buffer is
/// looked for (`crate::barriers` keeps its layout where the title leaves it UNDEFINED).
pub(crate) fn guide_target(resource: usize) -> bool {
    WATCH.load(Relaxed) && held(&SEEN).iter().any(|s| s.targets.contains(&resource))
}

/// The candidate for a dispatch with depth target `depth` at `render`: the
/// one drawn with that depth target, else the largest that holds the size.
fn pick(candidates: &[Candidate], depth: usize, render: [u32; 2], now: u64, epoch: u64) -> Option<usize> {
    let fits = |c: &Candidate| {
        c.epoch == epoch && now.saturating_sub(c.frame) <= RECENT && c.size[0] >= render[0] && c.size[1] >= render[1]
    };
    let area = |c: &Candidate| u64::from(c.size[0]) * u64::from(c.size[1]);
    let own = candidates.iter().enumerate().filter(|&(_, c)| fits(c) && c.depth == depth).max_by_key(|&(_, c)| c.frame);
    own.or_else(|| candidates.iter().enumerate().filter(|&(_, c)| fits(c)).max_by_key(|&(_, c)| (area(c), c.frame)))
        .map(|(i, _)| i)
}

/// The title's frame reset: its targets are made again.
pub(crate) fn forget() {
    EPOCH.fetch_add(1, Relaxed);
    let seen = std::mem::take(&mut *held(&SEEN));
    drop(seen);
    if let Some(b) = held(&BEFORE).as_mut() {
        b.taken = [(0, 0, 0); crate::rrhit::RING];
    }
    *held(&LAST_MATRICES) = None;
    raw::forget();
    layers::forget();
    crate::rrhit::forget();
}

/// The title's dispatch asks its upscaler's history anew (a camera cut):
/// the guides before it are not taken again, and of the G-buffers seen only
/// the one this frame drew for the dispatch's depth target stays.
pub(crate) fn cut(depth: usize, render: [u32; 2]) {
    if !WATCH.load(Relaxed) {
        return;
    }
    *held(&LAST_MATRICES) = None;
    let mut seen = held(&SEEN);
    let frame = crate::frame::current();
    let epoch = EPOCH.fetch_add(1, Relaxed);
    let previous = BOUND_AT_DISPATCH.load(Relaxed);
    seen.retain_mut(|s| {
        let c = s.candidate;
        let stays = depth != 0
            && c.depth == depth
            && c.epoch == epoch
            && c.frame == frame
            && s.bound > previous
            && !render.contains(&0)
            && c.size[0] >= render[0]
            && c.size[1] >= render[1];
        if stays {
            s.candidate.epoch = epoch.wrapping_add(1);
        }
        stays
    });
}

/// Why a dispatch had no fresh guides ([`MISSES`]).
#[derive(Clone, Copy)]
enum Miss {
    /// The title's camera was not read.
    Camera,
    /// Its camera's axes, planes or field of view are not the dispatch's ([`matrices`]).
    Matrices,
    /// No G-buffer of the size seen within the last frames since the last cut ([`pick`]).
    Gbuffer,
    /// The G-buffer was not set again since the last dispatch.
    NotRedrawn,
    /// A target of it the title left UNDEFINED, or in layouts not known.
    Unreadable,
}

const MISS_NAMES: [&str; 5] =
    ["camera not read", "camera not the dispatch's", "no G-buffer seen", "G-buffer not drawn again", "G-buffer not readable"];

/// Dispatches without fresh guides since the frame log's last 10 s line, by [`Miss`], those the
/// last guides stood in for, and the hand-overs to Super Resolution.
static MISSES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static STALE: AtomicU64 = AtomicU64::new(0);
static HANDED_OVER: AtomicU64 = AtomicU64::new(0);

/// The frame log's 10 s line's part: how many dispatches had no fresh guides since the last and
/// why, what stood in for them; empty where all had.
pub(crate) fn misses_line() -> String {
    let misses = MISSES.each_ref().map(|m| m.swap(0, Relaxed));
    let stale = STALE.swap(0, Relaxed);
    let handed = HANDED_OVER.swap(0, Relaxed);
    if misses.iter().all(|&m| m == 0) {
        return String::new();
    }
    let why = misses
        .iter()
        .zip(MISS_NAMES)
        .filter(|(m, _)| **m > 0)
        .map(|(m, name)| format!("{m} {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut line = format!("; RR dispatches without fresh guides: {why}; the last guides stood in for {stale}");
    if handed > 0 {
        let to = held(&FOLLOW).hand_overs;
        let how_long = if to > HAND_OVERS_MOST { String::from("for the rest of the run") } else { format!("{PAUSE_FRAMES} frames each") };
        line += &format!(", {handed} handed to SR ({how_long}, {to} so far)");
    }
    line
}

const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

/// The G-buffer for dispatch `d`, noted as read by `list`, and the barriers that take a target
/// the title's barriers left in a layout shaders do not read (a target, say) to one they do for
/// the guides' pass and back after it. A target the title left UNDEFINED holds nothing to read.
fn sources(list: &HostList, d: &Dispatch) -> Result<Sources, Miss> {
    let seen = held(&SEEN);
    let previous = BOUND_AT_DISPATCH.swap(BOUND.load(Relaxed), Relaxed);
    let candidates: Vec<Candidate> = seen.iter().map(|s| s.candidate).collect();
    let picked = pick(&candidates, d.depth as usize, d.render, crate::frame::current(), EPOCH.load(Relaxed));
    let s = &seen[picked.ok_or(Miss::Gbuffer)?];
    if s.bound <= previous {
        return Err(Miss::NotRedrawn);
    }
    // The layouts the title's barriers have them in here: those of the
    // lists submitted, with this list's own on top. (A texture of the
    // layer's own is moved for the read by `HostList::uses`.)
    let mut moves = Moves::new();
    for copy in s.copies.iter().filter(|copy| copy.rest().is_none()) {
        moves.add(list, copy, ACCESS_SHADER_RESOURCE).ok_or(Miss::Unreadable)?;
    }
    for (target, copy) in s.targets.iter().zip(&s.copies) {
        list.uses(*target as This, copy, NON_PIXEL_SHADER_RESOURCE);
    }
    Ok(Sources { copies: s.copies.clone(), moves })
}

/// Mip 0 of array slice 0 of plane 0: what the guides' pass reads of a G-buffer target.
const FIRST_SUBRESOURCE: [u32; 6] = [0, 1, 0, 1, 0, 1];

fn plain(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() } },
    }
}

/// The transitions of one dispatch. A UAV write after another write in
/// the same layout needs ordering on entry only.
struct Moves<const N: usize> {
    there: [crate::barriers::Texture; N],
    back: [crate::barriers::Texture; N],
    count: usize,
    restore: usize,
}

impl<const N: usize> Moves<N> {
    fn new() -> Self {
        Self { there: [Default::default(); N], back: [Default::default(); N], count: 0, restore: 0 }
    }

    fn add(&mut self, list: &HostList, copy: &Arc<HostTexture>, access: u32) -> Option<()> {
        self.transition(&copy.texture, list.first_layout_now(copy)?, access)
    }

    fn transition(&mut self, texture: &ID3D12Resource, layout: u32, access: u32) -> Option<()> {
        if layout == crate::barriers::LAYOUT_UNDEFINED { return None; }
        if !crate::barriers::holds(layout, access)
            && !self.there[..self.count].iter().any(|b| b.resource == texture.as_raw())
        {
            let [to, from] = crate::barriers::around(texture, FIRST_SUBRESOURCE, layout, access);
            self.there[self.count] = to;
            self.back[self.restore] = from;
            self.count += 1;
            self.restore += 1;
        }
        Some(())
    }

    fn order(&mut self, texture: &ID3D12Resource, layout: u32) {
        self.there[self.count] = crate::barriers::Texture {
            sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_UNORDERED_ACCESS; 2], layout: [layout; 2],
            resource: texture.as_raw(), sub: FIRST_SUBRESOURCE, flags: 0,
        };
        self.count += 1;
    }

    fn enter(&self, list: &ID3D12GraphicsCommandList) {
        crate::barriers::record_textures(list, &self.there[..self.count]);
    }

    fn leave(&self, list: &ID3D12GraphicsCommandList) {
        crate::barriers::record_textures(list, &self.back[..self.restore]);
    }
}

/// What [`sources`] found.
struct Sources {
    copies: [Arc<HostTexture>; 3],
    /// Room for the water's and the glass's textures too.
    moves: Moves<10>,
}

// ---------------------------------------------------------------------------
// The colour before the transparents.

/// The copies of the scene's colour before the title draws its transparents over it: the
/// title's colour and depth targets and the frame of each texture of the ring.
struct Before {
    size: [u32; 2],
    textures: [ID3D12Resource; crate::rrhit::RING],
    taken: [(usize, usize, u64); crate::rrhit::RING],
    next: usize,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Before {}

static BEFORE: Mutex<Option<Before>> = Mutex::new(None);

/// The title set `color` alone as its target with depth `depth`: the first time in a frame for a
/// scene colour (RGBA16F, of the depth's size) drawn with the depth of a G-buffer of this frame,
/// that is the opaque scene before the transparents are drawn over it, and it is copied for Ray
/// Reconstruction's `DLSSD.ColorBeforeTransparency` (taken by the guides' pass where the
/// upscaler's colour is that target). After VODKA PRO (GCSC666/VODKA-PRO@0ea416a
/// `crates/larp-gpu/src/dlssrr/transparency.rs`).
fn transparency_snapshot(list: &HostList, color: This, depth: This) {
    let frame = crate::frame::current();
    let key = (color as usize, depth as usize, frame);
    if held(&BEFORE).as_ref().is_some_and(|b| b.taken.contains(&key)) {
        return;
    }
    if !held(&SEEN).iter().any(|s| s.candidate.depth == depth as usize && s.candidate.frame == frame) {
        return;
    }
    let (Some(copy), Some(depth_texture)) = (crate::resource::host_copy(color), crate::resource::host_resource(depth)) else {
        return;
    };
    if copy.rest().is_some() {
        return;
    }
    // SAFETY: live textures' descriptions.
    let (desc, of_depth) = unsafe { (copy.texture.GetDesc(), depth_texture.GetDesc()) };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || desc.MipLevels != 1
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width != of_depth.Width
        || desc.Height != of_depth.Height
    {
        return;
    }
    let Some(layout) = list.first_layout_now(&copy).filter(|&l| l != crate::barriers::LAYOUT_UNDEFINED) else {
        return;
    };
    let size = [desc.Width as u32, desc.Height];
    let to = {
        let mut before = held(&BEFORE);
        if before.as_ref().is_none_or(|b| b.size != size) {
            let Some(textures) = crate::rrhit::textures(size, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE) else { return };
            if let Some(old) = before.replace(Before { size, textures, taken: [(0, 0, 0); crate::rrhit::RING], next: 0 }) {
                crate::host::retire(old.textures);
            }
        }
        let Some(b) = before.as_mut() else { return };
        let at = b.next;
        b.next = (at + 1) % crate::rrhit::RING;
        b.taken[at] = key;
        b.textures[at].clone()
    };
    crate::rrhit::copy_into(list, copy, layout, &to, size);
}

/// This frame's copy of `color` before the transparents, drawn with `depth`, kept by `list`.
fn before_transparency(list: &HostList, color: This, depth: This) -> Option<ID3D12Resource> {
    let key = (color as usize, depth as usize, crate::frame::current());
    let before = held(&BEFORE);
    let b = before.as_ref()?;
    let texture = &b.textures[b.taken.iter().position(|&t| t == key)?];
    list.keep(texture);
    Some(texture.clone())
}

// ---------------------------------------------------------------------------
// The camera.

#[derive(Clone, Copy, PartialEq)]
struct Matrices {
    world_to_view: [[f32; 4]; 4],
    view_to_clip: [[f32; 4]; 4],
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
    /// Where the camera is in the world.
    at: [f64; 3],
}

impl Matrices {
    /// These with the axes and the view's size of the camera the title traced its reflections with
    /// (`crate::rrhit`), the position kept; none where its axes are not near these. After VODKA PRO
    /// (`ViewFrame::with_reflection_camera`): the camera read here can be another frame's than the
    /// one the title renders.
    fn traced(&self, c: &crate::rrhit::Camera) -> Option<Matrices> {
        let w = &self.world_to_view;
        let column = |i: usize| [w[0][i], w[1][i], w[2][i]].map(f64::from);
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let back = c.forward.map(|v| -v);
        if dot(c.right, column(0)) <= 0.5 || dot(c.up, column(1)) <= 0.5 || dot(back, column(2)) <= 0.5 {
            return None;
        }
        let at = self.at;
        let world_to_view = [
            [c.right[0], c.up[0], back[0], 0.0],
            [c.right[1], c.up[1], back[1], 0.0],
            [c.right[2], c.up[2], back[2], 0.0],
            [-dot(at, c.right), -dot(at, c.up), -dot(at, back), 1.0],
        ];
        let mut view_to_clip = self.view_to_clip;
        view_to_clip[0][0] = (1.0 / c.half[0]) as f32;
        view_to_clip[1][1] = (1.0 / c.half[1]) as f32;
        let scaled = |v: [f64; 3], s: f64| v.map(|x| (x * s) as f32);
        Some(Matrices {
            world_to_view: world_to_view.map(|row| row.map(|v| v as f32)),
            view_to_clip,
            right: scaled(c.right, c.half[0]),
            up: scaled(c.up, c.half[1]),
            forward: scaled(c.forward, 1.0),
            at,
        })
    }
}

/// The matrices NGX is given and the axes the guides' pass finds each
/// pixel's ray with, of the title's camera; none unless its axes are of
/// length one and at right angles and its planes and field of view are
/// those of the dispatch.
fn matrices(camera: &Camera, planes: [f32; 2], fov: f32, inverted: bool) -> Option<Matrices> {
    let m = camera.matrix;
    let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
    let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if ![right, up, back, at].iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
    let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
    if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
        return None;
    }
    let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
    let vertical = f64::from(camera.fov_degrees).to_radians();
    let aspect = f64::from(camera.aspect);
    if !(near > 0.0 && far > near && far.is_finite() && vertical > 0.01 && vertical < 3.1 && aspect > 0.1 && aspect < 10.0) {
        return None;
    }
    let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
    if !(close(near, least) && close(far, most) && close(vertical, f64::from(fov))) {
        return None;
    }
    let world_to_view = [
        [right[0], up[0], back[0], 0.0],
        [right[1], up[1], back[1], 0.0],
        [right[2], up[2], back[2], 0.0],
        [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
    ];
    let half = (vertical / 2.0).tan();
    let (sx, sy) = (1.0 / (half * aspect), 1.0 / half);
    let (a, b) =
        if inverted { (near / (far - near), near * far / (far - near)) } else { (far / (near - far), near * far / (near - far)) };
    let view_to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
    let single = |m: [[f64; 4]; 4]| m.map(|row| row.map(|v| v as f32));
    let scaled = |v: [f64; 3], s: f64| v.map(|c| (c * s) as f32);
    Some(Matrices {
        world_to_view: single(world_to_view),
        view_to_clip: single(view_to_clip),
        right: scaled(right, half * aspect),
        up: scaled(up, half),
        forward: scaled(back, -1.0),
        at,
    })
}

/// The matrices the last guides were made with.
static LAST_MATRICES: Mutex<Option<Matrices>> = Mutex::new(None);

// ---------------------------------------------------------------------------
// Dispatches without fresh guides.

/// Dispatches in a row the last guides stand in for fresh ones.
const STALE_MOST: u32 = 8;
/// Frames Super Resolution answers after that.
const PAUSE_FRAMES: u64 = 240;
/// Hand-overs to Super Resolution after which it keeps answering.
const HAND_OVERS_MOST: u32 = 20;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Fresh,
    Stale,
    Super,
    /// Super Resolution answers from this dispatch on, for [`PAUSE_FRAMES`] frames or, past
    /// [`HAND_OVERS_MOST`], for the run.
    HandOver,
}

#[derive(Clone, Copy, Default)]
struct Follow {
    missing: u32,
    until: u64,
    hand_overs: u32,
}

impl Follow {
    fn step(&mut self, found: bool, running: bool, kept: bool, now: u64) -> Step {
        if self.waits(now) {
            return Step::Super;
        }
        if found {
            self.missing = 0;
            return Step::Fresh;
        }
        self.missing = self.missing.saturating_add(1);
        if running && kept && self.missing <= STALE_MOST {
            return Step::Stale;
        }
        if running {
            self.hand_overs += 1;
            self.until = now + PAUSE_FRAMES;
            return Step::HandOver;
        }
        Step::Super
    }

    fn waits(&self, now: u64) -> bool {
        self.hand_overs > HAND_OVERS_MOST || now < self.until
    }
}

static FOLLOW: Mutex<Follow> = Mutex::new(Follow { missing: 0, until: 0, hand_overs: 0 });

// ---------------------------------------------------------------------------
// The guides.

const SOURCE: &str = include_str!("rr/guides.hlsl");
const CONSTANT_WORDS: u32 = 40;
/// Views a pass: the three targets, the hit distance's capture, the depth, the motion vectors and
/// the colour before and after the transparents, the water's surface, depth, rays' distances and
/// words and the glass's layer, rays' distances and words read, the six guides written.
const READS: u32 = 15;
const GUIDES_MADE: usize = 6;
const VIEWS: u32 = READS + GUIDES_MADE as u32;
const RING: u32 = 64;
const GROUP: u32 = 8;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const GUIDE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
/// The hit distance's, in metres.
const HIT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;
/// The specular motion vectors'.
const MOTION_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16_FLOAT;
/// The transparents' responsivity mask's.
const MASK_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
/// The format guide `i` is made and written in.
fn guide_format(i: usize) -> DXGI_FORMAT {
    match i {
        3 => HIT_FORMAT,
        4 => MOTION_FORMAT,
        5 => MASK_FORMAT,
        _ => GUIDE_FORMAT,
    }
}
/// `guides.hlsl`'s flags: target 0's view decodes sRGB itself; a pixel no
/// geometry wrote gets neutral guides.
const SRGB_VIEW: u32 = 1;
const UNWRITTEN_NEUTRAL: u32 = 8;
/// A capture of the hit distance is bound; the depth is 1 at the near plane; the depth is bound.
const HIT_BOUND: u32 = 16;
const DEPTH_INVERTED: u32 = 32;
const DEPTH_BOUND: u32 = 64;
/// The motion vectors are bound and the specular motion vectors written.
const SPEC_MOTION: u32 = 128;
/// The colour before the transparents is bound and the responsivity mask written.
const TRANSPARENCY: u32 = 256;
/// The capture of the hit distance holds the mirror images' depth instead.
const HIT_MIRROR: u32 = 512;
/// The water's four textures are bound; the glass's three.
const WATER: u32 = 1024;
const GLASS: u32 = 2048;

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass() -> Result<&'static Pass, String> {
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    PASS.get_or_init(|| make_pass(SOURCE, CONSTANT_WORDS, READS, GUIDES_MADE as u32)).as_ref().map_err(Clone::clone)
}

fn make_pass(source: &str, words: u32, reads: u32, writes: u32) -> Result<Pass, String> {
    let host = crate::host::host().ok_or("no host device")?;
    let device = &host.device;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let range = |kind, at, count| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges =
        [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, reads), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, reads, writes)];
    let params = [
        crate::host::root_param_constants(0, words),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: ranges.len() as u32, pDescriptorRanges: ranges.as_ptr() },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root = crate::host::root_signature_from_params(device, &params).map_err(|e| format!("its root signature ({e})"))?;
    let pipeline = crate::host::compute_pipeline(device, source, &root).map_err(|e| format!("its pipeline ({e})"))?;
    // SAFETY: plain heap creation and queries.
    unsafe {
        let views: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: RING * (reads + writes),
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(|e| format!("its view heap ({e})"))?;
        Ok(Pass {
            cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
            gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
            step: device.GetDescriptorHandleIncrementSize(kind),
            views,
            next: AtomicU32::new(0),
            root,
            pipeline,
        })
    }
}

/// The six guides (diffuse albedo, specular albedo, normals with the
/// roughness, the reflections' hit distance, the specular motion vectors, the
/// transparents' responsivity mask), the size they were made at
/// and the render size they were last written at.
struct Guides {
    textures: [ID3D12Resource; GUIDES_MADE],
    size: [u32; 2],
    render: [u32; 2],
}

// SAFETY: host textures, which are free-threaded.
unsafe impl Send for Guides {}

static GUIDES: Mutex<Option<Guides>> = Mutex::new(None);

fn textures_for(render: [u32; 2]) -> Result<[ID3D12Resource; GUIDES_MADE], String> {
    let mut guides = held(&GUIDES);
    if let Some(g) = guides.as_ref()
        && g.size[0] >= render[0]
        && g.size[1] >= render[1]
    {
        return Ok(g.textures.clone());
    }
    let host = crate::host::host().ok_or("no host device")?;
    let desc = |i: usize| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(render[0]),
        Height: render[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: guide_format(i),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let make = |i: usize| -> Result<ID3D12Resource, String> {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain committed texture of ours.
        unsafe {
            host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc(i), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, None, &mut made)
        }
        .map_err(|e| format!("a guide of {}x{} ({e})", render[0], render[1]))?;
        made.ok_or_else(|| "a guide (none made)".to_owned())
    };
    let textures = [make(0)?, make(1)?, make(2)?, make(3)?, make(4)?, make(5)?];
    if let Some(old) = guides.replace(Guides { textures: textures.clone(), size: render, render: [0, 0] }) {
        crate::host::retire(old.textures);
    }
    Ok(textures)
}

/// The last guides, if they were written at `render`: kept by `list`.
fn last(list: &HostList, render: [u32; 2]) -> Option<[ID3D12Resource; GUIDES_MADE]> {
    let guides = held(&GUIDES);
    let g = guides.as_ref().filter(|g| g.render == render)?;
    for t in &g.textures {
        list.keep(t);
    }
    Some(g.textures.clone())
}

/// The format a view reads a depth texture of `format` in.
fn depth_read_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM => DXGI_FORMAT_R16_UNORM,
        _ => return None,
    })
}

/// The format a view of G-buffer target `i` of host format `format` reads
/// it in, and whether that view decodes sRGB.
fn read_format(format: i32, srgb: bool) -> Option<(i32, bool)> {
    const TYPELESS: i32 = 27;
    const UNORM: i32 = 28;
    const UNORM_SRGB: i32 = 29;
    match format {
        TYPELESS if srgb => Some((UNORM_SRGB, true)),
        TYPELESS | UNORM => Some((UNORM, false)),
        UNORM_SRGB => Some((UNORM_SRGB, true)),
        _ => None,
    }
}

fn guide_barrier(texture: &ID3D12Resource, to_write: bool) -> crate::barriers::Texture {
    let rest = (SYNC_ALL, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE);
    let write = (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS);
    let (from, to) = if to_write { (rest, write) } else { (write, rest) };
    crate::barriers::Texture {
        sync: [from.0, to.0],
        access: [from.1, to.1],
        layout: [from.2, to.2],
        resource: texture.as_raw(),
        sub: WHOLE,
        flags: 0,
    }
}

/// Records the guides' pass into `list`: `found`'s first `render` pixels
/// read (taken to a layout shaders read and back where they are not in one),
/// the guides written and left readable.
/// The hit distance guide is filled from this frame's capture of the
/// reflections' (`crate::rrhit`), weighed by `d`'s depth where that is a
/// texture shaders read (`crate::dlss` took it to that layout). The specular
/// motion vectors are written where the capture has the camera the title traced
/// with and `d`'s motion vectors are read: then whether they were, and the
/// matrices made with that camera (`m`'s else). The list's heaps, compute root
/// signature and pipeline are the pass's after it. The responsivity mask is
/// written where this frame has a copy of `d`'s colour before the transparents
/// ([`transparency_snapshot`]): then that copy. Where water or glass stands in
/// front of the G-buffer's surface, the guides describe it instead ([`layers`]).
fn record(
    list: &HostList,
    found: Sources,
    d: &Dispatch,
    m: &Matrices,
) -> Result<([ID3D12Resource; GUIDES_MADE], Matrices, bool, Option<ID3D12Resource>), String> {
    let render = d.render;
    let sources = &found.copies;
    let pass = pass()?;
    let host = crate::host::host().ok_or("no host device")?;
    let guides = textures_for(render)?;
    let mut srgb = false;
    let mut reads = [D3D12_SHADER_RESOURCE_VIEW_DESC::default(); 3];
    for (i, source) in sources.iter().enumerate() {
        // SAFETY: a live host texture.
        let format = unsafe { source.texture.GetDesc() }.Format.0;
        let (view, decodes) = read_format(format, i == 0).ok_or_else(|| format!("target {i} of the G-buffer is of format {format}"))?;
        srgb |= i == 0 && decodes;
        reads[i] = plain(DXGI_FORMAT(view));
    }
    let hit = crate::rrhit::newest(list);
    let hit_size = hit.as_ref().map_or([0, 0], |h| h.size);
    let traced = hit.as_ref().and_then(|h| h.camera).and_then(|c| m.traced(&c).map(|m| (m, c.previous)));
    let m = traced.as_ref().map_or(m, |t| &t.0);
    let motion = crate::resource::host_resource(d.vectors).and_then(|texture| {
        // SAFETY: a live texture's description.
        let desc = unsafe { texture.GetDesc() };
        let format = match desc.Format {
            DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => DXGI_FORMAT_R32G32_FLOAT,
            _ => return None,
        };
        (desc.Width >= u64::from(render[0]) && desc.Height >= render[1]).then_some((texture, format))
    });
    let depth = crate::resource::host_resource(d.depth).and_then(|texture| {
        // SAFETY: a live texture's description.
        let desc = unsafe { texture.GetDesc() };
        let reads = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && desc.DepthOrArraySize == 1
            && desc.SampleDesc.Count == 1
            && (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == D3D12_RESOURCE_FLAG_NONE
            && desc.Width >= u64::from(render[0])
            && desc.Height >= render[1];
        Some((texture, depth_read_format(desc.Format).filter(|_| reads)?))
    });
    let spec_motion = traced.is_some() && motion.is_some() && depth.is_some() && d.motion_scale.is_some();
    let before = before_transparency(list, d.color, d.depth);
    let after = before.as_ref().and_then(|_| crate::resource::host_resource(d.color));
    let mv_scale = d.motion_scale.unwrap_or([1.0; 2]);
    let previous = traced.map_or([[0.0; 4]; 4], |t| t.1);
    // The jitter in that matrix: its x and y columns' share of its w column, the camera's forward
    // axis, which the axes themselves have none of.
    let along = |column: usize| (0..3).map(|row| previous[row][column] * previous[row][3]).sum::<f32>();
    let jitter = if along(3) > 0.0 { [along(0) / along(3), along(1) / along(3)] } else { [0.0; 2] };
    let mut moves = found.moves;
    let mut readable = |inputs: &[&raw::Input]| {
        inputs.iter().all(|i| {
            list.uses(i.title as This, &i.copy, NON_PIXEL_SHADER_RESOURCE);
            list.keep(&i.copy.texture);
            moves.add(list, &i.copy, ACCESS_SHADER_RESOURCE).is_some()
        })
    };
    let (water, glass) = if depth.is_some() { layers::newest(render) } else { (None, None) };
    let water = water.filter(|(w, rays)| readable(&[&w.surface, &w.depth, &w.distance, rays]));
    let glass = glass.filter(|g| readable(&[&g.layer, &g.distance, &g.rays]));
    let (near, far) = (d.planes[0].min(d.planes[1]), d.planes[0].max(d.planes[1]));
    let write = |i: usize| D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: guide_format(i),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let f = f32::to_bits;
    let constants: [u32; CONSTANT_WORDS as usize] = [
        render[0],
        render[1],
        u32::from(srgb) * SRGB_VIEW
            | UNWRITTEN_NEUTRAL
            | u32::from(hit.is_some()) * HIT_BOUND
            | u32::from(d.depth_inverted) * DEPTH_INVERTED
            | u32::from(depth.is_some()) * DEPTH_BOUND
            | u32::from(spec_motion) * SPEC_MOTION
            | u32::from(after.is_some()) * TRANSPARENCY
            | u32::from(hit.as_ref().is_some_and(|h| h.mirror)) * HIT_MIRROR
            | u32::from(water.is_some()) * WATER
            | u32::from(glass.is_some()) * GLASS,
        f(water.as_ref().map_or(0.0, |(w, _)| w.bias)),
        f(m.right[0]),
        f(m.right[1]),
        f(m.right[2]),
        f(2.0 / render[0].max(1) as f32),
        f(m.up[0]),
        f(m.up[1]),
        f(m.up[2]),
        f(2.0 / render[1].max(1) as f32),
        f(m.forward[0]),
        f(m.forward[1]),
        f(m.forward[2]),
        0,
        hit_size[0],
        hit_size[1],
        f(near),
        f(far),
        f(mv_scale[0]),
        f(mv_scale[1]),
        f(jitter[0]),
        f(jitter[1]),
        f(previous[0][0]),
        f(previous[0][1]),
        f(previous[0][2]),
        f(previous[0][3]),
        f(previous[1][0]),
        f(previous[1][1]),
        f(previous[1][2]),
        f(previous[1][3]),
        f(previous[2][0]),
        f(previous[2][1]),
        f(previous[2][2]),
        f(previous[2][3]),
        f(previous[3][0]),
        f(previous[3][1]),
        f(previous[3][2]),
        f(previous[3][3]),
    ];
    let slot = pass.next.fetch_add(1, Relaxed) % RING * VIEWS;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let _pass = list.pass_own(crate::gpuprof::RECONSTRUCTION);
    let native = list.list();
    let l: &ID3D12GraphicsCommandList = &native;
    // SAFETY: an open host list; live textures, views in our heap, our root
    // signature and pipeline.
    unsafe {
        for (i, (source, read)) in sources.iter().zip(&reads).enumerate() {
            host.device.CreateShaderResourceView(&source.texture, Some(read), cpu(i as u32));
        }
        // (A view of nothing where there is none: its loads read zero, and its flag says not to.)
        host.device.CreateShaderResourceView(hit.as_ref().map(|h| &h.texture), Some(&plain(HIT_FORMAT)), cpu(3));
        host.device.CreateShaderResourceView(
            depth.map(|(texture, _)| texture),
            Some(&plain(depth.map_or(DXGI_FORMAT_R32_FLOAT, |(_, format)| format))),
            cpu(4),
        );
        host.device.CreateShaderResourceView(
            motion.filter(|_| spec_motion).map(|(texture, _)| texture),
            Some(&plain(motion.map_or(MOTION_FORMAT, |(_, format)| format))),
            cpu(5),
        );
        let transparency = before.as_ref().zip(after);
        host.device.CreateShaderResourceView(transparency.map(|t| t.0), Some(&plain(GUIDE_FORMAT)), cpu(6));
        host.device.CreateShaderResourceView(transparency.map(|t| t.1), Some(&plain(GUIDE_FORMAT)), cpu(7));
        let (water, glass) = (water.as_ref(), glass.as_ref());
        let layers = [
            (water.map(|(w, _)| &w.surface), DXGI_FORMAT_R8G8B8A8_UNORM),
            (water.map(|(w, _)| &w.depth), DXGI_FORMAT_R32_FLOAT),
            (water.map(|(w, _)| &w.distance), DXGI_FORMAT_R16G16_FLOAT),
            (water.map(|(_, rays)| rays), DXGI_FORMAT_R32_UINT),
            (glass.map(|g| &g.layer), DXGI_FORMAT_R32G32_UINT),
            (glass.map(|g| &g.distance), DXGI_FORMAT_R16G16_FLOAT),
            (glass.map(|g| &g.rays), DXGI_FORMAT_R32_UINT),
        ];
        for (i, (input, format)) in layers.into_iter().enumerate() {
            let view = input.map_or(plain(format), |i| i.srv);
            host.device.CreateShaderResourceView(input.map(|i| &i.copy.texture), Some(&view), cpu(8 + i as u32));
        }
        for (i, guide) in guides.iter().enumerate() {
            host.device.CreateUnorderedAccessView(guide, None::<&ID3D12Resource>, Some(&write(i)), cpu(READS + i as u32));
        }
        moves.enter(l);
        crate::barriers::record_textures(l, &guides.each_ref().map(|g| guide_barrier(g, true)));
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANT_WORDS, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
        crate::barriers::record_textures(l, &guides.each_ref().map(|g| guide_barrier(g, false)));
        moves.leave(l);
    }
    for g in &guides {
        list.keep(g);
    }
    list.keep(&pass.views);
    if let Some(g) = held(&GUIDES).as_mut() {
        g.render = render;
    }
    Ok((guides, *m, spec_motion, before.filter(|_| after.is_some())))
}

// ---------------------------------------------------------------------------
// A dispatch.

/// What a dispatch of the title's upscaler says of itself.
pub(crate) struct Dispatch {
    /// The title's colour, depth target and motion vectors.
    pub(crate) color: This,
    pub(crate) depth: This,
    pub(crate) vectors: This,
    pub(crate) render: [u32; 2],
    /// What turns a motion vector into pixels, where they are at the render size and without the
    /// jitter.
    pub(crate) motion_scale: Option<[f32; 2]>,
    /// `cameraNear`, `cameraFar`, `cameraFovAngleVertical`.
    pub(crate) planes: [f32; 2],
    pub(crate) fov: f32,
    pub(crate) depth_inverted: bool,
    /// The context is HDR.
    pub(crate) hdr: bool,
    /// The context's feature is Ray Reconstruction's now.
    pub(crate) running: bool,
}

/// What an evaluation of Ray Reconstruction is given besides Super
/// Resolution's inputs: host textures in a layout shaders read, kept by
/// the list, and the camera's world-to-view and view-to-clip matrices.
pub(crate) struct Ready {
    pub(crate) diffuse: *mut c_void,
    pub(crate) specular: *mut c_void,
    pub(crate) normals: *mut c_void,
    /// The reflections' hit distance in metres; none before the first capture of it
    /// (`crate::rrhit`).
    pub(crate) hit_distance: Option<*mut c_void>,
    /// The specular motion vectors, where this dispatch's guides have them: given in place of
    /// the hit distance.
    pub(crate) spec_motion: Option<*mut c_void>,
    /// The colour before the transparents and the responsivity mask made of it and the colour
    /// after them (the upscaler's), where this dispatch's guides have them.
    pub(crate) transparency: Option<[*mut c_void; 2]>,
    pub(crate) matrices: Box<[[[f32; 4]; 4]; 2]>,
}

/// Whether Ray Reconstruction answers dispatch `d`, recorded on `list`, and
/// with what; its guides' pass is recorded into the list then (or the last
/// guides stand in). None: Super Resolution answers.
pub(crate) fn ready(list: &HostList, d: &Dispatch) -> Option<Ready> {
    if !WATCH.load(Relaxed) || !d.hdr || !crate::rt::lately() {
        return None;
    }
    let now = crate::frame::current();
    if held(&FOLLOW).waits(now) {
        return None;
    }
    let found = crate::dlssfg::camera_now()
        .ok_or(Miss::Camera)
        .and_then(|c| matrices(&c, d.planes, d.fov, d.depth_inverted).ok_or(Miss::Matrices))
        .and_then(|m| sources(list, d).map(|s| (m, s)));
    // (one that got as far as the G-buffer counted there)
    if let Err(Miss::Camera | Miss::Matrices) = found {
        BOUND_AT_DISPATCH.store(BOUND.load(Relaxed), Relaxed);
    }
    let kept = held(&GUIDES).as_ref().is_some_and(|g| g.render == d.render);
    let continuing = d.running && held(&LAST_MATRICES).is_some();
    let step = held(&FOLLOW).step(found.is_ok(), continuing, kept, now);
    if let Err(miss) = &found {
        MISSES[*miss as usize].fetch_add(1, Relaxed);
        STALE.fetch_add(u64::from(step == Step::Stale), Relaxed);
        HANDED_OVER.fetch_add(u64::from(step == Step::HandOver), Relaxed);
    }
    let (guides, matrices, spec_motion, before) = match (step, found.ok()) {
        (Step::Fresh, Some((matrices, sources))) => match record(list, sources, d, &matrices) {
            Ok((guides, matrices, spec_motion, before)) => {
                *held(&LAST_MATRICES) = Some(matrices);
                (guides, matrices, spec_motion, before)
            }
            Err(why) => {
                end_for_the_run(format_args!("the guides' pass could not be made: {why}"));
                return None;
            }
        },
        (Step::Stale, _) => {
            let matrices = *held(&LAST_MATRICES);
            let (guides, matrices) = last(list, d.render).zip(matrices)?;
            (guides, matrices, false, None)
        }
        _ => return None,
    };
    let [diffuse, specular, normals, hit, motion, mask] = guides.each_ref().map(Interface::as_raw);
    LAST_READY.store(now, Relaxed);
    Some(Ready {
        diffuse,
        specular,
        normals,
        hit_distance: crate::rrhit::ever().then_some(hit),
        spec_motion: spec_motion.then_some(motion),
        transparency: before.map(|b| [b.as_raw(), mask]),
        matrices: Box::new([matrices.world_to_view, matrices.view_to_clip]),
    })
}

// Shadows precede upscaling. Only the frame of a successful RR evaluation
// and the one after it can use raw sun visibility (sun_rr.hlsli).
static RAW_SUN_UNTIL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn upscaled(by_rr: bool) {
    RAW_SUN_UNTIL.store(if by_rr { crate::frame::current() + 2 } else { 0 }, Relaxed);
}

pub(crate) fn sun_word() -> u32 {
    if WATCH.load(Relaxed) && crate::frame::current() < RAW_SUN_UNTIL.load(Relaxed) {
        0x5252_3173
    } else {
        0
    }
}

/// The frame of the last dispatch the guides were given to.
static LAST_READY: AtomicU64 = AtomicU64::new(0);

/// Whether Ray Reconstruction answered a dispatch within the last frames.
fn answered_lately() -> bool {
    let last = LAST_READY.load(Relaxed);
    WATCH.load(Relaxed) && last != 0 && crate::frame::current().saturating_sub(last) <= 4
}

/// The render size Ray Reconstruction answered at within the last frames: the reflections'
/// hit distance is captured for it (`crate::rrhit`). None while it does not answer.
pub(crate) fn answering() -> Option<[u32; 2]> {
    if !answered_lately() {
        return None;
    }
    held(&GUIDES).as_ref().map(|g| g.render).filter(|r| !r.contains(&0))
}

/// NGX refused an evaluation of the feature.
pub(crate) fn evaluated(result: u32) {
    end_for_the_run(format_args!("NGX refused an evaluation ({result:#x})"));
}

/// NGX would not make the feature.
pub(crate) fn refused(result: u32) {
    end_for_the_run(format_args!("NGX refused to make the feature ({result:#x})"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misses_stand_in_then_hand_over_once() {
        let mut f = Follow::default();
        assert!(f.step(true, true, true, 1) == Step::Fresh);
        for now in 2..2 + u64::from(STALE_MOST) {
            assert!(f.step(false, true, true, now) == Step::Stale);
        }
        let at = 2 + u64::from(STALE_MOST);
        assert!(f.step(false, true, true, at) == Step::HandOver);
        assert!(f.step(false, true, true, at + 1) == Step::Super);
        assert!(f.step(true, true, true, at + PAUSE_FRAMES) == Step::Fresh);
        assert_eq!(f.hand_overs, 1);
    }
}
