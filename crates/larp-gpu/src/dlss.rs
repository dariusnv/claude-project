//! NVIDIA DLSS in place of the title's FidelityFX upscaler.
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours. The jitter queries are answered as FSR answers them, and a
//! dispatch is a DLSS evaluation recorded into the title's host list where
//! the dispatch stands. The title picks the FidelityFX path only on a
//! Series S; `apps/larp` detours its pick, after [`prepare`] said DLSS is
//! ready.
//!
//! Which upscaler answers (the title's own or DLSS), and at what part of
//! the output size the title renders for DLSS, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"). The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! The DLSS feature outlives the context it was made for: the next
//! context takes it where it fits ([`KEPT`]), so a reset that changes
//! neither the sizes nor the context's flags makes no feature.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions ([`Map`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::object::This;

/// The upscalers: the title's own (TAA2), DLSS.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;

/// What is asked for: the upscaler, and the render size as a part of the
/// output size (an `f32`'s bits).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// DLSS cannot answer in this run (see [`not_used`]).
static NOT_USED: AtomicBool = AtomicBool::new(false);

/// Both sides of the title's render size are multiples of this: it makes
/// targets of a half, a quarter and a sixteenth of the size rounding down
/// and counts the 16-pixel tiles they hold rounding up.
const GRID: i32 = 16;

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        _ => true,
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

/// The upscaler asked for, as it can answer: DLSS, the default too, where
/// it is ready, else the title's own.
fn asked_upscaler() -> u32 {
    match ASKED_UPSCALER.load(Relaxed) {
        OWN => OWN,
        _ if ready(DLSS) => DLSS,
        _ => OWN,
    }
}

fn asked_for() -> u64 {
    u64::from(ASKED_SCALE.load(Relaxed)) | u64::from(asked_upscaler()) << UPSCALER_SHIFT
}

/// Asks for an upscaler: [`OWN`] or [`DLSS`]; `None` (or any other number)
/// for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// Asks for a render size of `scale` of the output size (to the title's
/// grid: [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    ASKED_SCALE.store((scale as f32).to_bits(), Relaxed);
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// DLSS cannot answer in this run.
pub fn not_used() {
    NOT_USED.store(true, Relaxed);
    render_size_unknown();
}

/// DLSS is asked for (the default too) and not ruled out for this run.
pub fn asked() -> bool {
    !NOT_USED.load(Relaxed) && ASKED_UPSCALER.load(Relaxed) != OWN
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    !NOT_USED.load(Relaxed) && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins() {
    crate::resethold::advance(crate::frame::current());
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    if request != 0 && taken != NOT_TAKEN && taken != asked_for() {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    crate::mips::frame_reset();
    // What the reset lets go is held from here ([`crate::resethold`]).
    crate::resethold::begin();
    crate::rr::forget();
    let asked = asked_for();
    if upscaler_of(asked) == OWN {
        render_size_unknown();
    }
    TAKEN.store(asked, Relaxed);
}

/// DLSS answers in place of the title's own upscaler (for the detour of its
/// pick): the layer answers the title's FidelityFX path.
pub fn answers() -> bool {
    let answers = !NOT_USED.load(Relaxed) && upscaler_of(taken()) != OWN;
    if !answers {
        render_size_unknown();
    }
    answers
}

/// The render size on the path DLSS answers for an output of `width` x
/// `height`: native uses the output size; other modes round down to the
/// nearest grid size when rounding up would exceed the output.
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let (w, h) = scaled_render_size(width, height, f64::from(f32::from_bits(taken() as u32)));
    LAST_RENDER.store((w as u32 as u64) << 32 | h as u32 as u64, Relaxed);
    // Before the title has the size: nothing is recorded at it yet.
    let tiles = |side: i32| u64::from((side.max(0) as u32).div_ceil(GRID as u32));
    MOST_TILES.fetch_max(tiles(w) * tiles(h), Relaxed);
    (w, h)
}

/// The most 16-pixel tiles ([`GRID`]) of a render size the title was given
/// in this run ([`render_size`]): 0 before the first, and `u64::MAX` from
/// the first time the title was left to a render size of its own
/// ([`render_size_unknown`]).
static MOST_TILES: AtomicU64 = AtomicU64::new(0);

/// The title renders at a size of its own from here on, not known here: its
/// own upscaler was asked for or taken, or its pick is not the FidelityFX
/// path the layer answers (`apps/larp` `hooks.rs`, `upscaler_mode_picked`).
/// Told before the title has the answer. For the rest of the run.
pub fn render_size_unknown() {
    MOST_TILES.store(u64::MAX, Relaxed);
    // No context of the title's may come for a kept feature ([`KEPT`]).
    let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(kept);
}

/// The most 16-pixel tiles of the title's render size at any time of this
/// run so far, where every render size it had is one the layer gave it;
/// `None` before the first, and for the rest of the run once the title's
/// own upscaler answered. It only grows: a list recorded at an earlier,
/// smaller size is within it too.
pub(crate) fn most_render_tiles() -> Option<u64> {
    match MOST_TILES.load(Relaxed) {
        0 | u64::MAX => None,
        tiles => Some(tiles),
    }
}

/// The render size the title was last given ([`render_size`]); 0 before the first.
static LAST_RENDER: AtomicU64 = AtomicU64::new(0);

/// The render size the title was last given, width and height; `None` before the first.
pub(crate) fn last_render_size() -> Option<(u32, u32)> {
    match LAST_RENDER.load(Relaxed) {
        0 => None,
        size => Some(((size >> 32) as u32, size as u32)),
    }
}

/// For the performance panel (`crate::hud`): the render size DLSS has for
/// an output of `width` x `height` and the scale it is from, as the title
/// was last answered (read without being a question of the title's, so
/// nothing is taken); `None` while DLSS does not answer.
pub(crate) fn answered(width: i32, height: i32) -> Option<((i32, i32), f32)> {
    let taken = TAKEN.load(Relaxed);
    if taken == NOT_TAKEN || NOT_USED.load(Relaxed) || upscaler_of(taken) == OWN {
        return None;
    }
    let scale = f32::from_bits(taken as u32);
    Some((scaled_render_size(width, height, f64::from(scale)), scale))
}

fn scaled_render_size(width: i32, height: i32, scale: f64) -> (i32, i32) {
    if scale == 1.0 && width > 0 && height > 0 {
        return (width, height);
    }
    let side = |output: i32| {
        let lines = (f64::from(output) * scale / f64::from(GRID) + 0.5).floor() as i32;
        lines.min(output / GRID).max(1) * GRID
    };
    (side(width), side(height))
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K` and `_L`, the presets requested:
/// K for DLAA (at native the second-generation model adds cost for no
/// visible gain), L, the newest (DLSS 4.5) model, for every scaled mode:
/// at quality on this card it costs 1.52 ms of the frame against K's 0.69
/// and M's 1.17, and resolves the title's fine geometry and ray-traced
/// shadow noise closest to the console's picture.
const PRESET_K: u32 = 11;
const PRESET_L: u32 = 12;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
// of one name in reverse order of declaration.
const SET_U32: usize = 4;
const SET_I32: usize = 3;
const SET_F32: usize = 6;
const SET_D3D12: usize = 1;
const SET_POINTER: usize = 0;
const GET_I32: usize = 11;
const GET_U32: usize = 12;

/// A parameter map of NGX's.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`SET_U32`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(SET_U32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(SET_I32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(SET_F32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(SET_D3D12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(GET_I32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(GET_U32, name).map(|v| v as u32)
    }

    /// A pointer NGX reads at the next evaluation (a matrix): `value` lives
    /// until that returns.
    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(SET_POINTER)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }
}

/// NGX makes the textures of a feature created with `map` (the history and work textures of
/// DLSS, of frame generation) through the layer: each a committed resource as NGX describes it,
/// those in the card's memory at the high residency priority (`crate::residency`), the render
/// targets' own. Made by NGX itself they stand at the normal priority, beside the streamed
/// textures: on a full card the system could move the upscaler's history to the PC's memory,
/// and every frame then pays for it. A refused one is left null, and NGX reports the failure
/// as it would its own.
pub(crate) fn own_resources(map: &Map) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_MEMORY_POOL_L1, D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES,
    };
    /// NGX's `PFN_NGX_D3D12_ResourceAllocCallback`.
    extern "C" fn allocate(
        desc: *mut D3D12_RESOURCE_DESC,
        state: i32,
        heap: *mut D3D12_HEAP_PROPERTIES,
        out: *mut *mut c_void,
    ) {
        if out.is_null() {
            return;
        }
        // SAFETY: NGX's out pointer.
        unsafe { *out = std::ptr::null_mut() };
        let Some(host) = crate::host::host() else { return };
        // SAFETY: NGX's description and heap properties, alive through the call.
        let (Some(desc), Some(heap)) = (unsafe { desc.as_ref() }, unsafe { heap.as_ref() }) else { return };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a description and heap properties of NGX's.
        let result = unsafe {
            host.device.CreateCommittedResource(heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATES(state), None, &mut made)
        };
        let (Ok(()), Some(resource)) = (result, made) else { return };
        let on_card = heap.Type == D3D12_HEAP_TYPE_DEFAULT
            || (heap.Type == D3D12_HEAP_TYPE_CUSTOM && heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L1);
        if on_card {
            crate::residency::set_resource(&host.device, &resource, crate::residency::Priority::Critical);
        }
        // SAFETY: NGX's out pointer; the reference is NGX's until its release callback.
        unsafe { *out = resource.into_raw() };
    }
    /// NGX's `PFN_NGX_ResourceReleaseCallback`: the reference NGX held goes once no
    /// submission running now can still use the resource.
    extern "C" fn release(resource: *mut c_void) {
        if resource.is_null() {
            return;
        }
        // SAFETY: the reference `allocate` gave NGX.
        crate::host::retire(unsafe { windows::core::IUnknown::from_raw(resource) });
    }
    map.set_pointer(c"ResourceAllocCallback", allocate as *const c_void);
    map.set_pointer(c"ResourceReleaseCallback", release as *const c_void);
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) capability: GetParams,
    pub(crate) allocate: GetParams,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
}

// SAFETY: function pointers into the core.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();

/// The core, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

/// What else of NGX's is on besides the upscaler, a bit each: one byte the
/// answer to the title's upscaler dispatch ([`dispatch`]) and the present
/// (`crate::host::Host::present`) each test once, and all that is left of
/// such a thing while it is off.
pub(crate) static EXTRAS: AtomicU8 = AtomicU8::new(0);

/// [`EXTRAS`]: frame generation (`crate::dlssfg`), from when a count is
/// asked for until the present that takes it down.
pub(crate) const EXTRA_FRAMES: u8 = 1 << 0;

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Loads NGX's core from the folder the driver's key names (the driver
/// store's, as NVIDIA's own loader reads it first: `nvsdk_ngx_loader.h`).
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let folder = registry_text(r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath")
        .ok_or("no NGX core: the driver names no NGXPath")?;
    let path = format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\'));
    let w = wide(&path);
    // SAFETY: a terminated path.
    let module = unsafe { LoadLibraryW(w.as_ptr()) };
    if module.is_null() {
        return Err(format!("no NGX core ({path})"));
    }
    Ok((module as usize, path))
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// The model folder (`LARP_DLSS_PATH`), or `dlss\` beside `larp.exe` if present:
/// NGX looks for its models there after the program's own folder.
pub(crate) fn model_folder() -> Option<String> {
    folder_of(std::env::var("LARP_DLSS_PATH").ok()).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.join("dlss")))
            .filter(|d| d.is_dir())
            .map(|d| d.display().to_string())
    })
}

/// The folder a variable of the value `value` names: none where it is not
/// set, empty or blank.
fn folder_of(value: Option<String>) -> Option<String> {
    value.filter(|folder| !folder.trim().is_empty())
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier and asks whether DLSS is
/// there. Err: why DLSS is not used.
pub fn prepare() -> Result<(), String> {
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folder, searched after the program's own (or `dlss\` beside `larp.exe`).
    let model = model_folder();
    // Kept for the run: NGX may look in the folder after init returns.
    let paths: &'static [*const u16] = Box::leak(
        model.as_deref().map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr()).into_iter().collect(),
    );
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: None,
        log_level: 0,
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!(
            "NGX init refused ({result:#x}; core {core})"
        ));
    }
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({result:#x})"
        ));
    }
    let map = Map { params: caps };
    let available = map.get_i32(c"SuperSampling.Available");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    let reconstruction =
        (map.get_i32(c"SuperSamplingDenoising.Available"), map.get_i32(c"SuperSamplingDenoising.NeedsUpdatedDriver"));
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {init_result:x?}; \
             model folder {})",
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset")
        ));
    }
    crate::rr::probed(reconstruction.0, reconstruction.1, model.as_deref());
    let _ = NGX.set(Ngx {
        capability: get_capability,
        allocate,
        destroy,
        create,
        evaluate,
        release,
    });
    Ok(())
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that
/// evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
/// Which of NGX's features answers a dispatch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// DLSS Super Resolution.
    Super,
    /// DLSS Ray Reconstruction (`crate::rr`), where its guides are there.
    Reconstruction,
}

struct Feature {
    kind: Kind,
    /// The mode it was made for (`PerfQualityValue`, [`perf_quality`]),
    /// which picks its preset.
    quality: i32,
    /// Ray Reconstruction's: the preset asked when it was made (`crate::rr::preset_asked`);
    /// one made for another is made again.
    rr_preset: u32,
    handle: usize,
    params: usize,
    history: History,
    /// Render and output size it was made for.
    render: [u32; 2],
    output: [u32; 2],
    /// Made to find the exposure itself (the context's flag, or a dispatch
    /// without an exposure texture).
    auto_exposure: bool,
    /// The flags of the context it was made for.
    flags: u32,
}

/// The feature of the context the title destroyed last, for the context it
/// makes next: the title's frame reset destroys its context and makes it
/// again whatever setting asked for the reset, and a feature made again
/// there is NGX's creation (its pipelines, its memory released and
/// allocated again) in the frame that makes every render target again too
/// (with motion blur turned off in play: a 4.2 s frame, the creation about
/// eight times as long in it as at the start). The next context's first
/// dispatch takes it if it fits what is asked, and releases it if not,
/// before it makes another. Not kept, and let go, once the title is left to
/// a render size of its own ([`render_size_unknown`]): no context may come.
static KEPT: Mutex<Option<Arc<Feature>>> = Mutex::new(None);

/// Only the dispatch following a successful evaluation can reproject from
/// this feature's history. The title's motion vectors span one frame.
#[derive(Default)]
struct History {
    /// Context dispatches start at one. Zero means the feature has no history.
    next_dispatch: AtomicU64,
    /// When the last successful evaluation was recorded
    /// (`crate::host::now_ms`).
    last_ms: AtomicU64,
    /// The last dispatch of a run of the title's reset requests ([`Run`]).
    run: Mutex<Option<Run>>,
}

/// A dispatch the title asked a history reset with, as the next one is held against it.
///
/// The title sets its upscaler's `reset` on runs of dispatches in a row. Each makes DLSS throw
/// its history away, so for the length of the run the picture has no temporal anti-aliasing
/// and no accumulated denoising: the raw jittered, noisy frame. The first [`RUN_WARMUP`] resets
/// of a run are honoured; from then on DLSS keeps its history for as long as each dispatch is
/// provably the frame after the last ([`Run::follows`]).
#[derive(Clone, Copy)]
struct Run {
    frame: u64,
    /// The colour, depth, motion vectors and output.
    resources: [usize; 4],
    render: [u32; 2],
    /// The jitter's phase and the count of phases ([`jitter_phase`]).
    phase: (i32, i32),
    camera: crate::dlssfg::Camera,
    /// How many dispatches of the run so far, this one counted.
    length: u64,
}

/// The resets of a run that are honoured before the history is kept.
const RUN_WARMUP: u64 = 3;

/// The jitter phases for a render and output width: 8 times the ratio of
/// pixel areas, rounded up, as NVIDIA's DLSS guide asks.
fn phase_count(render: u32, upscale: u32) -> i32 {
    (8.0f32 * (upscale as f32 / render as f32).powf(2.0)).ceil() as i32
}

/// Which of the jitter offsets the title is answered with ([`query`]) `jitter` is, for a
/// render and output width: its index and the count of phases. `None`: none of them (the title
/// jitters by something else, and nothing is known of its frames' order).
fn jitter_phase(jitter: [f32; 2], render: u32, upscale: u32) -> Option<(i32, i32)> {
    if render == 0 {
        return None;
    }
    let count = phase_count(render, upscale);
    (0..count).find(|&i| jitter == [halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5]).map(|i| (i, count))
}

impl Run {
    /// Whether this dispatch is the frame after `before` of one continuous view: the next
    /// frame number, the same four resources and render size, the jitter one phase on, the
    /// same projection, and a camera that moved, by at most 3 units and 2.5 degrees. A cut
    /// (where the title's reset is meant) moves the camera further or changes one of the
    /// others; a camera that did not move at all is a paused or frozen view, left to the title.
    fn follows(&self, before: &Run) -> bool {
        let (a, b) = (&self.camera, &before.camera);
        if before.frame.checked_add(1) != Some(self.frame)
            || self.resources != before.resources
            || self.render != before.render
            || self.phase.1 != before.phase.1
            || self.phase.0 != (before.phase.0 + 1) % self.phase.1
            || [a.near, a.far, a.fov_degrees, a.aspect] != [b.near, b.far, b.fov_degrees, b.aspect]
        {
            return false;
        }
        let distance_squared = |i: usize| (0..3).map(|j| (a.matrix[i][j] - b.matrix[i][j]).powi(2)).sum::<f32>();
        let translation = distance_squared(3);
        let rotation = (0..3).map(distance_squared).sum::<f32>() * 0.5;
        let chord = 2.0 * 2.5_f32.to_radians().sin();
        (translation > 0.0 || rotation > 0.0) && translation <= 9.0 && rotation <= chord * chord
    }
}

/// How long without an evaluation makes a feature's history old: longer
/// than any hitch in play, shorter than a pause or a loading screen, whose
/// last frame the next one would otherwise be blended with.
const HISTORY_KEPT_MS: u64 = 1000;

/// The history resets since the frame log's last 10 s line, of Super Resolution's features and
/// of Ray Reconstruction's: the title's passed on, the title's kept through ([`Run`]), after a
/// skipped dispatch or a feature's first (a new one, or a hand-over between the two), and after
/// [`HISTORY_KEPT_MS`] without an evaluation.
static RESETS: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];

/// The frame log's 10 s line's part: how often each feature's history was reset since the
/// last, and why; empty where it was not.
pub(crate) fn resets_line() -> String {
    let mut line = String::new();
    for (counts, name) in RESETS.iter().zip(["SR", "RR"]) {
        let [passed, kept, first, idle] = counts.each_ref().map(|c| c.swap(0, Relaxed));
        if passed + kept + first + idle > 0 {
            line += &format!(
                "; {name} history resets: {passed} the title asked, {kept} asked and kept through, {first} at a first or skipped dispatch, {idle} after a second idle"
            );
        }
    }
    line
}

impl History {
    /// Called under the NGX lock, together with the evaluation. `run`: what this dispatch
    /// is for a run of the title's resets ([`Run`]), asked only where the title's reset is the
    /// one reason for a reset; `None` where the dispatch is not one a run is kept through.
    fn needs_reset(&self, kind: Kind, dispatch: u64, title_reset: bool, run: impl FnOnce() -> Option<Run>) -> bool {
        let first = self.next_dispatch.load(Relaxed) != dispatch;
        let idle = crate::host::now_ms().saturating_sub(self.last_ms.load(Relaxed)) > HISTORY_KEPT_MS;
        let own = first || idle;
        let mut last = self.run.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = if title_reset && !own { run() } else { None };
        if let Some(now) = &mut next {
            now.length = match &*last {
                Some(before) if now.follows(before) => before.length.saturating_add(1),
                _ => 1,
            };
        }
        let kept = next.as_ref().is_some_and(|run| run.length > RUN_WARMUP);
        *last = next;
        let counts = &RESETS[usize::from(kind == Kind::Reconstruction)];
        for (count, happened) in counts.iter().zip([title_reset && !kept, kept, first, idle && !first]) {
            count.fetch_add(u64::from(happened), Relaxed);
        }
        (title_reset || own) && !kept
    }

    fn evaluated(&self, dispatch: u64, result: u32) {
        self.next_dispatch.store(if succeeded(result) { dispatch.wrapping_add(1) } else { 0 }, Relaxed);
        self.last_ms.store(crate::host::now_ms(), Relaxed);
        if !succeeded(result) {
            *self.run.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let _held = lock();
        // SAFETY: a handle and a map from the core, used by nothing that is
        // still to run (every list that evaluated it held a share).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS: a feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// A context the title made.
struct Context {
    flags: u32,
    feature: Mutex<Option<Arc<Feature>>>,
    /// The feature of the other kind, while the card has the room: Super
    /// Resolution's beside Ray Reconstruction's and the other way round, so
    /// a hand-over between the two has no creation in it.
    spare: Mutex<Option<Arc<Feature>>>,
    /// Includes dispatches for which the title's list or inputs were unavailable.
    dispatches: AtomicU64,
    /// The last evaluation failed (or no feature was there for it): the
    /// next starts its history anew.
    restart: AtomicBool,
    /// What the last feature that could not be made was asked for (render
    /// and output size, auto exposure, mode): not tried again as long as
    /// the title asks the same.
    refused: Mutex<Option<([u32; 2], [u32; 2], bool, i32)>>,
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for DLSS.
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        return FFX_UNKNOWN_DESCTYPE;
    }
    let ctx = Context {
        flags: read(desc, 0x10),
        feature: Mutex::new(None),
        spare: Mutex::new(None),
        dispatches: AtomicU64::new(0),
        restart: AtomicBool::new(false),
        refused: Mutex::new(None),
    };
    // SAFETY: the title's slot for the context.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    FFX_OK
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`; the title destroys it once.
    let ctx = unsafe { Box::from_raw(ctx.cast::<Context>()) };
    let feature = ctx.feature.lock().unwrap_or_else(|e| e.into_inner()).take();
    let replaced = {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        // (under the lock: `render_size_unknown` stores, then empties)
        if MOST_TILES.load(Relaxed) == u64::MAX { feature } else { std::mem::replace(&mut *kept, feature) }
    };
    // A release is NGX's call, under its own lock: outside this one.
    drop(replaced);
    drop(ctx);
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    FFX_OK
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`.
pub extern "system" fn query(_context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: the title's out pointer.
            unsafe { out.write(phase_count(render, display)) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        _ => FFX_UNKNOWN_DESCTYPE,
    }
}

/// One switch for each kind of failed NGX call, so each kind is logged once.
static ALLOCATE_FAILED: AtomicBool = AtomicBool::new(false);
static CREATE_FAILED: AtomicBool = AtomicBool::new(false);
static EVALUATE_FAILED: AtomicBool = AtomicBool::new(false);

/// Logs a failed NGX call, once for its kind (`said`: that kind's switch).
fn once_failed(said: &AtomicBool, what: &str, result: u32) {
    if !said.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = format_args!("{result:#x}"),
            "DLSS: a call failed; the title's upscaled picture is not written"
        );
    }
}

/// The perf-quality value for a render-to-output ratio. A size on the
/// title's grid ([`GRID`]) lies a little to either side of its mode's
/// ratio.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= 0.98 => 5,  // DLAA
        r if r >= 0.65 => 2,  // MaxQuality (0.667)
        r if r >= 0.57 => 1,  // Balanced (0.58)
        r if r >= 0.49 => 0,  // MaxPerf (0.5)
        _ => 3,               // UltraPerformance (0.333)
    }
}

/// Makes a feature on `list` for a render size up to `render`, an output of
/// `output` and the mode `quality`.
#[allow(clippy::too_many_arguments)]
fn make_feature(
    ngx: &Ngx,
    ctx: &Context,
    list: *mut c_void,
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
    kind: Kind,
    quality: i32,
) -> Option<Feature> {
    // (Ray Reconstruction takes the title's exposure or none.)
    let auto_exposure = auto_exposure && kind == Kind::Super;
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        once_failed(&ALLOCATE_FAILED, "allocating a parameter map", result);
        return None;
    }
    let map = Map { params };
    let mut flags = 0;
    if ctx.flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if ctx.flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if ctx.flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if ctx.flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    own_resources(&map);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    // (Read once: the feature is told apart by it later.)
    let rr_preset = if kind == Kind::Reconstruction { crate::rr::preset_asked() } else { 0 };
    let which = match kind {
        Kind::Super => {
            for (hint, preset) in [
                (c"DLSS.Hint.Render.Preset.DLAA", PRESET_K),
                (c"DLSS.Hint.Render.Preset.Quality", PRESET_L),
                (c"DLSS.Hint.Render.Preset.Balanced", PRESET_L),
                (c"DLSS.Hint.Render.Preset.Performance", PRESET_L),
                (c"DLSS.Hint.Render.Preset.UltraPerformance", PRESET_L),
                (c"DLSS.Hint.Render.Preset.UltraQuality", PRESET_L),
            ] {
                map.set_u32(hint, preset);
            }
            NGX_FEATURE_SUPER_SAMPLING
        }
        Kind::Reconstruction => {
            use crate::rr;
            map.set_i32(c"DLSS.Denoise.Mode", rr::DENOISE_MODE_UNIFIED);
            map.set_u32(c"DLSS.Roughness.Mode", rr::ROUGHNESS_PACKED);
            map.set_u32(c"DLSS.Use.HW.Depth", rr::DEPTH_HARDWARE);
            for (hint, preset) in rr::preset_hints(rr_preset) {
                map.set_u32(hint, preset);
            }
            rr::FEATURE
        }
    };
    let mut handle = std::ptr::null_mut();
    // The feature makes its own pipelines.
    let creating = crate::bgidle::creating();
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list, which, params, &mut handle) };
    drop(creating);
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        match kind {
            Kind::Super => once_failed(&CREATE_FAILED, "creating the feature", result),
            Kind::Reconstruction => crate::rr::refused(result),
        }
        return None;
    }
    Some(Feature {
        kind,
        quality,
        rr_preset,
        handle: handle as usize,
        params: params as usize,
        history: History::default(),
        render,
        output,
        auto_exposure,
        flags: ctx.flags,
    })
}

/// The `dlss_reactive_mask` option is off ([`ask_reactive`]).
static REACTIVE_OFF: AtomicBool = AtomicBool::new(false);

/// Whether an evaluation is given the title's reactive mask (the layer's
/// settings; on unless asked otherwise). Taken up by the next dispatch.
pub fn ask_reactive(on: bool) {
    REACTIVE_OFF.store(!on, Relaxed);
}

/// The legacy state of an `FfxApiResourceState` (`ffx_api.h`), as
/// FidelityFX's own D3D12 code reads it.
fn ffx_state(state: u32) -> u32 {
    const MAP: [(u32, u32); 8] = [
        (1 << 1, 0x8),   // unordered access
        (1 << 2, 0x40),  // compute read
        (1 << 3, 0x80),  // pixel read
        (1 << 4, 0x800), // copy source
        (1 << 5, 0x400), // copy destination
        (1 << 6, 0x200), // indirect argument
        (1 << 8, 0x4),   // render target
        (1 << 9, 0x10),  // depth attachment
    ];
    MAP.iter().filter(|(bit, _)| state & bit != 0).fold(0, |s, (_, legacy)| s | legacy)
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() {
        return None;
    }
    if let Some(source) = crate::resource::alias_of(resource) {
        crate::texture::alias(list, resource, source);
    }
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource).map(ID3D12Resource::as_raw)
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource).map(ID3D12Resource::as_raw)
}

/// `ffxDispatch(context, description)`: DLSS evaluated where the title's
/// list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    // The title's reactive mask (where the frame's own colour is to win
    // over the history: fog, particles, water) and the state it is handed
    // in, which FidelityFX reads it from: the resource's last field.
    let reactive = if REACTIVE_OFF.load(Relaxed) { std::ptr::null_mut() } else { resource(0xD8) };
    let reactive_from = ffx_state(read(desc, 0xD8 + 0x28));
    let jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let frame_ms: f32 = read(desc, 0x190);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = ctx.restart.load(Relaxed) && ctx.restart.swap(false, Relaxed) || read::<u8>(desc, 0x198) != 0;
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    if reset {
        crate::rr::cut(depth as usize, render);
    }
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let mut code = FFX_ERROR;
    let mut by_rr = false;
    let mut history = false;
    // (The names below are the host copies' from here on.)
    let title = (depth, vectors);
    let (title_inputs, title_out) = ([color, depth, vectors, exposure], out);
    crate::list::with_state(title_list, |list, state| {
        let found = (input(list, color), input(list, depth), input(list, vectors), output(list, out));
        // A resource the title named has no host copy: nothing is recorded,
        // and the output keeps what it had.
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            return;
        };
        let exposure = input(list, exposure);
        // NGX records into the list itself: nothing of it is captured from
        // here on (`crate::record`).
        let _pass = list.pass_own(crate::gpuprof::UPSCALER);
        list.record_directly();
        let raw = list.list().as_raw();
        // The mode of the render size at hand. Not of the context's most
        // render size: that is the output size on this title, which made
        // every mode's feature a DLAA one with DLAA's preset.
        let quality = perf_quality(render[0] as f32 / upscale[0].max(1) as f32);
        // Ray Reconstruction's guides, where it answers this dispatch
        // (`crate::rr`): their pass is recorded here, ahead of the
        // evaluation.
        let running =
            ctx.feature.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|f| f.kind == Kind::Reconstruction);
        let mut guides = crate::rr::ready(list, &crate::rr::Dispatch {
            color: title_inputs[0],
            depth: title.0,
            vectors: title.1,
            render,
            motion_scale: (ctx.flags & (FFX_MV_JITTERED | FFX_DISPLAY_RESOLUTION_MV) == 0
                && scale.iter().all(|v| v.is_finite() && *v != 0.0))
            .then_some(scale),
            planes: [read(desc, 0x19C), read(desc, 0x1A0)],
            fov: read(desc, 0x1A4),
            depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
            hdr: ctx.flags & FFX_HDR != 0,
            running,
        });
        // The feature for these sizes, made on this list if it is not yet.
        // NGX's creation records into the list (`make_feature`), failed or
        // not: the list's state is NGX's from then on, as it is the guides'
        // pass's after that.
        let mut made_here = guides.is_some();
        // With no exposure texture the feature finds the exposure.
        let auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
        // The context's shares of features replaced, which go outside its locks.
        let mut gone: Vec<Arc<Feature>> = Vec::new();
        let mut take = |kind: Kind| -> Option<Arc<Feature>> {
            // NGX refuses a feature that renders larger than it outputs,
            // and a feature takes no more than it was made for.
            if render[0] > upscale[0] || render[1] > upscale[1] {
                return None;
            }
            let fits = |f: &Feature| {
                f.kind == kind
                    && f.quality == quality
                    && (kind == Kind::Super || f.rr_preset == crate::rr::preset_asked())
                    && f.output == upscale
                    && render[0] <= f.render[0]
                    && render[1] <= f.render[1]
                    && (kind == Kind::Reconstruction || f.auto_exposure || !auto_exposure)
            };
            // The context's feature if it fits (`Ok`; none for one NGX
            // refused), else the render size to make one for: within one
            // output size and mode each side only grows, so a render size
            // that swings does not make the feature again at every swing.
            let find = |gone: &mut Vec<Arc<Feature>>| -> Result<Option<Arc<Feature>>, [u32; 2]> {
                let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                let mut spare = ctx.spare.lock().unwrap_or_else(|e| e.into_inner());
                // A new context's first dispatch: the feature the title's
                // last context left ([`KEPT`]), with no history for this
                // one; one that does not fit is released before another is
                // made.
                if slot.is_none()
                    && let Some(kept) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    if kept.flags == ctx.flags && fits(&kept) {
                        kept.history.next_dispatch.store(0, Relaxed);
                        *slot = Some(kept);
                    } else {
                        gone.push(kept);
                    }
                }
                if slot.as_deref().is_some_and(fits) {
                    return Ok(slot.clone());
                }
                // The other kind's turn: its feature's history is of frames
                // before the hand-over.
                if spare.as_deref().is_some_and(fits) {
                    std::mem::swap(&mut *slot, &mut *spare);
                    if let Some(feature) = slot.as_deref() {
                        feature.history.next_dispatch.store(0, Relaxed);
                    }
                    return Ok(slot.clone());
                }
                let before = slot.as_deref().filter(|f| f.kind == kind && f.quality == quality && f.output == upscale);
                let wanted: [u32; 2] = std::array::from_fn(|i| before.map_or(0, |f| f.render[i]).max(render[i]).min(upscale[i]));
                let refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
                if kind == Kind::Super && *refused == Some((wanted, upscale, auto_exposure, quality)) {
                    drop(refused);
                    gone.extend(slot.take());
                    return Ok(None);
                }
                Err(wanted)
            };
            if let Ok(found) = find(&mut gone) {
                return found;
            }
            // NGX's creation under NGX's lock alone, never under the
            // context's: another list's dispatch of the context is not held
            // up behind it. The order is NGX's lock, then the context's,
            // and the context is looked at again under NGX's: of two lists
            // that miss at once the second finds what the first made.
            let _held = lock();
            let wanted = match find(&mut gone) {
                Ok(found) => return found,
                Err(wanted) => wanted,
            };
            made_here = true;
            let made = make_feature(ngx, ctx, raw, wanted, upscale, auto_exposure, kind, quality).map(Arc::new);
            let beside = {
                let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                let mut spare = ctx.spare.lock().unwrap_or_else(|e| e.into_inner());
                if kind == Kind::Super {
                    *ctx.refused.lock().unwrap_or_else(|e| e.into_inner()) =
                        made.is_none().then_some((wanted, upscale, auto_exposure, quality));
                }
                let Some(made) = &made else {
                    // (A refusal of Ray Reconstruction's ends it for the run,
                    // and Super Resolution's is asked next.)
                    if kind == Kind::Super {
                        gone.extend(slot.take());
                    }
                    return None;
                };
                match slot.replace(made.clone()) {
                    Some(old) if old.kind != kind => gone.extend(spare.replace(old)),
                    Some(old) => gone.push(old),
                    None => {}
                }
                let spare_fits = |f: &Feature| {
                    f.kind == Kind::Super && f.quality == quality && f.output == upscale && render[0] <= f.render[0] && render[1] <= f.render[1]
                };
                kind == Kind::Reconstruction && !spare.as_deref().is_some_and(spare_fits)
            };
            // Super Resolution's made beside Ray Reconstruction's, in the
            // frame that makes the one anyway. The list holds it from here:
            // its making is recorded into the list.
            if beside && let Some(beside) = make_feature(ngx, ctx, raw, wanted, upscale, auto_exposure, Kind::Super, quality).map(Arc::new) {
                list.hold(Box::new(beside.clone()));
                gone.extend(ctx.spare.lock().unwrap_or_else(|e| e.into_inner()).replace(beside));
            }
            made
        };
        let mut feature = None;
        if guides.is_some() {
            feature = take(Kind::Reconstruction);
            if feature.is_none() {
                guides = None;
            }
        }
        if feature.is_none() {
            feature = take(Kind::Super);
        }
        drop(gone);
        let Some(feature) = feature else {
            // The frame's own colour in the picture's place
            // (`crate::nativecolour`).
            ctx.restart.store(true, Relaxed);
            let native = crate::nativecolour::record(list, color, out, render, upscale);
            if native {
                code = FFX_OK;
            }
            if native || made_here {
                // The pass's state, or what a failed creation may have set
                // of NGX's (heaps, a root signature, a pipeline): the
                // title's next draw sets its own.
                state.after_foreign(list);
            }
            return;
        };
        // The mask. One that is a view placed in another texture's memory
        // is brought up to date first, in the layouts the title left. It is
        // left out where that copy could not be made (its old contents
        // would mark the wrong pixels) and where it is the output itself,
        // which is not read while it is written. Else it is taken to a
        // layout the evaluation reads, there and back, as FidelityFX takes
        // its inputs from the states they are handed in: nothing for one
        // handed in a state shaders read it in or in the common one, for a
        // placed view, or for one another input names too, which stays as
        // that input needs it. Behind the returns above, so none is left
        // half way.
        const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
        let placed = if reactive.is_null() {
            None
        } else {
            crate::resource::alias_of(reactive).map(|source| crate::texture::alias(list, reactive, source))
        };
        let left_out = reactive.is_null() || placed == Some(false) || reactive == title_out;
        let moves = !left_out
            && placed.is_none()
            && reactive_from != 0
            && reactive_from & 0xc0 == 0
            && !title_inputs.contains(&reactive)
            && crate::resource::host_side(reactive).is_some();
        let moved = moves.then(|| {
            crate::barriers::Transition {
                resource: reactive as usize,
                subresource: u32::MAX,
                before: reactive_from,
                after: NON_PIXEL_SHADER_RESOURCE,
            }
        });
        if let Some(there) = moved {
            crate::barriers::title_transitions(list, &[there]);
        }
        let mask = if left_out { None } else { input(list, reactive) };
        let map = Map { params: feature.params as *mut Params };
        let result = {
            let _held = lock();
            // A run of the title's resets is kept through only for the dispatch the title
            // makes in play: the context's flags as it makes them there, no dispatch flag, no
            // exposure, mask or transparency texture, a pre-exposure of 1, motion vectors in
            // render pixels, and no frame generation (which takes the reset as the title
            // gave it).
            let reset = feature.history.needs_reset(feature.kind, dispatch, reset, || {
                let plain = feature.flags == FFX_HDR | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE
                    && read::<u32>(desc, 0x1AC) == 0
                    && pre_exposure == 1.0
                    && exposure.is_none()
                    && resource(0xD8).is_null()
                    && resource(0x108).is_null()
                    && scale == [1.0; 2]
                    && frame_ms > 0.0
                    && frame_ms <= 100.0
                    && EXTRAS.load(Relaxed) & EXTRA_FRAMES == 0;
                let frame = crate::frame::current();
                if !plain || frame == 0 {
                    return None;
                }
                let camera = crate::dlssfg::camera_now().filter(|c| c.near.is_finite() && c.far.is_finite())?;
                Some(Run {
                    frame,
                    resources: [color, depth, vectors, out].map(|r| r as usize),
                    render,
                    phase: jitter_phase(jitter, render[0], upscale[0])?,
                    camera,
                    length: 1,
                })
            });
            map.set_resource(c"Color", color);
            map.set_resource(c"Output", out);
            map.set_resource(c"Depth", depth);
            map.set_resource(c"MotionVectors", vectors);
            map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
            map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", mask.unwrap_or(std::ptr::null_mut()));
            // (the mask is read from its first texel, as the colour is)
            map.set_u32(c"DLSS.Input.Bias.Current.Color.Subrect.Base.X", 0);
            map.set_u32(c"DLSS.Input.Bias.Current.Color.Subrect.Base.Y", 0);
            if let (Kind::Reconstruction, Some(g)) = (feature.kind, guides.as_ref()) {
                map.set_resource(c"DLSS.Input.DiffuseAlbedo", g.diffuse);
                map.set_resource(c"DLSS.Input.SpecularAlbedo", g.specular);
                map.set_resource(c"GBuffer.Normals", g.normals);
                map.set_resource(c"GBuffer.Roughness", std::ptr::null_mut());
                // (Set at every evaluation: the map keeps what it was last given.) The specular
                // motion vectors where there are some, else the hit distance, which NVIDIA's guide
                // asks for only where they are not given (DLSS-RR Integration Guide 3.4.8, 3.4.9).
                let motion = g.spec_motion.unwrap_or(std::ptr::null_mut());
                map.set_resource(c"MotionVectorsReflection", motion);
                map.set_resource(c"GBuffer.SpecularMvec", motion);
                let hit = g.hit_distance.filter(|_| g.spec_motion.is_none());
                map.set_resource(c"DLSSD.SpecularHitDistance", hit.unwrap_or(std::ptr::null_mut()));
                // The scene's colour before the transparents, after them (the colour evaluated)
                // and where they changed it.
                let [before, mask] = g.transparency.unwrap_or([std::ptr::null_mut(); 2]);
                map.set_resource(c"DLSSD.ColorBeforeTransparency", before);
                map.set_resource(c"DLSSD.ColorAfterTransparency", if before.is_null() { std::ptr::null_mut() } else { color });
                map.set_resource(c"DLSSD.ResponsivityMask", mask);
                map.set_pointer(c"WorldToViewMatrix", g.matrices[0].as_ptr().cast());
                map.set_pointer(c"ViewToClipMatrix", g.matrices[1].as_ptr().cast());
            }
            // No number NGX cannot take reaches it: one that is none (or an
            // exposure or a scale of nothing) spreads through the history
            // as pink and white blobs, or blows the exposure out.
            let jitter = jitter.map(|v| if v.is_finite() { v } else { 0.0 });
            let scale = scale.map(|v| if v.is_finite() && v != 0.0 { v } else { 1.0 });
            map.set_f32(c"Jitter.Offset.X", jitter[0]);
            map.set_f32(c"Jitter.Offset.Y", jitter[1]);
            map.set_f32(c"MV.Scale.X", scale[0]);
            map.set_f32(c"MV.Scale.Y", scale[1]);
            map.set_i32(c"Reset", i32::from(reset));
            map.set_f32(c"Sharpness", 0.0);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
            map.set_f32(c"DLSS.Pre.Exposure", if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 });
            map.set_f32(c"DLSS.Exposure.Scale", 1.0);
            map.set_f32(c"FrameTimeDeltaInMsec", if frame_ms.is_finite() && frame_ms >= 0.0 { frame_ms } else { 16.667 });
            // SAFETY: an open host list, a live feature and its map.
            let result = unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) };
            feature.history.evaluated(dispatch, result);
            history = feature.kind == Kind::Reconstruction && succeeded(result) && !reset;
            result
        };
        #[cfg(feature = "inspect")]
        if crate::inspect::wanted() {
            let mut textures = vec![("color", color, render), ("depth", depth, render), ("motion", vectors, render)];
            let mut camera = String::new();
            if let Some(g) = guides.as_ref() {
                textures.extend([("diffuse", g.diffuse, render), ("specular", g.specular, render), ("normals", g.normals, render)]);
                textures.extend(g.hit_distance.map(|t| ("hit", t, render)));
                textures.extend(g.spec_motion.map(|t| ("specmotion", t, render)));
                if let Some([before, mask]) = g.transparency {
                    textures.extend([("opaque", before, render), ("transparency", mask, render)]);
                }
                camera = format!(",\"view\":{:?},\"clip\":{:?}", g.matrices[0], g.matrices[1]);
            }
            let (planes, fov): ([f32; 2], f32) = ([read(desc, 0x19C), read(desc, 0x1A0)], read(desc, 0x1A4));
            let numbers = format!(
                "\"frame\":{},\"render\":{render:?},\"output\":{upscale:?},\"jitter\":{jitter:?},\"scale\":{scale:?},\"reset\":{reset},\
                 \"planes\":{planes:?},\"fov\":{fov:?},\"rr\":{}{camera}",
                crate::frame::current(),
                feature.kind == Kind::Reconstruction,
            );
            crate::inspect::record(list, &textures, (out, upscale), &numbers);
        }
        if let Some(there) = moved {
            let back = crate::barriers::Transition { before: there.after, after: there.before, ..there };
            crate::barriers::title_transitions(list, &[back]);
        }
        // NGX left the list in a state of its own.
        state.after_foreign(list);
        by_rr = feature.kind == Kind::Reconstruction && succeeded(result);
        if feature.kind == Kind::Reconstruction && !succeeded(result) {
            crate::rr::evaluated(result);
        }
        // The list's run needs the feature: released only after it.
        list.hold(Box::new(feature));
        if succeeded(result) {
            code = FFX_OK;
            // The picture sharpened, where the option asks it; the list's
            // state is the pass's then.
            if crate::sharpen::record(list, out, ctx.flags & FFX_HDR != 0) {
                state.after_foreign(list);
            }
            // Frame generation, while it is on, takes the frame's depth
            // and motion vectors here.
            if EXTRAS.load(Relaxed) & EXTRA_FRAMES != 0 {
                crate::dlssfg::dispatched(list, &crate::dlssfg::Dispatched {
                    depth: title.0,
                    vectors: title.1,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    // `cameraNear`, `cameraFar`, `cameraFovAngleVertical`.
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                    queue: crate::queues::for_kind(crate::list::kind(title_list)),
                });
            }
        } else {
            once_failed(&EVALUATE_FAILED, "evaluating", result);
            // The frame's own colour in the picture's place
            // (`crate::nativecolour`), and the next evaluation's history
            // begun anew.
            ctx.restart.store(true, Relaxed);
            if crate::nativecolour::record(list, color, out, render, upscale) {
                code = FFX_OK;
                state.after_foreign(list);
            }
        }
    });
    crate::rr::upscaled(by_rr);
    crate::rr::raw::history(history);
    code
}

