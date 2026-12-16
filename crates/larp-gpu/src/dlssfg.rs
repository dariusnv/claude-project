//! DLSS frame generation between the title's presented frames: one to
//! three frames generated to each of the title's (2x to 4x), asked for at
//! any time from the layer's settings ([`ask`]); off until asked.
//!
//! Off is off: nothing here runs, and nothing of it exists (no feature,
//! textures, lists or thread). The two places that are there anyway, the
//! answer to the title's upscaler dispatch (`crate::dlss::dispatch`) and
//! the present (`crate::host::Host::present`), each test one bit of one
//! byte (`crate::dlss::EXTRAS`), which [`ask`] sets and the present that
//! takes everything down clears.
//!
//! The feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked, and Streamline is not used. It needs three things of each of the
//! title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours, and hands them on when that list is submitted
//!   (`crate::host::HostList::defer_host`);
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! Below 4K the title presents two planes (`crate::planes`): its picture
//! without the interface, and the interface, its colours weighted by its
//! alpha. They are what the feature asks for as `DLSSG.HUDLess` and
//! `DLSSG.UI`: the picture is drawn at the window's size, the interface
//! planes are drawn into one texture of that size with eight or more bits
//! of alpha whatever the window's format ([`interface_format`]), and the
//! frame the feature generates to is the picture with the planes blended
//! over it as the plain present blends them. The feature is made to put
//! the interface back itself (`DLSSG.UserInterfaceRecompositionEnabled`),
//! and the generated pictures are shown as it wrote them. With one plane
//! (4K: the title lays the interface over its picture itself) it is made
//! without that and given the picture alone.
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]),
//! the title's own last. The title's present call never waits for any of
//! it. A picture whose time has passed is never shown behind a later one,
//! and where the title's next frame comes before its last picture was
//! shown, that one is shown then and the new frame's pictures all wait
//! their steps: no two pictures go to the window at once.
//!
//! No more frames are generated than the screen can show: with the screen's
//! refresh rate read when frame generation goes on, the count is the
//! largest asked for whose shown rate stays at or below it ([`fitting`]),
//! by the title's measured frame time: none is generated before that has
//! been measured. A frame with no upscaler dispatch (menus, loading), a
//! frame after a long halt, and frames at a very low rate are presented as
//! they are, behind the last frame's own picture if that still waits, and
//! the next generation starts anew.
//!
//! The copies of depth and motion vectors are one pair, written by each
//! dispatch's list and read by the evaluation on the graphics queue. A
//! dispatch whose list runs there is ordered with the evaluations by the
//! queue; for one on the compute queue the two queues are told to wait for
//! each other ([`READ_UNTIL`], `crate::host::Host::behind_compute`).
//!
//! Our lists go to the graphics queue as submissions like the present's
//! copy (`crate::host::Host::fly_own`): counted, settled and waited for
//! with all others. The swap chain is the one the plain present uses,
//! unchanged.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateEventW, CreateWaitableTimerExW, INFINITE, SetEvent, SetWaitableTimer,
    TIMER_ALL_ACCESS, WaitForMultipleObjects,
};
use windows::core::{Interface, PCWSTR};

use crate::dlss::{EXTRA_FRAMES, EXTRAS, Map, Params, succeeded};
use crate::host::{Host, HostList, transition};
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to each of the title's (4x).
const MOST_GENERATED: u32 = 3;

/// The state our copies of the frame's depth and motion vectors, the
/// picture without the interface and the interface rest in between lists:
/// the one NGX reads its inputs in.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures rest in between lists: a copy into the window's
/// buffer reads them.
const PICTURE_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;

/// A generation that fails this many times in a row is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// A longer time than this between two of the title's presents is a halt
/// (a loading screen, a hitch): nothing is generated across it.
const HALT: Duration = Duration::from_millis(100);

/// A longer frame time than this, smoothed, is too low a rate to generate
/// between (20 frames a second).
const SLOWEST: Duration = Duration::from_millis(50);

/// How many of the last times between the title's presents the count goes
/// by, and how many are measured before anything is generated.
const STEPS: usize = 9;
const MEASURED: usize = 5;

/// How many frames are generated to each of the title's, as asked for.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// Given up for the run ([`give_up`]): a count asked for later is not
/// taken.
static GAVE_UP: AtomicBool = AtomicBool::new(false);

/// Frame generation is asked for and not given up for the run.
pub(crate) fn asked() -> bool {
    ASKED.load(Relaxed) != 0 && !GAVE_UP.load(Relaxed)
}

/// Asks for `count` generated frames to each of the title's (0: off; at
/// most three), from the layer's settings. Taken up at the title's next
/// present.
pub fn ask(count: u32) {
    ASKED.store(count.min(MOST_GENERATED), SeqCst);
    if count != 0 && !GAVE_UP.load(SeqCst) {
        EXTRAS.fetch_or(EXTRA_FRAMES, SeqCst);
    }
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// The title's camera for the frame the calling thread draws, where its viewport records are
/// known: for the upscaler's own checks of a dispatch (`crate::dlss`), read only where one is
/// made.
pub(crate) fn camera_now() -> Option<Camera> {
    CAMERA_SOURCE.get().and_then(|read| read())
}

/// Frame generation goes off and stays off for the run; `why` is said.
fn give_up(why: std::fmt::Arguments) {
    if !GAVE_UP.swap(true, SeqCst) {
        tracing::warn!("DLSS frame generation: off for this run: {why}; the title's frames are presented as they are");
    }
}

/// How many frames NGX's frame generation can generate to each of the
/// title's on this system, or why none.
fn offered() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err("no hook for this build of the title (its viewport records): no camera".to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps };
    let available = map.get_i32(c"FrameGeneration.Available");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if available != Some(1) {
        return Err(format!(
            "NGX has no frame generation (FrameGeneration.Available {available:?}, FeatureInitResult {init_result:x?}; \
             the model nvngx_dlssg.dll is looked for beside larp.exe and in {})",
            crate::dlss::model_folder().as_deref().unwrap_or("no model folder")
        ));
    }
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// What the layer's answer to the title's upscaler dispatch knows of the
/// frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
    /// The host queue the dispatch's list runs on (`crate::queues`).
    pub queue: usize,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

// SAFETY: host textures, which are free-threaded.
unsafe impl Send for InputCopies {}
// SAFETY: as above.
unsafe impl Sync for InputCopies {}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    camera: Option<Camera>,
    /// The host queue the list that wrote the copies runs on.
    queue: usize,
}

static COPIES: Mutex<Option<Arc<InputCopies>>> = Mutex::new(None);

/// The inputs of the dispatch whose list was submitted last, until a
/// present takes them. Locked for a store or a take only (the store runs
/// under the host's submission lock).
static HANDED: Mutex<Option<Inputs>> = Mutex::new(None);

/// The graphics fence's value behind the last list of ours that reads the
/// copies (an evaluation). A dispatch whose list runs on the compute queue
/// writes them behind it ([`dispatched`]); one on the graphics queue is
/// behind it by the queue's own order.
static READ_UNTIL: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical)),
        Err(e) => {
            tracing::warn!(
                error = %e,
                width = desc.Width,
                height = desc.Height,
                format = desc.Format.0,
                "DLSS frame generation: a texture of ours could not be made"
            );
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let mut slot = held(&COPIES);
    if let Some(copies) = slot.as_ref().filter(|c| c.made_for == [depth_key, vectors_key]) {
        return Some(copies.clone());
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: [depth_key, vectors_key],
    });
    *slot = Some(made.clone());
    Some(made)
}

/// The title's upscaler dispatch was answered on `list`: the frame's depth
/// and motion vectors are copied where the dispatch stands, its camera is
/// read, and both are handed to the present once the list is submitted (a
/// list reset without a submission hands nothing).
#[cold]
pub(crate) fn dispatched(list: &HostList, d: &Dispatched) {
    // Going off: the next present takes everything down.
    if ASKED.load(Relaxed) == 0 {
        return;
    }
    let (Some((depth, _)), Some((vectors, _))) = (crate::resource::host_side(d.depth), crate::resource::host_side(d.vectors))
    else {
        return;
    };
    let Some(copies) = input_copies(&depth.texture, &vectors.texture) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    // The title hands its upscaler both in a layout shaders read; where
    // that is not one a copy reads too, they are taken to the copy's and
    // back around ours.
    let (mut there, mut back) = (Vec::new(), Vec::new());
    for title in [&depth, &vectors] {
        let all = crate::resource::subresource_total(title.shape()).unwrap_or(1);
        if let Some(layout) = list.layouts_now(title).uniform_in(0, all)
            && !crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE)
        {
            let [to, from] =
                crate::barriers::around(&title.texture, [u32::MAX, 0, 0, 0, 0, 0], layout, crate::barriers::ACCESS_COPY_SOURCE);
            there.push(to);
            back.push(from);
        }
    }
    crate::barriers::record_textures7(&list.list7(), &there);
    // SAFETY: an open host list; the title's two textures in a layout a
    // copy reads; our two, which every list leaves in their state of rest.
    unsafe {
        list.list().ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list().CopyResource(&copies.depth, &depth.texture);
        list.list().CopyResource(&copies.vectors, &vectors.texture);
        list.list().ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    crate::barriers::record_textures7(&list.list7(), &back);
    list.hold(Box::new(copies.clone()));
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
        queue: d.queue,
    };
    // The title records a frame's dispatch, submits its lists and presents
    // on different threads, and records the next frame while this one is
    // still to be presented: the inputs go to the present when this list
    // is submitted.
    let inputs = Mutex::new(Some(inputs));
    list.defer_host(move || {
        let Some(mut inputs) = held(&inputs).take() else { return };
        // On the compute queue the copy is not behind the evaluation that
        // reads the copies as they were by the queue's own order: the
        // queue is told to wait for it here, before the list goes to it.
        if inputs.queue == crate::queues::COMPUTE
            && let Some(host) = crate::host::host()
        {
            host.order(crate::queues::COMPUTE, READ_UNTIL.load(SeqCst));
        }
        if ASKED.load(Relaxed) != 0 {
            let mut handed = held(&HANDED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= handed.as_ref().is_some_and(|earlier| earlier.reset);
            *handed = Some(inputs);
        }
    });
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

/// A far plane from here on is at infinity: the projections leave it out, and the far distance
/// that goes with them is this one, which is finite.
const FAR_LIMIT: f32 = 1e30;

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names. A far plane at infinity ([`FAR_LIMIT`]) is the record's only if the record's is
    /// there too, and the projection is then the one without a far plane. A dispatch with a
    /// plane or a field of view no projection has (not a number, not positive, half a turn or
    /// more) names none.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let distance = |v: f32| if v >= FAR_LIMIT { f64::INFINITY } else { f64::from(v) };
        let (near, far) = (distance(camera.near.min(camera.far)), distance(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // (`min` and `max` below pass over a NaN, so it is refused first.)
        let dispatch_fov = f64::from(inputs.fov);
        if !(inputs.planes.iter().all(|&p| p > 0.0) && dispatch_fov > 0.0 && dispatch_fov < std::f64::consts::PI) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (distance(inputs.planes[0].min(inputs.planes[1])), distance(inputs.planes[0].max(inputs.planes[1])));
        // (Infinity is close to itself alone: a share of it bounds nothing.)
        let close = |a: f64, b: f64| a == b || (a - b).abs() <= 1e-3 * a.abs().max(b.abs()).min(f64::MAX);
        if !(close(near, least) && close(far, most) && close(fov, dispatch_fov)) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = match (far.is_infinite(), inputs.depth_inverted) {
            (false, true) => (near / (far - near), near * far / (far - near)),
            (false, false) => (far / (near - far), near * far / (near - far)),
            (true, true) => (0.0, near),
            (true, false) => (-1.0, -near),
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: (far as f32).min(FAR_LIMIT), fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// The format of our texture of the interface for a window of `format`:
/// one with eight bits of alpha or more, which the window's own may not
/// have (two, at ten bits a colour), and the interface's edges are alpha.
/// Eight bits a channel for a window of that; else sixteen, which hold a
/// ten bit window's colours too.
fn interface_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    if matches!(format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM) {
        DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        DXGI_FORMAT_R16G16B16A16_FLOAT
    }
}

/// The pictures of ours a frame goes through, each of the window's size
/// and, but for the interface ([`interface_format`]), format: the title's
/// own with its interface, kept until it is shown; the generated ones;
/// and, where the title presents its interface as planes of its own, the
/// picture without it and the interface alone.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    /// The picture without the interface, and the interface.
    apart: Option<(ID3D12Resource, ID3D12Resource)>,
    made_for: (u32, u32, i32),
}

// SAFETY: host textures, which are free-threaded.
unsafe impl Send for Pictures {}
// SAFETY: as above.
unsafe impl Sync for Pictures {}

/// What the feature is made for: one is made again when any of it changes.
#[derive(Clone, Copy, PartialEq)]
struct Made {
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// Made to put the interface back itself, from the picture without it
    /// and the interface: only where every evaluation has the two.
    apart: bool,
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
    made_for: Made,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run (each holds a share until it is
        // reset, which is after its submission finished).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!("DLSS frame generation: the feature could not be released ({result:#x})");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// The picture to show at `now` of those that wait: a late pacer shows no
/// picture whose time has passed behind a later one, so of the generated
/// ones due only the last is shown; the title's own picture is never
/// passed over.
fn take_due(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant) -> Option<Shown> {
    while let Some(&(at, shown)) = waiting.front() {
        if at > now {
            break;
        }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some(shown);
        }
    }
    None
}

/// What the pacer waits with: an event the presenting side wakes it with,
/// a timer for a picture's time, and an event for the card having made a
/// picture.
struct Pace {
    wake: HANDLE,
    timer: HANDLE,
    made: HANDLE,
}

// SAFETY: kernel handles, usable from any thread.
unsafe impl Send for Pace {}
// SAFETY: as above.
unsafe impl Sync for Pace {}

/// How long before a picture's time the timer is asked to fire: the rest
/// is spun through, since a timer fires late by up to about this.
const SPIN: Duration = Duration::from_micros(300);

impl Pace {
    fn new() -> Option<Pace> {
        // SAFETY: plain object creation.
        unsafe {
            Some(Pace {
                wake: CreateEventW(None, false, false, PCWSTR::null()).ok()?,
                timer: CreateWaitableTimerExW(None, PCWSTR::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0)
                    .ok()?,
                made: CreateEventW(None, false, false, PCWSTR::null()).ok()?,
            })
        }
    }

    fn wake(&self) {
        // SAFETY: our event.
        let _ = unsafe { SetEvent(self.wake) };
    }

    /// Waits until woken, until `until` if there is one, or, with `made`,
    /// until the card signals that event.
    fn wait(&self, until: Option<Instant>, made: bool) {
        let handles = [self.wake, self.timer, self.made];
        // SAFETY: our handles; the due time lives through the call.
        unsafe {
            let Some(until) = until else {
                WaitForMultipleObjects(&handles[..1], false, INFINITE);
                return;
            };
            let left = until.saturating_duration_since(Instant::now());
            // A fence's signal has no exact time to meet: no spin for it.
            let ahead = if made { Duration::ZERO } else { SPIN };
            if left > ahead {
                // Relative, in units of 100 ns.
                let due = -(((left - ahead).as_nanos() / 100) as i64).max(1);
                if SetWaitableTimer(self.timer, &due, 0, None, None, false).is_err() {
                    return;
                }
                let woken = WaitForMultipleObjects(&handles[..if made { 3 } else { 2 }], false, INFINITE);
                if woken.0 != WAIT_OBJECT_0.0 + 1 {
                    return;
                }
            }
            if !made {
                while Instant::now() < until {
                    std::hint::spin_loop();
                }
            }
        }
    }
}

impl Drop for Pace {
    fn drop(&mut self) {
        // SAFETY: our handles, which nothing waits on any more (the pacer
        // holds a share while it runs).
        unsafe {
            let _ = CloseHandle(self.wake);
            let _ = CloseHandle(self.timer);
            let _ = CloseHandle(self.made);
        }
    }
}

/// The first generated picture of the title's frame, from the present until
/// the card has made it.
///
/// Only the generation's own time puts the pictures that wait off, not the
/// card's lag behind the present: a list sent later waits behind the title's
/// next frame by that same lag, so the title's own picture, sent at its step
/// after the present, reaches the window that step after the first. (Put off
/// by the whole wait, it went to the card a lag late, behind most of the next
/// frame, and reached the window just before that frame's first picture:
/// two pictures on one refresh, one of them never shown.)
#[derive(Clone, Copy)]
struct Anchor {
    /// The graphics fence's value behind the title's frame (all sent before
    /// the evaluation), and behind the first generated picture's copy.
    title: u64,
    made: u64,
    /// The title's present, and when the card was seen to have run its frame.
    since: Instant,
    title_done: Option<Instant>,
}

/// What the pacer does next ([`Presenting::next`]).
enum Next {
    /// Nothing waits: until woken.
    Idle,
    /// Until the card has made the frame's first picture (the graphics
    /// fence reaches the value), at most until the time.
    Made(u64, Instant),
    /// Until the next picture's time.
    Until(Instant),
}

/// The presenting side while frame generation is on.
struct Presenting {
    /// The swap chain of the title's last present; none across a change of it.
    swap_chain: Option<IDXGISwapChain3>,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    /// The screen's refresh rate when frame generation went on; 0: not known.
    refresh: f64,
    /// The most frames the feature generates to one.
    most: u32,
    /// Lists of ours, each with the submission it last flew as (it is used
    /// again once that one has finished).
    lists: Vec<(HostList, u64)>,
    /// Lists of ours sent to the swap chain's own queue
    /// (`crate::present_queue`), each with that queue's fence value behind
    /// it (it is used again once the card has reached it).
    shows: Vec<(HostList, u64)>,
    /// The graphics fence's value behind the list that last wrote
    /// `pictures`: a list on the swap chain's own queue that reads them
    /// waits for it.
    written: u64,
    pictures: Option<Arc<Pictures>>,
    feature: Option<Arc<NgxFeature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<(Instant, Shown)>,
    /// The title's last present, and the time between its presents, smoothed.
    last: Option<Instant>,
    interval: Duration,
    /// The last times between the title's presents, halts left out, and
    /// how many were measured since frame generation went on
    /// ([`Presenting::steady`]).
    steps: [Duration; STEPS],
    stepped: usize,
    /// How many frames are generated to each now ([`fitting`]).
    each: u32,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    failures: u32,
    /// The first generated picture of the title's last frame, until the card
    /// has made it ([`Anchor`]). The pictures that wait are shown at their
    /// steps from the present put off by the generation's time: the first
    /// reaches the window a generation's time after the card has run the
    /// title's frame, and the title's own picture, ready long before its
    /// time, would otherwise follow it by that much less than a step.
    anchor: Option<Anchor>,
    /// The card's time from the end of the title's frame to the first
    /// generated picture made (the evaluation and its copy), smoothed: what
    /// the pictures that wait are put off by where the card is too far
    /// behind to measure it in time.
    generation: Duration,
    pace: Arc<Pace>,
    pacer: Option<std::thread::JoinHandle<()>>,
}

// SAFETY: host objects that are free-threaded (a swap chain, lists used by
// whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

/// Locked by the title's present and by the pacer, each for the time it
/// takes to record and send a list of ours. Taken before the host's
/// submission lock, never under it.
static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// The refresh rate of the screen `swap_chain`'s window is on, in frames a
/// second; 0 if it is not known.
fn refresh_of(swap_chain: &IDXGISwapChain3) -> f64 {
    use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    // SAFETY: our swap chain; the mode is written within its stated size.
    unsafe {
        let Ok(desc) = swap_chain.GetContainingOutput().and_then(|output| output.GetDesc()) else { return 0.0 };
        let mut mode = DEVMODEW { dmSize: std::mem::size_of::<DEVMODEW>() as u16, ..Default::default() };
        if !EnumDisplaySettingsW(PCWSTR(desc.DeviceName.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode).as_bool() {
            return 0.0;
        }
        // (0 and 1 name the screen's default rate.)
        if mode.dmDisplayFrequency > 1 { f64::from(mode.dmDisplayFrequency) } else { 0.0 }
    }
}

/// How many frames to generate to each of the title's, at most `most`,
/// with `now` generated so far: the largest count whose shown rate (the
/// title's rate times the count and one) stays at or below `refresh`,
/// where the title's frames take `interval`. A count in use is kept while
/// the rate is within a few hundredths of fitting, so one that fits
/// exactly does not come and go with the frame time's noise; and the
/// refresh rate is a whole number that may be a little under the screen's
/// own (59 for 59.94).
fn fitting(most: u32, now: u32, refresh: f64, interval: Duration) -> u32 {
    if refresh <= 0.0 {
        return most;
    }
    // How many of the screen's frames go into one of the title's.
    let room = refresh * interval.as_secs_f64();
    let mut count = now.min(most);
    while count > 0 && room * 1.06 < f64::from(count + 1) {
        count -= 1;
    }
    while count < most && room * 1.02 >= f64::from(count + 2) {
        count += 1;
    }
    count
}

impl Presenting {
    /// Made when frame generation goes on: the pacer is started.
    fn new(swap_chain: &IDXGISwapChain3) -> Result<Presenting, String> {
        let most = offered()?;
        let pace = Arc::new(Pace::new().ok_or("no events or timer for the pacer")?);
        let pacer = std::thread::Builder::new()
            .name("larp-frame-pacer".into())
            .spawn({
                let pace = pace.clone();
                move || pacer(&pace)
            })
            .map_err(|e| format!("no pacer thread ({e})"))?;
        Ok(Presenting {
            swap_chain: None,
            window: ([0, 0], DXGI_FORMAT(0)),
            refresh: refresh_of(swap_chain),
            most,
            lists: Vec::new(),
            shows: Vec::new(),
            written: 0,
            pictures: None,
            feature: None,
            refused: None,
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::ZERO,
            steps: [Duration::ZERO; STEPS],
            stepped: 0,
            each: 0,
            earlier: None,
            anew: true,
            failures: 0,
            anchor: None,
            generation: Duration::ZERO,
            pace,
            pacer: Some(pacer),
        })
    }

    /// The title's frame time, which the count is taken from: the middle
    /// one of the last times between its presents, so that one long frame
    /// (a hitch, the frame the feature is made in) does not raise the count
    /// past what the screen shows. None until [`MEASURED`] were measured:
    /// nothing is generated by a guess.
    fn steady(&self) -> Option<Duration> {
        if self.stepped < MEASURED {
            return None;
        }
        let mut steps = self.steps;
        let steps = &mut steps[..self.stepped.min(STEPS)];
        steps.sort_unstable();
        Some(steps[steps.len() / 2])
    }

    /// A list of ours whose last submission has finished, or a new one: its
    /// place in `lists`.
    fn list(&mut self, host: &Host) -> Option<usize> {
        let finished = crate::host::finished();
        if let Some(i) = self.lists.iter().position(|(_, flown)| *flown <= finished) {
            return Some(i);
        }
        let list = host.new_list().ok()?;
        list.close();
        self.lists.push((list, 0));
        Some(self.lists.len() - 1)
    }

    /// [`Self::list`] for the swap chain's own queue: a list whose last run
    /// there has finished, or a new one; its place in `shows`.
    fn show_list(&mut self, host: &Host, queue: &crate::present_queue::PresentQueue) -> Option<usize> {
        let finished = queue.completed();
        if let Some(i) = self.shows.iter().position(|(_, sent)| *sent <= finished) {
            return Some(i);
        }
        let list = host.new_list().ok()?;
        list.close();
        self.shows.push((list, 0));
        Some(self.shows.len() - 1)
    }

    /// Shows one of our pictures: copied into the swap chain's buffer on a
    /// list of ours, with the layer's panels over it, then presented. The
    /// graphics fence's value behind the list, if it was sent; with the
    /// swap chain on a queue of its own (`crate::present_queue`) the list
    /// runs there, and the value is the one behind what wrote the picture.
    fn show(&mut self, host: &Host, shown: Shown) -> Option<u64> {
        let pictures = self.pictures.clone()?;
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => pictures.generated.get(i)?,
        };
        let swap_chain = self.swap_chain.clone()?;
        // SAFETY: our swap chain.
        let back = unsafe { swap_chain.GetBuffer::<ID3D12Resource>(swap_chain.GetCurrentBackBufferIndex()) }.ok()?;
        let ([width, height], format) = self.window;
        let queue = crate::present_queue::get();
        let i = match queue {
            Some(queue) => self.show_list(host, queue)?,
            None => self.list(host)?,
        };
        let own = if queue.is_some() { &self.shows[i].0 } else { &self.lists[i].0 };
        own.reset();
        let list = own.own();
        let mut state = D3D12_RESOURCE_STATE_PRESENT;
        let mut to = |next: D3D12_RESOURCE_STATES| {
            if state != next {
                // SAFETY: an open list of ours and the swap chain's current
                // buffer, in the state the list left it in.
                unsafe { list.ResourceBarrier(&[transition(&back, state, next)]) };
                state = next;
            }
        };
        to(D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: an open list of ours, the swap chain's current buffer and
        // a picture of ours of its size and format, in its state of rest.
        unsafe { list.CopyResource(&back, source) };
        // The performance panel, drawn over the picture (F9).
        if crate::hud::shown() {
            to(D3D12_RESOURCE_STATE_RENDER_TARGET);
            crate::hud::output(width, height);
            crate::overlay::record_hud(host, list, &back, format, width, height);
            let_go_of_target(host);
        }
        // The layer's panel over the picture, if one shows.
        if crate::overlay::shown() {
            to(D3D12_RESOURCE_STATE_COPY_DEST);
            crate::overlay::record(host, list, &back, format, width, height);
        }
        to(D3D12_RESOURCE_STATE_PRESENT);
        // Until the list is reset, which is after it has run.
        own.hold(Box::new(pictures.clone()));
        own.close();
        if let Some(queue) = queue {
            // Behind what wrote the picture, and behind nothing the title
            // sent after: the picture reaches the window at its time.
            let written = self.written;
            self.shows[i].1 = queue.present(Some((host.graphics_fence(), written)), Some(own.own()), &swap_chain);
            return Some(written);
        }
        let (number, fence) = host.fly_own(own, std::iter::empty());
        self.lists[i].1 = number;
        host.present_in_turn(&swap_chain);
        Some(fence)
    }

    /// The title's next frame is here: of what still waits of its last,
    /// the generated pictures are let go, and its own picture is shown
    /// now. Whether it was.
    fn catch_up(&mut self, host: &Host) -> bool {
        self.anchor = None;
        let kept = self.waiting.iter().any(|(_, shown)| *shown == Shown::Kept);
        self.waiting.clear();
        kept && self.show(host, Shown::Kept).is_some()
    }

    /// Nothing is generated to this frame, which the caller presents as it
    /// is, behind the last frame's own picture if that still waits (shown
    /// now, [`Self::catch_up`]); the next generation starts anew. False.
    fn aside(&mut self, host: &Host) -> bool {
        self.catch_up(host);
        self.let_go()
    }

    /// What waits to be shown is let go, and the next generation starts
    /// anew. False.
    fn let_go(&mut self) -> bool {
        self.waiting.clear();
        self.anchor = None;
        self.anew = true;
        self.earlier = None;
        false
    }

    /// Our pictures for a window of this size and format, with room for
    /// `count` generated ones, and with the two the interface's planes
    /// need (`apart`).
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, apart: bool) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        if let Some(p) =
            self.pictures.as_ref().filter(|p| p.made_for == key && p.generated.len() == count && p.apart.is_some() == apart)
        {
            return Some(p.clone());
        }
        let of = |format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let desc = |flags: D3D12_RESOURCE_FLAGS| of(format, flags);
        let drawn = desc(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let written = desc(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let interface = of(interface_format(format), D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let made = Arc::new(Pictures {
            kept: texture(&drawn, PICTURE_REST)?,
            generated: (0..count).map(|_| texture(&written, PICTURE_REST)).collect::<Option<Vec<_>>>()?,
            apart: if apart {
                Some((texture(&desc(D3D12_RESOURCE_FLAG_NONE), INPUT_REST)?, texture(&interface, INPUT_REST)?))
            } else {
                None
            },
            made_for: key,
        });
        // (The ones before go once the lists that name them are reset.)
        self.pictures = Some(made.clone());
        Some(made)
    }

    /// The pacer's next step: pictures whose time has come are shown, and
    /// what it waits for then comes back.
    fn next(&mut self, host: &Host) -> Next {
        loop {
            if let Some(mut a) = self.anchor.take() {
                let now = Instant::now();
                let done = host.graphics_done();
                let most = anchor_wait_cap(self.interval, self.each);
                if crate::present_queue::get().is_some() {
                    // On the swap chain's own queue a picture goes to the
                    // window when it is sent and made, not a lag later:
                    // what waits keeps its steps from when the first was
                    // made, and is not sent before (the title's next
                    // present lets it go, [`Self::catch_up`]).
                    if done < a.made {
                        self.anchor = Some(a);
                        return Next::Made(a.made, now + most.max(Duration::from_millis(1)));
                    }
                    let shift = now.saturating_duration_since(a.since);
                    for (at, _) in &mut self.waiting {
                        *at += shift;
                    }
                    continue;
                }
                // Seen just now: the card may have run it a while ago.
                let mut seen_now = false;
                if a.title_done.is_none() && done >= a.title {
                    a.title_done = Some(now);
                    seen_now = true;
                }
                let mut shift = None;
                if done >= a.made {
                    if let Some(title_done) = a.title_done.filter(|_| !seen_now) {
                        let took = now.saturating_duration_since(title_done);
                        self.generation =
                            if self.generation.is_zero() { took } else { (self.generation * 3 + took) / 4 };
                        shift = Some(took);
                    } else {
                        shift = Some(self.generation);
                    }
                } else if now >= a.since + most {
                    // Not made by the cap: by the estimate, and not waited
                    // for any longer.
                    shift = Some(self.generation);
                }
                let Some(shift) = shift else {
                    let fence = if a.title_done.is_none() { a.title } else { a.made };
                    self.anchor = Some(a);
                    return Next::Made(fence, a.since + most);
                };
                // What waits keeps its steps from here.
                let shift = shift.min(most);
                for (at, _) in &mut self.waiting {
                    *at += shift;
                }
            }
            let Some(&(at, _)) = self.waiting.front() else { return Next::Idle };
            let now = Instant::now();
            if at > now {
                return Next::Until(at);
            }
            if let Some(shown) = take_due(&mut self.waiting, now) {
                self.show(host, shown);
            }
        }
    }
}

/// This thread's render target slot (`Host::rtv`) holds the texture it
/// last made a view of until it makes another: here a view of nothing, so
/// that neither a buffer of the swap chain (which is made again only with
/// no reference to its buffers left) nor a picture of ours let go stays
/// held by a thread that draws nothing else.
fn let_go_of_target(host: &Host) {
    let nothing = D3D12_RENDER_TARGET_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    host.rtv(0, None, Some(&nothing));
}

/// Makes NGX's feature for `made` on `list`.
fn make_ngx(list: &ID3D12GraphicsCommandList, made: Made) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!("DLSS frame generation: no parameter map ({result:#x})");
        return None;
    }
    let map = Map { params };
    let picture = made.picture;
    crate::dlss::own_resources(&map);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", made.render[0]);
    map.set_u32(c"DLSSG.InternalHeight", made.render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    // The interface is put back over a generated frame by the feature,
    // from `DLSSG.HUDLess` and `DLSSG.UI`, where the evaluations have them.
    map.set_u32(c"DLSSG.UserInterfaceRecompositionEnabled", u32::from(made.apart));
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", made.render[0], made.render[1]),
            "DLSS frame generation: the feature could not be made ({result:#x}); the title's frames are presented as they are"
        );
        // `FeatureNotSupported`, `FeatureNotFound`: at no size or format.
        if matches!(result, 0xBAD0_0001 | 0xBAD0_0004) {
            give_up(format_args!("NGX would not make the feature ({result:#x})"));
        }
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize, made_for: made })
}

/// A feature made off the presenting thread ([`feature_ahead`]).
enum Ahead {
    Making,
    Made(Arc<NgxFeature>),
    /// NGX would not make it.
    Refused(Made),
    /// Frame generation went off while one was being made: it is let go
    /// when it is there.
    Cancelled,
}

static AHEAD: Mutex<Option<Ahead>> = Mutex::new(None);

/// The longest the card is waited for to run the list a feature is made on.
const AHEAD_WAIT: Duration = Duration::from_secs(20);

/// The feature for `wanted` once it has been made. Until then its making is
/// begun, on a thread and a list of its own, unless one is under way:
/// NGX's creation takes long enough that the title's present, which made
/// the feature on its own list, stood for it. `Err(true)`: NGX refused it.
fn feature_ahead(wanted: Made) -> Result<Arc<NgxFeature>, bool> {
    let mut ahead = held(&AHEAD);
    let stale = match ahead.take() {
        Some(Ahead::Made(feature)) if feature.made_for == wanted => return Ok(feature),
        Some(Ahead::Refused(made)) if made == wanted => return Err(true),
        Some(under_way @ (Ahead::Making | Ahead::Cancelled)) => {
            *ahead = Some(under_way);
            return Err(false);
        }
        // One made or refused for sizes no longer asked.
        stale => stale,
    };
    *ahead = Some(Ahead::Making);
    drop(ahead);
    drop(stale);
    let spawned = std::thread::Builder::new().name("larp-fg-make".into()).spawn(move || {
        let feature = made_on_own_list(wanted);
        let mut ahead = held(&AHEAD);
        let cancelled = matches!(*ahead, Some(Ahead::Cancelled));
        *ahead = match &feature {
            _ if cancelled => None,
            Some(feature) => Some(Ahead::Made(feature.clone())),
            None => Some(Ahead::Refused(wanted)),
        };
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "DLSS frame generation: no thread to make the feature on");
        *held(&AHEAD) = Some(Ahead::Refused(wanted));
    }
    Err(false)
}

/// Makes the feature for `made` on a list of its own and waits until the
/// card has run it.
fn made_on_own_list(made: Made) -> Option<Arc<NgxFeature>> {
    let host = crate::host::host()?;
    let own = host.new_list().ok()?;
    let feature = make_ngx(own.own(), made);
    own.close();
    let (number, _) = host.fly_own(&own, std::iter::empty());
    let began = Instant::now();
    while crate::host::finished() < number {
        if began.elapsed() > AHEAD_WAIT {
            tracing::warn!("DLSS frame generation: the list the feature was made on did not run in {AHEAD_WAIT:?}");
            // Neither may go while the list may still run.
            std::mem::forget((own, feature));
            return None;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    feature.map(Arc::new)
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let scale = |v: f32| if v.is_finite() && v != 0.0 { v } else { 1.0 };
    let (hudless, interface) = match &e.pictures.apart {
        Some((hudless, interface)) => (hudless.as_raw(), interface.as_raw()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(c"DLSSG.HUDLess", hudless);
    map.set_resource(c"DLSSG.UI", interface);
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The jitter as the upscaler is given it, in render pixels, as
    // `DLSSG.MvecScale` is the scale to pixels. (Given in clip space, about
    // a thousandth of that, the feature took jittered frames as unjittered,
    // and thin, bright edges shimmered in generated frames.)
    let jitter = inputs.jitter.map(|v| if v.is_finite() { v } else { 0.0 });
    map.set_f32(c"DLSSG.JitterOffsetX", jitter[0]);
    map.set_f32(c"DLSSG.JitterOffsetY", jitter[1]);
    map.set_f32(c"DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    // (The feature takes a reset at a frame's first evaluation only.)
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// A plane the title presents over its picture: its host copy and the
/// format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT, u32, u32);

/// Frame generation goes off: the pacer ends, our lists are waited for,
/// and everything of ours is released.
fn stop(mut old: Presenting) {
    old.pace.wake();
    if let Some(pacer) = old.pacer.take() {
        let _ = pacer.join();
    }
    // A feature made ahead and not taken goes; one still being made goes
    // when it is there.
    let ahead = {
        let mut ahead = held(&AHEAD);
        match ahead.take() {
            Some(Ahead::Making | Ahead::Cancelled) => {
                *ahead = Some(Ahead::Cancelled);
                None
            }
            made => made,
        }
    };
    drop(ahead);
    // Every list of ours has run: nothing names our textures or the feature.
    crate::host::settle_now();
    crate::present_queue::idle();
    drop(old);
    if let Some(host) = crate::host::host() {
        let_go_of_target(host);
    }
    *held(&HANDED) = None;
    *held(&COPIES) = None;
}

/// The title presents `shown` (a title texture's host copy, of the
/// window's size if `whole`) with the planes `over` it, in a window of
/// `window` whose swap chain has `format`, which fits `shown`. True: its
/// picture is shown by us, after the frames generated before it. False:
/// the caller presents it as it always did, and nothing of ours waits to be
/// shown.
#[cold]
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    window: [u32; 2],
    format: DXGI_FORMAT,
    whole: bool,
) -> bool {
    let asked = ASKED.load(SeqCst);
    let mut presenting = held(&PRESENTING);
    if asked == 0 || GAVE_UP.load(SeqCst) {
        let old = presenting.take();
        drop(presenting);
        if let Some(old) = old {
            stop(old);
            tracing::info!("DLSS frame generation: off; the title's frames are presented as they are");
        }
        // Off: the two tests of the bit are all that is left. (A count
        // asked for meanwhile sets it again.)
        EXTRAS.fetch_and(!EXTRA_FRAMES, SeqCst);
        if ASKED.load(SeqCst) != 0 && !GAVE_UP.load(SeqCst) {
            EXTRAS.fetch_or(EXTRA_FRAMES, SeqCst);
        }
        return false;
    }
    if presenting.is_none() {
        match Presenting::new(swap_chain) {
            Ok(made) => {
                tracing::info!(
                    refresh = made.refresh,
                    "DLSS frame generation: on, up to {} generated to each frame of the title ({}x)",
                    asked.min(made.most),
                    asked.min(made.most) + 1
                );
                // Of frames before it was on, and maybe of one long before.
                *held(&HANDED) = None;
                *presenting = Some(made);
            }
            Err(why) => {
                give_up(format_args!("{why}"));
                return false;
            }
        }
    }
    let Some(p) = presenting.as_mut() else { return false };
    if p.swap_chain.as_ref() != Some(swap_chain) {
        p.swap_chain = Some(swap_chain.clone());
    }
    let now = Instant::now();
    let step = p.last.replace(now).map(|last| now.duration_since(last));
    if let Some(step) = step {
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps. (The first one measured is
        // all there is.)
        let clamped = clamp_step(step);
        p.interval = if p.interval.is_zero() { clamped } else { (p.interval + clamped) / 2 };
        if step <= HALT {
            p.steps[p.stepped % STEPS] = clamped;
            p.stepped += 1;
        }
    }
    let inputs = held(&HANDED).take();
    // No dispatch came with this frame (a menu, a loading screen), or the
    // frame before it is long ago, or frames come too slowly, or their time
    // is not measured yet.
    let Some(inputs) = inputs else { return p.aside(host) };
    if step.is_none_or(|step| step > HALT) || p.interval > SLOWEST {
        return p.aside(host);
    }
    let Some(steady) = p.steady() else { return p.aside(host) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "DLSS frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once)"
            );
        }
        return p.aside(host);
    };
    let most = asked.min(p.most);
    let each = fitting(most, p.each, p.refresh, steady);
    if each != p.each {
        // The feature is told the count with each evaluation; with another
        // count its next evaluation starts anew.
        p.each = each;
        p.anew = true;
    }
    if each == 0 {
        return p.aside(host);
    }
    let wanted = Made { picture: (window[0], window[1], format.0), render: inputs.render, apart: !over.is_empty() };
    if p.refused == Some(wanted) {
        return p.aside(host);
    }
    // The feature is made off this thread ([`feature_ahead`]); until it is
    // there the title's frames are presented as they are.
    if !p.feature.as_ref().is_some_and(|f| f.made_for == wanted) {
        match feature_ahead(wanted) {
            Ok(feature) => p.feature = Some(feature),
            Err(refused) => {
                if refused {
                    p.refused = Some(wanted);
                }
                return p.aside(host);
            }
        }
    }
    // What still waits is shown from the pictures it was made in, before
    // they are written or made again. (The window is the one they were made
    // for: a change of it let them go, [`before_resize`].)
    p.window = (window, format);
    let late = p.catch_up(host);
    // (As many generated ones as are asked for, whatever the count is now:
    // none is made in play when the count follows the frame rate.)
    let Some(pictures) = p.pictures_for(window, format, most as usize, !over.is_empty()) else {
        give_up(format_args!("no textures for the generated frames"));
        return p.aside(host);
    };
    let Some(i) = p.list(host) else {
        give_up(format_args!("no host list"));
        return p.aside(host);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    let feature = p.feature.clone().filter(|f| f.made_for == wanted);
    let mut failed: Option<u32> = None;
    let own = &p.lists[i].0;
    own.reset();
    let list = own.own();
    let kept = &pictures.kept;
    let mut state = PICTURE_REST;
    let mut to = |next: D3D12_RESOURCE_STATES| {
        if state != next {
            // SAFETY: an open list of ours and our picture, in the state
            // the list left it in.
            unsafe { list.ResourceBarrier(&[transition(kept, state, next)]) };
            state = next;
        }
    };
    // SAFETY: an open list of ours; the title's planes, bracketed to the
    // layouts the copy and the draws read them in; textures of ours, each
    // taken from its state of rest and back to it.
    unsafe {
        let reads = if whole { crate::barriers::ACCESS_COPY_SOURCE } else { crate::barriers::ACCESS_SHADER_RESOURCE };
        let (mut read, mut unread) = (Vec::new(), Vec::new());
        crate::barriers::bracket_into(shown, reads, &mut read, &mut unread);
        for plane in over {
            crate::barriers::bracket_into(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE, &mut read, &mut unread);
        }
        crate::barriers::record_textures7(&own.list7(), &read);
        // The title's picture at the window's size.
        if whole {
            to(D3D12_RESOURCE_STATE_COPY_DEST);
            list.CopyResource(kept, &shown.texture);
        } else {
            to(D3D12_RESOURCE_STATE_RENDER_TARGET);
            crate::planes::record(host, list, kept, window, format, &shown.texture, format, false);
        }
        if let Some((hudless, interface)) = &pictures.apart {
            // The picture without the interface is that; the interface is
            // the title's planes over nothing, in a format of its own; and
            // the frame the feature generates to, which is also shown, is
            // the planes blended over the picture as the plain present
            // blends them, not by way of the interface's texture.
            to(D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.ResourceBarrier(&[
                transition(hudless, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(interface, INPUT_REST, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
            list.CopyResource(hudless, kept);
            list.ClearRenderTargetView(host.rtv(0, Some(interface), None), &[0.0; 4], None);
            for plane in over {
                crate::planes::record(host, list, interface, window, interface_format(format), &plane.0.texture, plane.1, true);
            }
            list.ResourceBarrier(&[
                transition(hudless, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
                transition(interface, D3D12_RESOURCE_STATE_RENDER_TARGET, INPUT_REST),
            ]);
            to(D3D12_RESOURCE_STATE_RENDER_TARGET);
            for plane in over {
                crate::planes::record(host, list, kept, window, format, &plane.0.texture, plane.1, true);
            }
        }
        crate::barriers::record_textures7(&own.list7(), &unread);
        if let Some(feature) = &feature {
            to(INPUT_REST);
            let to_write: Vec<_> = pictures
                .generated
                .iter()
                .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                .collect();
            list.ResourceBarrier(&to_write);
            let evaluation = Evaluation {
                feature,
                pictures: &pictures,
                inputs: &inputs,
                view: &view,
                clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                reset,
                count: each,
            };
            for index in 1..=each {
                let result = evaluate(list, &evaluation, index);
                if !succeeded(result) {
                    failed = Some(result);
                    break;
                }
            }
            let to_show: Vec<_> = pictures
                .generated
                .iter()
                .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                .collect();
            list.ResourceBarrier(&to_show);
        }
        to(PICTURE_REST);
    }
    // Until the list is reset, which is after it has run.
    own.hold(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone())));
    own.close();
    // As before the present's own copy: what nothing names any more is let go.
    host.sweep(true);
    let textures = std::iter::once(std::ptr::from_ref(shown) as usize)
        .chain(over.iter().map(|plane| std::ptr::from_ref(plane.0) as usize));
    // The copies were written on the compute queue: the evaluation waits
    // for what was sent to it (their list was, before its inputs came here).
    if inputs.queue == crate::queues::COMPUTE {
        host.behind_compute();
    }
    // The list writes the pictures, which a list sent to the swap chain's
    // own queue may still read.
    host.behind_presents();
    let (number, read_until) = host.fly_own(own, textures);
    // The list that makes the frame's pictures is sent: its submission ends
    // here, and the first picture shown from now is its present
    // (`crate::reflex`); the last frame's picture, shown above where it
    // still waited, was not.
    crate::reflex::submit_end();
    p.lists[i].1 = number;
    p.written = read_until;
    READ_UNTIL.fetch_max(read_until, SeqCst);
    if feature.is_none() || failed.is_some() {
        if let Some(result) = failed {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::error!(
                    "DLSS frame generation: an evaluation returned {result:#x}; the frame is presented as it is (said once)"
                );
            }
            p.failures += 1;
            if p.failures >= FAILURES_TO_GIVE_UP {
                give_up(format_args!("{FAILURES_TO_GIVE_UP} evaluations failed in a row, the last with {result:#x}"));
            }
        }
        p.anew = true;
        p.earlier = None;
        // The title's picture as our list put it together.
        p.show(host, Shown::Kept);
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    if late {
        // The last frame's own picture went to the window just now: this
        // frame's pictures all wait, at even steps up to the next present.
        let step = p.interval / (each + 2);
        for k in 0..each {
            p.waiting.push_back((now + step * (k + 1), Shown::Generated(k as usize)));
        }
        p.waiting.push_back((now + step * (each + 1), Shown::Kept));
    } else {
        p.anchor = p
            .show(host, Shown::Generated(0))
            .map(|made| Anchor { title: read_until - 1, made, since: now, title_done: None });
        let step = p.interval / (each + 1);
        for k in 1..each {
            p.waiting.push_back((now + step * k, Shown::Generated(k as usize)));
        }
        p.waiting.push_back((now + step * each, Shown::Kept));
    }
    p.pace.wake();
    true
}

/// The swap chain's buffers are about to be made again (or the swap chain
/// itself): what waits to be shown is let go, the swap chain is let go of,
/// and the next generation starts anew. The caller waits for every list
/// sent before it touches the buffers.
#[cold]
pub(crate) fn before_resize() {
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return };
    p.let_go();
    p.swap_chain = None;
}

/// A step of the title's that counts toward its frame time: a halt does
/// not stretch the steps of the frames after it.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), HALT)
}

/// The longest the pictures that wait are held for the frame's first to be
/// made: a little less than one step, so the title's own picture is still
/// shown before its next present.
fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// The thread that shows the pictures that wait, each at its time; it ends
/// when frame generation goes off ([`stop`]).
fn pacer(pace: &Pace) {
    crate::host::frame_priority();
    let Some(host) = crate::host::host() else { return };
    loop {
        let next = {
            let mut presenting = held(&PRESENTING);
            let Some(p) = presenting.as_mut() else { return };
            p.next(host)
        };
        match next {
            Next::Idle => pace.wait(None, false),
            Next::Until(at) => pace.wait(Some(at), false),
            Next::Made(value, until) => {
                // SAFETY: the host's fence and our event.
                let _ = unsafe { host.graphics_fence().SetEventOnCompletion(value, pace.made) };
                pace.wait(Some(until), true);
            }
        }
    }
}
