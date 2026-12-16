//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The submission begins where the title's submit thread begins a frame
//!   (the origin event, [`crate::frame`]) and ends where the list that
//!   makes the picture to show has been sent to the card
//!   ([`submit_end`]); the present's markers stand around the swap chain's
//!   `Present` alone ([`present_start`]), the first one after that. With
//!   frame generation that is the first picture shown of the frame,
//!   whichever thread shows it; the pictures the pacer shows after it carry
//!   no markers.
//!
//! A frame's present takes a number of its own, carried from the render
//! thread to the present:
//!
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): a new
//!   number joins a queue in the items' order.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes.
//!
//! The calls are NVAPI's (`nvapi64.dll`), the driver's own.
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so NVAPI is first called where
//! the host device is sure to be there, and is not loaded at all while the
//! mode stays off.
//!
//! Off is what the settings ask for unless told otherwise: while the card
//! is the limit, the driver's sleep cost 3 to 6 fps in the downtown
//! benchmark on the owner's PC (44.9 to 48.4 fps on against 50.8 off).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use windows::core::Interface;

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);

/// A structure's version word: its size, and version 1 above it.
const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

struct Api {
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or none where NVAPI cannot be loaded; looked for when the
/// mode is first asked to be on.
static API: OnceLock<Option<Api>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first), and whether the driver has the mode on.
static WANTED: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// The mode asked for, by name (for the performance panel, `crate::hud`).
pub(crate) fn asked_name() -> &'static str {
    match wanted_now() {
        1 => "on",
        2 => "boost",
        _ => "off",
    }
}

/// The calls while the mode is on. A change of what is asked for is given
/// to the driver first.
/// The mode asked for; at least on while frame generation is (each
/// generated frame adds a frame of latency, which Reflex's shorter queue
/// takes back, as NVIDIA requires of frame generation).
fn wanted_now() -> u8 {
    if TRIPPED.load(Relaxed) {
        return Mode::Off as u8;
    }
    let wanted = WANTED.load(Relaxed);
    if wanted == Mode::Off as u8 && crate::dlssfg::asked() { Mode::On as u8 } else { wanted }
}

fn api() -> Option<&'static Api> {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        give(wanted);
    }
    if ACTIVE.load(Relaxed) { API.get()?.as_ref() } else { None }
}

/// Gives the mode asked for to the driver: one thread at a time.
#[cold]
fn give(wanted: u8) {
    static GIVING: Mutex<()> = Mutex::new(());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if GIVEN.load(Relaxed) == wanted {
        return;
    }
    let on = wanted != Mode::Off as u8;
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { API.get_or_init(load).as_ref() } else { API.get().and_then(Option::as_ref) };
    let active = match api {
        None => false,
        Some(api) => {
            let boost = wanted == Mode::Boost as u8;
            let mut mode = SleepMode {
                version: version::<SleepMode>(),
                low_latency: u8::from(on),
                boost: u8::from(boost),
                minimum_interval_us: 0,
                use_markers: 1,
                use_min_queue_time: 0,
                reserved: [0; 30],
            };
            // SAFETY: the host device and a structure of the version it
            // names. The mode is the device's: a swap chain made later
            // takes it.
            let status = unsafe { (api.set_sleep_mode)(api.device as *mut c_void, &mut mode) };
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else {
                on
            }
        }
    };
    // The frames numbered so far were begun under the mode of before: none
    // of their markers goes to the driver under this one ([`mark`]).
    STALE.store(LAST.load(Relaxed), Relaxed);
    ACTIVE.store(active, Relaxed);
    GIVEN.store(wanted, Relaxed);
}

fn load() -> Option<Api> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let host = crate::host::host()?;
    let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
    // SAFETY: a terminated name.
    let module = unsafe { LoadLibraryW(name.as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: a loaded module and a terminated name.
    let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }?;
    // SAFETY: NVAPI's one export, which takes a function's number and
    // returns the function or null.
    let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
    let find = |id: u32| {
        // SAFETY: as above.
        let f = unsafe { query(id) };
        (!f.is_null()).then_some(f)
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (initialize, set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(find(INITIALIZE)?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP)?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
            )?),
        )
    };
    // SAFETY: NVAPI's initialisation, which takes nothing.
    let status = unsafe { initialize() };
    if status != 0 {
        return None;
    }
    Some(Api { device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker })
}

/// The counter the frames' numbers come from (the first is 1).
static LAST: AtomicU64 = AtomicU64::new(0);

fn number() -> u64 {
    LAST.fetch_add(1, Relaxed) + 1
}

/// The frame of the tick being run (only the update thread ticks), and the
/// last one whose heaps flipped.
static TICK: AtomicU64 = AtomicU64::new(0);

/// Frames whose token item the render thread has posted and the submit
/// thread has not run, oldest first, and the frame the submit thread is in.
#[derive(Default)]
struct Submitting {
    posted: VecDeque<u64>,
    current: Option<u64>,
}

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

fn submitting() -> std::sync::MutexGuard<'static, Submitting> {
    static SUBMITTING: OnceLock<Mutex<Submitting>> = OnceLock::new();
    SUBMITTING.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// The last frame numbered when the mode was last given to the driver
/// ([`give`]): a frame up to it has no more markers.
static STALE: AtomicU64 = AtomicU64::new(0);

/// The frame whose submission has ended and whose present has not begun
/// ([`submit_end`], [`present_start`]); 0 for none.
static TO_PRESENT: AtomicU64 = AtomicU64::new(0);

fn mark(api: &Api, frame: u64, kind: Kind) {
    if frame <= STALE.load(Relaxed) {
        return;
    }
    let mut marker = Marker { version: version::<Marker>(), frame, kind: kind as u32, reserved0: 0, reserved: [0; 56] };
    // SAFETY: the host device and a structure of the version it names.
    unsafe { (api.marker)(api.device as *mut c_void, &mut marker) };
}

/// A driver's sleep longer than this is one that held the frames.
const SLEEP_LONG: std::time::Duration = std::time::Duration::from_millis(250);
/// So many long sleeps in a row turn the mode off for the rest of the run.
const SLEEPS_LONG: u32 = 3;
/// The long sleeps in a row so far (only the update thread sleeps), and whether they turned
/// the mode off ([`wanted_now`] then answers off, whatever is asked).
static LONG_RUN: AtomicU32 = AtomicU32::new(0);
static TRIPPED: AtomicBool = AtomicBool::new(false);

/// The title's update thread is about to run a game tick: the driver's
/// sleep, then the simulation of a new frame begins.
///
/// The sleep is the driver's to end. One that does not (after a switch away from the window, a
/// mode change, a driver fault) holds every tick: the game runs at under 4 frames a second
/// with nothing in the layer to end it. Three sleeps in a row over 250 ms turn the low latency
/// mode off for the rest of the run.
pub fn tick_begin() {
    let Some(api) = api() else { return };
    let frame = number();
    let before = std::time::Instant::now();
    // SAFETY: the host device.
    unsafe { (api.sleep)(api.device as *mut c_void) };
    if before.elapsed() <= SLEEP_LONG {
        LONG_RUN.store(0, Relaxed);
    } else if LONG_RUN.fetch_add(1, Relaxed) + 1 >= SLEEPS_LONG && !TRIPPED.swap(true, Relaxed) {
        tracing::warn!(
            "Reflex: the driver's sleep before the game tick lasted over {} ms {SLEEPS_LONG} times in a row; the low \
             latency mode is off for the rest of the run",
            SLEEP_LONG.as_millis()
        );
    }
    TICK.store(frame, Relaxed);
    mark(api, frame, Kind::SimulationStart);
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    let frame = TICK.swap(0, Relaxed);
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::SimulationEnd);
    }
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own.
pub fn frame_posted(token: u64) {
    if token != 0 || !ACTIVE.load(Relaxed) {
        return;
    }
    let frame = number();
    let mut submitting = submitting();
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own.
pub(crate) fn submit_begin() {
    let Some(api) = api() else { return };
    let frame = {
        let mut submitting = submitting();
        let frame = submitting.posted.pop_front().unwrap_or_else(number);
        submitting.current = Some(frame);
        frame
    };
    mark(api, frame, Kind::SubmitStart);
}

/// The list that makes the picture the title presents has been sent to
/// the card: the frame's submission ends, and the swap chain's next
/// `Present` is the frame's ([`present_start`]). Before, both markers stood
/// ahead of the layer's whole present, which records that list and sends
/// it: the driver saw a submission that ended before its last list was
/// there and a present that held recording and sending.
pub(crate) fn submit_end() {
    let Some(api) = api() else { return };
    let frame = submitting().current.take().unwrap_or_else(number);
    mark(api, frame, Kind::SubmitEnd);
    TO_PRESENT.store(frame, Relaxed);
}

/// The title's present has returned: a frame whose submission was not
/// ended on the way (no picture was sent: no window, or none it could be
/// shown in) ends here, with no present.
pub(crate) fn frame_presented() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let open = submitting().current.take();
    if let Some(frame) = open
        && let Some(api) = api()
    {
        mark(api, frame, Kind::SubmitEnd);
    }
}

/// The swap chain is about to be presented, by any thread: the frame whose
/// present this is, for [`present_end`]; 0 for a present that is no frame's
/// first (a picture of frame generation's pacer) and without the mode.
pub(crate) fn present_start() -> u64 {
    if TO_PRESENT.load(Relaxed) == 0 {
        return 0;
    }
    let frame = TO_PRESENT.swap(0, Relaxed);
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::PresentStart);
    }
    frame
}

/// The present [`present_start`] opened has been made.
pub(crate) fn present_end(frame: u64) {
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::PresentEnd);
    }
}
