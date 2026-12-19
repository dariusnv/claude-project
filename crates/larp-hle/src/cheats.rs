//! The F1-F5 keys, in place of a mod menu's options:
//!
//! - F1: god mode, on and off: the player can't be hurt.
//! - F2: ignored by everyone and the police, on and off; while it is on the
//!   wanted level is held at none (the cap at 0, any level cleared).
//! - F3: the vehicle the player is in repaired once (body, engine, fuel
//!   tank, tyres, windows) and washed.
//! - F4: the wanted level cleared once.
//! - F5: the player, with the vehicle they are in, taken to the map's
//!   waypoint and put on the ground there.
//!
//! Each press shows a short note over the game (`larp_gpu::overlay::note`),
//! the toggles with their new state.
//!
//! The work is done with the title's own script natives, called on one of
//! its script threads, the way a script does (and as ViceHook's plugins do):
//! many of a ped's and a player's states are kept per script thread, and
//! the natives expect one to be current. The way in is the end of
//! `PLAYER_PED_ID`'s handler, which nearly every script calls on every frame
//! (`larp_game::hooks::Cheats`): while work waits, its last jump is aimed at
//! [`tail`], which does what the jump did and then the work, at most once a
//! frame, on one script thread and only when the title's own code called the
//! handler; once nothing waits the jump is aimed back.
//! So while no key has been pressed and no toggle is on, nothing of this
//! runs but the poll of the five keys with the others (`modules::gameinput`)
//! and, once a second, the player's place read for the frame log's record
//! (asked by its thread, `larp_gpu::perf::asks_for_place`): the jump aimed
//! at [`tail`] for one frame, five natives called, the jump aimed back.
//! While god mode or the ignore toggle is on, they are applied again every
//! half second, because the title's own scripts set those states back.
//!
//! The natives and how they are used are Kerosene's (ACDevkit/Kerosene@ba9169a,
//! MIT: `src/player.cpp` god mode, Everyone Ignores You, Police Ignore You
//! and Never Wanted, `src/vehicles.cpp` Instant Repair, `src/vehshop.cpp`
//! Fix Tires, `src/teleport.cpp` the landing, `src/game.cpp` the ground
//! probe), written again here; the handlers are found as ViceHook finds
//! them (0x000NULL/vicehook@baeb45c, MIT, `src/core.cpp`), and its notes
//! on script threads and the cells of arguments are followed.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The natives used, in the order of [`IDS`].
#[derive(Clone, Copy)]
enum N {
    PlayerIndex,
    PlayerPed,
    ThisThread,
    FrameCount,
    Invincible,
    CanBeDamaged,
    EveryoneIgnore,
    PoliceIgnore,
    SetMaxWanted,
    GetMaxWanted,
    ClearWanted,
    DisableWanted,
    VehicleUsing,
    Fixed,
    EngineHealth,
    BodyHealth,
    TankHealth,
    TyreFixed,
    Dirt,
    WaypointActive,
    WaypointCoords,
    GroundZ,
    RequestCollision,
    SetCoords,
    GetCoords,
    Freeze,
    CollisionLoaded,
    Velocity,
    WaterHeight,
    Exists,
    Dead,
    ClockHours,
    ClockMinutes,
    Speed,
    Interior,
}

/// The natives' ids (ViceHook's SDK, `template/SDK/inc/natives.h`).
const IDS: [u64; 35] = [
    0x26A8_372B_B81C_7A4F, // GET_PLAYER_INDEX
    0x2DFE_46C8_D8A0_DAA1, // GET_PLAYER_PED
    0x9410_969F_AAAD_A3CB, // GET_ID_OF_THIS_THREAD
    0x030E_FF3E_8820_56A7, // GET_FRAME_COUNT
    0x3BD9_0347_5A3C_78C9, // SET_ENTITY_INVINCIBLE
    0x46F1_79E0_F2F9_2ADD, // SET_ENTITY_CAN_BE_DAMAGED
    0x76DA_47AD_CB9C_F589, // SET_EVERYONE_IGNORE_PLAYER
    0x3CDC_5451_252F_7504, // SET_POLICE_IGNORE_PLAYER
    0x11DC_91E6_D75B_42D3, // SET_MAX_WANTED_LEVEL
    0x1D48_67B5_2FB3_052E, // GET_MAX_WANTED_LEVEL
    0x6D73_8559_B1B4_6693, // CLEAR_PLAYER_WANTED_LEVEL
    0xC6E0_04E4_798B_2EC7, // _SET_DISABLE_PLAYER_WANTED_LEVEL
    0xE5D1_5782_9F6B_52FE, // GET_VEHICLE_PED_IS_USING
    0x562E_51A9_867E_ED7D, // SET_VEHICLE_FIXED
    0x74B9_AB10_7423_A466, // SET_VEHICLE_ENGINE_HEALTH
    0x0D73_985F_AA33_551B, // SET_VEHICLE_BODY_HEALTH
    0x1C41_36B3_954D_6E71, // SET_VEHICLE_PETROL_TANK_HEALTH
    0xE96D_F8FD_94B9_3678, // SET_VEHICLE_TYRE_FIXED
    0x116E_A2F5_8A73_CB9F, // SET_VEHICLE_DIRT_LEVEL
    0x3954_A11B_DFD4_E440, // IS_WAYPOINT_ACTIVE
    0x3C08_78C4_D64C_F2F8, // _GET_WAYPOINT_COORDS
    0x9CE6_1954_D5D6_3565, // GET_GROUND_Z_AND_NORMAL_FOR_3D_COORD
    0x9D5F_CC36_F5C8_DF0E, // REQUEST_COLLISION_AT_COORD
    0xF9F5_FD94_F97B_C258, // SET_ENTITY_COORDS
    0x6C66_0BB2_5792_A0F9, // GET_ENTITY_COORDS
    0x294E_68AB_8261_0485, // FREEZE_ENTITY_POSITION
    0xAD46_30A3_414E_9FF6, // HAS_COLLISION_LOADED_AROUND_ENTITY
    0x9169_2E90_E366_4484, // SET_ENTITY_VELOCITY
    0x5D9D_3FC0_230C_96F5, // GET_WATER_HEIGHT_NO_WAVES
    0xD1F0_E988_2BD4_2914, // DOES_ENTITY_EXIST
    0x18AF_B445_82A4_E077, // IS_ENTITY_DEAD
    0x3D4E_6E66_37D3_0DF7, // GET_CLOCK_HOURS
    0x47DC_2440_B1E9_DDCE, // GET_CLOCK_MINUTES
    0x5ACC_207E_0494_5AEF, // GET_ENTITY_SPEED
    0xA89B_909E_4BE8_9767, // GET_INTERIOR_FROM_ENTITY
];

/// The handlers' addresses, in the order of [`IDS`], once the hook is ready.
static HANDLERS: OnceLock<[usize; IDS.len()]> = OnceLock::new();
/// The lock's release that the handler's last jump goes to.
static UNLOCK: AtomicUsize = AtomicUsize::new(0);
/// The title's image: where its own calls of the handler come from.
static IMAGE: OnceLock<std::ops::Range<usize>> = OnceLock::new();

/// The aligned 8 bytes that hold the handler's last jump, and their value
/// aimed at [`tail`] (`on`) and as the image has them (`off`).
struct Tail {
    at: usize,
    on: u64,
    off: u64,
}
static TAIL: OnceLock<Tail> = OnceLock::new();
/// Whether the jump is aimed at [`tail`]; its lock is held while it is
/// aimed either way.
static ARMED: Mutex<bool> = Mutex::new(false);

/// Work for the script thread, a bit each (`WANT_*`).
static WANT: AtomicU32 = AtomicU32::new(0);
const WANT_GOD: u32 = 1;
const WANT_IGNORE: u32 = 2;
const WANT_REPAIR: u32 = 4;
const WANT_CLEAR: u32 = 8;
const WANT_TELEPORT: u32 = 16;
/// The player's place for the frame log (`larp_gpu::perf::place`), asked
/// once a second.
const WANT_PLACE: u32 = 32;

/// The toggles as the keys left them.
static GOD: AtomicBool = AtomicBool::new(false);
static IGNORE: AtomicBool = AtomicBool::new(false);
/// The keys held at the last poll, a bit each from F1's up.
static HELD: AtomicU8 = AtomicU8::new(0);
/// When the toggles that are on are applied again next.
static REAPPLY: Mutex<Option<Instant>> = Mutex::new(None);
const REAPPLY_EVERY: Duration = Duration::from_millis(500);
/// One thread at a time runs the work.
static RUNNING: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<State> = Mutex::new(State::new());

/// Aims the handler's last jump at [`tail`] (`armed`) or back.
fn aim(armed: &mut bool, on: bool) {
    let Some(t) = TAIL.get() else { return };
    let mut old = 0u32;
    // SAFETY: the title's code, 8 bytes at an address that is a multiple of
    // 8 (`install`), made writable for one atomic write of the same bytes
    // but the jump's displacement: a thread running there sees either jump.
    unsafe {
        if VirtualProtect(t.at as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return;
        }
        AtomicU64::from_ptr(t.at as *mut u64).store(if on { t.on } else { t.off }, Ordering::SeqCst);
        VirtualProtect(t.at as *const _, 8, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), t.at as *const _, 8);
    }
    *armed = on;
}

/// Asks the script thread for `work`.
fn want(work: u32) {
    WANT.fetch_or(work, Ordering::AcqRel);
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    if !*armed {
        aim(&mut armed, true);
    }
}

/// Asks the script thread for the player's place, which it gives the frame
/// log's once-a-second record (`larp_gpu::perf::place`).
fn ask_place() {
    want(WANT_PLACE);
}

/// The keys F1-F5 held at a poll of the keyboard (`modules::gameinput`),
/// a bit each from F1's up: a press asks for its work.
pub(crate) fn keys(held: u8) {
    let pressed = held & !HELD.swap(held, Ordering::Relaxed);
    if pressed != 0 {
        press(pressed);
    }
    let god = GOD.load(Ordering::Relaxed);
    let ignore = IGNORE.load(Ordering::Relaxed);
    if god || ignore {
        let mut next = REAPPLY.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if next.is_none_or(|at| now >= at) {
            *next = Some(now + REAPPLY_EVERY);
            want(if god { WANT_GOD } else { 0 } | if ignore { WANT_IGNORE } else { 0 });
        }
    }
}

fn press(pressed: u8) {
    if HANDLERS.get().is_none() {
        larp_gpu::overlay::note("F1-F5: not available for this build of the game".into());
        return;
    }
    let on_off = |on: bool| if on { "on" } else { "off" };
    if pressed & 1 != 0 {
        let on = !GOD.fetch_xor(true, Ordering::Relaxed);
        larp_gpu::overlay::note(format!("F1 God mode: {}", on_off(on)));
        want(WANT_GOD);
    }
    if pressed & 2 != 0 {
        let on = !IGNORE.fetch_xor(true, Ordering::Relaxed);
        larp_gpu::overlay::note(format!("F2 Ignored by everyone and the police: {}", on_off(on)));
        want(WANT_IGNORE);
    }
    if pressed & 4 != 0 {
        want(WANT_REPAIR);
    }
    if pressed & 8 != 0 {
        want(WANT_CLEAR);
    }
    if pressed & 16 != 0 {
        want(WANT_TELEPORT);
    }
}

/// In place of the handler's last jump while work waits: [`tail_from`],
/// given the handler's caller (the return address on top of the stack, the
/// last jump being a tail call).
#[unsafe(naked)]
extern "system" fn tail(_lock: usize) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {}", sym tail_from);
}

/// The lock's release the jump went to, then the work, if the handler was
/// called by the title's own code (its scripts). Not from another module's
/// call of the native: ViceHook runs its plugins' scripts (Kerosene's) in
/// its own fibers from inside a game script's call, and a ped native called
/// there faulted in a test. The handler's caller reads nothing from either.
extern "system" fn tail_from(lock: usize, from: usize) {
    // SAFETY: the title's release, with the lock its handler passes it.
    let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(UNLOCK.load(Ordering::Relaxed)) };
    unlock(lock);
    if !IMAGE.get().is_some_and(|image| image.contains(&from)) || RUNNING.swap(true, Ordering::Acquire) {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.run();
    drop(state);
    RUNNING.store(false, Ordering::Release);
}

/// A script reference to an entity: two cells, all zero for none.
#[derive(Clone, Copy, PartialEq, Default)]
struct Entity([u64; 2]);

impl Entity {
    fn valid(self) -> bool {
        self.0 != [0, 0]
    }
}

#[derive(Clone, Copy, Default)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

/// What a native handler is given (ViceHook's `NativeContext`).
#[repr(C)]
struct Context {
    args: *mut u64,
    ret: *mut u64,
    argc: i32,
    retc: i32,
}

#[repr(C, align(16))]
struct Cells<const C: usize>([u64; C]);

/// Calls native `n` with `args` (cells) on this script thread; its result
/// cells.
fn call(n: N, args: &[u64]) -> [u64; 4] {
    let Some(handlers) = HANDLERS.get() else { return [0; 4] };
    let mut a = Cells([0u64; 12]);
    a.0[..args.len()].copy_from_slice(args);
    let mut ret = Cells([0u64; 4]);
    let mut context = Context { args: a.0.as_mut_ptr(), ret: ret.0.as_mut_ptr(), argc: args.len() as i32, retc: 4 };
    // SAFETY: the build's handler for this native (checked in `install`),
    // called as the script machine calls it, on a script thread.
    let handler: extern "system" fn(*mut Context) = unsafe { std::mem::transmute(handlers[n as usize]) };
    handler(&mut context);
    ret.0
}

fn int(n: N, args: &[u64]) -> i32 {
    call(n, args)[0] as i32
}

fn truth(n: N, args: &[u64]) -> bool {
    call(n, args)[0] as u8 != 0
}

fn f(v: f32) -> u64 {
    u64::from(v.to_bits())
}

fn b(v: bool) -> u64 {
    u64::from(v)
}

/// A Vector3 in its two cells: x and y in the first, z in the second.
fn v(p: Vec3) -> [u64; 2] {
    [f(p.x) | f(p.y) << 32, f(p.z)]
}

fn vec3(cells: [u64; 4]) -> Vec3 {
    Vec3 { x: f32::from_bits(cells[0] as u32), y: f32::from_bits((cells[0] >> 32) as u32), z: f32::from_bits(cells[1] as u32) }
}

fn with(e: Entity, rest: &[u64]) -> Vec<u64> {
    let mut args = e.0.to_vec();
    args.extend_from_slice(rest);
    args
}

fn entity(cells: [u64; 4]) -> Entity {
    Entity([cells[0], cells[1]])
}

fn usable(e: Entity) -> bool {
    e.valid() && truth(N::Exists, &e.0) && !truth(N::Dead, &e.0)
}

fn place_at(e: Entity, p: Vec3) {
    let [a, c] = v(p);
    // Kerosene's teleport: no axis flags, no clearing of the area.
    call(N::SetCoords, &with(e, &[a, c, 0, 0, 0, 0, f(-1.0)]));
}

fn coords(e: Entity) -> Vec3 {
    vec3(call(N::GetCoords, &with(e, &[0])))
}

fn freeze(e: Entity, on: bool) {
    call(N::Freeze, &with(e, &[b(on)]));
}

/// The highest solid surface under (x, y), where its collision is loaded.
fn ground(x: f32, y: f32) -> Option<f32> {
    let mut found = Cells([0u64; 2]);
    let mut normal = Cells([0u64; 2]);
    let [a, c] = v(Vec3 { x, y, z: 1000.0 });
    let hit = truth(N::GroundZ, &[a, c, found.0.as_mut_ptr() as u64, normal.0.as_mut_ptr() as u64]);
    let z = f32::from_bits(found.0[0] as u32);
    (hit && z.is_finite()).then_some(z)
}

/// The water's surface at (x, y) above `ground`, if the title reports one.
fn water(x: f32, y: f32, ground: f32) -> Option<f32> {
    [ground + 3.0, ground.max(0.0) + 40.0].into_iter().find_map(|reference| {
        let mut height = Cells([0u64; 2]);
        let [a, c] = v(Vec3 { x, y, z: reference });
        let hit = truth(N::WaterHeight, &[a, c, height.0.as_mut_ptr() as u64]);
        let w = f32::from_bits(height.0[0] as u32);
        (hit && w.is_finite() && w > ground + 0.3 && w < ground + 80.0 && w > -20.0 && w < 300.0).then_some(w)
    })
}

/// The heights the mover is held at over the waypoint while the ground's
/// collision streams in, and for how long each (Kerosene's `kSteps`): the
/// title streams collision around the player, so it has to be near the
/// ground's own height.
const STEPS: [(f32, u64); 7] = [(40.0, 1400), (140.0, 700), (8.0, 700), (280.0, 600), (450.0, 600), (650.0, 600), (850.0, 600)];
const GROUND_BUDGET: Duration = Duration::from_secs(10);
/// The ground's answer must stay the same this long, and the collision be
/// reported loaded or this long pass, or at most the last.
const SETTLE_SAME: Duration = Duration::from_millis(200);
const SETTLE_LOADED: Duration = Duration::from_millis(600);
const SETTLE_MOST: Duration = Duration::from_millis(1500);
/// After landing: how long a fall through the ground is watched for, and
/// how often the mover is put back on top before it goes back home.
const WATCH: Duration = Duration::from_millis(2500);
const RESCUES: u32 = 2;
/// How long the stars are held at none by F4 (Kerosene's Clear Wanted
/// Level: a clear alone mid-chase came back).
const STARS_HOLD: Duration = Duration::from_secs(1);

enum Teleport {
    /// Held at step `step`'s height over (x, y) until the ground is found.
    Find { step: usize, step_ends: Instant, gives_up: Instant },
    /// Held just over the ground found until it stops changing.
    Settle { ground: f32, same_since: Instant, began: Instant },
    /// Landed at `at`: put back if it falls below `floor`.
    Watch { at: Vec3, floor: f32, until: Instant, rescues: u32 },
    /// Put back at `at` after a fall, held until the collision has loaded.
    Hold { at: Vec3, floor: f32, from: Instant, rescues: u32 },
}

struct Trip {
    mover: Entity,
    x: f32,
    y: f32,
    /// How far over the surface the mover's origin goes.
    lift: f32,
    /// Where it started, for a landing that fails.
    home: Vec3,
    stage: Teleport,
}

/// The script thread's side: kept between frames.
struct State {
    frame: i32,
    /// The script thread the work runs on, and since when a call from
    /// another has waited for it while work waited.
    thread: i32,
    waiting: Option<Instant>,
    /// The ped god mode was last applied to.
    god_ped: Entity,
    /// The ignore toggle is applied, and the wanted cap it replaced.
    ignoring: bool,
    cap: i32,
    /// F4's hold of the stars at none: until when, and the cap to put back.
    stars: Option<(Instant, i32)>,
    trip: Option<Trip>,
}

impl State {
    const fn new() -> Self {
        Self { frame: -1, thread: 0, waiting: None, god_ped: Entity([0, 0]), ignoring: false, cap: 5, stars: None, trip: None }
    }

    /// Once a frame on one script thread: the work asked for, and the next
    /// step of what takes several frames; the jump back once nothing is
    /// left.
    fn run(&mut self) {
        let frame = int(N::FrameCount, &[]);
        if frame == self.frame {
            return;
        }
        let thread = int(N::ThisThread, &[]);
        if thread <= 0 {
            return;
        }
        // The same script thread as before, as long as it still runs: states
        // set under one script are cleared under it (ViceHook's notes).
        if thread != self.thread {
            let since = *self.waiting.get_or_insert_with(Instant::now);
            if self.thread != 0 && since.elapsed() < Duration::from_secs(1) {
                return;
            }
            self.thread = thread;
        }
        self.waiting = None;
        self.frame = frame;
        let work = WANT.swap(0, Ordering::AcqRel);
        let player = int(N::PlayerIndex, &[]);
        let ped = entity(call(N::PlayerPed, &[player as u64]));
        if !ped.valid() {
            // No player yet (loading): asked again next frame; the place
            // at the next second.
            WANT.fetch_or(work & !WANT_PLACE, Ordering::AcqRel);
            self.aim_back_when_done();
            return;
        }
        if work & WANT_PLACE != 0 {
            tell_place(ped);
        }
        if work & WANT_GOD != 0 {
            self.god(ped);
        }
        if work & WANT_IGNORE != 0 {
            self.ignore(ped);
        }
        if work & WANT_REPAIR != 0 {
            repair(ped);
        }
        if work & WANT_CLEAR != 0 {
            self.clear_wanted(ped);
        }
        if work & WANT_TELEPORT != 0 {
            self.teleport(ped);
        }
        self.stars_step(ped);
        self.trip_step();
        self.aim_back_when_done();
    }

    /// The jump aimed back once nothing is left to do.
    fn aim_back_when_done(&mut self) {
        let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
        if *armed && self.stars.is_none() && self.trip.is_none() && WANT.load(Ordering::Acquire) == 0 {
            aim(&mut armed, false);
            self.waiting = None;
        }
    }

    fn god(&mut self, ped: Entity) {
        let set = |p: Entity, on: bool| {
            call(N::Invincible, &with(p, &[b(on)]));
            call(N::CanBeDamaged, &with(p, &[b(!on)]));
        };
        let on = GOD.load(Ordering::Relaxed);
        if self.god_ped != ped && self.god_ped.valid() && usable(self.god_ped) {
            set(self.god_ped, false);
        }
        set(ped, on);
        self.god_ped = if on { ped } else { Entity::default() };
    }

    fn ignore(&mut self, ped: Entity) {
        let on = IGNORE.load(Ordering::Relaxed);
        // The player's ped: both handlers read an entity and a flag (Kerosene
        // also sends the player's index, which this build's handlers would
        // read as an entity).
        for n in [N::EveryoneIgnore, N::PoliceIgnore] {
            call(n, &with(ped, &[b(on)]));
        }
        if on {
            if !self.ignoring {
                self.cap = self.stars.map_or_else(|| int(N::GetMaxWanted, &[]), |(_, cap)| cap);
                self.ignoring = true;
            }
            call(N::SetMaxWanted, &[0]);
            call(N::DisableWanted, &with(ped, &[1]));
            call(N::ClearWanted, &ped.0);
        } else if self.ignoring {
            self.ignoring = false;
            if self.stars.is_none() {
                call(N::DisableWanted, &with(ped, &[0]));
                call(N::SetMaxWanted, &[cap(self.cap) as u64]);
            }
        }
    }

    /// F4: the stars to none and held there a moment, so a chase that still
    /// has the crime does not bring them back.
    fn clear_wanted(&mut self, ped: Entity) {
        call(N::ClearWanted, &ped.0);
        if !self.ignoring && self.stars.is_none() {
            let cap = int(N::GetMaxWanted, &[]);
            call(N::SetMaxWanted, &[0]);
            call(N::DisableWanted, &with(ped, &[1]));
            self.stars = Some((Instant::now() + STARS_HOLD, cap));
        }
        larp_gpu::overlay::note("F4 Wanted level cleared".into());
    }

    fn stars_step(&mut self, ped: Entity) {
        let Some((until, saved)) = self.stars else { return };
        if Instant::now() < until {
            call(N::ClearWanted, &ped.0);
            return;
        }
        self.stars = None;
        if self.ignoring {
            self.cap = saved;
        } else {
            call(N::DisableWanted, &with(ped, &[0]));
            call(N::SetMaxWanted, &[cap(saved) as u64]);
        }
    }

    /// F5: the mover (the player's vehicle, else the player) held over the
    /// waypoint until the ground there has streamed in.
    fn teleport(&mut self, ped: Entity) {
        if self.trip.is_some() {
            larp_gpu::overlay::note("F5 Still teleporting".into());
            return;
        }
        if !truth(N::WaypointActive, &[]) {
            larp_gpu::overlay::note("F5 No waypoint on the map".into());
            return;
        }
        let to = vec3(call(N::WaypointCoords, &[]));
        let vehicle = entity(call(N::VehicleUsing, &with(ped, &[0])));
        let (mover, lift) = if usable(vehicle) { (vehicle, 1.3) } else { (ped, 1.0) };
        if !usable(mover) {
            larp_gpu::overlay::note("F5 Can't teleport right now".into());
            return;
        }
        let home = coords(mover);
        freeze(mover, true);
        let now = Instant::now();
        larp_gpu::overlay::note("F5 Teleporting to the waypoint".into());
        self.trip = Some(Trip {
            mover,
            x: to.x,
            y: to.y,
            lift,
            home,
            stage: Teleport::Find { step: 0, step_ends: now + step_time(0), gives_up: now + GROUND_BUDGET },
        });
    }

    fn trip_step(&mut self) {
        let Some(trip) = self.trip.as_mut() else { return };
        let e = trip.mover;
        if !usable(e) {
            self.trip = None;
            return;
        }
        let (x, y) = (trip.x, trip.y);
        let now = Instant::now();
        match trip.stage {
            Teleport::Find { step, step_ends, gives_up } => {
                let h = STEPS[step].0;
                place_at(e, Vec3 { x, y, z: h });
                request(x, y, h);
                if h > 60.0 {
                    request(x, y, 20.0);
                }
                if let Some(g) = ground(x, y) {
                    trip.stage = Teleport::Settle { ground: g, same_since: now, began: now };
                } else if now >= gives_up {
                    // Nothing solid came: open sea, or off the map.
                    match water(x, y, -30.0) {
                        Some(w) => land(trip, -30.0, w, true),
                        None => {
                            place_at(e, trip.home);
                            release(e);
                            self.trip = None;
                            larp_gpu::overlay::note("F5 The ground there didn't load: back where you were".into());
                        }
                    }
                } else if now >= step_ends {
                    let step = (step + 1) % STEPS.len();
                    trip.stage = Teleport::Find { step, step_ends: now + step_time(step), gives_up };
                }
            }
            Teleport::Settle { ground: g, same_since, began } => {
                place_at(e, Vec3 { x, y, z: g + trip.lift });
                request(x, y, g);
                let (g, same_since) = match ground(x, y) {
                    // More came in (a hilltop's detail, a roof): follow it.
                    Some(again) if (again - g).abs() > 0.3 => (again, now),
                    _ => (g, same_since),
                };
                trip.stage = Teleport::Settle { ground: g, same_since, began };
                let loaded = truth(N::CollisionLoaded, &e.0);
                let total = now - began;
                if (now - same_since >= SETTLE_SAME && (loaded || total >= SETTLE_LOADED)) || total >= SETTLE_MOST {
                    match water(x, y, g) {
                        Some(w) => land(trip, g, w, true),
                        // The sea bed: the surface is the sea's.
                        None if g < -0.5 => land(trip, g, 0.0, true),
                        None => land(trip, g, g, false),
                    }
                }
            }
            Teleport::Watch { at, floor, until, rescues } => {
                if now > until {
                    self.trip = None;
                } else if coords(e).z < floor {
                    if rescues < RESCUES {
                        freeze(e, true);
                        place_at(e, at);
                        trip.stage = Teleport::Hold { at, floor, from: now, rescues: rescues + 1 };
                    } else {
                        place_at(e, trip.home);
                        release(e);
                        self.trip = None;
                        larp_gpu::overlay::note("F5 The ground there wouldn't hold: back where you were".into());
                    }
                }
            }
            Teleport::Hold { at, floor, from, rescues } => {
                place_at(e, at);
                request(at.x, at.y, at.z);
                let held = now - from;
                if (held >= Duration::from_millis(500) && truth(N::CollisionLoaded, &e.0)) || held >= Duration::from_secs(3) {
                    release(e);
                    trip.stage = Teleport::Watch { at, floor, until: now + WATCH, rescues };
                }
            }
        }
    }
}

fn step_time(step: usize) -> Duration {
    Duration::from_millis(STEPS[step].1)
}

fn request(x: f32, y: f32, z: f32) {
    let [a, c] = v(Vec3 { x, y, z });
    call(N::RequestCollision, &[a, c]);
}

fn release(e: Entity) {
    freeze(e, false);
    let [a, c] = v(Vec3::default());
    call(N::Velocity, &with(e, &[a, c]));
}

/// Puts the trip's mover down at surface `z` over `ground` (`wet`: the
/// water's surface) and watches it for a moment.
fn land(trip: &mut Trip, ground: f32, z: f32, wet: bool) {
    let ped = trip.lift < 1.2;
    let at = Vec3 { x: trip.x, y: trip.y, z: z + if wet && ped { 0.5 } else { trip.lift } };
    place_at(trip.mover, at);
    release(trip.mover);
    let floor = if wet { ground.min(z) - 10.0 } else { ground - 4.0 };
    trip.stage = Teleport::Watch { at, floor, until: Instant::now() + WATCH, rescues: 0 };
    larp_gpu::overlay::note(if wet { "F5 Teleported to the waypoint (in the water)" } else { "F5 Teleported to the waypoint" }.into());
}

/// The wanted cap to put back: the one read before, else the title's
/// usual 5.
fn cap(saved: i32) -> i32 {
    if saved > 0 { saved } else { 5 }
}

/// Where the player is, told the frame log.
fn tell_place(ped: Entity) {
    let at = coords(ped);
    let vehicle = entity(call(N::VehicleUsing, &with(ped, &[0])));
    let moving = if vehicle.valid() { vehicle } else { ped };
    larp_gpu::perf::place(larp_gpu::perf::Place {
        x: at.x,
        y: at.y,
        z: at.z,
        speed: f32::from_bits(call(N::Speed, &moving.0)[0] as u32),
        vehicle: vehicle.valid(),
        interior: int(N::Interior, &ped.0) != 0,
        hour: int(N::ClockHours, &[]) as u8,
        minute: int(N::ClockMinutes, &[]) as u8,
    });
}

/// F3: the vehicle the player is in, repaired and washed (Kerosene's
/// Instant Repair and Fix Tires).
fn repair(ped: Entity) {
    let vehicle = entity(call(N::VehicleUsing, &with(ped, &[0])));
    if !usable(vehicle) {
        larp_gpu::overlay::note("F3 Not in a vehicle".into());
        return;
    }
    call(N::Fixed, &vehicle.0);
    for n in [N::EngineHealth, N::BodyHealth, N::TankHealth] {
        call(n, &with(vehicle, &[f(1000.0)]));
    }
    for tyre in 0..8 {
        call(N::TyreFixed, &with(vehicle, &[tyre]));
    }
    call(N::Dirt, &with(vehicle, &[f(0.0)]));
    larp_gpu::overlay::note("F3 Vehicle repaired".into());
}

/// Readies the keys for the image (BLAKE3 `blake3_hex`) at `base`, `size`
/// bytes long, if its build has the table and every checked byte is as
/// expected; a warning says why not otherwise. Nothing of the title's is changed until a key
/// is pressed. Call before the title runs.
pub fn install(blake3_hex: &str, base: usize, size: usize) {
    let Some(c) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.cheats.as_ref()) else {
        return;
    };
    // SAFETY: the image mapped at `base`, its code readable.
    if let Err(why) = unsafe { ready(c, base, size) } {
        tracing::warn!("keys F1-F5: left out, nothing placed: {why}");
    }
}

/// # Safety
/// The image of the table's build is mapped at `base`, `size` bytes long.
unsafe fn ready(c: &larp_game::hooks::Cheats, base: usize, size: usize) -> Result<(), String> {
    let at = base + c.tail;
    if at % 8 != 0 {
        return Err(format!("the jump's 8 bytes at title+{:#x} are not aligned", c.tail));
    }
    // SAFETY: the image's code, by contract.
    let bytes: [u8; 8] = unsafe { (at as *const [u8; 8]).read() };
    if bytes != c.tail_bytes {
        return Err(format!("title+{:#x} is {bytes:02x?}, not {:02x?}", c.tail, c.tail_bytes));
    }
    let to = i32::from_le_bytes(bytes[3..7].try_into().expect("four bytes"));
    if (at + 7).wrapping_add_signed(to as isize) != base + c.unlock {
        return Err(format!("the jump at title+{:#x} does not go to title+{:#x}", c.tail + 2, c.unlock));
    }
    let mut handlers = [0usize; IDS.len()];
    for (handler, &id) in handlers.iter_mut().zip(&IDS) {
        let &(_, rva, cold) =
            c.natives.iter().find(|n| n.0 == id).ok_or_else(|| format!("no handler for native {id:#018x}"))?;
        // SAFETY: as above: the cold block's `mov r64, imm64` at +3.
        let load: [u8; 10] = unsafe { ((base + rva + cold + 3) as *const [u8; 10]).read() };
        let named = u64::from_le_bytes(load[2..].try_into().expect("eight bytes"));
        if !matches!(load[0], 0x48 | 0x49) || !(0xB8..=0xBF).contains(&load[1]) || named != id {
            return Err(format!("the handler at title+{rva:#x} is not native {id:#018x}'s"));
        }
        *handler = base + rva;
    }
    let jump = larp_loader::jump_to(at + 2, tail as *const () as usize).map_err(|e| e.to_string())?;
    let mut on = bytes;
    on[3..7].copy_from_slice(&jump.to_le_bytes());
    UNLOCK.store(base + c.unlock, Ordering::Relaxed);
    let _ = HANDLERS.set(handlers);
    let _ = IMAGE.set(base..base + size);
    let _ = TAIL.set(Tail { at, on: u64::from_le_bytes(on), off: u64::from_le_bytes(bytes) });
    larp_gpu::perf::asks_for_place(ask_place);
    Ok(())
}
