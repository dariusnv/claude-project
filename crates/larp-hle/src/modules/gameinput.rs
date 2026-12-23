//! `gameinput.dll`: input devices from the host. Gamepads (host slots 0-3)
//! come from XInput (`host`); while no slot has one, the title is shown a
//! stand-in gamepad at rest. The keyboard is a device of its own. A poll
//! thread turns host state into readings (a new one per change) and runs
//! device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{Thread, ThreadId};
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

mod motors;

/// Stops the rumble motors of the connected pads. Safe to call from any
/// exit path (`lifecycle::end`, `kernel::exit`, a host GPU failure).
pub fn shutdown() {
    motors::stop();
}

/// Ctrl+C and closing the console stop the pads' motors too.
pub fn stop_rumble_on_console_close() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    unsafe extern "system" fn on_ctrl(ctrl_type: u32) -> i32 {
        // CTRL_C_EVENT (0), CTRL_BREAK_EVENT (1), CTRL_CLOSE_EVENT (2).
        if ctrl_type <= 2 {
            shutdown();
            larp_core::logging::shutdown();
        }
        0 // FALSE: continue to default handler after pads are released.
    }
    INSTALLED.call_once(|| {
        // SAFETY: valid process-lifetime console control handler.
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl), 1);
        }
    });
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the stand-in pad shown while no slot has a pad, the keyboard.
const PADS: usize = 4;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
const POLL: Duration = Duration::from_millis(8);

/// The longest the game tick waits for its reading ([`before_tick`]).
const FRESH_WAIT: Duration = Duration::from_millis(2);

/// Readings asked for out of turn and readings taken since, by count
/// (from fablinoo/kelvaroq@0.3.1-test.46,
/// `crates/kelvaroq-hle/src/modules/input/gameinput/fresh.rs`;
/// GPL-3.0-or-later, the Kelvaroq contributors).
#[derive(Default)]
struct Turns {
    asked: u64,
    served: u64,
}

struct Fresh {
    turns: Mutex<Turns>,
    wake: Condvar,
    done: Condvar,
}

impl Fresh {
    /// The poll thread's wait for its next reading: `period`, or until one
    /// is asked for. The turn the reading serves.
    fn next_turn(&self, period: Duration) -> u64 {
        let turns = lock(&self.turns);
        let turns = if turns.asked == turns.served {
            self.wake.wait_timeout_while(turns, period, |t| t.asked == t.served).unwrap_or_else(|e| e.into_inner()).0
        } else {
            turns
        };
        turns.asked
    }

    fn served(&self, turn: u64) {
        let mut turns = lock(&self.turns);
        turns.served = turns.served.max(turn);
        self.done.notify_all();
    }

    /// Asks the poll thread for a reading now and waits for it, `most` at
    /// the longest.
    fn ask(&self, most: Duration) {
        let mut turns = lock(&self.turns);
        turns.asked += 1;
        let mine = turns.asked;
        self.wake.notify_one();
        drop(self.done.wait_timeout_while(turns, most, |t| t.served < mine).unwrap_or_else(|e| e.into_inner()));
    }
}

static FRESH: Fresh = Fresh { turns: Mutex::new(Turns { asked: 0, served: 0 }), wake: Condvar::new(), done: Condvar::new() };
/// The poll thread runs: the title made its input hub.
static POLLING: AtomicBool = AtomicBool::new(false);

/// A reading of the pads right before the game's tick reads them, after the
/// driver's latency sleep (`apps/larp` `hooks.rs` `ingame_ticking`): the
/// tick otherwise uses the poll thread's last one, up to [`POLL`] old.
pub fn before_tick() {
    if POLLING.load(Ordering::Relaxed) {
        FRESH.ask(FRESH_WAIT);
    }
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(dead_code)] // layout read by title code
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// The settings menu's share of a poll (`crate::settings`): its actions
/// held on the host's keyboard and pads. While the menu takes the input the
/// title gets pads at rest and no keys. F9 shows and hides the performance
/// panel (`larp_gpu::hud`), which takes nothing from the title.
fn menu_input(pads: &[Option<PadState>; PADS], f9: bool, key_held: u32) -> bool {
    use crate::settings as menu;
    larp_gpu::hud::key(f9);
    const BUTTONS: [(u32, u32); 6] = [
        (UP, menu::UP),
        (DOWN, menu::DOWN),
        (LEFT, menu::LEFT),
        (RIGHT, menu::RIGHT),
        (A, menu::APPLY),
        (B, menu::CLOSE),
    ];
    let mut held = key_held;
    let mut buttons = 0;
    for pad in pads.iter().flatten() {
        // View + Menu together are a pad's F10.
        if pad.buttons & (VIEW | MENU) == VIEW | MENU {
            held |= menu::TOGGLE;
        }
        held |= BUTTONS.iter().filter(|(bit, _)| pad.buttons & bit != 0).fold(0, |all, (_, action)| all | action);
        buttons |= pad.buttons;
    }
    menu::input(held, buttons)
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..4].copy_from_slice(b"larp");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency and the two trigger motors.
            rumble_motors: if index < PADS { 0xF } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

/// Both stick clicks, the title's chord while aiming.
const CLICKS: u32 = LEFT_STICK | RIGHT_STICK;
/// The longest a released chord is still shown to the title, in the
/// timestamps' microseconds.
const CHORD_KEPT: u64 = 32_000;
/// A trigger counts as pulled from here.
const PULLED: f32 = 0.5;

/// Both stick clicks pressed together while aiming, kept until the title
/// has taken a reading that shows them: a quick press can be down and up
/// again between two readings the title takes (it reads once a tick), and
/// was then lost. After Kelvaroq 0.3.1-test.46
/// (`crates/kelvaroq-hle/src/modules/input/gameinput/focus.rs`,
/// GPL-3.0-or-later).
#[derive(Default)]
struct Chord {
    /// Both clicks were down at the last poll, as the title was shown.
    down: bool,
    /// The left trigger was pulled at the last poll.
    aimed: bool,
    /// A press the title has not taken yet: the first reading that shows
    /// it, and when it began.
    unread: Option<(u64, u64)>,
}

impl Chord {
    /// A poll's state of the pad in a slot whose last reading is
    /// `sequence`: `pad` gets the clicks back while a press is unread.
    fn poll(&mut self, pad: &mut PadState, sequence: u64, now: u64) {
        let down = pad.buttons & CLICKS == CLICKS;
        let aiming = pad.left_trigger >= PULLED;
        if down && !self.down {
            self.unread = Some((sequence + 1, now));
        }
        // Kept only while the aim it was pressed in goes on, and dropped by
        // any other button or the other trigger.
        let keep = down || (self.aimed && aiming);
        if !keep || pad.buttons & !CLICKS != 0 || pad.right_trigger >= PULLED {
            self.unread = None;
        }
        self.aimed = aiming;
        if let Some((_, since)) = self.unread {
            if now.saturating_sub(since) >= CHORD_KEPT {
                self.unread = None;
            } else if !down {
                pad.buttons |= CLICKS;
            }
        }
        self.down = pad.buttons & CLICKS == CLICKS;
    }

    /// The title took the reading `sequence`.
    fn delivered(&mut self, sequence: u64) {
        if self.unread.is_some_and(|(first, _)| sequence >= first) {
            self.unread = None;
        }
    }
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    /// Per pad slot and for the stand-in pad.
    chords: [Chord; PADS + 1],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// The motor levels the title asked for last on each pad
    /// ([`motors::Levels`], 16 bits each).
    rumble: [AtomicU64; PADS],
    /// Set by `ask_rumble` and cleared by the rumble thread so idle periods
    /// park with zero wakeups.
    rumble_pending: AtomicBool,
    rumble_thread: OnceLock<Thread>,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new() -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            rumble: [const { AtomicU64::new(0) }; PADS],
            rumble_pending: AtomicBool::new(false),
            rumble_thread: OnceLock::new(),
            state: Mutex::new(State {
                slots: Default::default(),
                chords: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start() -> &'static Hub {
        let hub = Hub::new();
        hub.poll();
        std::thread::spawn(move || {
            POLLING.store(true, Ordering::Relaxed);
            loop {
                // A period from the last reading, or at once when the game
                // tick asks for one.
                let turn = FRESH.next_turn(POLL);
                hub.poll();
                FRESH.served(turn);
            }
        });
        let rumble = std::thread::spawn(move || {
            motors::start();
            loop {
                while !hub.rumble_pending.swap(false, Ordering::AcqRel) {
                    std::thread::park();
                }
                for (slot, levels) in hub.rumble.iter().enumerate() {
                    let levels = levels.load(Ordering::Acquire);
                    motors::set(slot, std::array::from_fn(|i| (levels >> (16 * i)) as u16));
                }
            }
        });
        let _ = hub.rumble_thread.set(rumble.thread().clone());
        hub
    }

    /// Leaves a pad's motor levels for the rumble thread and wakes it when
    /// they are new.
    fn ask_rumble(&self, slot: usize, levels: motors::Levels) {
        let levels = levels.iter().rev().fold(0, |all, &level| all << 16 | u64::from(level));
        if self.rumble[slot].swap(levels, Ordering::AcqRel) != levels
            && !self.rumble_pending.swap(true, Ordering::AcqRel)
            && let Some(thread) = self.rumble_thread.get()
        {
            thread.unpark();
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let pads: [_; PADS] = std::array::from_fn(host::pad);
        let (f9, key_held, cheat_keys) = host::menu_keys(crate::settings::is_open());
        crate::cheats::keys(cheat_keys);
        // F8, read only while the profiler's sampler runs.
        larp_gpu::gpuprof::capture_key(|| host::held(0x77));
        // F11: a screenshot.
        larp_gpu::shot::key(host::held(0x7A));
        // The title gets pads at rest and no keys while the settings menu
        // or the pipeline progress screen has the input.
        let blocked = menu_input(&pads, f9, key_held) || larp_gpu::pipeline::holding_input();
        let mut state = self.state();
        for (slot, pad) in pads.iter().enumerate() {
            // The motors of a pad that came or went are at rest.
            if state.slots[slot].connected != pad.is_some() {
                self.ask_rumble(slot, [0; 4]);
            }
        }
        let events = state.poll(&self.devices, pads, blocked);
        drop(state);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        mut pads: [Option<PadState>; PADS],
        blocked: bool,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        if blocked {
            pads = pads.map(|p| p.map(|_| PadState::default()));
        }
        // While no slot has a pad the title still finds one, at rest.
        let stand_in = pads.iter().all(Option::is_none).then(PadState::default);
        for (slot, pad) in pads.into_iter().chain([stand_in]).enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        // Keep the keyboard device registered with a single empty reading;
        // the game is played on XInput and never receives host keys.
        self.update(devices, KEYBOARD, Some(Value::Keys(Vec::new())), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        mut value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        if let Some(chord) = self.chords.get_mut(index) {
            match &mut value {
                Some(Value::Pad(pad)) => chord.poll(pad, slot.sequence, now),
                _ => *chord = Chord::default(),
            }
        }
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(Hub::start);

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

/// The pad slot and sequence of a reading about to be handed to the title,
/// for its chord ([`Chord::delivered`]).
fn taken(hub: &Hub, reading: Option<&Ref>) -> Option<(usize, u64)> {
    let reading = reading?;
    Some((hub.index(reading.device).filter(|&i| i <= PADS)?, reading.sequence))
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    let taken = taken(hub, found);
    let result = hand(out, found);
    if let Some((slot, sequence)) = taken.filter(|_| result == S_OK) {
        state.chords[slot].delivered(sequence);
    }
    result
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    let found = history.iter().rev().find(|r| r.timestamp <= time);
    hand(out, found)
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let levels = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    // The call returns at once, as the API's does: the levels are left for
    // the rumble thread, which sets the newest on the host. The title calls
    // this from its input update, and the host's call can block.
    device.hub().ask_rumble(device.index, levels.map(speed));
}

extern "system" fn unsupported(_: *const c_void) -> HRESULT {
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported as *const (), // battery
    unsupported as *const (), // force feedback
    unsupported as *const (), //
    unsupported as *const (), //
    unsupported as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported as *const (), // input synchronization
    unsupported as *const (), //
    unsupported as *const (), // power off
    unsupported as *const (), // raw device access
    unsupported as *const (), //
    unsupported as *const (), //
    unsupported as *const (), //
    unsupported as *const (), //
    unsupported as *const (), //
    unsupported as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
mod host {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow (up to 67 ms),
    /// so a thread of its own does it ([`empty_slots`]); the poll thread asks
    /// only about slots with a pad. Rechecks every 1 s while no pad is
    /// connected; while one is (this setup has one pad) it waits until the
    /// pad is gone ([`pad`] wakes it).
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);
    /// Per host slot: a pad was there when it was last asked about.
    static CONNECTED: [AtomicBool; PADS] = [const { AtomicBool::new(false) }; PADS];
    static EMPTY_THREAD: OnceLock<Thread> = OnceLock::new();

    /// Asks XInput about every slot that had no pad when last asked.
    fn empty_slots() {
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.load(Ordering::Relaxed) {
                continue;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            let found = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
            connected.store(found, Ordering::Relaxed);
        }
    }

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    /// The pad in host slot `slot`, `None` when the slot is empty.
    pub(super) fn pad(slot: usize) -> Option<PadState> {
        // The slots are asked about once here, so that the first poll
        // sees the pads there are, then by a thread of their own.
        static EMPTY: std::sync::Once = std::sync::Once::new();
        EMPTY.call_once(|| {
            empty_slots();
            let handle = std::thread::spawn(|| {
                loop {
                    if CONNECTED.iter().any(|c| c.load(Ordering::Relaxed)) {
                        std::thread::park();
                    } else {
                        std::thread::park_timeout(EMPTY_SLOT_RECHECK);
                    }
                    empty_slots();
                }
            });
            let _ = EMPTY_THREAD.set(handle.thread().clone());
        });
        if !CONNECTED[slot].load(Ordering::Relaxed) {
            return None;
        }
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
            CONNECTED[slot].store(false, Ordering::Relaxed);
            if let Some(thread) = EMPTY_THREAD.get() {
                thread.unpark();
            }
            return None;
        }
        Some(convert(&state.Gamepad))
    }

    /// Sets a pad's motor speeds (low frequency, left; high frequency,
    /// right). The call can block: the rumble thread makes it.
    pub(super) fn rumble(slot: usize, low: u16, high: u16) {
        let speeds = XINPUT_VIBRATION {
            wLeftMotorSpeed: low,
            wRightMotorSpeed: high,
        };
        // SAFETY: a valid vibration; an empty slot just fails.
        unsafe { XInputSetState(slot as u32, &speeds) };
    }

    /// Stops motors on any connected XInput pad on exit (idempotent; no-op when
    /// no XInput slot was marked connected).
    pub(super) fn stop_xinput_rumble() {
        for (slot, connected) in CONNECTED.iter().enumerate() {
            if connected.swap(false, Ordering::AcqRel) {
                rumble(slot, 0, 0);
            }
        }
    }

    /// Menu and HUD keys held while our process has focus: F9 and F10 always,
    /// plus arrows, Enter and Escape only while the F10 settings menu is open;
    /// and F1-F5 (`crate::cheats`), a bit each from F1's up.
    pub(super) fn menu_keys(menu_open: bool) -> (bool, u32, u8) {
        if !focused() {
            return (false, 0, 0);
        }
        // SAFETY: plain queries.
        let down = |vk: i32| unsafe { GetAsyncKeyState(vk) } < 0;
        let f9 = down(0x78);
        let mut held = if down(0x79) { crate::settings::TOGGLE } else { 0 };
        if menu_open {
            const NAV: [(i32, u32); 6] = [
                (0x26, crate::settings::UP),
                (0x28, crate::settings::DOWN),
                (0x25, crate::settings::LEFT),
                (0x27, crate::settings::RIGHT),
                (0x0D, crate::settings::APPLY),
                (0x1B, crate::settings::CLOSE),
            ];
            for (vk, action) in NAV {
                if down(vk) {
                    held |= action;
                }
            }
        }
        let cheats = (0..5).filter(|&i| down(0x70 + i)).fold(0, |all, i| all | 1 << i);
        (f9, held, cheats)
    }

    /// Key `vk` is held while our process has focus.
    pub(super) fn held(vk: i32) -> bool {
        // SAFETY: a plain query.
        focused() && unsafe { GetAsyncKeyState(vk) } < 0
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }
}

