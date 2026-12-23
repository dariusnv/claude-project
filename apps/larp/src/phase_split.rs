//! The lights' render phase recorded in four parts and the water's in two,
//! on different recording threads.
//!
//! From LarpCity (larpcity/larp@68f314c4a, #190,
//! `apps/larp/src/subrender/schedule.rs` and `schedule/patches.rs`), which
//! adapts the GPL-3.0-or-later scheduler of larpalpatin/LarpCeption v2
//! (35bfab6 and a521335) by way of cuddlyblanket/larp-frontier (53c5fa03).
//! There it is the opt-in `LARP_REA_SCHED`; here it has no switch, and the
//! order the recording threads take their jobs in stays `crate::phases`'
//! (that half of LarpCity's change is not taken).
//!
//! The lights' phase (`title+0x15B4AA0`) is the longest job of a frame and
//! the water's (`title+0x1258AD0`) the second: one thread records each from
//! end to end. Both functions are cut at calls inside them:
//!
//! - Before `frame_run_render_phases` queues a frame's phases ([`begin`]),
//!   three more phase records for the lights and one for the water are put
//!   right behind the title's own in its list of phases, so each part gets
//!   a job and a command list of its own, sent in the title's order.
//! - A part's record enters the function just past its wrapper. At the
//!   function's first marker call ([`route`]) a later part jumps to where it
//!   starts, after the state the skipped code would have set for the thread
//!   is set ([`bind_part`]); at the call where its part ends, a part jumps
//!   to the function's end. Each lights' part records with a viewport of
//!   its own ([`own_viewport`]).
//! - The second lights' part starts once the first is at its end, the
//!   third waits at its history call, or at its reflections' lighting when
//!   no mirror is on screen, for the second to pass its marker, the fourth
//!   waits for that before it starts, and the water's second part waits for
//!   the first to start; the title's own record keeps the wait on what the
//!   phase draws.
//! - The added records never go back to the title's pool ([`free_phase`]).
//!
//! Every replaced call is compared with the call the build has before it
//! changes; one that differs stops the start. The parts are only made once
//! the call that records a job is `crate::phases`' ([`activate`]): it says
//! which part a thread records.

use std::cell::{Cell, UnsafeCell};
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

/// `frame_run_render_phases` of the build the offsets below describe.
const RUNNER: usize = 0x043C_38A0;
const LIGHT: usize = 0x015B_4AA0;
const WATER: usize = 0x0125_8AD0;
const MARKER: usize = 0x0036_9A50;
const DEPTH: usize = 0x050C_CB70;
const LOCK_RT: usize = 0x052D_22E0;
const HISTORY: usize = 0x0329_8510;
/// The pass that lights the reflections' rays (no arguments).
const REFLECTION_LIGHTING: usize = 0x0359_A320;
/// The function that gives a phase record back to the title's pool.
const RELEASE: usize = 0x04EA_5B20;
/// Where the lights' second part starts.
const A2_START: usize = 0x015B_5120;
/// The pointer to the lights' state the function reads its shadow flag from.
const LIGHT_STATE: usize = 0x08FD_C570;
/// The call in the lights' prologue that makes the phase's viewport
/// (`this+0x780`) the thread's, and the function it calls.
const VIEWPORT_SITE: usize = 0x015B_4B3A;
const SET_VIEWPORT: usize = 0x0500_3EE0;
/// The size of the title's viewport.
const VIEWPORT_SIZE: usize = 0x730;
/// In the list `frame_run_render_phases` is given: its ring of 128 phase
/// records, the ring's three counters (written last, taken last, count),
/// and the pointer to a dword per phase number.
const LIST_RING: usize = 0x50;
const LIST_COUNTERS: usize = 0x450;
const LIST_FLAGS: usize = 0x530;
/// A phase number's dword when the phase is not recorded in parallel.
const NOT_PARALLEL: u32 = 0x8000_0000;

/// The image's address once the calls are placed (read by the thunks too).
static IMAGE: AtomicUsize = AtomicUsize::new(0);
/// The parts are made: the calls are placed and the job's call is hooked.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The phase release as it was.
static RELEASE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

fn image() -> usize {
    IMAGE.load(Ordering::Relaxed)
}

/// A render phase's record, as the title lays it out.
#[derive(Clone, Copy)]
#[repr(C)]
struct Phase {
    dep: usize,
    entry: usize,
    object: usize,
    arg: u32,
    id: u32,
}

const _: () = {
    assert!(size_of::<Phase>() == 32);
    assert!(offset_of!(Phase, dep) == 0);
    assert!(offset_of!(Phase, entry) == 8);
    assert!(offset_of!(Phase, object) == 16);
    assert!(offset_of!(Phase, arg) == 24);
    assert!(offset_of!(Phase, id) == 28);
};

/// A record of ours for a part, on a cache line of its own.
#[repr(C, align(64))]
struct Extra {
    phase: Phase,
    padding: [u64; 4],
}

const _: () = assert!(size_of::<Extra>() == 64);

/// The four added records: three lights' parts, one water's. Written by the
/// render thread before a frame's jobs are queued, read by the title after.
struct Extras(UnsafeCell<[Extra; 4]>);

// SAFETY: written only by the render thread in `begin`, when no recording
// thread has a job of the frame; everything else uses their addresses.
unsafe impl Sync for Extras {}

static EXTRA: Extras = Extras(UnsafeCell::new(
    [const { Extra { phase: Phase { dep: 0, entry: 0, object: 0, arg: 0, id: 0 }, padding: [0; 4] } }; 4],
));

fn extra_address(i: usize) -> usize {
    EXTRA.0.get() as usize + i * size_of::<Extra>()
}

fn is_extra(addr: usize) -> bool {
    (0..4).any(|i| extra_address(i) == addr)
}

/// A viewport of each lights' part's own ([`own_viewport`]), on cache
/// lines of its own.
#[repr(C, align(64))]
struct Viewport(UnsafeCell<[u8; VIEWPORT_SIZE]>);

// SAFETY: each is written only by the thread recording its part, and a
// frame's parts have all ended before the next frame's begin.
unsafe impl Sync for Viewport {}

static VIEWPORTS: [Viewport; 4] = [const { Viewport(UnsafeCell::new([0; VIEWPORT_SIZE])) }; 4];

const CAP: usize = 128;
const MAX_PHASES: usize = 121;

/// The part of a split phase a record stands for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Part {
    /// A phase that is not split.
    #[default]
    Whole,
    A1,
    A2,
    B,
    C,
    WaterA,
    WaterB,
}

/// The records of the frame's split phases, by address (0: not split).
#[derive(Default)]
struct Frame {
    lighting: usize,
    water: usize,
    extra: [usize; 4],
    water_ready: bool,
}

/// The lights' shadow flag for the frame's second part. The function sets
/// it in `dil` at `0x15B4DD8`, in the code that part jumps over, and tests
/// it at `0x15B57E8`, `0x15B5875` and `0x15B59EA` (the shadowed lights'
/// work); at `0x15B59ED` it sets `rdi` to the phase's object again. Read by
/// the thunk, written by the render thread before the frame's jobs.
static A2_SHADOWS: AtomicU8 = AtomicU8::new(0);

static LIGHTING: AtomicUsize = AtomicUsize::new(0);
static WATERING: AtomicUsize = AtomicUsize::new(0);
static EXTRAS_USED: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// What a part waits for from the one before it.
struct Flags {
    /// The water's first part has started.
    water_ready: bool,
    /// The lights' first part is at its end (`0x15B5120`), or done.
    a1_done: bool,
    /// The lights' second part is past its marker, or done.
    past_46: bool,
}

// Taken after the title's queue lock where both are held; no call into the
// title is made with it.
static FLAGS: Mutex<Flags> = Mutex::new(Flags { water_ready: false, a1_done: false, past_46: false });
static READY: Condvar = Condvar::new();

thread_local! {
    /// The part this thread records.
    static PART: Cell<Part> = const { Cell::new(Part::Whole) };
}

fn flags() -> MutexGuard<'static, Flags> {
    FLAGS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The part the phase record at `addr` stands for in this frame.
pub fn part_of(addr: usize) -> Part {
    if addr == 0 {
        return Part::Whole;
    }
    if addr == LIGHTING.load(Ordering::Acquire) {
        return Part::A1;
    }
    if addr == WATERING.load(Ordering::Acquire) {
        return Part::WaterA;
    }
    for (used, part) in EXTRAS_USED.iter().zip([Part::A2, Part::B, Part::C, Part::WaterB]) {
        if addr == used.load(Ordering::Acquire) {
            return part;
        }
    }
    Part::Whole
}

/// What a part's time is kept under (in place of its function) and the
/// microseconds it is taken to cost until it is measured; none for a whole
/// phase. The parts have times of their own: they are a fraction of the
/// whole phase's.
pub fn estimate(part: Part) -> Option<(usize, u32)> {
    const KEY: usize = 0x7FFF_FF00;
    Some(match part {
        Part::Whole => return None,
        Part::A1 => (KEY, 5_000),
        Part::A2 => (KEY + 1, 6_000),
        Part::B => (KEY + 2, 7_500),
        Part::C => (KEY + 3, 5_500),
        Part::WaterA => (KEY + 4, 4_800),
        Part::WaterB => (KEY + 5, 5_200),
    })
}

/// The parts that wait, one after the other, for `part`: the lights' second
/// for the first to be at its end, the fourth for the second to pass its
/// marker.
pub fn behind(part: Part) -> &'static [Part] {
    match part {
        Part::A1 => &[Part::A2, Part::C],
        Part::A2 => &[Part::C],
        _ => &[],
    }
}

/// Whether a part cannot start yet: the water's second before its first
/// has, the lights' fourth before the second is past its marker.
pub fn waits(part: Part) -> bool {
    match part {
        Part::WaterB => !flags().water_ready,
        Part::A2 => !flags().a1_done,
        Part::C => !flags().past_46,
        _ => false,
    }
}

fn signal(producer: Part) {
    let mut f = flags();
    match producer {
        Part::A1 => f.a1_done = true,
        Part::A2 => f.past_46 = true,
        Part::WaterA => f.water_ready = true,
        _ => return,
    }
    READY.notify_all();
}

fn wait_for(producer: Part) {
    let mut f = flags();
    while match producer {
        Part::A1 => !f.a1_done,
        Part::A2 => !f.past_46,
        Part::WaterA => !f.water_ready,
        _ => false,
    } {
        f = READY.wait(f).unwrap_or_else(|e| e.into_inner());
    }
}

/// The title's list of a frame's phases: a ring that stores the index taken
/// last, not the next one.
struct Ring<'a> {
    entries: &'a mut [usize; CAP],
    read: usize,
    count: usize,
    write: usize,
}

impl Ring<'_> {
    fn valid(&self) -> bool {
        self.count <= CAP && self.read < CAP && self.write < CAP && (self.read + self.count) % CAP == self.write
    }

    fn slot(&self, index: usize) -> usize {
        (self.read + 1 + index) % CAP
    }

    fn insert(&mut self, after: usize, parts: &[usize]) {
        for j in (after + 1..self.count).rev() {
            self.entries[self.slot(j + parts.len())] = self.entries[self.slot(j)];
        }
        for (i, &part) in parts.iter().enumerate() {
            self.entries[self.slot(after + 1 + i)] = part;
        }
        self.count += parts.len();
        self.write = (self.write + parts.len()) % CAP;
    }

    /// Puts the added records behind the lights' phase and the water's.
    ///
    /// # Safety
    /// The entries are the title's live phase records; `extra` is not in
    /// use by any thread; `parallel` may be asked about phase numbers 1 and 11.
    unsafe fn split(&mut self, base: usize, extra: &mut [Extra; 4], parallel: impl Fn(u32) -> bool) -> Frame {
        let mut frame = Frame::default();
        if !self.valid() || !(4..MAX_PHASES).contains(&self.count) {
            return frame;
        }
        // The lights first: they matter more when the ring has room for one split only.
        for (id, entry, range) in [(1, LIGHT, 0..3), (11, WATER, 3..4)] {
            if self.count + range.len() > MAX_PHASES || !parallel(id) {
                continue;
            }
            for j in 0..self.count {
                let addr = self.entries[self.slot(j)];
                if addr == 0 || frame.extra.contains(&addr) {
                    continue;
                }
                // SAFETY: a live phase record, by contract.
                let p = unsafe { (addr as *const Phase).read() };
                if p.id != id || p.entry.checked_sub(base) != Some(entry) {
                    continue;
                }
                if id == 1 {
                    if p.dep != 0 {
                        continue;
                    }
                    frame.lighting = addr;
                } else {
                    frame.water = addr;
                    // Only the first part takes the title's wait. The second
                    // waits for the first's thread to start recording it.
                    frame.water_ready = p.dep == 0;
                }
                for i in range.clone() {
                    // Past the wrapper, so the function's prologue runs on
                    // the part's thread. The record's address says the part.
                    extra[i].phase = Phase { dep: 0, entry: p.entry + 16, ..p };
                    frame.extra[i] = extra_address(i);
                }
                self.insert(j, &frame.extra[range]);
                break;
            }
        }
        frame
    }
}

fn publish(frame: Frame) {
    {
        let mut f = flags();
        f.water_ready = frame.water_ready;
        f.a1_done = false;
        f.past_46 = false;
    }
    LIGHTING.store(frame.lighting, Ordering::Release);
    WATERING.store(frame.water, Ordering::Release);
    for (used, addr) in EXTRAS_USED.iter().zip(frame.extra) {
        used.store(addr, Ordering::Release);
    }
}

/// Before `frame_run_render_phases(list)` runs: the parts' records go into
/// the list. The render thread's.
pub fn begin(list: usize) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let base = image();
    let frame = if list == 0 {
        Frame::default()
    } else {
        // SAFETY: only the render thread runs this, before any recording
        // thread has a job of the frame, and the call before joined every
        // user of EXTRA. The list has 128 record pointers, then its three
        // counters; its entries are live phase records, and its flags have
        // a dword for every phase number.
        unsafe {
            let flags = ((list + LIST_FLAGS) as *const usize).read();
            let counters = (list + LIST_COUNTERS) as *mut u32;
            let mut ring = Ring {
                entries: &mut *((list + LIST_RING) as *mut [usize; CAP]),
                write: counters.read() as usize,
                read: counters.add(1).read() as usize,
                count: counters.add(2).read() as usize,
            };
            let before = ring.count;
            let frame = ring.split(base, &mut *EXTRA.0.get(), |id| {
                flags != 0 && (flags as *const u32).add(id as usize).read() != NOT_PARALLEL
            });
            if ring.count != before {
                counters.write(ring.write as u32);
                counters.add(2).write(ring.count as u32);
            }
            if frame.lighting != 0 {
                // The function's own test at 0x15B4DD8: the lights' state
                // (made once at the title's start) has a shadow state and
                // lights.
                let state = ((base + LIGHT_STATE) as *const usize).read();
                let shadows = ((state + 0x248) as *const u64).read() != 0 && ((state + 8) as *const u32).read() != 0;
                A2_SHADOWS.store(u8::from(shadows), Ordering::Relaxed);
            }
            frame
        }
    };
    publish(frame);
}

/// After `frame_run_render_phases` returned: no record stands for a part.
pub fn end() {
    if ACTIVE.load(Ordering::Acquire) {
        publish(Frame::default());
    }
}

/// A thread's part while it records a job, and the one it had before.
pub struct Entered {
    part: Part,
    previous: Part,
}

/// Before the call that records the job of the phase record at `phase`: the
/// thread's part is set, the water's second part waits for the first, and
/// the lights' fourth for the second to be past its marker: the second's
/// `0x35D89F0` (at `0x15B57F2`) reads `title+0x8D422A0`, which the
/// fourth's `0x142A430` writes. The lights' second waits for the first to
/// be at its end: the four parts split the recording, not only the lists,
/// and what the second sets for its thread and records next follows the
/// first's depth copy and render target unlock (`0x15B511B`).
pub fn enter(phase: usize) -> Entered {
    let part = part_of(phase);
    match part {
        Part::WaterA => signal(Part::WaterA),
        Part::WaterB => wait_for(Part::WaterA),
        Part::A2 => wait_for(Part::A1),
        Part::C => wait_for(Part::A2),
        _ => {}
    }
    Entered { part, previous: PART.replace(part) }
}

/// After that call.
pub fn leave(entered: Entered) {
    PART.set(entered.previous);
    // A part that returned before the call its waiter waits on lets that
    // one go too.
    if matches!(entered.part, Part::A1 | Part::A2) {
        signal(entered.part);
    }
}

/// The call that records a job is hooked (`crate::phases`): the parts are
/// made from the next frame on, if the calls were placed.
pub fn activate() {
    if image() != 0 {
        ACTIVE.store(true, Ordering::Release);
    }
}

unsafe extern "C" {
    fn larp_light_begin();
    fn larp_light_depth();
    fn larp_light_49();
    fn larp_light_lock();
    fn larp_water_begin();
    fn larp_water_6d();
    fn larp_light_viewport();
}

/// Places the release's detour and the ten calls inside the two phases,
/// for the image at `base` whose `frame_run_render_phases` is at `runner`;
/// nothing for another build. An error leaves the title's code patched in
/// part: the caller stops the start. Call before the title runs.
pub fn place(
    base: usize,
    runner: usize,
    detour: impl Fn(&str, usize, usize, &AtomicUsize) -> Result<(), String>,
) -> Result<(), String> {
    if runner != RUNNER {
        return Ok(());
    }
    // Before the first call is placed: the thunks read it.
    IMAGE.store(base, Ordering::Release);
    detour("the phase record's release", RELEASE, free_phase as *const () as usize, &RELEASE_ORIGINAL)?;
    for (site, target, hook) in [
        (VIEWPORT_SITE, SET_VIEWPORT, larp_light_viewport as *const ()),
        (0x015B_4B71, MARKER, larp_light_begin as *const ()),
        (A2_START, DEPTH, larp_light_depth as *const ()),
        (0x015B_58AE, MARKER, past_46 as *const ()),
        (0x015B_5C66, MARKER, larp_light_49 as *const ()),
        (0x015B_6207, HISTORY, history as *const ()),
        (0x015B_62EB, REFLECTION_LIGHTING, reflection_lighting as *const ()),
        (0x015B_63B4, LOCK_RT, larp_light_lock as *const ()),
        (0x0125_8B62, MARKER, larp_water_begin as *const ()),
        (0x0125_90BA, MARKER, larp_water_6d as *const ()),
    ] {
        // The whole call is compared, the function it names included.
        let rel = i32::try_from(target as i64 - site as i64 - 5).map_err(|_| format!("the call at title+{site:#x} is out of range"))?;
        let mut bytes = [0xE8; 5];
        bytes[1..].copy_from_slice(&rel.to_le_bytes());
        // SAFETY: the offsets are this build's (the caller's table is for
        // its hash, and the runner is where they expect it); each hook has
        // the replaced callee's ABI, and `call_site` compares the bytes.
        unsafe { larp_loader::call_site(base + site, &bytes, hook as usize) }
            .map_err(|e| format!("a split phase's call at title+{site:#x} not replaced: {e}"))?;
    }
    Ok(())
}

/// In place of the phase record's release: an added record stays out of the
/// title's pool, and the thread's current phase is cleared as the title's
/// function clears it.
extern "system" fn free_phase(manager: usize, phase: usize) -> u64 {
    if is_extra(phase) {
        if let Some(block) = larp_loader::title_tls_block() {
            // SAFETY: the title's function runs on a title thread and
            // clears this field of its thread-local block.
            unsafe { ((block + 0x10E8) as *mut usize).write(0) };
        }
        return 0;
    }
    // SAFETY: the address the detour stored before the title ran.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(RELEASE_ORIGINAL.load(Ordering::Acquire)) };
    original(manager, phase)
}

/// # Safety
/// The caller is in a split function's prologue with the thread's graphics
/// context `ctx`; `id_rva` and `cbv_rva` are the build's global number and
/// constant buffer view.
unsafe fn bind_cbv(base: usize, ctx: usize, id_rva: usize, cbv_rva: usize) {
    // SAFETY: the two numbers index the same tables of the context as the title's setter.
    unsafe {
        let id = u32::from(*((base + id_rva) as *const u16));
        if id == 0 {
            return;
        }
        let slot = (id >> 2) as usize;
        let cbv = base + cbv_rva;
        let cell = (ctx + 0x5540 + slot * 8) as *mut usize;
        if cell.read() != cbv {
            cell.write(cbv);
            let dirty = (ctx + 0x20) as *mut u64;
            dirty.write(dirty.read() | (0x1000u64 << (id & 3)));
            let notify: extern "system" fn(usize, u32, u32) = std::mem::transmute(base + 0x04DA_8E20);
            notify(ctx, id, 0);
            *((ctx + 0x70C0 + slot * 2) as *mut u16) = 0;
        }
    }
}

/// The two constant buffers of the deferred mirrors, set on `ctx` as the
/// lights' second part sets them (`title+0x025E_83D0`, after its history
/// call at `0x15B54DB`): the flags, and the blend weights with their two
/// fades over the frame's time.
///
/// # Safety
/// On a recording thread of the lights, with its graphics context `ctx`.
unsafe fn bind_mirror_cbvs(base: usize, ctx: usize) {
    #[repr(C, align(16))]
    struct Constants<T>(T);
    // SAFETY: the build's mirror ids, values and functions, called as
    // `0x025E_83D0` calls them.
    unsafe {
        let upload: extern "system" fn(usize, u32, *const u8, usize) -> usize = std::mem::transmute(base + 0x04E3_D460);
        let notify: extern "system" fn(usize, u32, usize) = std::mem::transmute(base + 0x04DA_8E20);
        let set = |id: u16, data: *const u8, len: usize| {
            let at = upload(ctx, u32::from(id), data, len);
            notify(ctx, u32::from(id), at);
            *((ctx + 0x70C0 + usize::from(id >> 2) * 2) as *mut u16) = 0;
        };
        let flags_id = *((base + 0x0765_8A00) as *const u16);
        if flags_id != 0 {
            let flags = Constants([*((base + 0x0765_8974) as *const u32), 0, 0, 0]);
            set(flags_id, flags.0.as_ptr().cast(), size_of_val(&flags));
        }
        let blend_id = *((base + 0x0765_8A02) as *const u16);
        if blend_id != 0 {
            let weights: extern "system" fn() -> *const [f32; 5] = std::mem::transmute(base + 0x025E_85C0);
            let tau: extern "system" fn() -> f32 = std::mem::transmute(base + 0x025E_6980);
            let expf: extern "system" fn(f32) -> f32 = std::mem::transmute(base + 0x05F4_0780);
            let [w0, w1, w2, w3, w4] = *weights();
            let dt = *((base + 0x0A94_3794) as *const f32);
            let fade = expf(-dt / tau());
            let half = expf(dt / (tau() * -0.5));
            let blend = Constants([w0, w1, w2, w3, w4, 0.0, 0.0, 0.0, fade, half, 0.0, 0.0]);
            set(blend_id, blend.0.as_ptr().cast(), size_of_val(&blend));
        }
    }
}

/// Sets for the thread what the code a later part jumps over would have
/// set. The command lists stay next to each other in the title's order.
///
/// # Safety
/// Called at the lights' or the water's first marker call on the thread
/// that records `part`; for the water, `object` is the phase object that
/// holds the viewports.
unsafe fn bind_part(base: usize, part: Part, object: usize) {
    let Some(block) = larp_loader::title_tls_block() else {
        return;
    };
    // SAFETY: the title has set up this thread's block and graphics
    // context; the objects' viewports are there for the added threads'
    // index bytes too (`crate::subrender`).
    unsafe {
        let ctx = *((block + 0x12A8) as *const usize);
        if part != Part::WaterB {
            *((block + 0x973) as *mut u8) = 1;
            ((block + 0x974) as *mut u32).write_unaligned(0);
            if part != Part::A2 {
                *((block + 0x9A0) as *mut u32) = 0;
                *((block + 0x9A4) as *mut u8) = 1;
                *((block + 0x9A5) as *mut u8) = 0;
            }
        }
        if ctx != 0 {
            let bind: extern "system" fn(usize) = std::mem::transmute(base + 0x050D_0D10);
            bind(ctx);
            bind_cbv(base, ctx, 0x0876_A790, 0x0876_A750);
            bind_cbv(base, ctx, 0x0876_F2E0, 0x0876_F2A0);
            if part == Part::C {
                bind_mirror_cbvs(base, ctx);
            }
        }
        if part == Part::WaterB {
            let worker = *((block + 0x1294) as *const u8) as usize;
            let viewport: extern "system" fn(usize) = std::mem::transmute(base + 0x0500_3EE0);
            let global: extern "system" fn(u32) = std::mem::transmute(base + 0x050C_C3C0);
            viewport(object + 0x7C0 + worker * 0x730);
            global(0);
        }
        if part != Part::A2 {
            for rva in [DEPTH, 0x001D_9C50, 0x001D_9CF0, 0x0357_4440] {
                let bind: extern "system" fn() = std::mem::transmute(base + rva);
                bind();
            }
        }
        if part == Part::WaterB && ctx != 0 {
            scene_colour_uav(base, ctx);
        }
    }
}

/// On the water's second part, at its start: the request that puts the
/// scene colour in its UAV state, as the title makes it at `0x1259248`
/// (the view from `0x5425710`, its texture's range, through `0x4DBCE00`
/// with code `0x105`). Whole, the phase's list has that request last
/// before marker 0x6D (`0x93D998`, at the end of `0x3276190`); split, it
/// ends the first part's list, and the sky's dispatch in the second
/// (`0x1185F13`, `CS_SkyMain` 348e1e8c414c7eca), which writes the scene
/// colour through a UAV with no request of its own, found it moved to a
/// render target by the list's first tracked use: tiles of the sky read
/// back as zero, small black squares flickering in the sky.
///
/// # Safety
/// On the water's second recording thread, at its start, with its
/// graphics context `ctx`.
unsafe fn scene_colour_uav(base: usize, ctx: usize) {
    // SAFETY: the build's getter, view, texture and context fields, as the
    // title's own request at 0x1259248 reads and passes them.
    unsafe {
        let view: extern "system" fn() -> usize = std::mem::transmute(base + 0x0542_5710);
        let view = view();
        if view == 0 {
            return;
        }
        let texture = *((view + 8) as *const usize);
        let limit = *((base + 0x0A94_3AB8) as *const u16);
        if (*((texture + 0x12) as *const u16)).wrapping_sub(1) >= limit {
            return;
        }
        let mut range = [0u8; 8];
        std::ptr::copy_nonoverlapping((view + 0x12) as *const u8, range.as_mut_ptr(), 6);
        *((ctx + 0x121A4) as *mut u8) = 1;
        let request: extern "system" fn(usize, u8, usize, *const u8, u16) = std::mem::transmute(base + 0x04DB_CE00);
        request(ctx, 1, texture, range.as_ptr(), 0x105);
    }
}

/// At the lights' prologue's call that makes the phase's viewport the
/// thread's (`0x15B4B3A`): a part takes a copy of its own, made now, and
/// its thread uses that. The function was written for one thread: its
/// code changes the viewport in place as it goes (world matrices through
/// `0x4E3D5C0`, the jitter taken out and put back with the projection made
/// again through `0x146C320`, clip planes through `0x20CF4A0`) while it
/// reads and uploads it, so four parts on one viewport changed each
/// other's matrices halfway. 0: the phase is whole, it keeps the phase's.
extern "C" fn own_viewport(shared: usize) -> usize {
    let i = match PART.get() {
        Part::A1 => 0,
        Part::A2 => 1,
        Part::B => 2,
        Part::C => 3,
        _ => return 0,
    };
    let own = VIEWPORTS[i].0.get() as usize;
    // SAFETY: the phase's viewport, which no part changes (each changes
    // its own), and this part's, which only this thread uses.
    unsafe { std::ptr::copy_nonoverlapping(shared as *const u8, own as *mut u8, VIEWPORT_SIZE) };
    own
}

/// In place of the lights' marker call their second part ends its wait at.
extern "system" fn past_46(ctx: usize, id: u32) -> u64 {
    if PART.get() == Part::A2 {
        signal(Part::A2);
    }
    // SAFETY: the marker the compared call named, with its arguments.
    let marker: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(image() + MARKER) };
    marker(ctx, id)
}

/// In place of the lights' history call: the third part waits here for the
/// second to be past its marker, and after the call sets the deferred
/// mirrors' view and constants the second part set after its own history
/// call (`0x15B552D` and `0x15B5532`), which the third's code reads.
extern "system" fn history(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let part_b = PART.get() == Part::B;
    if part_b {
        wait_for(Part::A2);
    }
    let base = image();
    // SAFETY: the function the compared call named, with its four register arguments.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(base + HISTORY) };
    let result = original(a, b, c, d);
    if part_b && let Some(block) = larp_loader::title_tls_block() {
        // SAFETY: a lights' recording thread with its graphics context; the
        // view's setter is called as `0x15B552D` calls it.
        unsafe {
            let ctx = *((block + 0x12A8) as *const usize);
            let bind_view: extern "system" fn(usize, u8) = std::mem::transmute(base + 0x0202_E7D0);
            bind_view(ctx, 0);
            bind_mirror_cbvs(base, ctx);
        }
    }
    result
}

/// In place of the lights' call that lights the reflections' rays: the third
/// part waits here too for the second to be past its marker. The first bind
/// of a global block in a frame runs the block's setter on the binding
/// thread's context, and for the reflections' block (0x2F) the title makes it
/// at `0x15B5723`, in the second part ahead of its marker. The third's own
/// first bind of it is in this call, and `0x15B61F4` jumps over the history
/// call and its wait when no mirror is on screen: the setter then ran in the
/// middle of the third's pass and replaced views bound there.
extern "system" fn reflection_lighting() -> u64 {
    if PART.get() == Part::B {
        wait_for(Part::A2);
    }
    // SAFETY: the function the compared call named; it takes no arguments.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(image() + REFLECTION_LIGHTING) };
    original()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Boundary {
    LightBegin,
    Depth,
    Marker49,
    LockRt,
    WaterBegin,
    Marker6d,
}

/// Where the thread recording `part` goes on from `boundary`, when not on
/// into the call there: a later part's start, or the function's end.
fn redirect(boundary: Boundary, part: Part) -> Option<usize> {
    use Boundary::*;
    match (boundary, part) {
        (LightBegin, Part::A2) => Some(A2_START),
        (LightBegin, Part::B) => Some(0x015B_5C3C),
        (LightBegin, Part::C) => Some(0x015B_63AB),
        (Depth, Part::A1) | (Marker49, Part::A2) | (LockRt, Part::B) => Some(0x015B_6D84),
        (WaterBegin, Part::WaterB) => Some(0x0125_90B2),
        // The water's end without the second's 0x35984B0, but with the
        // call that takes the thread's viewport back (0x200F610).
        (Marker6d, Part::WaterA) => Some(0x0125_9370),
        _ => None,
    }
}

/// The thunks' question: the address to jump to from call `site`, or 0 to
/// make the call as the title would. `object` is the function's `rdi`.
extern "C" fn route(site: usize, object: usize) -> usize {
    let boundary = match site {
        0 => Boundary::LightBegin,
        1 => Boundary::Depth,
        2 => Boundary::Marker49,
        3 => Boundary::LockRt,
        4 => Boundary::WaterBegin,
        _ => Boundary::Marker6d,
    };
    let part = PART.get();
    let Some(target) = redirect(boundary, part) else {
        return 0;
    };
    if part == Part::A1 {
        // The first part's end: the second records on from here.
        signal(Part::A1);
    }
    let base = image();
    if part == Part::WaterA
        && let Some(block) = larp_loader::title_tls_block()
    {
        // What the water's end does first (0x1259366): 0x4ADDF0 ends the
        // render targets on the part's context (clears its +0x1237C).
        // SAFETY: the thread's graphics context, as the title passes it.
        unsafe {
            let end_targets: extern "system" fn(usize) = std::mem::transmute(base + 0x004A_DDF0);
            end_targets(*((block + 0x12A8) as *const usize));
        }
    }
    if matches!(boundary, Boundary::LightBegin | Boundary::WaterBegin) {
        // SAFETY: the function's prologue has run on this thread, and the thunk passes its rdi.
        unsafe { bind_part(base, part, object) };
    }
    base + target
}

// The six calls take rcx and rdx at most: both are kept across `route`,
// with the shadow space and the stack aligned. A jump away drops only the
// replaced call's return address. The code the lights' later parts jump
// over also set rdi: the phase's object for the third and fourth, which
// start past 0x15B59ED, and the shadow flag in dil for the second.
std::arch::global_asm!(
    r#"
    .macro phase_call name, site, target
    .globl \name
\name:
    push rcx
    push rdx
    sub rsp, 0x28
    mov ecx, \site
    mov rdx, rdi
    call {route}
    add rsp, 0x28
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    mov rax, [rip + {image}]
    add rax, \target
    jmp rax
1:
    add rsp, 8
    .if \site == 0
    mov rdi, [rip + {image}]
    add rdi, {a2_start}
    cmp rax, rdi
    mov rdi, rbx
    jne 2f
    movzx edi, byte ptr [rip + {a2_shadows}]
2:
    .endif
    jmp rax
    .endm
    phase_call larp_light_begin, 0, {marker}
    phase_call larp_light_depth, 1, {depth}
    phase_call larp_light_49, 2, {marker}
    phase_call larp_light_lock, 3, {lock_rt}
    phase_call larp_water_begin, 4, {marker}
    phase_call larp_water_6d, 5, {marker}

    // The viewport's setter takes rcx only. The caller also keeps the
    // viewport at its [rsp+0x98] (ours +0xA0, past the return address)
    // and passes it on later: a part's own goes there too.
    .globl larp_light_viewport
larp_light_viewport:
    push rcx
    sub rsp, 0x20
    call {own_viewport}
    add rsp, 0x20
    pop rcx
    test rax, rax
    jz 1f
    mov rcx, rax
    mov [rsp + 0xA0], rax
1:
    mov rax, [rip + {image}]
    add rax, {set_viewport}
    jmp rax
    "#,
    route = sym route, own_viewport = sym own_viewport, set_viewport = const SET_VIEWPORT, image = sym IMAGE, a2_shadows = sym A2_SHADOWS, a2_start = const A2_START, marker = const MARKER, depth = const DEPTH, lock_rt = const LOCK_RT,
);
