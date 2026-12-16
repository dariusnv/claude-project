//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed. Nothing of the title's sizes itself by the host's
//! card (its budgets are constants by console), so the bound is the layer's
//! to keep.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **A dip of the budget** is followed late ([`History`]): the system lowers
//! its figure for seconds at a time (another program takes memory and gives
//! it back) and each dip, taken at once, had the kept mip textures dropped
//! and heaps refused for no lasting reason, to be read, detiled and uploaded
//! again when the title came back to them. A higher budget is taken at
//! once; a lower one only after it has stood [`GRACE`], then [`STEP`] every
//! [`INTERVAL`], unless the use is at the lower budget's target already.
//!
//! **The physical room** ([`second`]). The system's budget is what it
//! accounts to this process, not what the card can hold beside the other
//! programs on it (a browser, a recorder): where the budget is more than is
//! physically free, the system moves the process's memory to the PC's and
//! frames take far longer. NVML is the one source of the card's use by every
//! program. While the process's use is past the card's memory less the
//! others' less a margin, the budget is held at that target's
//! ([`Physical::bound`]). And what the system has moved to the PC's memory
//! since the card was last with room counts as use of the card ([`Spill`]):
//! a card the system already spills is over, whatever its own use reads.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it;
//! - the rest is required and is never refused.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The system's budget, a dip of it followed late ([`History`]).
    pub(crate) budget: u64,
    /// The card's own memory in use, by the system's count, with what the
    /// system moved to the PC's memory since the card was last with room
    /// ([`Spill`]).
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// How long a lower budget stands before the layer follows it, and how it
/// then follows: so many bytes each interval ([`History`]).
const GRACE: Duration = Duration::from_secs(3);
const STEP: u64 = 512 << 20;
const INTERVAL: Duration = Duration::from_secs(1);

/// The budget in force against the system's ([`History::observe`]).
struct History {
    /// The last look's time: a pause between looks (a load with no frames)
    /// starts a lower budget's wait again.
    last: Option<Instant>,
    /// A lower budget being waited out: when the next step is due, and the
    /// highest the system gave meanwhile.
    next: Option<(Instant, u64)>,
    /// The budget in force.
    effective: u64,
}

impl History {
    const fn new() -> Self {
        History { last: None, next: None, effective: 0 }
    }

    /// The budget in force at `now`, the budget to follow being `raw`
    /// (the system's, bound by the physical room). A budget at or above
    /// the one in force is taken at once, and so is a lower one while
    /// `tight`: the use has reached the target of the system's own budget,
    /// so the card is short now, and what can be given up is. Else the lower
    /// one is taken after [`GRACE`], [`STEP`] every [`INTERVAL`], and never
    /// below the highest figure given while it waited.
    fn observe(&mut self, now: Instant, raw: u64, tight: bool) -> u64 {
        let previous = self.last.replace(now);
        if previous.is_some_and(|at| now.duration_since(at) > Duration::from_millis(1500)) {
            self.next = None;
        }
        if tight || raw >= self.effective {
            self.effective = raw;
            self.next = None;
        } else {
            let (due, peak) = self.next.get_or_insert((now + GRACE, raw));
            *peak = (*peak).max(raw);
            if now >= *due {
                self.effective = (*peak).max(self.effective.saturating_sub(STEP));
                self.next = (self.effective > raw).then_some((now + INTERVAL, raw));
            }
        }
        self.effective
    }
}

/// How often [`second`] is asked for.
const SECOND: Duration = Duration::from_secs(1);

/// The most left free on the card beside every program's use: that, or a
/// fifteenth of a smaller card.
const ROOM_MOST: u64 = 1024 << 20;

/// The physical room of the card, as [`second`] last found it.
struct Physical {
    /// What the process's use may be: the card's memory less the other
    /// programs' use less the margin. 0: not known (no NVML).
    target: AtomicU64,
    /// Whether the use is past the target, and until it is half the margin
    /// under it again.
    tense: AtomicBool,
}

static PHYSICAL: Physical = Physical { target: AtomicU64::new(0), tense: AtomicBool::new(false) };

impl Physical {
    /// The system's `budget`, or while the card is physically tense the
    /// budget whose target is the physical one ([`budget_for`]), if that is
    /// lower; never under half the system's.
    fn bound(&self, budget: u64) -> u64 {
        let target = self.target.load(Relaxed);
        if target == 0 || !self.tense.load(Relaxed) {
            return budget;
        }
        budget.min(budget_for(target).max(budget / 2))
    }
}

/// The budget whose [`Figures::target`] is `target`.
fn budget_for(target: u64) -> u64 {
    target.saturating_add(target.div_ceil(15).max(MARGIN_LEAST))
}

/// Whether a use of `used` is past the physical `target`: once it is, until
/// it is half the `margin` under it.
fn tense(used: u64, target: u64, margin: u64, was: bool) -> bool {
    if was { used.saturating_add(margin / 2) > target } else { used > target }
}

/// The card's memory in bytes by NVML, the driver's own count for every
/// program: (total, used). `None` without `nvml.dll` (it comes with the
/// driver, in System32) or its first card.
fn nvml_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
    type Proc = unsafe extern "system" fn() -> isize;
    type Init = unsafe extern "C" fn() -> i32;
    type ByIndex = unsafe extern "C" fn(u32, *mut *mut std::ffi::c_void) -> i32;
    type Memory = unsafe extern "C" fn(*mut std::ffi::c_void, *mut [u64; 3]) -> i32;
    static NVML: std::sync::OnceLock<Option<(usize, Memory)>> = std::sync::OnceLock::new();
    let &(device, memory) = NVML
        .get_or_init(|| {
            let name: Vec<u16> = "nvml.dll".encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name, System32 only; NVML's C entry points by their
            // documented signatures (`nvmlInit_v2`, `nvmlDeviceGetHandleByIndex_v2`,
            // `nvmlDeviceGetMemoryInfo`, whose structure is three qwords: total, free, used).
            unsafe {
                let module = LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
                if module.is_null() {
                    return None;
                }
                let init = std::mem::transmute::<Proc, Init>(GetProcAddress(module, c"nvmlInit_v2".as_ptr().cast())?);
                let by_index = std::mem::transmute::<Proc, ByIndex>(GetProcAddress(
                    module,
                    c"nvmlDeviceGetHandleByIndex_v2".as_ptr().cast(),
                )?);
                let memory =
                    std::mem::transmute::<Proc, Memory>(GetProcAddress(module, c"nvmlDeviceGetMemoryInfo".as_ptr().cast())?);
                if init() != 0 {
                    return None;
                }
                let mut device = std::ptr::null_mut();
                if by_index(0, &mut device) != 0 {
                    return None;
                }
                Some((device as usize, memory))
            }
        })
        .as_ref()?;
    let mut m = [0u64; 3];
    // SAFETY: the device handle NVML gave, and its structure of three qwords.
    (unsafe { memory(device as *mut std::ffi::c_void, &mut m) } == 0).then_some((m[0], m[2]))
}

/// The least growth of the PC's memory used for the card that counts as
/// spilled.
const SPILL_LEAST: u64 = 256 << 20;

/// What the system moved to the PC's memory since the card was last with
/// room ([`Spill::second`]), counted in [`Figures::used`].
static SPILLED: AtomicU64 = AtomicU64::new(0);

/// The PC's memory the process uses for the card (the system's count of the
/// shared segment), against what it was when the card last had room.
struct Spill {
    base: Option<u64>,
    /// The card's use reached the target, and has not been under it by the
    /// reserve since.
    held: bool,
}

impl Spill {
    /// The growth of `shared` to count as use, the card's own use being
    /// `used`: none while the card has room (the layer's own upload memory
    /// is in that segment and moves with the streaming). From the use
    /// reaching `ceiling` until it is at or under `floor`, what `shared`
    /// grew by over its lowest since, if [`SPILL_LEAST`] or more: the card
    /// is full, and what arrives in the PC's memory then is mostly what
    /// the system moved off it.
    fn second(&mut self, shared: u64, used: u64, floor: u64, ceiling: u64) -> u64 {
        if used >= ceiling {
            self.held = true;
        } else if used <= floor {
            self.held = false;
        }
        let base = match self.base {
            Some(base) if self.held => base.min(shared),
            _ => shared,
        };
        self.base = Some(base);
        let moved = shared - base;
        if moved >= SPILL_LEAST { moved } else { 0 }
    }
}

/// `crate::ahead`'s job of once a second, off the threads that hold the
/// layer's locks (NVML's call goes into the driver): the physical room of
/// the card ([`Physical`]) and what the system spilled ([`Spill`]).
pub(crate) fn second() -> crate::ahead::Step {
    static SPILL: Mutex<Spill> = Mutex::new(Spill { base: None, held: false });
    let Some([budget, used, _, shared]) = crate::host::host_if_initialized().and_then(|h| h.video_memory()) else {
        return crate::ahead::Step::Done;
    };
    if let Some((total, nvml_used)) = nvml_memory() {
        let margin = ROOM_MOST.min(total / 15);
        let others = nvml_used.saturating_sub(used);
        let target = total.saturating_sub(others).saturating_sub(margin);
        let was = PHYSICAL.tense.load(Relaxed);
        PHYSICAL.target.store(target, Relaxed);
        PHYSICAL.tense.store(tense(used, target, margin, was), Relaxed);
    }
    let f = Figures { budget, used };
    let spilled = SPILL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).second(
        shared,
        used,
        f.target().saturating_sub(f.reserve()),
        f.target(),
    );
    SPILLED.store(spilled, Relaxed);
    crate::ahead::Step::Done
}

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then; and what was
/// allowed against the budget since ([`admit`]).
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    /// The bytes [`may_place`] allowed, and reservations committed, since
    /// this look (the use of the next look has them).
    placed_since: u64,
    /// The bytes of [`Reservation`]s whose heaps are being made: kept
    /// across a look, until each is committed or given back.
    in_flight: u64,
    /// The budget in force against the system's.
    history: History,
    /// When [`second`] was last asked for.
    asked: Option<Instant>,
    /// How many looks were taken: what a holder of figures tells a newer look by
    /// ([`figures_with_look`]).
    count: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    placed_since: 0,
    in_flight: 0,
    history: History::new(),
    asked: None,
    count: 0,
});

impl Look {
    /// What a new look does to the charges: what was placed since the last is
    /// in the use now; reservations in flight are not, and stay.
    fn reset_charges(&mut self) {
        self.placed_since = 0;
    }

    /// A reservation's heap is in: its bytes count as placed this frame.
    fn commit(&mut self, bytes: u64) {
        self.in_flight = self.in_flight.saturating_sub(bytes);
        self.placed_since = self.placed_since.saturating_add(bytes);
    }

    /// A reservation given back: only its own bytes.
    fn cancel(&mut self, bytes: u64) {
        self.in_flight = self.in_flight.saturating_sub(bytes);
    }
}

fn lock_look() -> std::sync::MutexGuard<'static, Look> {
    LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Asks the system again at the first call of a frame (and after [`HELD`]
/// where none begins), with the lock held.
fn refresh(l: &mut Look, host: &crate::host::Host) {
    let frame = crate::frame::current();
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return;
    }
    let now = Instant::now();
    if l.asked.is_none_or(|at| now.duration_since(at) >= SECOND) {
        l.asked = Some(now);
        crate::ahead::want(crate::ahead::Job::CardRoom);
    }
    l.figures = match host.card_memory() {
        // A budget of 0 is a sample the system had nothing to say in, not a card with no room:
        // gone by, it has every kept texture dropped and every new heap refused until the next
        // look, and all of it streams back. The figures held stand.
        Some([0, _]) => l.figures,
        Some([budget, used]) => {
            let tight = used >= (Figures { budget, used }).target();
            let budget = l.history.observe(now, PHYSICAL.bound(budget), tight);
            Some(Figures { budget, used: used.saturating_add(SPILLED.load(Relaxed)) })
        }
        None => {
            l.history.next = None;
            None
        }
    };
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.reset_charges();
    l.count += 1;
    (l.frame, l.at) = (frame, Some(now));
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them ([`refresh`]). `None`: the system reports none,
/// or no host is made yet.
fn look() -> (Option<Figures>, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0);
    };
    let mut l = lock_look();
    refresh(&mut l, host);
    (l.figures, l.heaps)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// [`figures`] with the number of the look that gave them: another number, another look. A
/// frame that stands still (a load) is looked at again every [`HELD`].
pub(crate) fn figures_with_look() -> (Option<Figures>, u64) {
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0);
    };
    let mut l = lock_look();
    refresh(&mut l, host);
    (l.figures, l.count)
}

/// How far the card's own use is past the layer's target (0 at or under
/// it): what copies of title memory are let go by
/// (`crate::shadow::let_go_pressed`). Refusing new copies ([`may_place`])
/// bounds what is added, never what a run took on earlier.
pub(crate) fn over_target() -> u64 {
    figures().map_or(0, |f| f.used.saturating_sub(f.target()))
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks. A copy
/// allowed and then not made is given back ([`unplace`]).
pub(crate) fn may_place(bytes: u64) -> bool {
    !matches!(admit(bytes, false), Admit::Refused)
}

/// A copy of `bytes` that [`may_place`] allowed is not made after all: its
/// bytes no longer count as allowed since the look (a look between the two
/// has already dropped them, and then they come off newer ones).
pub(crate) fn unplace(bytes: u64) {
    let mut l = lock_look();
    l.placed_since = l.placed_since.saturating_sub(bytes);
}

/// What [`admit`] said.
#[derive(Debug, PartialEq, Eq)]
enum Admit {
    Granted,
    Refused,
    NoFigures,
}

/// The look refreshed, the room checked and the bytes charged, under one
/// hold of `LOOK` (never held across a heap's making): to the frame's
/// placements, or `in_flight` for a [`Reservation`].
fn admit(bytes: u64, in_flight: bool) -> Admit {
    let Some(host) = crate::host::host_if_initialized() else { return Admit::NoFigures };
    let mut l = lock_look();
    refresh(&mut l, host);
    admit_in(&mut l, bytes, in_flight)
}

/// [`admit`]'s check and charge, on a look already refreshed: the use, what
/// was allowed since the look and what is in flight stay under four fifths
/// of the budget.
fn admit_in(l: &mut Look, bytes: u64, in_flight: bool) -> Admit {
    let Some(f) = l.figures else { return Admit::NoFigures };
    let with = f.used.saturating_add(l.placed_since).saturating_add(l.in_flight).saturating_add(bytes);
    if with > f.budget / 10 * 8 {
        return Admit::Refused;
    }
    if in_flight {
        l.in_flight = l.in_flight.saturating_add(bytes);
    } else {
        l.placed_since = l.placed_since.saturating_add(bytes);
    }
    Admit::Granted
}

/// What [`reserve`] said.
pub(crate) enum Reserve {
    Granted(Reservation),
    Refused,
    NoFigures,
}

/// Room for a heap of `bytes` about to be made for copies of title memory
/// (`crate::ownedslab`), held against the budget as [`may_place`] counts it.
/// Unlike `may_place`, no figures means no.
pub(crate) fn reserve(bytes: u64) -> Reserve {
    match admit(bytes, true) {
        Admit::Granted => Reserve::Granted(Reservation { bytes }),
        Admit::Refused => Reserve::Refused,
        Admit::NoFigures => Reserve::NoFigures,
    }
}

/// A heap's bytes held against the budget while it is made: counted across
/// a look (`in_flight`), then charged to the frame's placements when the heap
/// is in ([`Reservation::commit`]), or given back when dropped (the heap was
/// not made or not wanted, or the maker unwound).
#[must_use]
pub(crate) struct Reservation {
    bytes: u64,
}

impl Reservation {
    /// The heap is in: its bytes count as placed this frame, until the next
    /// look sees them in the use.
    pub(crate) fn commit(mut self) {
        lock_look().commit(self.bytes);
        self.bytes = 0;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            lock_look().cancel(self.bytes);
        }
    }
}

