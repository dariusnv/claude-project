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
use std::time::{Duration, Instant};

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The system's budget, a dip of it followed late ([`History`]).
    pub(crate) budget: u64,
    /// The card's own memory in use, by the system's count.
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
    l.figures = match host.card_memory() {
        Some([budget, used]) => {
            let tight = used >= (Figures { budget, used }).target();
            let budget = l.history.observe(now, budget, tight);
            Some(Figures { budget, used })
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
/// what those heaps grew by since the frame's look and the copies of title
/// memory allowed since it or in flight ([`admit_in`]), stays at or under
/// the target. Heaps and copies of one frame come out of the same room. With
/// no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let Some(host) = crate::host::host_if_initialized() else { return true };
    let (figures, at_look, copies) = {
        let mut l = lock_look();
        refresh(&mut l, host);
        (l.figures, l.heaps, l.placed_since.saturating_add(l.in_flight))
    };
    let Some(f) = figures else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used.saturating_add(grown).saturating_add(copies).saturating_add(bytes) <= f.target()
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

