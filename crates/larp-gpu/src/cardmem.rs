//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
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
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The system's budget.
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
}

static LOOK: Mutex<Look> =
    Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0, placed_since: 0, in_flight: 0 });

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
    l.figures = host.video_memory().map(|[budget, used, ..]| Figures { budget, used });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.reset_charges();
    (l.frame, l.at) = (frame, Some(Instant::now()));
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them ([`refresh`]). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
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
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    !matches!(admit(bytes, false), Admit::Refused)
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

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
pub(crate) fn share_pool() -> bool {
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    }
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;


#[cfg(test)]
mod tests {
    use super::*;

    /// A look with a budget of 1,000 MB, 700 MB in use: four fifths leave 100 MB.
    fn look() -> Look {
        let figures = Some(Figures { budget: 1000 << 20, used: 700 << 20 });
        Look { frame: 0, at: None, figures, heaps: 0, placed_since: 0, in_flight: 0 }
    }

    #[test]
    fn no_figures_admit_nothing_to_reserve() {
        let mut l = look();
        l.figures = None;
        assert_eq!(admit_in(&mut l, 16 << 20, true), Admit::NoFigures);
        assert_eq!((l.placed_since, l.in_flight), (0, 0));
    }

    /// What is placed and what is in flight both count; the last 16 MiB go once.
    #[test]
    fn the_last_room_is_granted_once() {
        let mut l = look();
        assert_eq!(admit_in(&mut l, 84 << 20, false), Admit::Granted);
        assert_eq!(admit_in(&mut l, 16 << 20, true), Admit::Granted);
        assert_eq!(admit_in(&mut l, 16 << 20, true), Admit::Refused);
        assert_eq!(admit_in(&mut l, 1, false), Admit::Refused);
        assert_eq!((l.placed_since, l.in_flight), (84 << 20, 16 << 20));
    }

    /// A look clears what was placed since the last (the use now has it), not what is in flight.
    #[test]
    fn in_flight_bytes_outlive_a_look() {
        let mut l = look();
        assert_eq!(admit_in(&mut l, 16 << 20, true), Admit::Granted);
        assert_eq!(admit_in(&mut l, 16 << 20, false), Admit::Granted);
        l.reset_charges();
        assert_eq!((l.placed_since, l.in_flight), (0, 16 << 20));
        assert_eq!(admit_in(&mut l, 84 << 20, false), Admit::Granted);
        assert_eq!(admit_in(&mut l, 1, false), Admit::Refused);
    }

    /// A reservation committed after a look moves its bytes from in flight to placed; one given
    /// back takes only its own bytes.
    #[test]
    fn a_reservation_commits_or_cancels_its_own_bytes() {
        let mut l = look();
        assert_eq!(admit_in(&mut l, 16 << 20, true), Admit::Granted);
        assert_eq!(admit_in(&mut l, 16 << 20, true), Admit::Granted);
        l.reset_charges();
        l.commit(16 << 20);
        assert_eq!((l.placed_since, l.in_flight), (16 << 20, 16 << 20));
        l.cancel(16 << 20);
        assert_eq!((l.placed_since, l.in_flight), (16 << 20, 0));
    }
}
