//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
//!
//! The title never asks for an interval under a sixtieth: with the
//! frame-rate cap (`frame_rate`) above 60, the cap's interval takes the
//! place of the title's ([`host_rate`]), else nothing above 60 is honoured.
//! From larpcity/larp 85d17ca2e (#2447), without its environment variable
//! and its display modes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
/// The title's last interval, in ns.
static TITLE_NS: AtomicU64 = AtomicU64::new(16_667_000);
/// The frame-rate cap's interval in place of the title's, in ns (0: the
/// title's).
static ASKED_NS: AtomicU64 = AtomicU64::new(0);

/// The interval the clock runs at: the cap's above 60, else the title's.
fn interval_now() -> Duration {
    match ASKED_NS.load(Ordering::Relaxed) {
        0 => Duration::from_nanos(TITLE_NS.load(Ordering::Relaxed)),
        ns => Duration::from_nanos(ns),
    }
}

/// Starts the clock afresh at `interval` from now, after the last tick
/// handed out.
fn restart(clock: &mut Option<Clock>, interval: Duration) {
    let first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
    *clock = Some(Clock { start: Instant::now(), interval, first });
}

/// The frame-rate cap the title's settings now have (`larp_hle`'s
/// settings, at each apply): above 60 its interval paces the frames in
/// place of the title's.
pub fn host_rate(fps: u32) {
    let ns = if fps > 60 { 1_000_000_000 / u64::from(fps) } else { 0 };
    if ASKED_NS.swap(ns, Ordering::Relaxed) != ns {
        let mut clock = clock();
        if clock.is_some() {
            restart(&mut clock, interval_now());
        }
    }
}
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let title = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    TITLE_NS.store(title.as_nanos() as u64, Ordering::Relaxed);
    // A new interval starts from now, after the last tick handed out.
    restart(&mut clock(), interval_now());
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// The interval the title runs at, in microseconds (a sixtieth before it
/// set one).
pub(crate) fn interval_us() -> u64 {
    clock().as_ref().map_or(SIXTIETH, |c| c.interval).as_micros() as u64
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), how long until it, and when it
/// is (the clock's start plus whole intervals: a wait for it ends there
/// however long the caller took to start waiting).
fn next_tick(kind: u32) -> (u64, Duration, Instant) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: interval_now(),
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    let wait = Duration::from_nanos(at.saturating_sub(elapsed) as u64);
    let deadline = c.start.checked_add(Duration::from_nanos(at as u64)).unwrap_or_else(|| Instant::now() + wait);
    (tick, wait, deadline)
}
/// The end of a wait for a tick that is spun, not slept: a sleep on Windows
/// ends up to a timer interval late, which shows as uneven frame times at
/// the cap.
/// 0.7 ms: a high-resolution sleep here wakes 0.02-0.52 ms late (the next
/// 0.5 ms timer interrupt), so 0.7 ms still ends on time in about 99.8% of
/// frames, at about a third of the spin of 1.5 ms.
const SPIN_MARGIN: Duration = Duration::from_micros(700);

/// Waits until `deadline`: sleeps to [`SPIN_MARGIN`] before it, then spins.
fn wait_until(deadline: Instant) {
    let sleep = deadline.saturating_duration_since(Instant::now()).saturating_sub(SPIN_MARGIN);
    if !sleep.is_zero() {
        std::thread::sleep(sleep);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates; a blocking flip that missed its tick moves
/// the start to now.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, deadline) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost a whole tick of
    // every such frame. Polls (a time-out shorter than a tick) answer as
    // before.
    if limit >= wait && tick > last(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
        // A blocking flip that missed its tick starts the clock from now on
        // that tick, so the next flip is a whole interval later: on the
        // fixed grid it came at the grid's next point however soon, and a
        // 30 ms frame at the 90 cap showed as 11.1, 30, 3 ms.
        if !origin && let Some(c) = clock().as_mut() && limit >= c.interval {
            c.start = Instant::now();
            c.first = tick;
        }
    }
    // The flip wait that paces the title is the frame log's headroom.
    let pace = (!origin).then(|| crate::perf::time(crate::perf::Work::Pace));
    let hr = if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        TIMEOUT
    } else {
        if !wait.is_zero() {
            wait_until(deadline);
        }
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    drop(pace);
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        crate::host::tick();
        crate::texjobs::frame();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}
