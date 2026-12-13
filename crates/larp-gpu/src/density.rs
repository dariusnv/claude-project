//! The crowd and traffic density options (`crowd_density`,
//! `traffic_density`; `larp_hle`'s settings, F10): the title's population
//! density getters (`larp_game::hooks::Population`) return a multiplier in
//! xmm0, and `apps/larp` `hooks.rs` `population` detours them to multiply
//! it by [`CROWD`], [`CROWD_POOL`] or [`TRAFFIC`] on its way back. From
//! vodka (skuza-oss, 225e47f8), itself larpcity/larp PR #2563: its getters,
//! its scales (0 to 1.5, the people pool's share held to 1) and its rule
//! that a group whose getters were not all hooked stays at the title's own.
//!
//! Ours, after dilih's port: the hooks are placed only when a density other
//! than 100% is set at the start, so the default runs the title's code as
//! it was. And `auto`: the density follows the frame time, 100% while the
//! frames keep up with the frame-rate cap, then lower by 5% steps (down to
//! 50%) while the CPU's part of the frame misses the cap for seconds on
//! end, and back up by 5% steps after a long stretch well under it
//! ([`frame`]). The getters only steer how many people and vehicles the
//! title spawns and keeps around: none is taken away by the layer, and a
//! step of 5% a few seconds apart shows as a gradual thinning.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The value of the `auto` choice.
pub const AUTO: f64 = -1.0;

const ONE: u32 = 1.0_f32.to_bits();

/// The scales the hooks' `vmulss` reads, as f32 bits: 1.0 (the title's own)
/// until a group's hooks are all placed.
pub static CROWD: AtomicU32 = AtomicU32::new(ONE);
/// The people pool's share to fill: the crowd's scale, at most 1.
pub static CROWD_POOL: AtomicU32 = AtomicU32::new(ONE);
pub static TRAFFIC: AtomicU32 = AtomicU32::new(ONE);

/// The two groups of getters.
#[derive(Clone, Copy)]
pub enum Group {
    Crowd,
    Traffic,
}

/// What is asked of each group, as f32 bits: a scale, or `AUTO`.
static ASKED: [AtomicU32; 2] = [AtomicU32::new(ONE), AtomicU32::new(ONE)];
/// Which groups had every getter hooked.
static HOOKED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
/// The scale `auto` gives, as f32 bits.
static TRIM: AtomicU32 = AtomicU32::new(ONE);
/// A hooked group is at `auto`: the frames are watched ([`frame`]).
static TRIMMING: AtomicBool = AtomicBool::new(false);
/// The driver's low latency sleep since the last frame, in ns
/// (`crate::reflex`): time the CPU waited for the card.
static SLEPT: AtomicU64 = AtomicU64::new(0);

/// The lowest scale `auto` goes to, and its step.
const FLOOR: f32 = 0.5;
const STEP: f32 = 0.05;
/// `auto` steps down after this many seconds on end whose CPU frame time
/// was above the cap's interval by [`OVER`], and up after [`CALM`] seconds
/// on end under [`UNDER`] of it; seconds between the two count for
/// neither.
const MISSES: u32 = 3;
const CALM: u32 = 10;
const OVER: f32 = 1.03;
const UNDER: f32 = 0.85;
/// Frames longer than this (loads, menus, hitches) are not counted.
const LONGEST_MS: f32 = 100.0;

fn load(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Relaxed))
}

/// The scale a group's hooks multiply by.
fn effective(group: Group) -> f32 {
    let i = group as usize;
    if !HOOKED[i].load(Relaxed) {
        return 1.0;
    }
    let asked = load(&ASKED[i]);
    if asked < 0.0 { load(&TRIM) } else { asked }
}

fn sync() {
    let crowd = effective(Group::Crowd);
    CROWD.store(crowd.to_bits(), Relaxed);
    CROWD_POOL.store(crowd.min(1.0).to_bits(), Relaxed);
    TRAFFIC.store(effective(Group::Traffic).to_bits(), Relaxed);
    let auto = |g: Group| HOOKED[g as usize].load(Relaxed) && load(&ASKED[g as usize]) < 0.0;
    TRIMMING.store(auto(Group::Crowd) || auto(Group::Traffic), Relaxed);
}

/// The density asked of `group`: a choice's value (`AUTO` for `auto`), or
/// `None`, the title's own.
pub fn set(group: Group, value: Option<f64>) {
    let v = match value {
        Some(v) if v == AUTO => -1.0,
        Some(v) if v.is_finite() => v.clamp(0.0, 1.5) as f32,
        _ => 1.0,
    };
    ASKED[group as usize].store(v.to_bits(), Relaxed);
    sync();
}

/// Whether the start should place the hooks: a density other than 100% is
/// asked of either group.
pub fn placing() -> bool {
    ASKED.iter().any(|a| a.load(Relaxed) != ONE)
}

/// Which groups had every getter hooked (`apps/larp` `hooks.rs`
/// `population`); the others stay at the title's own.
pub fn hooked(crowd: bool, traffic: bool) {
    HOOKED[0].store(crowd, Relaxed);
    HOOKED[1].store(traffic, Relaxed);
    sync();
}

/// Whether a change of `group`'s density takes effect in this run.
pub fn live(group: Group) -> bool {
    HOOKED[group as usize].load(Relaxed)
}

/// The scales now applied, crowd and traffic, each with whether it is
/// `auto`'s (the performance panel, `crate::hud`).
pub(crate) fn now() -> [(f32, bool); 2] {
    [Group::Crowd, Group::Traffic].map(|g| (effective(g), live(g) && load(&ASKED[g as usize]) < 0.0))
}

/// Whether the frames are watched for `auto`.
pub(crate) fn trimming() -> bool {
    TRIMMING.load(Relaxed)
}

/// The driver's low latency sleep took `d` (`crate::reflex`).
pub(crate) fn slept(d: Duration) {
    SLEPT.fetch_add(d.as_nanos() as u64, Relaxed);
}

struct Watch {
    /// The CPU frame time, smoothed over about a second.
    average: f32,
    /// Frames counted since it was judged last.
    counted: u32,
    /// When it is judged next, and the seconds on end it was over or under.
    next: Option<Instant>,
    over: u32,
    under: u32,
}

static WATCH: Mutex<Watch> = Mutex::new(Watch { average: 0.0, counted: 0, next: None, over: 0, under: 0 });

/// A frame of `frame_ms` ended at `now`, of which `cpu_ms` was the CPU's
/// part: its time less the title's sleep on its frame clock and the
/// present (which waits while the card is behind); the driver's low
/// latency sleep is taken off here. Once a second the average goes against
/// the interval of the frame-rate cap `cap` (none: nothing changes), and
/// `auto`'s scale steps after a sustained miss or calm.
pub(crate) fn frame(now: Instant, frame_ms: f32, cpu_ms: f32, cap: u32) {
    let slept = SLEPT.swap(0, Relaxed) as f32 / 1e6;
    let cpu = (cpu_ms - slept).max(0.0);
    let mut w = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    if frame_ms <= LONGEST_MS {
        let k = (frame_ms / 1000.0).min(1.0);
        w.average += (cpu - w.average) * k;
        w.counted += 1;
    }
    // Watched afresh after a pause (`auto` was off).
    let next = w.next.filter(|&next| now < next + Duration::from_secs(2));
    let Some(next) = next else {
        w.average = cpu;
        w.next = Some(now + Duration::from_secs(1));
        return;
    };
    if now < next || cap == 0 {
        return;
    }
    w.next = Some(now + Duration::from_secs(1));
    // A second of loading or hitches only is not judged, and breaks a run.
    if std::mem::take(&mut w.counted) == 0 {
        w.over = 0;
        w.under = 0;
        return;
    }
    let interval = 1000.0 / cap as f32;
    let trim = load(&TRIM);
    let mut to = trim;
    if w.average > interval * OVER {
        w.under = 0;
        w.over += 1;
        if w.over >= MISSES {
            w.over = 0;
            to = (trim - STEP).max(FLOOR);
        }
    } else if w.average < interval * UNDER {
        w.over = 0;
        w.under += 1;
        if w.under >= CALM {
            w.under = 0;
            to = (trim + STEP).min(1.0);
        }
    } else {
        w.over = 0;
        w.under = 0;
    }
    drop(w);
    if to != trim {
        // Whole percents, so the steps add up to 100% again exactly.
        TRIM.store(((to * 100.0).round() / 100.0).to_bits(), Relaxed);
        sync();
    }
}
