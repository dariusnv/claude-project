//! The title's stuck weather: the `weather_fix` option (on by default).
//!
//! The title picks each in-game day's weather from the active cycle of the
//! active season set (winter, spring, summer, autumn; two cycles each).
//! Three things of its own keep that schedule from being used, on the
//! consoles as here:
//!
//! 1. The season stays the first chapter's winter whatever the story's
//!    progress, and saves keep it, so the later seasons' weather (showers,
//!    storms, heavy rain) never comes.
//! 2. Scripts force a weather type (missions, activities and menus do, on
//!    purpose) and some never let go of it.
//! 3. A timed weather hold is only cleared, once its end time is past, on
//!    the path of the weather update that runs with no weather forced, so
//!    an expired hold stays while a type is forced or the weather frozen.
//!
//! One hook, at the entry of the title's weather update, on the thread the
//! title itself reads and writes this state on. About every three seconds,
//! while the option is on, it:
//!
//! - asks for the season of the furthest story chapter reached through the
//!   title's own season switch (set-cycle-by-hash) under the title's
//!   weather lock, as the title's own callers do; only forward (a later
//!   season is never taken back), only when first seen, after a load or a
//!   time skip or at a new chapter, and never while a script holds the
//!   weather or has since picked a season itself;
//! - lets go of a forced weather that is still on ten in-game minutes after
//!   a game save (the title does not save during a mission), or that has
//!   been on for a whole in-game day, through the title's own release, and
//!   never while a timed transition or hold runs;
//! - clears a hold the title's own test says is past, writing what the
//!   title writes.
//!
//! Which weather a day gets stays the title's schedule. No title code is
//! changed but the hook's jump, and no file is written. What the title's
//! own functions set here is state the title keeps in its saves as it keeps
//! any season it sets itself: a save made afterwards has the chapter's
//! season, and turning the option off does not take it back.
//!
//! Before the hook is placed every address is compared with the operand of
//! an instruction of the title that uses it, and the hooked and called
//! functions with their first bytes (`larp_game::hooks::Weather`); one
//! difference, or a build without the table, places nothing. The title's
//! tables behind pointers (the story flags, the season sets and their
//! cycles) are copied through the kernel (`ReadProcessMemory` of our own
//! process, which fails where a page is gone, without a fault) and only the
//! copies are looked at, with their sizes capped.
//!
//! From larpcity/larp's `crates/larp-hle/src/weather.rs` (v1.3.1, merged
//! to main in e04f8f0a): ported there from lowbit/ps5-gta6-weather
//! (GPL-3.0; the stale lock and season state machine, the expired hold) by
//! boludoz (PR 4458), the hook, the address checks and the season through
//! the title's own function by FIocker (PR 3744) after ZiZc3's VI-Patch
//! "Weather fix" 3.3 (ZiZc3, TaPiOn-, idarius: the story flags and the
//! seasons they stand for), and the forward-only season and the release
//! through the title's own function after sov87/larp-weather-fix
//! (GPL-3.0-or-later). Here: an F10 option on by default in place of its
//! off-by-default `LARP_WEATHER_FIX`, the addresses in the build's hook
//! table, no log lines but its warnings.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use larp_game::hooks::Weather;
use larp_loader::callhook::Regs;

/// How often the hook looks (the weather update runs far more often).
const POLL: Duration = Duration::from_secs(3);
/// More in-game minutes than this between two looks: a save loaded or the
/// time skipped.
const JUMP_MINUTES: i64 = 15;
/// In-game minutes a forced weather may stay before it is taken for left
/// behind: a whole in-game day.
const STALE_PIN_MINUTES: i64 = 24 * 60;
/// In-game minutes after a save for a mission's cleanup to finish.
const SAVE_GRACE_MINUTES: i64 = 10;
/// Asks for a season the title did not take, before that chapter is left.
const MOST_ASKS: u32 = 8;

const SET_BYTES: usize = 0x18;
const CYCLE_BYTES: usize = 0x28;
const FLAG_BYTES: usize = 12;
const SEASONS: usize = 4;
const MAX_CYCLES: usize = 8;
/// The most slots a flag table is taken to have (512 were seen in game).
const MAX_FLAG_SLOTS: u32 = 65_536;

/// The `weather_fix` option is off.
static OFF: AtomicBool = AtomicBool::new(false);
/// The build's table and the image's base, once the hook is placed.
static AT: std::sync::OnceLock<(&'static Weather, usize)> = std::sync::OnceLock::new();
/// Game saves the title has committed in this run (`modules::xgamesave`).
static SAVES: AtomicU64 = AtomicU64::new(0);
static STATE: Mutex<State> = Mutex::new(State::new());

/// The `weather_fix` option's value (`crate::settings`), at once.
pub(crate) fn set(on: bool) {
    OFF.store(!on, Relaxed);
}

/// The title has committed a save container of this name
/// (`modules::xgamesave`). Only the game's save slots count (`SARC...`),
/// not its profile and settings containers.
pub(crate) fn saved(container: &str) {
    if container.starts_with("SARC") {
        SAVES.fetch_add(1, Relaxed);
    }
}

/// Hooks the weather update of the image (BLAKE3 `blake3_hex`, `size` bytes
/// at `base`) if its build has the table and every checked byte is as
/// expected; a warning says why not otherwise. The `weather_fix` and
/// `rain_fix` options decide at each look whether the hook does anything.
/// Call before the title runs.
pub fn install(blake3_hex: &str, base: usize, size: usize) {
    let Some(w) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.weather.as_ref()) else {
        return;
    };
    // SAFETY: the image of `size` bytes mapped at `base`; no title thread
    // runs yet.
    let placed = unsafe { checks(w, base, size) }.and_then(|()| {
        let _ = AT.set((w, base));
        // SAFETY: the title's mapped code, its first bytes compared in
        // `checks` (whole instructions, position independent); no title
        // thread runs yet.
        unsafe { larp_loader::callhook::hook_entry(base + w.update.rva, w.update.entry, on_update) }
            .map_err(|e| format!("the weather update not hooked: {e}"))
    });
    if let Err(why) = placed {
        tracing::warn!("weather and rain fix: left out, nothing placed: {why}");
    }
}

/// Every address of the table, checked against the instructions of the
/// title that use it, and the functions against their first bytes.
///
/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn checks(w: &Weather, base: usize, size: usize) -> Result<(), String> {
    let bytes = |at: usize, len: usize| -> Option<&[u8]> {
        // SAFETY: inside the mapped image (checked against its size).
        (at.checked_add(len)? <= size).then(|| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) })
    };
    for u in w.uses {
        let d = u.op.len();
        let got = bytes(u.rva, u.len).filter(|b| b.starts_with(u.op)).map(|b| {
            let disp = i32::from_le_bytes([b[d], b[d + 1], b[d + 2], b[d + 3]]);
            (u.rva as i64 + u.len as i64 + i64::from(disp)) as usize
        });
        if got != Some(u.target) {
            return Err(format!("title+{:#x} does not reach title+{:#x} ({got:x?})", u.rva, u.target));
        }
    }
    for f in [&w.update, &w.hold_expired, &w.clear_forced, &w.set_cycle_by_hash] {
        if bytes(f.rva, f.entry.len()) != Some(f.entry) {
            return Err(format!("the function at title+{:#x} does not start as expected", f.rva));
        }
    }
    for (at, want) in w.release_writes {
        if bytes(at, want.len()) != Some(want) {
            return Err("the forced weather's release does not write what is expected".to_owned());
        }
    }
    for (at, want) in w.type_writes {
        if bytes(at, want.len()) != Some(want) {
            return Err("the weather types are not laid out as expected".to_owned());
        }
    }
    Ok(())
}

/// The in-game clock as the title keeps it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Clock {
    weekday: i32,
    day: i32,
    /// 0 to 11.
    month: i32,
    year: i32,
    hour: i32,
    minute: i32,
    second: i32,
    ms: i32,
}

const _: () = assert!(size_of::<Clock>() == 32);

fn clock_valid(c: &Clock) -> bool {
    (0..12).contains(&c.month)
        && (1..=31).contains(&c.day)
        && (0..24).contains(&c.hour)
        && (0..60).contains(&c.minute)
        && (1901..2600).contains(&c.year)
}

/// Minutes that only grow with the clock, for comparing (31-day months).
fn clock_minutes(c: &Clock) -> i64 {
    (((i64::from(c.year) * 12 + i64::from(c.month)) * 31 + i64::from(c.day)) * 1440)
        + i64::from(c.hour) * 60
        + i64::from(c.minute)
}

/// Copies `out.len()` bytes at `addr` of our own process, through the
/// kernel: false, with no fault, where they are not all readable.
pub(crate) fn copy(addr: usize, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if addr == 0 || out.is_empty() || addr.checked_add(out.len()).is_none() {
        return false;
    }
    let mut done = 0;
    // SAFETY: the destination is `out`; the kernel checks the source.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), addr as _, out.as_mut_ptr().cast(), out.len(), &mut done) };
    ok != 0 && done == out.len()
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Why a look at the title's tables came to nothing.
#[derive(Debug, PartialEq, Eq)]
enum Skip {
    /// Not loaded yet, being replaced, or not readable just now: look again.
    NotNow,
    /// Not the tables this was written for: leave the title alone for good.
    Differs(&'static str),
}

/// Whether `hash` is in the flag table copied to `table` (`capacity`
/// entries of 12 bytes), probed as the title probes it.
fn flag_set(table: &[u8], capacity: u32, hash: u32) -> bool {
    let mask = capacity - 1;
    let mut slot = hash & mask;
    for _ in 0..capacity {
        let key = u32_at(table, slot as usize * FLAG_BYTES);
        if key == 0 {
            return false;
        }
        if key == hash {
            return true;
        }
        slot = (slot + 1) & mask;
    }
    false
}

/// The index into the story of the furthest chapter whose flag is set,
/// `story.len()` with none, from the flag table's header. `buf` is kept
/// between looks.
fn story_step(w: &Weather, capacity: u32, used: u32, entries: usize, buf: &mut Vec<u8>) -> Result<usize, Skip> {
    if capacity == 0 || entries == 0 {
        return Ok(w.story.len());
    }
    // A header that is being replaced (a save loading) or is not a table's:
    // nothing is read by it.
    if !capacity.is_power_of_two() || capacity > MAX_FLAG_SLOTS || used > capacity {
        return Err(Skip::NotNow);
    }
    buf.resize(capacity as usize * FLAG_BYTES, 0);
    if !copy(entries, buf) {
        return Err(Skip::NotNow);
    }
    Ok(w.story.iter().position(|c| flag_set(buf, capacity, c.0)).unwrap_or(w.story.len()))
}

/// The season sets as the title has them loaded: each set's hash, its
/// cycles' hashes and their count.
struct Seasons {
    sets: [(u32, [u32; MAX_CYCLES], usize); SEASONS],
}

impl Seasons {
    /// Copies and checks the title's sets (`count` of them at `sets`):
    /// four, each a season known by its hash, each with one to eight cycles.
    fn read(w: &Weather, sets: usize, count: u16) -> Result<Self, Skip> {
        if count == 0 || sets == 0 {
            return Err(Skip::NotNow);
        }
        if usize::from(count) != SEASONS {
            return Err(Skip::Differs("the season sets are not four"));
        }
        let mut raw = [0u8; SEASONS * SET_BYTES];
        if !copy(sets, &mut raw) {
            return Err(Skip::NotNow);
        }
        let mut out = Seasons { sets: [(0, [0; MAX_CYCLES], 0); SEASONS] };
        for (s, set) in raw.chunks_exact(SET_BYTES).enumerate() {
            let hash = u32_at(set, 0);
            let cycles = u64::from_le_bytes(set[8..16].try_into().unwrap_or_default()) as usize;
            let n = usize::from(u16::from_le_bytes([set[0x10], set[0x11]]));
            if !w.season_hashes.contains(&hash) {
                return Err(Skip::Differs("a season set is not one of the four known"));
            }
            if n == 0 || n > MAX_CYCLES {
                return Err(Skip::Differs("a season set's cycle count is not 1 to 8"));
            }
            let mut copied = [0u8; MAX_CYCLES * CYCLE_BYTES];
            let copied = &mut copied[..n * CYCLE_BYTES];
            if !copy(cycles, copied) {
                return Err(Skip::NotNow);
            }
            out.sets[s].0 = hash;
            out.sets[s].2 = n;
            for (i, cycle) in copied.chunks_exact(CYCLE_BYTES).enumerate() {
                out.sets[s].1[i] = u32_at(cycle, 0);
            }
        }
        Ok(out)
    }

    /// The indices of the set and cycle with these hashes.
    fn find(&self, set: u32, cycle: u32) -> Option<[u32; 2]> {
        let s = self.sets.iter().position(|s| s.0 == set)?;
        let c = self.sets[s].1[..self.sets[s].2].iter().position(|&h| h == cycle)?;
        Some([s as u32, c as u32])
    }

    /// How far on in the year `[set, cycle]` is: the season's place, then
    /// the cycle's; `None` for indices of no set and cycle.
    fn rank(&self, w: &Weather, at: [u32; 2]) -> Option<usize> {
        let set = self.sets.get(at[0] as usize).filter(|s| (at[1] as usize) < s.2)?;
        let season = w.season_hashes.iter().position(|&h| h == set.0)?;
        Some(season * MAX_CYCLES + at[1] as usize)
    }

    /// The season of chapter `step` if it is later in the year than the
    /// `active` one: `Ok(None)` with no chapter yet, or the title already
    /// there or further on.
    fn ahead(&self, w: &Weather, step: usize, active: [u32; 2]) -> Result<Option<[u32; 2]>, Skip> {
        let Some(&(_, set, cycle, _)) = w.story.get(step) else { return Ok(None) };
        let want = self.find(set, cycle).ok_or(Skip::Differs("a chapter's season is not in the season sets"))?;
        let now = self.rank(w, active).ok_or(Skip::NotNow)?;
        Ok(self.rank(w, want).filter(|&r| r > now).map(|_| want))
    }
}

/// What the hook remembers between its looks.
struct Session {
    have_last: bool,
    /// A season is to be asked for once nothing holds the weather.
    pending: bool,
    have_active: bool,
    step: usize,
    last_active: [u32; 2],
    /// The season last asked for and taken.
    written: [u32; 2],
    last_minutes: i64,
    pin_since: i64,
    saved_at: i64,
    last_save: i64,
    pin: i32,
}

/// What a look decides: let go of the forced weather; ask for this set and
/// cycle (indices).
struct Decision {
    release_pin: bool,
    set_season: Option<[u32; 2]>,
}

impl Session {
    const fn new() -> Self {
        Self {
            have_last: false,
            pending: false,
            have_active: false,
            step: usize::MAX,
            last_active: [0; 2],
            written: [u32::MAX; 2],
            last_minutes: 0,
            pin_since: 0,
            saved_at: -1,
            last_save: -1,
            pin: -1,
        }
    }

    /// One look: `active` the title's set and cycle, `want` the chapter's
    /// where it is further on, `step` the chapter, `pin` the forced type
    /// (-1 none), `held` a timed transition or hold running, `frozen` the
    /// weather frozen by a script, `saves` the game saves committed so far.
    #[allow(clippy::too_many_arguments)]
    fn decide(
        &mut self,
        clock: &Clock,
        active: [u32; 2],
        want: Option<[u32; 2]>,
        step: usize,
        mut pin: i32,
        held: bool,
        frozen: bool,
        saves: i64,
    ) -> Decision {
        let minutes = clock_minutes(clock);
        let jumped = self.have_last && (minutes < self.last_minutes || minutes - self.last_minutes > JUMP_MINUTES);
        let changed = self.have_active && active != self.last_active;
        let ours = active == self.written;
        if !self.have_last || jumped || step != self.step {
            // First sight, a save loaded or the time skipped, or a new chapter.
            self.pending = true;
        } else if changed && !ours {
            // A script picked this season on purpose: left until the next
            // load or chapter.
            self.pending = false;
        }
        self.have_last = true;
        self.last_minutes = minutes;
        self.step = step;
        self.have_active = true;
        self.last_active = active;

        let saved = self.last_save >= 0 && saves > self.last_save;
        if saves > self.last_save {
            self.last_save = saves;
        }
        let mut release_pin = false;
        if pin < 0 || held {
            self.pin = -1;
        } else if pin != self.pin || jumped {
            self.pin = pin;
            self.pin_since = minutes;
            self.saved_at = if saved && !jumped { minutes } else { -1 };
        } else {
            if saved {
                // A save while this weather is forced: no mission owns it.
                self.saved_at = minutes;
            }
            if (self.saved_at >= 0 && minutes - self.saved_at >= SAVE_GRACE_MINUTES)
                || minutes - self.pin_since >= STALE_PIN_MINUTES
            {
                release_pin = true;
                self.pin = -1;
                pin = -1;
            }
        }

        let mut set_season = None;
        if self.pending {
            match want {
                None => self.pending = false,
                Some(w) if w == active => self.pending = false,
                Some(w) if pin < 0 && !held && !frozen => set_season = Some(w),
                // A script holds the weather: wait until it lets go.
                Some(_) => {}
            }
        }
        Decision { release_pin, set_season }
    }
}

struct State {
    session: Session,
    next: Option<Instant>,
    /// The title's tables were not the ones expected: nothing more is done.
    idle: bool,
    /// Asks the title did not take.
    failed: u32,
    flags: Vec<u8>,
}

impl State {
    const fn new() -> Self {
        Self { session: Session::new(), next: None, idle: false, failed: 0, flags: Vec::new() }
    }
}

/// A global of the title's image.
///
/// # Safety
/// `rva` is one of the table's checked globals of the image at `base`.
pub(crate) unsafe fn at<T: Copy>(base: usize, rva: usize) -> T {
    // SAFETY: the caller's promise.
    unsafe { std::ptr::read_volatile((base + rva) as *const T) }
}

unsafe extern "C" fn on_update(_regs: *mut Regs) {
    let Some(&(w, base)) = AT.get() else { return };
    // SAFETY: the hook is placed, on the thread of the title's weather
    // update.
    unsafe { crate::rain::tick(w, base) };
    if OFF.load(Relaxed) {
        return;
    }
    // The update's own thread only; a second one would find it taken.
    let Ok(mut state) = STATE.try_lock() else { return };
    let now = Instant::now();
    if state.idle || state.next.is_some_and(|next| now < next) {
        return;
    }
    state.next = Some(now + POLL);
    // SAFETY: the hook is placed, on the thread that runs the title's
    // weather update.
    unsafe { look(w, base, &mut state) };
}

/// One look at the title's weather, and what the fix does about it.
///
/// # Safety
/// The hook is placed (`w` checked against the image at `base`); called at
/// the entry of the title's weather update, on its thread.
unsafe fn look(w: &Weather, base: usize, state: &mut State) {
    // SAFETY (the reads below): checked globals of the image.
    let clock = unsafe { at::<Clock>(base, w.clock) };
    if !clock_valid(&clock) {
        return;
    }
    let mut hold = unsafe { at::<i32>(base, w.hold_until) };
    if hold > 0 {
        // SAFETY: the title's own test (its first bytes checked), which
        // only reads the clock it is given and the weather's offsets, as
        // the update calls it a little further on.
        let expired = unsafe {
            let hold_expired: unsafe extern "system" fn(*const Clock) -> u8 =
                std::mem::transmute(base + w.hold_expired.rva);
            hold_expired(&clock) != 0
        };
        if expired {
            // SAFETY: the title's own write (in the update), on its thread.
            unsafe { std::ptr::write_volatile((base + w.hold_until) as *mut i32, 0) };
            hold = 0;
        }
    }
    let (forced, frozen, over, from) = unsafe {
        (
            at::<i32>(base, w.forced_type),
            at::<u8>(base, w.frozen) != 0,
            at::<i32>(base, w.over_type),
            at::<i32>(base, w.transition_from),
        )
    };
    let active = unsafe { [at::<u32>(base, w.active_set), at::<u32>(base, w.active_cycle)] };
    let (capacity, used, entries) =
        unsafe { (at::<u32>(base, w.flags_capacity), at::<u32>(base, w.flags_used), at::<usize>(base, w.flags_entries)) };
    let (sets, set_count) = unsafe { (at::<usize>(base, w.sets), at::<u16>(base, w.set_count)) };

    let tables = story_step(w, capacity, used, entries, &mut state.flags).and_then(|step| {
        let seasons = Seasons::read(w, sets, set_count)?;
        Ok((step, seasons.ahead(w, step, active)?))
    });
    let (step, want) = match tables {
        Ok(found) => found,
        Err(Skip::NotNow) => return,
        Err(Skip::Differs(why)) => {
            state.idle = true;
            tracing::warn!("weather fix: {why}; the title's weather is left as it is");
            return;
        }
    };

    // A timed transition or hold, or a scripted transition, under way.
    let held = over >= 0 || hold != 0 || from != -1;
    let saves = SAVES.load(Relaxed).min(i64::MAX as u64) as i64;
    let decision = state.session.decide(&clock, active, want, step, forced, held, frozen, saves);

    if decision.release_pin {
        // SAFETY: the title's lock and its own release (first bytes
        // checked), on the thread of its weather update.
        unsafe {
            locked(w, base, || {
                let clear: unsafe extern "system" fn() = std::mem::transmute(base + w.clear_forced.rva);
                clear();
            });
        }
    }
    if let Some(want) = decision.set_season {
        let (_, set, cycle, name) = w.story[step];
        // SAFETY: the title's lock and set-cycle-by-hash (checked), called
        // with the arguments its own callers pass, on the thread of its
        // weather update.
        unsafe {
            locked(w, base, || {
                let set_by_hash: unsafe extern "system" fn(u32, u32) =
                    std::mem::transmute(base + w.set_cycle_by_hash.rva);
                set_by_hash(set, cycle);
            });
        }
        // SAFETY: as the reads above.
        let now = unsafe { [at::<u32>(base, w.active_set), at::<u32>(base, w.active_cycle)] };
        if now == want {
            state.failed = 0;
            state.session.pending = false;
            state.session.written = want;
            state.session.last_active = want;
        } else {
            state.failed += 1;
            if state.failed >= MOST_ASKS {
                state.failed = 0;
                state.session.pending = false;
                tracing::warn!("weather fix: the title did not take the season {name}; left as it is");
            }
        }
    }
}

/// Runs `inside` with the title's weather lock held.
///
/// # Safety
/// The hook is placed (`w` checked against the image at `base`), on a title
/// thread.
unsafe fn locked(w: &Weather, base: usize, inside: impl FnOnce()) {
    // SAFETY: the title's lock and unlock (checked), as its callers use
    // them; the lock is recursive.
    unsafe {
        let lock: unsafe extern "system" fn(usize) = std::mem::transmute(base + w.lock);
        let unlock: unsafe extern "system" fn(usize) = std::mem::transmute(base + w.unlock);
        lock(base + w.weather_lock);
        inside();
        unlock(base + w.weather_lock);
    }
}
