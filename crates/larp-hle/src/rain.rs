//! Rain that does not fall: the `rain_fix` option (on by default).
//!
//! Each weather type of the title names its kind (a pointer at +0x30 to the
//! kind's name hash) and its settings (a pointer at +0x28, whose f32 at
//! +0x18 is how much it rains). The types the season cycles use (17 on)
//! point at regional settings that do not rain, so the sky clouds over for
//! a shower or a storm and nothing falls. About every three seconds, from
//! the weather fix's hook at the entry of the title's weather update
//! (`crate::weather`, on the thread the title reads the table on), each type
//! of a wet kind whose own settings do not rain is pointed at the settings
//! of the base type of that kind, which do: rain at the rain, drizzle at the
//! drizzle, shower at the shower, heavy rain and thunderstorm at the
//! thunderstorm, tropical storm at the hurricane. A loaded save builds the
//! table again, so it is looked at again. Dry types are never touched. If a
//! base type's settings do not rain either, the table is not the one
//! expected and nothing more is changed. Turning the option off points the
//! types back at their own settings.
//!
//! Only the table in memory changes: nothing is written to a save, and the
//! title keeps no copy of these pointers in one. The table is read through
//! the kernel (`crate::weather::copy`), its size capped, and only the
//! copies are looked at; the addresses and the layout are checked with the
//! weather fix's (`larp_game::hooks::Weather`).
//!
//! From KetcappDev's Larp Universal Rain Fix (MIT,
//! <https://github.com/KetcappDev/Larp-Universal-Rain-Fix>, its
//! `weather-probe.ps1`: the table, the kinds and their base types), as
//! ported natively in vodka's PR 1652 (`apps/larp/src/rain.rs`, after
//! Enlil's rain fix, GPL-3.0-or-later). Here: an F10 option on by default,
//! only the settings (not vodka's override of the rain effect's intensity,
//! which needs the mission state), KetcappDev's six wet kinds (the title's
//! own thunder stays dry), and no log lines but its warning.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

use larp_game::hooks::Weather;

use crate::weather::{at, copy};

const POLL: Duration = Duration::from_secs(3);
const TYPE_BYTES: usize = 0x38;
const TYPE_SETTINGS: usize = 0x28;
const TYPE_KIND: usize = 0x30;
const SETTINGS_RAIN: usize = 0x18;
/// The cycles' types start here; below are the base types, each named by
/// its own hash.
const FIRST_CYCLE_TYPE: usize = 17;
/// The most types the table is taken to have.
const MAX_TYPES: usize = 512;

/// The `rain_fix` option is off.
static OFF: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<State> = Mutex::new(State::new());

struct State {
    next: Option<Instant>,
    /// The table the types below were changed in.
    table: usize,
    /// Table pointer and count already scanned and patched; skipped on future
    /// ticks while the spot-checked patched entry still holds its pointer.
    patched_for: Option<(usize, usize)>,
    /// Each type changed: its index, its own settings and the ones put.
    changed: Vec<(usize, usize, usize)>,
    /// The table was not the one expected: nothing more is done.
    refused: bool,
}

impl State {
    const fn new() -> Self {
        Self { next: None, table: 0, patched_for: None, changed: Vec::new(), refused: false }
    }
}

/// The `rain_fix` option's value (`crate::settings`), at the next look.
pub(crate) fn set(on: bool) {
    OFF.store(!on, Relaxed);
}

/// The base type whose settings a type of this kind takes (KetcappDev's map).
fn rainy_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54A6_9840 => 8,  // rain
        0x7D71_0BF6 => 10, // heavyrain: the thunderstorm
        0xE726_79D5 => 12, // shower
        0x995C_7F44 => 7,  // drizzle
        0x7C1C_4A13 => 10, // thunderstorm
        0x6515_D1FA => 11, // tropicalstorm: the hurricane
        _ => return None,
    })
}

/// The base types [`rainy_base`] gives.
const BASES: [usize; 5] = [7, 8, 10, 11, 12];

fn read<const N: usize>(addr: usize) -> Option<[u8; N]> {
    let mut out = [0; N];
    copy(addr, &mut out).then_some(out)
}

/// How much the settings at `settings` rain; none where unreadable.
fn rain_of(settings: usize) -> Option<f32> {
    read::<4>(settings.checked_add(SETTINGS_RAIN)?).map(f32::from_le_bytes)
}

/// One look at the weather types, from the weather update's hook.
///
/// # Safety
/// The hook is placed (`w` checked against the image at `base`), on the
/// thread of the title's weather update.
pub(crate) unsafe fn tick(w: &Weather, base: usize) {
    let off = OFF.load(Relaxed);
    let Ok(mut state) = STATE.try_lock() else { return };
    if off && state.changed.is_empty() {
        return;
    }
    let now = Instant::now();
    if state.next.is_some_and(|next| now < next) {
        return;
    }
    state.next = Some(now + POLL);
    // SAFETY: checked globals of the image.
    let (table, count) = unsafe { (at::<usize>(base, w.types), at::<u32>(base, w.type_count) as usize) };
    if table != state.table {
        // A new table has every type's own settings.
        state.changed.clear();
        state.patched_for = None;
        state.table = table;
    }
    if off {
        state.patched_for = None;
        for (i, own, put) in std::mem::take(&mut state.changed) {
            let slot = table + i * TYPE_BYTES + TYPE_SETTINGS;
            if read::<8>(slot).map(usize::from_le_bytes) == Some(put) {
                // SAFETY: a slot of the title's table just read, the
                // pointer the title itself put there.
                unsafe { std::ptr::write_volatile(slot as *mut usize, own) };
            }
        }
        return;
    }
    if state.refused || table == 0 || count <= FIRST_CYCLE_TYPE || count > MAX_TYPES {
        return;
    }
    // Check every patched entry (a few 8-byte reads) instead of copying the
    // whole table every 3 s. An entry the title has since rewritten (a table
    // rebuilt in place, whole or in part, e.g. by a save load at the same
    // address) leaves the restore list and the table is looked at again; the
    // entries still ours stay on it, so turning the fix off restores them. An
    // unreadable entry is looked at again next time.
    if !state.changed.is_empty() {
        let mut kept = Vec::with_capacity(state.changed.len());
        for &(i, own, put) in &state.changed {
            if i >= count {
                continue;
            }
            match read::<8>(table + i * TYPE_BYTES + TYPE_SETTINGS).map(usize::from_le_bytes) {
                None => return,
                Some(now) if now == put => kept.push((i, own, put)),
                Some(_) => {}
            }
        }
        if kept.len() == state.changed.len() && state.patched_for == Some((table, count)) {
            return;
        }
        state.changed = kept;
        state.patched_for = None;
    }
    let mut types = vec![0; count * TYPE_BYTES];
    if !copy(table, &mut types) {
        return;
    }
    let ptr = |i: usize, at: usize| {
        let at = i * TYPE_BYTES + at;
        usize::from_le_bytes(types[at..at + 8].try_into().unwrap())
    };
    if let Some(dry) = BASES.into_iter().find(|&b| !rain_of(ptr(b, TYPE_SETTINGS)).is_some_and(|rain| rain > 0.0)) {
        state.refused = true;
        tracing::warn!("rain fix: base weather type {dry} does not rain; the weather types are left as they are");
        return;
    }
    for i in FIRST_CYCLE_TYPE..count {
        let Some(base_type) = read::<4>(ptr(i, TYPE_KIND)).map(u32::from_le_bytes).and_then(rainy_base) else {
            continue;
        };
        let own = ptr(i, TYPE_SETTINGS);
        if rain_of(own).is_none_or(|rain| rain > 0.0) {
            continue;
        }
        let put = ptr(base_type, TYPE_SETTINGS);
        // SAFETY: a slot of the title's table just read, given a pointer
        // the title itself keeps in the same table, on the thread of its
        // weather update.
        unsafe { std::ptr::write_volatile((table + i * TYPE_BYTES + TYPE_SETTINGS) as *mut usize, put) };
        state.changed.push((i, own, put));
    }
    if !state.changed.is_empty() {
        state.patched_for = Some((table, count));
    }
}
