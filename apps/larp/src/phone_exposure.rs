//! The phone taken out or put away leaves the scene's exposure easing, as it
//! does everywhere else. Found and fixed by PengVIn 9293224
//! (`crates/pengvin-loader/src/phone_exposure.rs`, GPL-3.0-or-later).
//!
//! The phone's script sets a timecycle modifier as the phone comes up (the
//! depth of field that blurs the scene behind it) and clears it as the phone
//! goes away. The title's set and clear both end in its exposure reset
//! request: for 3 frames the auto exposure drops its averaged history and
//! takes its target at once. With the phone in view the target is about half
//! a stop away, so the scene stepped brighter or darker for a frame.
//!
//! Around the set of the phone's modifier, and around a clear while the
//! phone's modifier is the one set, the counter gets back what it held
//! before. The modifier and its blur stay; every other set, clear and reset
//! (camera cuts) is the title's own.

use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize};

use larp_game::hooks::PhoneExposure;

/// The build's table and the image's base, set before the hooks go in.
static TABLE: OnceLock<(PhoneExposure, usize)> = OnceLock::new();
/// The set and the clear as they were.
static SET: AtomicUsize = AtomicUsize::new(0);
static CLEAR: AtomicUsize = AtomicUsize::new(0);
/// The phone's modifier index, once its set has run (-2 before: no index, and not the
/// title's -1 for none).
static PHONE_INDEX: AtomicI32 = AtomicI32::new(-2);

/// The script's modifier index now.
fn script_modifier(t: &PhoneExposure, base: usize) -> i32 {
    // SAFETY: the title's i32 in its mapped data.
    unsafe { ((base + t.script_modifier) as *const i32).read_volatile() }
}

/// Runs `call`, a set or a clear of the phone's modifier, and puts back in the reset counter
/// what it held before, if what it holds after is the call's own request (a frame that
/// counted it down in between keeps its count).
fn keep_counter(t: &PhoneExposure, base: usize, call: impl FnOnce() -> u64) -> u64 {
    // SAFETY: the title's aligned u32 in its mapped data, for the process.
    let counter = unsafe { AtomicU32::from_ptr((base + t.counter) as *mut u32) };
    let before = counter.load(Relaxed);
    let made = call();
    let _ = counter.compare_exchange(t.frames, before, Relaxed, Relaxed);
    made
}

/// In place of the set by hash `(hash)`.
extern "system" fn set(hash: u32) -> u64 {
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(u32) -> u64 = unsafe { std::mem::transmute(SET.load(Acquire)) };
    match TABLE.get() {
        Some((t, base)) if hash == t.phone => {
            let made = keep_counter(t, *base, || original(hash));
            PHONE_INDEX.store(script_modifier(t, *base), Relaxed);
            made
        }
        _ => original(hash),
    }
}

/// In place of the clear `()`.
extern "system" fn clear() -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(CLEAR.load(Acquire)) };
    match TABLE.get() {
        Some((t, base)) if script_modifier(t, *base) == PHONE_INDEX.load(Relaxed) => keep_counter(t, *base, || original()),
        _ => original(),
    }
}

/// Hooks the title's timecycle modifier set and clear in the image at
/// `base`, if it is a build we have them for. Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    let Some(t) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.phone_exposure) else {
        return;
    };
    let _ = TABLE.set((t, base));
    for (f, hook, original) in [(t.set, set as *const () as usize, &SET), (t.clear, clear as *const () as usize, &CLEAR)] {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
        // code runs yet; the detour compares the entry before it writes.
        if let Err(e) = unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            tracing::warn!("hook: the phone's modifier at title+{:#x} not placed: {e}; the exposure steps with the phone", f.rva);
        }
    }
}
