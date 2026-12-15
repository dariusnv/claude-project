//! Changes to the title's own instructions that give the same results in
//! fewer cycles, for the one build they were read in. Placed before the
//! title runs.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The build these are for (1.0.2.1).
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Rewrites the title's compare-and-swap loops that add a constant to a
/// word as one locked add (`larp_loader::add_loops`), each where what the
/// loop leaves in registers and flags is not read after it. They take and
/// give back the count in the render context's lock word on every
/// recording thread's draws. Call after `crate::subrender::recording_threads`
/// and before the title runs.
pub fn add_loops(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    // SAFETY: the image of the build, mapped at `base`.
    for (rva, old, new) in unsafe { larp_loader::add_loops(base) } {
        // SAFETY: whole instructions of the image's code (`old`, read just
        // now), and no title code runs yet.
        let _ = unsafe { larp_loader::patch(base + rva as usize, &old, &new) };
    }
}

/// The title's sweep of a render context's slots (`0x4da9ec0(context)`):
/// a call of `0x4e8aa10(context)`, then for each 64-bit slot of the
/// context in [`SLOTS`], in order, a call of `0x4da9f50(context, value)`
/// and a zero stored where it is not zero. Its whole code, which no branch
/// enters but at its start.
const SWEEP: usize = 0x4DA_9EC0;
const SWEEP_CODE: [u8; 129] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0xE8, 0x42, 0x0B, 0x0E, 0x00, 0xBF, 0x40, 0xDB, 0x00, 0x00,
    0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85,
    0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF, 0x00, 0xE8, 0x00, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48,
    0x89, 0xF1, 0xE8, 0x50, 0x00, 0x00, 0x00, 0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0xBF, 0x00,
    0xE8, 0x00, 0x00, 0x90, 0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81,
    0xFF, 0x80, 0x21, 0x01, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x20, 0x00, 0x00, 0x00, 0x48, 0xC7,
    0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3,
];
/// Its first instructions (push rsi; push rdi; sub rsp, 28h), which the
/// jump to ours covers.
const SWEEP_ENTRY: usize = 6;
/// What it calls first, and for each slot that is not zero (which reads
/// only the context and the value).
const SWEEP_FIRST: usize = 0x4E8_AA10;
const SWEEP_SLOT: usize = 0x4DA_9F50;
/// The slots, as offsets in the context: 2248 of them, 140 groups of 16
/// and one of 8.
const SLOTS: std::ops::Range<usize> = 0xDB40..0x1_2180;

static SWEEP_FIRST_AT: AtomicUsize = AtomicUsize::new(0);
static SWEEP_SLOT_AT: AtomicUsize = AtomicUsize::new(0);

type SlotFn = extern "system" fn(*mut u8, u64);

/// In place of the title's sweep: the same calls and stores in the same
/// order, with the slots tested 16 at a time (a group that is all zero has
/// no call and no store). Its callers read nothing it leaves in a register.
extern "system" fn sweep(context: *mut u8) {
    // SAFETY: the title's functions, stored before this could be reached:
    // the first takes the context, the second the context and a value.
    let (first, slot): (extern "system" fn(*mut u8), SlotFn) = unsafe {
        (
            std::mem::transmute(SWEEP_FIRST_AT.load(Ordering::Relaxed)),
            std::mem::transmute(SWEEP_SLOT_AT.load(Ordering::Relaxed)),
        )
    };
    first(context);
    let mut at = SLOTS.start;
    while at + 128 <= SLOTS.end {
        // SAFETY: the context the title passed, which has the slots.
        unsafe { sweep_group::<16>(context, at, slot) };
        at += 128;
    }
    // SAFETY: as above, the last 8.
    unsafe { sweep_group::<8>(context, at, slot) };
}

/// The `N` slots at `at` in `context` (`N` 8 or 16), as the sweep does
/// them, skipped at once when all are zero, and otherwise from the four
/// that hold the first that is not (those before it were zero when tested,
/// and nothing is called between the test and the reading of them). A slot
/// from there on is read after the calls for the slots before it, as the
/// title's loop reads it.
///
/// # Safety
/// `context` is a render context of the title's with its slots.
#[target_feature(enable = "avx512f")]
unsafe fn sweep_group<const N: usize>(context: *mut u8, at: usize, slot: SlotFn) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_test_epi64_mask};
    const _: () = assert!(cfg!(target_feature = "avx512f"));
    const { assert!(N == 8 || N == 16) };
    // SAFETY: N slots of the context, by contract, unaligned loads.
    let slots = unsafe { context.add(at) } as *mut u64;
    // A bit for each slot that is not zero.
    let mut set = 0u32;
    for i in 0..N / 8 {
        let eight = unsafe { _mm512_loadu_si512(slots.add(8 * i).cast()) };
        set |= u32::from(_mm512_test_epi64_mask(eight, eight)) << (8 * i);
    }
    if set == 0 {
        return;
    }
    // From the four slots that hold the first set one.
    for four in (set.trailing_zeros() as usize / 4 * 4..N).step_by(4) {
        for i in four..four + 4 {
            // SAFETY: as above.
            let value = unsafe { slots.add(i).read() };
            if value != 0 {
                slot(context, value);
                unsafe { slots.add(i).write(0) };
            }
        }
    }
}

/// Replaces the title's sweep of a render context's slots (`SWEEP`) with
/// one that skips 16 zero slots at a time. It runs on the render thread at
/// each frame's end. Call before the title runs.
pub fn slot_sweep(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    // SAFETY: the image of the build, mapped at `base`; a read of its code.
    if unsafe { std::slice::from_raw_parts((base + SWEEP) as *const u8, SWEEP_CODE.len()) } != SWEEP_CODE {
        return;
    }
    SWEEP_FIRST_AT.store(base + SWEEP_FIRST, Ordering::Relaxed);
    SWEEP_SLOT_AT.store(base + SWEEP_SLOT, Ordering::Relaxed);
    // SAFETY: the function, compared above, and `sweep` does all it does
    // (its callers read no register it leaves); no title code runs yet.
    let _ = unsafe { larp_loader::replace(base + SWEEP, &SWEEP_CODE[..SWEEP_ENTRY], sweep as *const () as usize) };
}
