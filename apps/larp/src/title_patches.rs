//! Changes to the title's own instructions that give the same results in
//! fewer cycles, for the one build they were read in. Placed before the
//! title runs.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The build these are for (1.0.2.1).
pub(crate) const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Rewrites the title's compare-and-swap loops that add a constant to a
/// word as one locked add (`larp_loader::add_loops`): a plain one where what
/// the loop leaves in registers and flags is not read after it, else an
/// exchanging one that leaves them as the loop does. They take and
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

/// `sysCriticalSectionToken::Lock(token)`, the title's recursive lock, and
/// its first instructions (push r15, r14, rsi, rdi, rbp, rbx; sub rsp, 28h).
/// The token: +0 the owner word (`LOCK_FREE`, or the owner's thread id in
/// the high dword and the owner and its waiters counted in the low), +0x10
/// the depth, +0x1C the spins before the wait (1000 in every token of the
/// build). The thread id is cached at +0x1454 of the title's TLS block
/// (`u32::MAX` before the first ask of `LOCK_TID`).
const LOCK: usize = 0x4B40;
const LOCK_ENTRY: [u8; 12] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28];
const LOCK_FREE: u64 = 0xFFFF_FFFF_0000_0000;
const LOCK_TID_AT: usize = 0x1454;
/// `() -> u32`: the thread's id (a jump through an import).
const LOCK_TID: usize = 0x10D_65A0;
/// `(token, tid, observed) -> al`: the lock's wait once its spins are
/// spent: counts itself in the owner word's low dword by `lock cmpxchg`
/// from `observed` (0 back when that fails), waits for the token and
/// returns 1 owning it at depth 1.
const LOCK_WAIT: usize = 0xA7_C330;

static TLS_INDEX: AtomicUsize = AtomicUsize::new(0);
static LOCK_TID_FN: AtomicUsize = AtomicUsize::new(0);
static LOCK_WAIT_FN: AtomicUsize = AtomicUsize::new(0);

/// In place of the title's lock: the same owner word, depth, thread id,
/// spins and wait. Where the title's spin was a `lock cmpxchg` and a call
/// of a `pause` each time round, this one reads the owner word and tries
/// the `lock cmpxchg` only when it reads the token free, with one `pause`
/// each time round, the token's count of times. A held token's cache line
/// then stays shared among the spinning threads, rather than taken for
/// writing by each of them each time round, which also slowed its owner's
/// release.
extern "system" fn lock(token: usize) {
    // SAFETY: the title's token (aligned; +0 written only by `lock cmpxchg`,
    // +0x10 only by its owner) and its thread's TLS block, through the slot
    // the title's own loads of it read.
    unsafe {
        let owner = &*(token as *const AtomicU64);
        let depth = (token + 0x10) as *mut u32;
        let mut spins = ((token + 0x1C) as *const u32).read_volatile();
        let mut observed = owner.load(Ordering::Relaxed);
        let array: usize;
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags));
        let cached = (*((array + TLS_INDEX.load(Ordering::Relaxed) * 8) as *const usize) + LOCK_TID_AT) as *mut u32;
        let mut tid = cached.read();
        if tid == u32::MAX {
            let ask: extern "system" fn() -> u32 = std::mem::transmute(LOCK_TID_FN.load(Ordering::Relaxed));
            tid = ask();
            cached.write(tid);
        }
        if (observed >> 32) as u32 == tid {
            depth.write(depth.read() + 1);
            return;
        }
        let mine = (u64::from(tid) << 32) | 1;
        while spins != 0 {
            if observed == LOCK_FREE && owner.compare_exchange(LOCK_FREE, mine, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                depth.write(1);
                return;
            }
            std::hint::spin_loop();
            spins -= 1;
            observed = owner.load(Ordering::Relaxed);
        }
        let wait: extern "system" fn(usize, u32, u64) -> u8 = std::mem::transmute(LOCK_WAIT_FN.load(Ordering::Relaxed));
        loop {
            while observed == LOCK_FREE {
                match owner.compare_exchange(LOCK_FREE, mine, Ordering::Acquire, Ordering::Relaxed) {
                    Ok(_) => {
                        depth.write(1);
                        return;
                    }
                    Err(now) => observed = now,
                }
            }
            if wait(token, tid, observed) != 0 {
                return;
            }
            observed = owner.load(Ordering::Relaxed);
        }
    }
}

/// The job queue's pop (`(queue) -> item`, 0 when empty): a bounded
/// 2048-slot Vyukov ring, the dequeue position at +4, the slots' sequences
/// at +8 and their items at +0x2008. A leaf; its first instructions (mov
/// eax, [rcx+4]; mov r8d, eax; mov edx, eax).
const POP: usize = 0x4D9_DA60;
const POP_ENTRY: [u8; 8] = [0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2];

/// In place of the title's pop: the same reads, swap and stores, with a
/// `pause` before each retry where the title went round again at once
/// (another thread took the slot first, or moved the position past it).
extern "system" fn pop(queue: usize) -> u64 {
    // SAFETY: the title's queue, laid out as above; slot `pos & 0x7FF` is
    // this thread's from its won swap until its sequence store.
    unsafe {
        let position = &*((queue + 4) as *const AtomicU32);
        let mut pos = position.load(Ordering::Relaxed);
        loop {
            let slot = (pos & 0x7FF) as usize;
            let sequence = &*((queue + 8 + 4 * slot) as *const AtomicU32);
            let next = pos.wrapping_add(1);
            let seq = sequence.load(Ordering::Acquire);
            if seq == next {
                match position.compare_exchange(pos, next, Ordering::AcqRel, Ordering::Relaxed) {
                    Ok(_) => {
                        let item = ((queue + 0x2008 + 8 * slot) as *const u64).read();
                        sequence.store(pos.wrapping_add(0x800), Ordering::Release);
                        return item;
                    }
                    Err(now) => pos = now,
                }
            } else if (seq.wrapping_sub(next) as i32) < 0 {
                return 0;
            } else {
                pos = position.load(Ordering::Relaxed);
            }
            std::hint::spin_loop();
        }
    }
}

/// `frameheap_alloc(size, reverse, class, align, heap) -> address`: a bump
/// allocation in frame heap `heap` (its state eight bytes, the bottom
/// cursor in the low dword and the top in the high, offsets from its base)
/// at the least common multiple of the class's alignment and `align`, from
/// the bottom or, `reverse`, from the top (the top first rounded down to
/// 128 bytes), the offset aligned as the heap's base plus its bias less its
/// first buffer, plus the offset; by `lock cmpxchg`, again on a lost swap.
/// Its multiple takes up to three `div`s and the alignment two more. When
/// the allocation does not fit, the title waits on a lock of its own and
/// does not return. Its first instructions (push r15, r14, r13, r12, rsi,
/// rdi, rbp, rbx; sub rsp, 38h).
const HEAP_ALLOC: usize = 0x3_1E30;
const HEAP_ALLOC_ENTRY: [u8; 16] =
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38];
/// The class alignments (u64 each, read-only data: 16 to 64), and per heap
/// the bias (u32), the base, the buffers (24 bytes apart) and the state
/// (u64 each).
const HEAP_CLASS_ALIGN: usize = 0x620_85C0;
const HEAP_BIAS: usize = 0x77A_E2A0;
const HEAP_BASE: usize = 0x77A_E310;
const HEAP_BUFFERS: usize = 0x77A_E1D0;
const HEAP_STATE: usize = 0x77A_E340;

static IMAGE: AtomicUsize = AtomicUsize::new(0);
static HEAP_ALLOC_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// The title's multiple of two alignments, `a * b / gcd(a, b)` in wrapping
/// 64-bit products: both powers of two, the larger when the product does
/// not wrap; 48 and a power of two; any other pair by Euclid's divisions,
/// as the title. `None` when either is 0 or the multiple is (where the
/// title divides by 0).
fn multiple(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    if a.is_power_of_two() && b.is_power_of_two() && a.trailing_zeros() + b.trailing_zeros() < 64 {
        return Some(a.max(b));
    }
    if a == 0x30 && b.is_power_of_two() && b <= 1 << 57 {
        return Some(if b <= 16 { 0x30 } else { 3 * b });
    }
    let (mut x, mut y) = (a.max(b), a.min(b));
    while y != 0 {
        (x, y) = (y, x % y);
    }
    Some(a.wrapping_mul(b) / x).filter(|&m| m != 0)
}

/// `x % m`, with a mask for a power of two and a constant divisor for the
/// multiples 48 makes.
fn rem(x: u64, m: u64) -> u64 {
    match m {
        _ if m.is_power_of_two() => x & (m - 1),
        0x30 => x % 0x30,
        0x60 => x % 0x60,
        0xC0 => x % 0xC0,
        _ => x % m,
    }
}

/// In place of the title's frame heap allocation: the same multiple,
/// alignment, fit and swap on the same state, without a `div` for the
/// alignments the title uses, and a `pause` before a retried swap. An
/// allocation that does not fit, or a pair of alignments with no multiple,
/// goes to the title's.
extern "system" fn heap_alloc(size: u64, reverse: u64, class: u64, align: u64, heap: u64) -> u64 {
    let image = IMAGE.load(Ordering::Relaxed);
    let (class, heap) = (class as u32 as usize, heap as u32 as usize);
    // SAFETY: the title's class alignments and frame heap globals.
    let base = (image + HEAP_BASE + 8 * heap) as *const u64;
    let (class_align, delta, state) = unsafe {
        let class_align = ((image + HEAP_CLASS_ALIGN + 8 * class) as *const u64).read();
        let bias = u64::from(((image + HEAP_BIAS + 4 * heap) as *const u32).read_volatile());
        let buffer = ((image + HEAP_BUFFERS + 24 * heap) as *const u64).read_volatile();
        (class_align, bias.wrapping_add(base.read_volatile()).wrapping_sub(buffer), &*((image + HEAP_STATE + 8 * heap) as *const AtomicU64))
    };
    let size = size as u32;
    let taken = multiple(class_align, align).and_then(|m| {
        let mut now = state.load(Ordering::Relaxed);
        loop {
            let (offset, next) = if reverse as u8 == 0 {
                let bottom = u64::from(now as u32);
                let sum = delta.wrapping_add(bottom);
                let offset = if rem(sum, m) == 0 {
                    bottom
                } else {
                    m.wrapping_add(bottom).wrapping_sub(1).wrapping_sub(rem(m.wrapping_add(sum).wrapping_sub(1), m))
                } as u32;
                let end = offset.wrapping_add(size);
                if end as i32 > (now >> 32) as i32 {
                    return None;
                }
                (offset, (end as i32 as u64) | (now & 0xFFFF_FFFF_0000_0000))
            } else {
                let top = ((now >> 32) as u32).wrapping_sub(size) & 0xFFFF_FF80;
                let offset = u64::from(top).wrapping_sub(rem(delta.wrapping_add(u64::from(top)), m)) as u32;
                if now as i32 > offset as i32 {
                    return None;
                }
                (offset, (now as i32 as u64) | (u64::from(offset) << 32))
            };
            match state.compare_exchange(now, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some(offset),
                Err(seen) => now = seen,
            }
            std::hint::spin_loop();
        }
    });
    match taken {
        // SAFETY: as above; the base read again, as the title does.
        Some(offset) => u64::from(offset).wrapping_add(unsafe { base.read_volatile() }),
        None => {
            // SAFETY: the function as it was, stored before the detour was
            // placed.
            let original: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(HEAP_ALLOC_ORIGINAL.load(Ordering::Relaxed)) };
            original(u64::from(size), reverse, class as u64, align, heap as u64)
        }
    }
}

/// From VIctory Suspect v1.0.1 (DKSus17, 3d0d921, after LARP More Better
/// v0.7.0's `LARP_TTAS_SPINFIX`): replaces the title's lock entry (`LOCK`)
/// and its job queue's pop (`POP`) and detours its frame heap allocation
/// (`HEAP_ALLOC`), each with the same results in fewer cycles. All three
/// run on many title threads every frame. Call last before the title runs:
/// other hooks compare the lock's first bytes when they are placed.
pub fn spin_fixes(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    let Some(index) = larp_loader::title_tls_index() else {
        return;
    };
    TLS_INDEX.store(index as usize, Ordering::Relaxed);
    LOCK_TID_FN.store(base + LOCK_TID, Ordering::Relaxed);
    LOCK_WAIT_FN.store(base + LOCK_WAIT, Ordering::Relaxed);
    IMAGE.store(base, Ordering::Relaxed);
    // SAFETY: the functions of the build, mapped at `base`, each entry
    // compared before it is written over; what the replacements read is
    // stored above, and no title code runs yet.
    unsafe {
        let _ = larp_loader::replace(base + LOCK, &LOCK_ENTRY, lock as *const () as usize);
        let _ = larp_loader::replace(base + POP, &POP_ENTRY, pop as *const () as usize);
        let _ = larp_loader::detour(base + HEAP_ALLOC, &HEAP_ALLOC_ENTRY, &[], heap_alloc as *const () as usize, &HEAP_ALLOC_ORIGINAL);
    }
}

/// The title's raw-view description in `0x4d9f200` (a buffer view of
/// format 0x27, R32_TYPELESS, over `r14` bytes): the bits of the format
/// from a call of `0x4d9f3c0` (a table look-up in `.rdata`: 32), shifted
/// down by 3, then a 64-bit `div` of the size by that 4 for the view's
/// element count (a dword). Done as `shr eax, 2` instead: the call, the
/// `mov ecx, eax` and the `shr ecx, 3` go (no-ops), the `div rcx` becomes
/// the shift. The same element count for every size below 4 GiB (the
/// title allocates the bytes with a 32-bit size, `mov edx, r14d` before
/// `0x4d9f3e0`); the remainder `rdx` (0 from the `xor edx, edx` now) is
/// written by `0x4d9deb0` before it is read, `rcx` is set again at once,
/// the flags at the `cmp` four instructions on, and no branch enters
/// between. On the serial render thread: a 64-bit `div` and a call less
/// per view (Bandaid's rage_opt.rs `install_div4_patch`). Call before the
/// title runs.
pub fn view_div4(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    const SITES: [(usize, &[u8], &[u8]); 4] = [
        // call 0x4d9f3c0 -> nop5
        (0x4D9_F2C9, &[0xE8, 0xF2, 0x00, 0x00, 0x00], &[0x0F, 0x1F, 0x44, 0x00, 0x00]),
        // mov ecx, eax -> nop2
        (0x4D9_F2CE, &[0x89, 0xC1], &[0x66, 0x90]),
        // shr ecx, 3 -> nop3
        (0x4D9_F2DF, &[0xC1, 0xE9, 0x03], &[0x0F, 0x1F, 0x00]),
        // div rcx -> shr eax, 2
        (0x4D9_F2F8, &[0x48, 0xF7, 0xF1], &[0xC1, 0xE8, 0x02]),
    ];
    for (rva, old, new) in SITES {
        // SAFETY: whole instructions of the build's code (`old`), and no
        // title code runs yet.
        let _ = unsafe { larp_loader::patch(base + rva, old, new) };
    }
}

/// Glass drawn again after the water, seen from under it: the title takes a
/// copy of the scene behind it, then binds its black picture over that copy
/// for the pass kinds 0x0B and 0x2B (`mov eax, esi; or eax, 20h; cmp eax,
/// 2Bh`: equal takes the black one). Here the test is also false when the
/// draw is the one after the water (the function's fourth argument, a byte
/// kept in `dil`): `lea eax, [rsi-0Bh]; and al, 0DFh; or al, dil`. The
/// branch on the flags after it stays. Both are Coroq's (`hooks/water_glass.rs`,
/// 761f18cf). Call before the title runs.
pub fn glass_behind_water(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    // SAFETY: whole instructions of the build's code, and no title code runs
    // yet.
    let _ = unsafe {
        larp_loader::patch(
            base + 0x20_5046,
            &[0x89, 0xF0, 0x83, 0xC8, 0x20, 0x83, 0xF8, 0x2B],
            &[0x8D, 0x46, 0xF5, 0x24, 0xDF, 0x40, 0x08, 0xF8],
        )
    };
}
