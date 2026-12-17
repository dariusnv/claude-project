//! Twice the stock records in two of the title's GPU record pools: the
//! 48-byte render records in GPU slab R3 and the 32-byte GPU records
//! (`pool[9]`) in slab R4, 20,000 each in the title's config. With every
//! record live (dense crowds), the take hits the pool's empty free-list
//! mark and the title writes through a null record at title+0x4F3FC13.
//! The slabs grow by 4 MiB each before the title allocates them, and the
//! two counts become 40,000, the size of the title's per-frame
//! deferred-free ring for these records. The table for the build is
//! `larp_game::hooks::RecordPools`. From gimzzy/GimzzyLarp@d9fd3b1
//! (`apps/larp/src/poolfix.rs`, on by default there), without its
//! `LARP_RECORD_POOL` count and its logs.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_game::hooks::RecordPools;

/// Bytes each of slabs R3 and R4 grows by (the title rounds to 64 KiB).
const SLAB_EXTRA: u64 = 4 << 20;
/// The count both pools get: the title's per-frame deferred-free ring holds
/// 40,000 records, and 40,000 of either size fit the slabs' extra bytes.
const RECORDS: u32 = 40_000;

static TABLE: OnceLock<(RecordPools, usize)> = OnceLock::new();
/// Set once the title made its slabs with the extra bytes; only then do
/// the counts grow.
static GROWN: AtomicBool = AtomicBool::new(false);

static SLABS_INIT: AtomicUsize = AtomicUsize::new(0);
static LAYOUT_INIT: AtomicUsize = AtomicUsize::new(0);
/// The layout detour is placed: the same function is the descriptor rings'
/// maker the global tables wait for (`crate::hooks::global_tables`).
static LAYOUT_PLACED: AtomicBool = AtomicBool::new(false);
static COUNT_LOOKUP: AtomicUsize = AtomicUsize::new(0);

/// A grown count: never below the title's own, 0 left alone.
fn grown(stock: u32) -> u32 {
    if stock == 0 { 0 } else { stock.max(RECORDS) }
}

/// In place of `gpu_slabs_init() -> u64` (low byte: made): the slab sizes
/// with the extra bytes, then the function; if it could not make the
/// larger slabs (it frees what it made), the sizes as they were and the
/// function again.
extern "system" fn slabs_init() -> u64 {
    // SAFETY: the function as it was, stored before the detour was placed.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(SLABS_INIT.load(Ordering::Acquire)) };
    let Some((t, base)) = TABLE.get() else {
        return original();
    };
    let r3 = (base + t.r3_slab_size) as *mut u64;
    let r4 = (base + t.r4_slab_size) as *mut u64;
    // SAFETY: the title's two u64 slab sizes, read by this function once at
    // boot, before any other thread uses them.
    let (old_r3, old_r4) = unsafe { (r3.read_unaligned(), r4.read_unaligned()) };
    if old_r3 == 0 || old_r4 == 0 {
        return original();
    }
    // SAFETY: as above.
    unsafe {
        r3.write_unaligned(old_r3.saturating_add(SLAB_EXTRA));
        r4.write_unaligned(old_r4.saturating_add(SLAB_EXTRA));
    }
    let made = original();
    if made as u8 != 0 {
        GROWN.store(true, Ordering::Release);
        return made;
    }
    tracing::warn!("record pools: the larger GPU slabs could not be made; stock sizes");
    // SAFETY: as above.
    unsafe {
        r3.write_unaligned(old_r3);
        r4.write_unaligned(old_r4);
    }
    original()
}

/// In place of `frameheap_layout_init(cfg, r4_bytes, flag)`, which slices
/// R3 and R4: the 48-byte record count in `cfg` grown, then the function.
extern "system" fn layout_init(cfg: usize, r4_bytes: usize, flag: i32) {
    // SAFETY: the function as it was, stored before the detour was placed.
    let original: extern "system" fn(usize, usize, i32) = unsafe { std::mem::transmute(LAYOUT_INIT.load(Ordering::Acquire)) };
    if cfg != 0
        && GROWN.load(Ordering::Acquire)
        && let Some((t, _)) = TABLE.get()
    {
        let count = (cfg + t.record48_count_at) as *mut u32;
        // SAFETY: the caller's config block on its stack, alive for the call;
        // the u32 count the function multiplies by 48.
        unsafe { count.write_unaligned(grown(count.read_unaligned())) };
    }
    original(cfg, r4_bytes, flag);
    crate::hooks::rings_made();
}

/// In place of `gpupool_count_lookup(pool) -> count`, which sizes R4's
/// sub-pools, sets them up and binds them: pool `record32_pool`'s count
/// grown.
extern "system" fn count_lookup(pool: u32) -> u32 {
    // SAFETY: the function as it was, stored before the detour was placed.
    let original: extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(COUNT_LOOKUP.load(Ordering::Acquire)) };
    let count = original(pool);
    match TABLE.get() {
        Some((t, _)) if pool == t.record32_pool && GROWN.load(Ordering::Acquire) => grown(count),
        _ => count,
    }
}

/// Places the three detours in the image at `base`, if it is a build we
/// have them for. The counts grow only once the slabs did, so a detour
/// that is not placed leaves the pools as the title makes them. Call
/// before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    let Some(t) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.record_pools) else {
        return;
    };
    let _ = TABLE.set((t, base));
    let detours = [
        ("gpu_slabs_init", t.slabs_init, slabs_init as *const () as usize, &SLABS_INIT),
        ("frameheap_layout_init", t.layout_init, layout_init as *const () as usize, &LAYOUT_INIT),
        ("gpupool_count_lookup", t.count_lookup, count_lookup as *const () as usize, &COUNT_LOOKUP),
    ];
    for (name, f, hook, original) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`; each entry is whole instructions no branch lands in (the
        // detour compares them), and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) if name == "frameheap_layout_init" => LAYOUT_PLACED.store(true, Ordering::Release),
            Ok(()) => (),
            Err(e) => {
                tracing::warn!("record pools: {name} at title+{:#x} not placed: {e}; stock pools", f.rva);
                if name == "gpu_slabs_init" {
                    return;
                }
            }
        }
    }
}

/// Whether the layout detour is placed (`crate::hooks::global_tables` then
/// learns from it when the descriptor rings are made).
pub fn layout_hooked() -> bool {
    LAYOUT_PLACED.load(Ordering::Acquire)
}
