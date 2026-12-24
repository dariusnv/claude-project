//! Ray-traced reflections for retail build b99f876b.
//!
//! - High and Ultra trace at the render size. The High row sets all three texture size
//!   shifts to zero. At each reset the upscaler and ray programs follow the row it selects, and
//!   the title's own store of the upscaler's flag is taken out.
//! - The ultra row of its ray-tracing quality table, and the live copies its reflections'
//!   reset makes of it, hold roughness and remap ranges `[1, 1, 1, 1]`: a range from 1 to 1,
//!   whose `1 / (e1 - e0)` is no number. They are given a range of some width that maps the
//!   same roughnesses to the same ends (`[1, 2, 1, 1]`, `[0, 0.25, 0, 0]`), at the start and
//!   before each reset.
//! - Its reflections' destroy frees two sets of three tile-list buffers and their views; after
//!   a reset at that quality one set's pointers can be the other's, and the second free of
//!   the same object ends the run. A pointer that is in both sets is replaced in the first by
//!   the set's own from before (or none) before the destroy runs.
//! - That reset makes each buffer and view from the object its slot holds, but at that quality
//!   it only writes the other set's pointers over the first set's (`0x1EECE61`). At a lower
//!   quality, which needs both sets, the next reset would make both from one object, and the
//!   passes read the tiles of the other list (reflections in squares). So the first set gets
//!   its own objects back before each reset.
//!
//! After GimzzyLarp V5 (`crates/larp-hle/src/rtultra.rs`, its always-on layer; GPL-3.0-or-later).

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const HIGH: usize = 0x06B4_D960;
/// The tier a reset sets, in the settings that are its argument. The title's own word of it
/// (`0x6B4DEF4`) holds the tier of the reset before until this one's end.
const RESET_TIER: usize = 0x58;
/// A byte: 1 while the reflections' result is brought to the screen from a grid of half its size,
/// 0 while each pixel's own is resolved.
const SR_UPSCALE: usize = 0x06B4_DF58;
/// The title's own store of it, `seta byte [rip + disp]`, in the update of its tuning values:
/// always 1, whatever the tier, and after the reset. Taken out, so the reset's stays.
const UPSCALE_STORE: (usize, [u8; 7]) = (0x015E_B674, [0x0F, 0x97, 0x05, 0xDD, 0x28, 0x56, 0x05]);
/// The ultra row of the ray-tracing quality table.
const ULTRA: usize = 0x06B4_DA60;
const ROW_ROUGHNESS: [usize; 2] = [ULTRA + 0x60, ULTRA + 0x70];
const ROW_REMAP: [usize; 3] = [ULTRA + 0x80, ULTRA + 0x90, ULTRA + 0xA0];
const LIVE_ROUGHNESS: [usize; 3] = [0x06B4_DF70, 0x06B4_DF80, 0x06B4_DF90];
const LIVE_REMAP: [usize; 3] = [0x0876_E160, 0x0876_E170, 0x0876_E180];
const SAFE_ROUGHNESS: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const SAFE_REMAP: [f32; 4] = [0.0, 0.25, 0.0, 0.0];
/// The tile lists' buffers and views, two sets of three pointers each. The reset at ultra
/// writes the second set's pointers over the first's.
const TILE_BUFFERS: [usize; 2] = [0x0876_E640, 0x0876_E680];
const TILE_VIEWS: [usize; 2] = [0x0876_E660, 0x0876_E6A0];
/// The reflections' reset and destroy, and their first instructions (pushes, and the
/// destroy's `sub rsp, 0x28`).
const RESET: usize = 0x01EE_A9E0;
const RESET_ENTRY: [u8; 7] = [0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const DESTROY: usize = 0x0358_D170;
const DESTROY_ENTRY: [u8; 16] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28];

static BASE: AtomicUsize = AtomicUsize::new(0);
/// What the first set's slots (buffers, then views) held when they last had objects of their own.
static OWN: [[AtomicUsize; 3]; 2] = [const { [const { AtomicUsize::new(0) }; 3] }; 2];

/// A range from a number to itself, as the table has them (1 to 1).
fn degenerate(v: [f32; 4]) -> bool {
    (v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5
}

/// # Safety
/// `base` is the mapped title image of [`BUILD`].
unsafe fn widen(base: usize) {
    for (at, safe) in [
        (&ROW_ROUGHNESS[..], SAFE_ROUGHNESS),
        (&ROW_REMAP[..], SAFE_REMAP),
        (&LIVE_ROUGHNESS[..], SAFE_ROUGHNESS),
        (&LIVE_REMAP[..], SAFE_REMAP),
    ] {
        for &rva in at {
            let range = (base + rva) as *mut [f32; 4];
            // SAFETY: the title's own data, four floats at each address.
            unsafe {
                if degenerate(range.read_volatile()) {
                    range.write_volatile(safe);
                }
            }
        }
    }
}

unsafe extern "C" fn on_reset(regs: *mut larp_loader::callhook::Regs) {
    let base = BASE.load(Relaxed);
    // SAFETY: set at the install, for the image the hook is in.
    unsafe {
        widen(base);
        let full = matches!((((*regs).rcx as usize + RESET_TIER) as *const i32).read(), 2 | 3);
        ((base + SR_UPSCALE) as *mut u8).write_volatile(u8::from(!full));
        larp_gpu::rr::set_full_res_reflections(full);
    }
    own_tiles(base);
}

/// Gives each slot of the tile lists' first set that holds the second set's object its own
/// back, or none, and keeps what the others hold in [`OWN`].
fn own_tiles(base: usize) {
    for ([first, second], own) in [TILE_BUFFERS, TILE_VIEWS].into_iter().zip(&OWN) {
        for (k, own) in own.iter().enumerate() {
            let (a, b) = ((base + first + k * 8) as *mut usize, (base + second + k * 8) as *const usize);
            // SAFETY: the title's own pointers, on the thread that is about to make or free them.
            unsafe {
                let held = a.read_volatile();
                if held != 0 && held == b.read_volatile() {
                    a.write_volatile(own.load(Relaxed));
                } else {
                    own.store(held, Relaxed);
                }
            }
        }
    }
}

unsafe extern "C" fn on_destroy(_regs: *mut larp_loader::callhook::Regs) {
    own_tiles(BASE.load(Relaxed));
}

/// Places the guards in the image (BLAKE3 `blake3_hex`, `size` bytes at `base`) if it is the
/// build they were read from. Call before the title runs.
pub fn install(blake3_hex: &str, base: usize, size: usize) {
    if blake3_hex != BUILD || size < LIVE_REMAP[2] + 16 || size < TILE_VIEWS[1] + 24 {
        return;
    }
    BASE.store(base, Relaxed);
    // SAFETY: the image of the build, mapped at `base`; no title thread runs yet. The hooks'
    // first bytes are compared (whole instructions, position independent).
    unsafe {
        widen(base);
        ((base + HIGH + 0x20) as *mut [i32; 3]).write_volatile([0; 3]);
        if let Err(why) = larp_loader::patch(base + UPSCALE_STORE.0, &UPSCALE_STORE.1, &[0x0F, 0x1F, 0x80, 0, 0, 0, 0]) {
            tracing::warn!("ray-traced reflections: the title's store of the upscale flag not removed: {why}");
        }
        for (what, rva, entry, before) in [
            ("reset", RESET, &RESET_ENTRY[..], on_reset as larp_loader::callhook::Before),
            ("destroy", DESTROY, &DESTROY_ENTRY[..], on_destroy as larp_loader::callhook::Before),
        ] {
            if let Err(why) = larp_loader::callhook::hook_entry(base + rva, entry, before) {
                tracing::warn!("ray-traced reflections: the guard of their {what} not placed: {why}");
            }
        }
    }
}
