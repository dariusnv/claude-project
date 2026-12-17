//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `larp_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Patches the title's constant buffer uploads in the image at `base` to
/// allocate on 256 bytes of the transient pool, if it is a build we have
/// them for (`larp_game::hooks::Hooks::constant_alignments`): a table's
/// constant view in the fed graphics heap is then on 256 bytes of its card
/// buffer, and bound where it is with no copy where no heap view reads it
/// (`larp_gpu`'s `draw::table_constants`). Without them such a view is
/// copied into the list's scratch memory there, as any view off 256 bytes
/// is. Call before the title runs.
pub fn constant_uploads(blake3_hex: &str, base: usize) {
    let Some(hooks) = larp_game::hooks::hooks(blake3_hex).filter(|h| !h.constant_alignments.is_empty()) else {
        return;
    };
    for &rva in hooks.constant_alignments.iter() {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet; `mov r8d, 10h` becomes
        // `mov r8d, 100h`.
        if let Err(e) = unsafe { larp_loader::patch(base + rva, &[0x41, 0xB8, 0x10, 0, 0, 0], &[0x41, 0xB8, 0, 1, 0, 0]) } {
            tracing::warn!("hook: constant alignment at title+{rva:#x} not patched: {e}");
        }
    }
}

/// Points the early return of the title's audio mix, taken when it has no
/// output stream, at the function's own exit that gives the stream
/// manager's lock back (`larp_game::hooks::AudioMixUnlock`), if it is a
/// build we have it for. Without it, once the title's setup of the playback
/// device has failed the audio thread waits for the lock forever and the
/// title breaks when an effect command buffer is full. Call before the
/// title runs.
pub fn audio_mix_unlock(blake3_hex: &str, base: usize) {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.audio_mix_unlock.as_ref()) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`; a read of its code.
    let tail = unsafe { std::slice::from_raw_parts((base + p.tail) as *const u8, p.tail_bytes.len()) };
    if tail != p.tail_bytes {
        tracing::warn!(
            "hook: audio mix lock not patched: the unlocking exit at title+{:#x} is {tail:02x?}, expected {:02x?}",
            p.tail,
            p.tail_bytes
        );
        return;
    }
    let Some(new) = p.patched() else {
        tracing::warn!("hook: audio mix lock not patched: the unlocking exit is out of a jump's reach");
        return;
    };
    // SAFETY: as above, and no title code runs yet; a `je rel32` becomes
    // one of the same length to another exit of the same function.
    match unsafe { larp_loader::patch(base + p.rva, &p.bytes, &new) } {
        Ok(()) => (),
        Err(e) => tracing::warn!("hook: audio mix lock at title+{:#x} not patched: {e}", p.rva),
    }
}

/// Computes the 2 MiB-aligned UI memory pool size for two 3840x2160 legacy UI
/// surfaces plus two `w x h` RGBA8 64 KiB-tiled (`SW_64KB_D_X`, 128x128 px/tile)
/// UI targets. The title asserts at `+0x247AF2D` that at most `0x1FFFFF` bytes
/// remain unused in this pool (Issues #7 & #14).
pub fn ui_pool_bytes_for(w: u32, h: u32) -> u32 {
    ui_pool_bytes_for_layout((3840, 2160), (w, h))
}

pub(crate) fn ui_pool_bytes_for_layout(legacy: (u32, u32), output: (u32, u32)) -> u32 {
    let surface_64k = |(width, height): (u32, u32)| -> u64 {
        u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128)) * 65_536
    };
    let total = surface_64k(legacy) * 2 + surface_64k(output) * 2;
    total.next_multiple_of(2 << 20) as u32
}

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";


/// Patches the UI memory pool size of the console the title sees, Series X
/// (`+0x247AD4A`) or Series S (`+0x247AD45`), in the retail build when a
/// custom output resolution is requested, preventing the `+0x247AF2D`
/// (`exit -2147483645`) assert at `System Init`. The Series S's own pool is
/// for its 1920x1080 output under a 3840x2160 interface plane; a requested
/// size keeps the plane at 3840x2160 (`larp_hle::settings`), and
/// [`ui_pool_bytes_for`] is the pool of that plane and the requested output.
pub fn ui_pool_for_resolution(blake3_hex: &str, base: usize, series_s: bool, (w, h): (u32, u32)) {
    const UI_POOL_X: usize = 0x0247_AD4A; // mov ecx, 0x04000000 (64 MiB)
    const UI_POOL_S: usize = 0x0247_AD45; // mov eax, 0x05200000 (82 MiB)
    if blake3_hex != RETAIL_BUILD {
        return;
    }
    let pool = ui_pool_bytes_for(w, h);
    let bytes = pool.to_le_bytes();
    let (rva, expected, replacement) = if series_s {
        (UI_POOL_S, [0xB8, 0x00, 0x00, 0x20, 0x05], [0xB8, bytes[0], bytes[1], bytes[2], bytes[3]])
    } else {
        (UI_POOL_X, [0xB9, 0x00, 0x00, 0x00, 0x04], [0xB9, bytes[0], bytes[1], bytes[2], bytes[3]])
    };
    // SAFETY: verified retail build hash and exact stock opcode bytes before patching.
    match unsafe { larp_loader::patch(base + rva, &expected, &replacement) } {
        Ok(()) => (),
        Err(e) => {
            tracing::warn!("hook: UI pool at title+{rva:#x} not patched: {e}");
        }
    }
}

/// Steps over the break of the title's frame-stall watchdog
/// (`+0x2279DAA`) in the retail build: after three or more slow frames that
/// none of the jobs it lists explains, the watchdog breaks for a debugger
/// and then jumps to its normal return (`int3; jmp short`). On a console
/// with no debugger the break does nothing; here it would end the process
/// with 0x80000003. The `int3` becomes a `nop`. Call before the title runs.
pub fn frame_stall_break(blake3_hex: &str, base: usize) {
    const BREAK: usize = 0x0227_9DAA;
    if blake3_hex != RETAIL_BUILD {
        return;
    }
    // SAFETY: the retail build's image, mapped at `base`, and no title code
    // runs yet; the helper compares the old bytes (`int3; jmp short -0x6C`)
    // first, and the jump stays as it is.
    let _ = unsafe { larp_loader::patch(base + BREAK, &[0xCC, 0xEB, 0x94], &[0x90, 0xEB, 0x94]) };
}

/// The write-combined heap's size given to the title in place of the
/// console's: the most its allocator's u32 offsets hold, on the heap's
/// 2 MiB pages.
const WC_HEAP: u64 = 0xF000_0000;
/// The alias pool's pages given to the title in place of the console's
/// (just under 4 GiB): the title turns the count into bytes in 32 bits, and
/// 0xFFFF pages of 64 KiB are the most that fit (fablinoo/kelvaroq@0.3.1-test.46's
/// default, `crates/kelvaroq-game/src/alias_pool.rs`; 0x8000, 2 GiB, before).
const ALIAS_PAGES: u32 = 0xFFFF;

/// `xmem_extheap_alloc_vfn` as it was.
static WC_HEAP_ALLOC: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_extheap_alloc_vfn(allocator, size, align)`: the
/// function as it was, then any uncommitted pages of what it handed out
/// are committed if the allocator is the write-combined heap's
/// (`larp_gpu::wcdemand`).
extern "system" fn wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    // SAFETY: the function as it was, with its arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_ALLOC.load(Ordering::Acquire)) };
    let at = original(allocator, size, align);
    larp_hle::wcdemand::allocated(allocator as usize, at as usize, size as usize);
    at
}

/// Gives the title's write-combined heap and its alias pool room past the
/// console's (`larp_game::hooks::Capacities`), in the image at `base`,
/// if it is a build we have them for. Both are sized for the console's
/// memory, by the model the title sees, and the title stops at a break
/// when its render targets do not fit: at the render sizes and quality
/// options this host is given they do not (the pool's placer wanted 811
/// and 1293 MiB of its 710; the heap had no range for a target of the
/// output's size). Here neither size is memory: the heap is a reservation
/// committed as the title allocates from it (`larp_gpu::wcdemand`), and
/// the pool's pages are a section never committed, its targets and buffers
/// on the card only (`larp_gpu::regions`).
///
/// The pool's page numbers lie in a table in the image with room for 1 GiB
/// of pages, so the table moves to memory of ours near the image and the
/// four instructions that address it are aimed there; without that the
/// pool keeps the console's size. Call before the title runs.
pub fn capacities(blake3_hex: &str, base: usize) {
    let Some(c) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.capacities.as_ref()) else {
        return;
    };
    // The heap committed as it is used: alloc entry hooked, or the heap
    // stays the title's own commit (at the size patched below).
    let f = c.wc_heap_alloc;
    // SAFETY: the image is mapped at `base`; the entry's bytes are read.
    if unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry {
        tracing::warn!("hook: xmem_extheap_alloc_vfn at title+{:#x} is not the code the table names", f.rva);
    } else {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, its
        // entry compared above, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, wc_heap_alloc as *const () as usize, &WC_HEAP_ALLOC) } {
            Ok(()) => larp_hle::wcdemand::arm(base + c.wc_heap_allocator),
            Err(e) => tracing::warn!("hook: xmem_extheap_alloc_vfn at title+{:#x} not placed: {e}", f.rva),
        }
    }
    // SAFETY (every patch below): the table is for this exact image (its
    // hash), mapped at `base`; each patch replaces bytes it compares
    // first with as many, and no title code runs yet.
    for &(rva, size) in c.wc_heap.iter() {
        if let Err(e) = unsafe { larp_loader::patch(base + rva, &size.to_le_bytes(), &WC_HEAP.to_le_bytes()) } {
            tracing::warn!("hook: write-combined heap size at title+{rva:#x} not patched: {e}");
        }
    }

    let table = match larp_loader::near_data(base + c.alias_page_table, ALIAS_PAGES as usize * 8) {
        Ok(table) => table,
        Err(e) => {
            tracing::warn!("hook: alias pool not enlarged: {e}");
            return;
        }
    };
    // An instruction that addresses the table, aimed at `to`.
    let lea = |rva: usize, head: [u8; 3], to: usize| -> Option<[u8; 7]> {
        let disp = i32::try_from(to as i64 - (base + rva + 7) as i64).ok()?;
        let mut code = [0u8; 7];
        code[..3].copy_from_slice(&head);
        code[3..].copy_from_slice(&disp.to_le_bytes());
        Some(code)
    };
    let image = base + c.alias_page_table;
    let mut moved = 0;
    for &(rva, head) in &c.alias_page_table_uses {
        let done = match (lea(rva, head, image), lea(rva, head, table)) {
            (Some(old), Some(new)) => unsafe { larp_loader::patch(base + rva, &old, &new) }.map_err(|e| e.to_string()),
            _ => Err("the table of ours is out of reach".to_owned()),
        };
        if let Err(e) = done {
            tracing::warn!("hook: alias pool not enlarged: its page table's use at title+{rva:#x}: {e}");
            break;
        }
        moved += 1;
    }
    if moved < c.alias_page_table_uses.len() {
        // All four or none: the page allocation fills the table the placer reads.
        for &(rva, head) in &c.alias_page_table_uses[..moved] {
            if let (Some(old), Some(new)) = (lea(rva, head, image), lea(rva, head, table)) {
                // SAFETY: as above; the bytes written a moment ago.
                let _ = unsafe { larp_loader::patch(base + rva, &new, &old) };
            }
        }
        return;
    }
    let pages = c
        .alias_pages
        .iter()
        .filter(|&&(rva, opcode, count)| {
            let code = |n: u32| {
                let mut code = [opcode; 5];
                code[1..].copy_from_slice(&n.to_le_bytes());
                code
            };
            match unsafe { larp_loader::patch(base + rva, &code(count), &code(ALIAS_PAGES)) } {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!("hook: alias pool page count at title+{rva:#x} not patched: {e}");
                    false
                }
            }
        })
        .count();
    if pages > 0 {
        larp_hle::alias_pool_pages(ALIAS_PAGES as usize);
    }
}

/// `sub_140BC0380(this, size, slot)` as it was.
static SLOT_ENSURE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The allocator's recursive critical section, as the image has it: the
/// object, the lock and the unlock.
static ALLOCATOR_LOCK_OBJECT: AtomicUsize = AtomicUsize::new(0);
static ALLOCATOR_LOCK: AtomicUsize = AtomicUsize::new(0);
static ALLOCATOR_UNLOCK: AtomicUsize = AtomicUsize::new(0);

/// The slot ensure's arguments and result, and the lock's one argument.
type SlotEnsureFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
type LockFn = unsafe extern "system" fn(usize);

/// In place of `sub_140BC0380`: the slot's A and B sizes are read, the four
/// free/alloc helpers are called and the tail call runs as one step under the
/// allocator's own lock, so two workers cannot both pass the size test on one
/// slot and overwrite a live node (issue #395: a list cycle a walker spins on,
/// or a dangling -1 link whose merge writes 20 bytes times 0xFFFFFFFF past the
/// array). The helpers take the same object and it is recursive (the lock at
/// `+0x4B40` counts its owner's re-entries), so their own lock/unlock nest.
unsafe extern "system" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    // SAFETY: all three are stored before the detour is placed and never change.
    let (lock, unlock, original) = unsafe {
        (
            std::mem::transmute::<usize, LockFn>(ALLOCATOR_LOCK.load(Ordering::Relaxed)),
            std::mem::transmute::<usize, LockFn>(ALLOCATOR_UNLOCK.load(Ordering::Relaxed)),
            std::mem::transmute::<usize, SlotEnsureFn>(SLOT_ENSURE_ORIGINAL.load(Ordering::Acquire)),
        )
    };
    let object = ALLOCATOR_LOCK_OBJECT.load(Ordering::Relaxed);
    // SAFETY: the allocator's own object and entry points, and the body as it
    // was with its own arguments.
    unsafe {
        lock(object);
        let out = original(this, size, slot);
        unlock(object);
        out
    }
}

static POOL_WALK: std::sync::OnceLock<(larp_game::hooks::PoolWalk, usize)> = std::sync::OnceLock::new();
static FIT_FROM_HEAD: AtomicUsize = AtomicUsize::new(0);
static FIT_FROM_TAIL: AtomicUsize = AtomicUsize::new(0);
/// Allocations refused by `pool_fit`; the first 16 and then every 1024th
/// are logged.
static POOL_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

type FitFn = unsafe extern "system" fn(usize, usize) -> usize;

/// Whether the title's walk of the pool's free blocks for `size` would not
/// end, or would end at a block it cannot unlink; logged if so.
///
/// # Safety
/// The offsets are those of the image mapped at `image`.
unsafe fn pool_walk_broken(
    s: &larp_game::hooks::PoolWalk,
    image: usize,
    direction: larp_game::free_list::Direction,
    size: u32,
) -> bool {
    use larp_game::free_list::{self, Direction, NODE_BYTES, Node, SIZE_AT, Walk};
    // SAFETY: the pool's globals, per the table; the node array holds
    // `count` nodes and `walk` reads none outside it.
    let (walk, head, sentinel, count, blocks) = unsafe {
        let nodes = ((image + s.nodes) as *const usize).read_volatile();
        if nodes == 0 {
            return false;
        }
        let count = ((image + s.count) as *const u32).read_volatile();
        let head = ((image + s.head) as *const u16).read_volatile();
        let sentinel = ((image + s.sentinel) as *const u16).read_volatile();
        let node = |i: u16| {
            let at = nodes + usize::from(i) * NODE_BYTES;
            Node {
                links: (at as *const [u16; 4]).read_unaligned(),
                size: ((at + SIZE_AT) as *const u32).read_unaligned(),
            }
        };
        (
            free_list::walk(head, sentinel, count, size, direction, node),
            head,
            sentinel,
            count,
            ((image + s.blocks) as *const u32).read_volatile(),
        )
    };
    let why = match walk {
        Walk::Ends(_) => return false,
        Walk::Outside { from, link } => {
            format!("would never end: node {from:#x} links to node {link:#x}, outside the array")
        }
        Walk::Endless { steps, last } if sentinel > 0x7FFF || head > 0x7FFF => format!(
            "would never end: no block large enough and no end after {steps} nodes, the last \
             {last:#x}; an end node past 0x7fff, which the title's comparison never sees"
        ),
        Walk::Endless { steps, last } => format!(
            "would never end: no block large enough and no end after {steps} nodes, the last \
             {last:#x}; a cycle in the list"
        ),
        Walk::Broken { node, link } => format!(
            "found node {node:#x}, whose link {link:#x} it would write through outside the \
             array: a block already taken out of the list, still reached from a neighbour"
        ),
    };
    let n = POOL_REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(1024) {
        let side = match direction {
            Direction::FromHead => "from the head",
            Direction::FromTail => "from the end node",
        };
        tracing::warn!(
            "pool walk: the title's walk {side} of a pool's free blocks for a block of {size} \
             {why} (head {head:#x}, end node {sentinel:#x}, {count} nodes, {blocks} blocks): the \
             allocation is refused, as for a full pool (refusal {n})"
        );
    }
    true
}

fn pool_fit(
    direction: larp_game::free_list::Direction,
    original: &AtomicUsize,
    node: usize,
    size: usize,
) -> usize {
    // SAFETY: stored by the detour before this can run; the table and base
    // are those of the running image.
    unsafe {
        if let Some((s, image)) = POOL_WALK.get()
            && pool_walk_broken(s, *image, direction, size as u32)
        {
            return 0;
        }
        std::mem::transmute::<usize, FitFn>(original.load(Ordering::Acquire))(node, size)
    }
}

extern "system" fn fit_from_head(node: usize, size: usize) -> usize {
    pool_fit(larp_game::free_list::Direction::FromHead, &FIT_FROM_HEAD, node, size)
}

extern "system" fn fit_from_tail(node: usize, size: usize) -> usize {
    pool_fit(larp_game::free_list::Direction::FromTail, &FIT_FROM_TAIL, node, size)
}

/// Checks each walk of the range allocator's free blocks before the title
/// makes it, in the image at `base`, if it is a build we have the two fit
/// searches for (`larp_game::hooks::PoolWalk`, `larp_game::free_list`): a
/// walk that would not end is answered as a full pool is, with zero.
/// `range_allocator` closes the race known to break the list; this is for a
/// list broken any other way. Call before the title runs.
///
/// Ported from Kelvaroq 0.3.1-test.46 (`apps/kelvaroq-engine/src/hooks/pool_walk.rs`,
/// GPL-3.0-or-later).
pub fn pool_walk(blake3_hex: &str, base: usize) {
    const WITHOUT: &str =
        "a broken list of free blocks spins a task worker until the title's watchdog stops the game";
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.pool_walk.as_ref()) else {
        return;
    };
    let _ = POOL_WALK.set((*s, base));
    for (f, hook, original) in [
        (&s.from_head, fit_from_head as *const () as usize, &FIT_FROM_HEAD),
        (&s.from_tail, fit_from_tail as *const () as usize, &FIT_FROM_TAIL),
    ] {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`; the entry bytes are whole instructions with no
        // rip-relative operand and no branch into them, and no title code
        // runs yet.
        if let Err(e) = unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            tracing::warn!(
                "hook: a pool's free block walk at title+{:#x} not placed: {e}; {WITHOUT}",
                f.rva
            );
        }
    }
}

/// The title's pool-size lookup, and the hash of the batch contexts' pool
/// (`larp_game::hooks::JobPool`).
static JOB_POOL_LOOKUP: AtomicUsize = AtomicUsize::new(0);
static JOB_POOL_HASH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// In place of the batch contexts' pool maker's call of the size lookup: the
/// lookup, then four times its count for that pool, 4,096 at most (154 MiB of
/// contexts, made once at boot; the title's own limits, a 17-bit index and
/// the pool's u32 byte size, are far above).
extern "system" fn job_pool_size(table: usize, buckets: u32, hash: u32, default: u32) -> u32 {
    // SAFETY: the title's lookup, stored before the call was retargeted, with its own arguments.
    let lookup: extern "system" fn(usize, u32, u32, u32) -> u32 = unsafe { std::mem::transmute(JOB_POOL_LOOKUP.load(Ordering::Acquire)) };
    let count = lookup(table, buckets, hash, default);
    if hash != JOB_POOL_HASH.load(Ordering::Relaxed) {
        return count;
    }
    count.saturating_mul(4).min(4096).max(count)
}

/// Gives the frame task graph's pool of parallel-for batch contexts four
/// times the count the title's config gives it, in the image at `base`, if
/// it is a build we have it for (`larp_game::hooks::JobPool`): with every
/// context taken, the next batch ends the game with `int3` at
/// title+0x8F67E7, as a run whose job workers were short of CPU did in
/// GimzzyLarp's play. Only the maker's one call of the lookup is
/// retargeted; no other pool's size changes. From
/// gimzzy/GimzzyLarp@d9fd3b1 (`apps/larp/src/jobpool.rs`, its
/// `LARP_JOBPOOL_SCALE`, 4 by default there), without its sampling log.
/// Call before the title runs.
pub fn job_pool(blake3_hex: &str, base: usize) {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.job_pool) else {
        return;
    };
    JOB_POOL_LOOKUP.store(base + p.lookup, Ordering::Release);
    JOB_POOL_HASH.store(p.hash, Ordering::Relaxed);
    // SAFETY: the table is for this exact image (its hash), mapped at `base`;
    // `call_site` compares the call's bytes; the hook has the lookup's
    // signature; no title code runs yet.
    if let Err(e) = unsafe { larp_loader::call_site(base + p.size_lookup.rva, &p.size_lookup.bytes, job_pool_size as *const () as usize) } {
        tracing::warn!("hook: the job pool's size at title+{:#x} not placed: {e}; it keeps the title's count", p.size_lookup.rva);
    }
}

/// Turns the trap of the title's element pool take into its empty return, in
/// the image at `base`, if it is a build we have it for
/// (`larp_game::hooks::Hooks::pool_take_trap`): a full pool then gives its
/// caller 0, which every caller tests, instead of ending the game with
/// 0x80000003. From gimzzy/GimzzyLarp@d9fd3b1 (`apps/larp/src/poolfull.rs`,
/// GPL-3.0-or-later), without its count of empty takes. Call before the
/// title runs.
pub fn pool_take_trap(blake3_hex: &str, base: usize) {
    let Some(l) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.pool_take_trap) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`;
    // `patch` compares the bytes first, and no title code runs yet.
    if let Err(e) = unsafe { larp_loader::patch(base + l.rva, l.old, l.new) } {
        tracing::warn!("hook: the pool take's trap at title+{:#x} not turned: {e}; a full pool ends the game", l.rva);
    }
}

/// Wraps the title's 16-bit range allocator's slot ensure in the allocator's
/// own lock and makes its free-node check reject the -1 link, in the image at
/// `base`, if it is a build we have them for
/// (`larp_game::hooks::RangeAllocator`). Without the first, two workers can
/// both pass the slot size test and overwrite a live node: the free lists take
/// a cycle (a walker spins for good) or a link becomes -1 (the merge scales it
/// by the node's 20 bytes and writes far outside the array). Without the
/// second, `is_free_node(-1)` is true and the "mint a node" path hands -1 to
/// that merge. Call before the title runs.
///
/// Ported from Victory-xmem's `crates/victory-loader/src/range_allocator.rs`
/// (upstream PR #466, by vMohammad24, GPL-3.0-or-later; ported 2026-12-06):
/// the same two fixes at the same three RVAs, with `larp_loader::detour`
/// building the relay, the copy of the displaced prologue and the jump back,
/// so no page is written executable and writable at once and no hand-written
/// trampoline is needed.
pub fn range_allocator(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "#395's hang and its -1 crash are not fixed";
    let Some(r) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.range_allocator.as_ref()) else {
        return;
    };
    ALLOCATOR_LOCK_OBJECT.store(base + r.lock_object, Ordering::Relaxed);
    ALLOCATOR_LOCK.store(base + r.lock, Ordering::Relaxed);
    ALLOCATOR_UNLOCK.store(base + r.unlock, Ordering::Relaxed);
    let f = &r.slot_ensure;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`;
    // the entry bytes are whole instructions with no rip-relative operand and
    // no branch into them, and no title code runs yet.
    match unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            slot_ensure_locked as *const () as usize,
            &SLOT_ENSURE_ORIGINAL,
        )
    } {
        Ok(()) => (),
        Err(e) => tracing::warn!(
            "hook: range allocator's slot ensure at title+{:#x} not placed: {e}; {WITHOUT}",
            f.rva
        ),
    }
    let p = &r.is_free_node_head;
    // SAFETY: as above; the patch replaces bytes it compares first with as many.
    match unsafe { larp_loader::patch(base + p.rva, p.old, p.new) } {
        Ok(()) => (),
        Err(e) => tracing::warn!(
            "hook: range allocator's free-node check at title+{:#x} not patched: {e}; {WITHOUT}",
            p.rva
        ),
    }
}

const RECORD_SET_PUSH_BYTES: u32 = 0x30;
const RECORD_SET_NEAR: u32 = 0xFF00;
const RECORD_SET_KEEP: u32 = 0x8000;

static RECORD_SET_KILL: AtomicUsize = AtomicUsize::new(0);
static RECORD_SET_COMPACT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static RECORD_SET_BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

type RecordSetFn = unsafe extern "system" fn(u64);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RecordSetHead {
    base: u64,
    count: u16,
    used: u16,
    cap: u16,
}

fn record_set_head_from(b: &[u8; 0x30]) -> RecordSetHead {
    RecordSetHead {
        base: u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8])),
        count: u16::from_le_bytes([b[0x24], b[0x25]]),
        used: u16::from_le_bytes([b[0x26], b[0x27]]),
        cap: u16::from_le_bytes([b[0x28], b[0x29]]),
    }
}

/// Walks the records of `h` from newest (`base + cap - used`) to oldest:
/// `(address, size, type)`; `None` if the header or chain is inconsistent.
fn walk_record_set(h: &RecordSetHead, rd: impl Fn(u64) -> [u8; 16]) -> Option<Vec<(u64, u8, u8)>> {
    if h.cap == 0
        || h.used > h.cap
        || h.base < (1 << 16)
        || h.base >= (1 << 47)
        || u32::from(h.count) * 0x10 > u32::from(h.used)
    {
        return None;
    }
    let end = h.base + u64::from(h.cap);
    let mut pos = end - u64::from(h.used);
    let mut recs = Vec::with_capacity(usize::from(h.count));
    for _ in 0..h.count {
        if pos + 0x10 > end {
            return None;
        }
        let r = rd(pos);
        let (size, ty) = (r[0xE], r[0xF]);
        if size < 0x10 || ty > 0x24 || pos + u64::from(size) > end {
            return None;
        }
        recs.push((pos, size, ty));
        pos += u64::from(size);
    }
    (pos == end).then_some(recs)
}

/// Chooses the oldest live records to kill so remaining live bytes are at most `keep`.
fn oldest_live_to_kill(recs: &[(u64, u8, u8)], keep: u32) -> (Vec<u64>, u32) {
    let mut live: u32 = recs.iter().filter(|r| r.2 != 0).map(|r| u32::from(r.1)).sum();
    let mut kill = Vec::new();
    for &(at, size, ty) in recs.iter().rev() {
        if live <= keep {
            break;
        }
        if ty != 0 {
            kill.push(at);
            live -= u32::from(size);
        }
    }
    (kill, live)
}

#[derive(Debug, PartialEq, Eq)]
enum RecordSetTrimPlan {
    Broken,
    DeadEnough,
    Kill(Vec<u64>),
}

fn plan_record_set_trim(h: &RecordSetHead, rd: impl Fn(u64) -> [u8; 16]) -> RecordSetTrimPlan {
    let Some(recs) = walk_record_set(h, rd) else {
        return RecordSetTrimPlan::Broken;
    };
    let live: u32 = recs.iter().filter(|r| r.2 != 0).map(|r| u32::from(r.1)).sum();
    if live + RECORD_SET_PUSH_BYTES <= RECORD_SET_NEAR {
        return RecordSetTrimPlan::DeadEnough;
    }
    RecordSetTrimPlan::Kill(oldest_live_to_kill(&recs, RECORD_SET_KEEP).0)
}

/// Compares every expected instruction sequence against the mapped image at `base`
/// (`image_size` bytes), returning descriptions of any out-of-bounds or mismatched sites.
///
/// # Safety
/// `base..base + image_size` must be readable mapped image memory.
unsafe fn verify_image_bytes(base: usize, image_size: usize, checks: &[(usize, &[u8], &str)]) -> Vec<String> {
    let mut mismatches = Vec::new();
    for &(rva, want, label) in checks {
        if rva.checked_add(want.len()).is_none_or(|end| end > image_size) {
            mismatches.push(format!("{rva:#x} ({label}): outside image ({image_size:#x} bytes)"));
            continue;
        }
        let Some(addr) = base.checked_add(rva) else {
            mismatches.push(format!("{rva:#x} ({label}): address overflow"));
            continue;
        };
        // SAFETY: bounds checked above against `image_size`; caller guarantees mapped image.
        let got = unsafe { std::slice::from_raw_parts(addr as *const u8, want.len()) };
        if got != want {
            mismatches.push(format!("{rva:#x} ({label}): got {got:02x?}, expected {want:02x?}"));
        }
    }
    mismatches
}

/// Cold path entered when a type-`0x1a` push would bring `used` within 48 bytes of 64 KiB.
///
/// # Safety
/// `c` must be a valid record-set header currently being pushed into on this thread.
#[cold]
#[inline(never)]
unsafe fn handle_near_record_set_overflow(c: u64) {
    let planned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `c` is a valid record-set header on this thread.
        let before = record_set_head_from(&unsafe { std::ptr::read_volatile(c as *const [u8; 0x30]) });
        if u32::from(before.used) + RECORD_SET_PUSH_BYTES <= RECORD_SET_NEAR {
            return None;
        }
        // SAFETY: `walk_record_set` bounds every read inside `[before.base, before.base + before.cap)`.
        match plan_record_set_trim(&before, |at| unsafe { std::ptr::read_volatile(at as *const [u8; 16]) }) {
            RecordSetTrimPlan::Broken | RecordSetTrimPlan::DeadEnough => None,
            RecordSetTrimPlan::Kill(kill) => (!kill.is_empty()).then_some(kill),
        }
    }));

    let Some(kill) = (match planned {
        Ok(plan) => plan,
        Err(_) => {
            tracing::error!(
                set = format_args!("{c:#x}"),
                "record-set guard: panic while inspecting set; skipping intervention"
            );
            return;
        }
    }) else {
        return;
    };

    let (kill_addr, compact_addr) = (
        RECORD_SET_KILL.load(Ordering::Acquire),
        RECORD_SET_COMPACT.load(Ordering::Acquire),
    );
    if kill_addr == 0 || compact_addr == 0 {
        return;
    }

    struct BusyGuard;
    impl Drop for BusyGuard {
        fn drop(&mut self) {
            let _ = RECORD_SET_BUSY.try_with(|b| b.set(false));
        }
    }

    let _ = RECORD_SET_BUSY.try_with(|b| b.set(true));
    let busy = BusyGuard;

    // SAFETY: `kill_addr` and `compact_addr` were verified against the known image before installing.
    let (kill_fn, compact_fn) = unsafe {
        (
            std::mem::transmute::<usize, RecordSetFn>(kill_addr),
            std::mem::transmute::<usize, RecordSetFn>(compact_addr),
        )
    };
    // Call the title's own kill/compact helpers outside `catch_unwind` so no unwind crosses title frames.
    for &at in &kill {
        // SAFETY: `at` is a live record address inside this set validated by `walk_record_set`.
        unsafe { kill_fn(at) };
    }
    // SAFETY: `c` is the set being pushed on this thread.
    unsafe { compact_fn(c) };
    drop(busy);
}

/// Entry hook on the title's type-`0x1a` record pusher (`rcx` = record set).
unsafe extern "C" fn record_set_pusher_entry(regs: *mut larp_loader::callhook::Regs) {
    if RECORD_SET_BUSY.try_with(std::cell::Cell::get).unwrap_or(true) {
        return;
    }
    // SAFETY: `larp_loader::callhook` passes a valid pointer to the saved registers.
    let c = unsafe { (*regs).rcx };
    if c == 0 || c & 7 != 0 || c >= 1 << 47 {
        return;
    }
    // SAFETY: `c` is an aligned non-null user-mode record-set pointer (`used` is u16 at +0x26).
    let used = unsafe { ((c + 0x26) as *const u16).read_volatile() };
    if u32::from(used) + RECORD_SET_PUSH_BYTES <= RECORD_SET_NEAR {
        return;
    }
    // SAFETY: `c` is the set being pushed on the current thread and is approaching the 16-bit limit.
    unsafe { handle_near_record_set_overflow(c) };
}

/// Installs the 16-bit record-set overflow guard for known builds
/// (`larp_game::hooks::RecordSetGuard`).
///
/// The title's `reserve/grow` computes the new capacity in 32 bits but
/// truncates it into a 16-bit `cap` field (`+0x4DA2EB0`), so once live
/// records pass `0xFFE0` bytes the capacity wraps and pushes corrupt memory
/// below the buffer. Type-`0x1a` records are never deduplicated by compaction,
/// so long sessions accumulate them until wrap. After verifying all relied-on
/// instruction sites against `base..base + image_size`, this places an entry
/// hook on the type-`0x1a` pusher that drops the oldest live records and
/// compacts the set whenever a push would cross `0xFF00` live bytes.
///
/// Ported from GIMZZY larp V4 (`crates/larp-hle/src/recguard.rs`,
/// GPL-3.0-or-later). Call before the title runs.
pub fn record_set_guard(blake3_hex: &str, base: usize, image_size: usize) {
    const WITHOUT: &str = "long-session type-0x1a record-set 16-bit capacity wrap is not guarded";
    let Some(r) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.record_set_guard.as_ref()) else {
        return;
    };
    // SAFETY: `base` is the mapped title image of `image_size` bytes from `LoadedImage`.
    let mismatches = unsafe { verify_image_bytes(base, image_size, r.checks) };
    if !mismatches.is_empty() {
        tracing::warn!(
            mismatches = %mismatches.join("; "),
            "hook: record-set guard byte checks failed; nothing placed ({WITHOUT})"
        );
        return;
    }
    RECORD_SET_KILL.store(base + r.kill, Ordering::Release);
    RECORD_SET_COMPACT.store(base + r.compact, Ordering::Release);
    let f = &r.pusher;
    // SAFETY: `base` is the verified mapped image matching `blake3_hex`, all relied-on
    // instruction sites matched above, `f.entry` is whole position-independent instructions
    // (9 bytes), and no title thread runs yet.
    match unsafe { larp_loader::callhook::hook_entry(base + f.rva, f.entry, record_set_pusher_entry) } {
        Ok(()) => (),
        Err(e) => tracing::warn!(
            "hook: type-0x1a record-set guard at title+{:#x} not placed: {e}; {WITHOUT}",
            f.rva
        ),
    }
}

/// The title's functions as they were, for the detours below, and where
/// its globals for the pager's windows are.
static RELEASE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The pager's windows as the title's globals hold them now.
fn pager_windows() -> larp_hle::streamed::Windows {
    // SAFETY: the title's globals, eight bytes each, in its mapped image
    // (their addresses were stored before any detour could run).
    let read = |i: usize| unsafe { (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile() };
    larp_hle::streamed::Windows { cpu: read(0), size: read(1), gpu: read(2) }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; (destination, size) of each, read as the iterator goes.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// while the iterator is used.
unsafe fn physical_chunks(map: *const u8) -> impl Iterator<Item = (usize, usize)> {
    // SAFETY: by the contract, the header.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    (virtuals..virtuals + physicals).map(move |i| {
        // SAFETY: by the contract, a chunk the header counts.
        unsafe {
            let chunk = map.add(16 + 24 * i).cast::<u64>();
            (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize)
        }
    })
}

/// In place of `xmem_pager_writeback_ranges_if_unaliased_q(map)`, with the
/// layer's allocator in the pager's place (`larp_gpu::pager`): the map's
/// physical chunks are final. The title's function does nothing else on a
/// console with a GPU, and with the pager's windows one it writes the
/// chunks' cache lines back, which is the console's concern and not the
/// host's. It has no result (what it leaves in the register is the window's
/// address or its loop's counter).
extern "system" fn chunks_placed(map: *const u8) {
    // SAFETY: the map the title passed, alive for this call.
    let chunks: Vec<(usize, usize)> =
        unsafe { physical_chunks(map) }.filter(|&(address, size)| address != 0 && size != 0).collect();
    larp_hle::streamed::placed(pager_windows(), &chunks);
}

/// In place of `xmem_stream_free_single_chunk_q(address, size,
/// is_physical)`: a physical chunk stops being final, then the function
/// gives it back (from then on it can be handed out again).
extern "system" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        larp_hle::streamed::released(
            pager_windows(),
            address as usize,
            size as usize,
        );
    }
    original(address, size, is_physical)
}

/// In place of `xmem_resource_map_release_q(manager, map)`: the map's
/// physical chunks that go back other than through
/// `xmem_stream_free_single_chunk_q` (under 0x801 bytes, to the tiny slab;
/// all of a map with a page count at +2) stop being final, then the
/// function releases the map.
extern "system" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    // SAFETY: the map the title passed, alive for this call, which the
    // chunks are read through before the function releases it.
    let (whole, chunks) = unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
    let windows = pager_windows();
    for (address, size) in chunks {
        if address != 0 && (whole || size < 0x801) {
            larp_hle::streamed::released(windows, address, size);
        }
    }
    original(manager, map)
}

/// In place of one of the three functions that write the vertices of a
/// vertex-buffer editor copy (`fn(owner, ...)`): the function itself, then
/// the bytes of the vertex buffer of the copy the owner now shows are final
/// (`larp_gpu::streamed::filled`). The buffer has no resource of the API
/// (bind 9: `gbuf_wants_d3d_resource` is false), so its range is read from
/// the title's buffer object.
fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; it takes at most four integer
    // arguments and its `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    // SAFETY: the owner the title passed, alive for this call: its current
    // copy at +32 (null if none was made), the copy's vertex buffer object
    // at +32 (null if its creation failed), which the copy keeps alive.
    let (memory, len) = unsafe {
        let copy = (owner as *const u8).add(32).cast::<usize>().read_unaligned();
        let buffer = if copy == 0 { 0 } else { (copy as *const u8).add(32).cast::<usize>().read_unaligned() };
        if buffer == 0 {
            (0, 0)
        } else {
            let buffer = resource_at(buffer as *const u8);
            (buffer.memory, buffer.len)
        }
    };
    larp_hle::streamed::filled(pager_windows(), memory, len);
    result
}

extern "system" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

/// Detours the streaming pager's placement and releases of chunks in the
/// image at `base`, if it is a build we have them for: what they say makes
/// physical chunks final for the host copies (`larp_gpu::streamed`).
/// Call before the title runs.
pub fn streamed_final(blake3_hex: &str, base: usize) {
    let Some(chunks) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.streamed) else {
        return;
    };
    for (slot, rva) in WINDOW_GLOBALS.iter().zip([chunks.window_a, chunks.window_size, chunks.window_b]) {
        slot.store(base + rva, Ordering::Relaxed);
    }
    // The vertex copies' fills: without them a vertex copy's piece keeps
    // the bytes it had when it was made (`larp_gpu::pieces::filled`).
    let fills = [
        ("gbuf_vertex_copy_fill_q", vertex_copy_filled_0 as *const () as usize),
        ("gbuf_vertex_copy_fill_from_editor_q", vertex_copy_filled_1 as *const () as usize),
        ("gbuf_vertex_copy_fill_b_q", vertex_copy_filled_2 as *const () as usize),
    ];
    for (((name, hook), f), original) in fills.into_iter().zip(&chunks.vertex_copy_fills).zip(&VERTEX_FILLS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => tracing::warn!(
                "hook: {name} at title+{:#x} not placed: {e}; vertex copies it fills keep the bytes \
                 they were made with (streamed chunks)",
                f.rva
            ),
        }
    }
    // The releases first: a placement detoured without them would leave
    // ranges final after their release.
    let detours = [
        ("xmem_stream_free_single_chunk_q", &chunks.release, chunk_released as *const () as usize, &RELEASE),
        ("xmem_resource_map_release_q", &chunks.release_map, map_released as *const () as usize, &RELEASE_MAP),
    ];
    for (name, f, hook, original) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; no streamed chunk is final \
                     (streamed chunks)",
                    f.rva
                );
                return;
            }
        }
    }
    let f = &chunks.place;
    // SAFETY: as above; the function is replaced for good (its entry is
    // compared first).
    match unsafe { larp_loader::replace(base + f.rva, f.entry, chunks_placed as *const () as usize) } {
        Ok(()) => (),
        Err(e) => {
            tracing::warn!(
                "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} not replaced: {e}; no \
                 streamed chunk is final (streamed chunks)",
                f.rva
            );
            return;
        }
    }
}

/// Where the title keeps what the replacements of its pager read: the
/// windows' bases and size, the prereserved window and its size (offsets
/// resolved to addresses), and the functions the readback's destination
/// calls.
static PAGER_GLOBALS: std::sync::OnceLock<PagerGlobals> = std::sync::OnceLock::new();

struct PagerGlobals {
    window_a: usize,
    window_size: usize,
    window_b: usize,
    prereserved: usize,
    prereserved_size: usize,
    readback: larp_game::hooks::ReadbackCalls,
    base: usize,
}

fn pager_globals() -> &'static PagerGlobals {
    PAGER_GLOBALS.get().expect("set before the replacements are placed")
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena of the
/// layer's allocator, of the window's size (the prereserved window's, which
/// overrides the argument as in the title's code), in the title's window's
/// address range (XMem flags 0x21: from 4 GiB to 2^40), published as both
/// windows; no pool, no pool view, no queue. Beside it, by the same call,
/// the range of the pieces' addresses (`larp_gpu::pieces`), of the
/// same size: reserved, never backed. 0 if the windows are set already, or
/// the arena cannot be reserved (said).
extern "system" fn pager_init(window_size: u64, _pool_size: u64) -> u64 {
    let g = pager_globals();
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (at as *const u64).read_volatile() };
    if read(g.window_a) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(g.prereserved), read(g.prereserved_size));
    let size = if pre != 0 && pre_size != 0 { pre_size } else { window_size } as usize;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    let arena =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if arena.is_null() {
        larp_hle::pager::not_reserved(size);
        return 0;
    }
    larp_hle::pager::open(arena as usize, size);
    let pieces =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if pieces.is_null() {
        larp_hle::pieces::not_reserved(size);
    } else {
        larp_hle::pieces::open(pieces as usize, size);
    }
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (g.window_size as *mut u64).write_volatile(size as u64);
        (g.window_b as *mut u64).write_volatile(arena as u64);
        (g.window_a as *mut u64).write_volatile(arena as u64);
    }
    1
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`.
extern "system" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { larp_hle::pager::alloc_map(map) })
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
extern "system" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { larp_hle::pager::free_map(map) }
}

/// In place of `xmem_pager_span_encode(address, size)`: no span of pool
/// pages, so every read names its destination by address.
extern "system" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// In place of `xmem_readback_item_alloc_dest_q(item)` (0x1409799E0, read
/// in its disassembly): it sizes the item and says where the CPU reads the
/// texture, as the title's does with three differences. The copy into a
/// block of the general heap is made whenever `tex_readback_copy_wanted_q`
/// says so (the title's test that window A is not window B is gone: the
/// card's memory is apart from the processor's here, always); the
/// texture's address is taken as it is (the title moves one in window B
/// into window A; the allocator's arena is both windows); and an item over
/// a texture the card writes reads a block of the layer's (below).
///
/// The item (`rage_tex_readback_item`): +8 its descriptor (width +8, height
/// +0xA, depth +0xC, dimension +0xE, format +0xF), +0x18 the CPU's source,
/// +0x24 the size, +0x30 the texture, +0x38 the getter, +0x40 the mip
/// (eight bytes copied), +0x48 the kind, +0x50 the copy's destination,
/// +0x58 the row pitch. The texture (`rage_gpu_resource`): +8 the count,
/// +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the memory
/// flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute list,
/// +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
extern "system" fn readback_dest(item: *mut u8) -> u64 {
    let g = pager_globals();
    let calls = &g.readback;
    let at = |rva: usize| g.base + rva;
    // SAFETY: the title's functions at their offsets in this build, with
    // the signatures read in their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.substitute)),
            std::mem::transmute::<usize, extern "system" fn(u32, u32, u32) -> u32>(at(calls.blocks)),
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.bits)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> usize>(at(calls.getter)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize)>(at(calls.set_getter)),
            std::mem::transmute::<usize, extern "system" fn(usize, u8) -> u64>(at(calls.copy_wanted)),
            std::mem::transmute::<usize, extern "system" fn(u64) -> u64>(at(calls.new16)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> u32>(at(calls.plain_size)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call,
    // at the offsets above.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        // Block-compressed formats (BC1 to BC5, BC6H and BC7, and 121 to 124):
        // a row of blocks is four rows of pixels.
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(u32::from(item.add(8).cast::<u16>().read_unaligned()), format, 0);
        let height = blocks(u32::from(item.add(0xA).cast::<u16>().read_unaligned()), format, 0);
        // Bits times width, in bytes (per row of blocks for a compressed
        // format), on 256 bytes, at least 256.
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF) & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth =
            if item.add(0xE).read() == 3 { u32::from(item.add(0xC).cast::<u16>().read_unaligned()) } else { 1 };
        item.add(0x24).cast::<u32>().write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        // A texture the card writes: the console's reader read its memory
        // in place, through a layout of the texture's. Here the item reads
        // a block of the layer's holding the item's level, rows in order at
        // the item's pitch (`crate::copyback::item_block`), through the
        // layout of the item's description (its level the first) in the
        // plain layout: swizzle mode (byte 8) 0 and flags byte 0xC without
        // 0x10, which would force a tiled mode (`tex_desc_to_d3d_desc`).
        let resource = texture.add(0x20).cast::<usize>().read_unaligned();
        if crate::copyback::card_written(resource) {
            let mut block = [0u64; 4];
            let b = block.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(item.add(8).cast_const(), b, 14);
            b.add(8).write(0);
            b.add(0xC).write(b.add(0xC).read() & !0x10);
            b.add(0xE).write(texture.add(0x10).read() & 3);
            b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
            b.add(0x1C).write(item.add(0x48).read());
            let layout = getter(b);
            set_getter(item, layout);
            return crate::copyback::item_block(item as usize, resource, layout);
        }
        // The getter's block: the texture's descriptor (its first 14
        // bytes), the memory flags' low two bits, the item's mip (eight
        // bytes), the bind flags, the kind. The title leaves byte 15 and
        // the last three as its stack held them; here they are 0.
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>().write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6).cast::<u64>().write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10).cast::<u64>().write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "system" fn(*mut usize) -> u64 = std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(texture.add(0x30).cast::<usize>().read_unaligned(), texture.add(0x44).read()) != 0 {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 { bytes } else { plain_size(item.add(8)) };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

/// Replaces the streaming pager's entry points in the image at `base` with
/// the layer's allocator (`larp_gpu::pager`). All or none: every entry
/// is compared before the first is written. The layer serves streamed
/// memory only through the allocator, so a build with no table, or an
/// image whose entries are not the code the table names, is an error that
/// stops the run. Call before the title runs, and before
/// [`streamed_final`], which follows it.
pub fn stream_pager(blake3_hex: &str, base: usize) -> Result<(), String> {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.stream_pager) else {
        return Err("no table of the streaming pager's entry points for this build (stream pager): the layer serves \
                    streamed memory only through its allocator in the pager's place"
            .into());
    };
    let replacements = [
        ("xmem_pager_init", p.init, pager_init as *const () as usize),
        ("xmem_pager_alloc_resource_map", p.alloc_map, pager_alloc_map as *const () as usize),
        ("xmem_pager_free_resource_map", p.free_map, pager_free_map as *const () as usize),
        ("xmem_pager_span_encode", p.span_encode, pager_span_encode as *const () as usize),
        ("xmem_readback_item_alloc_dest_q", p.readback_dest, readback_dest as *const () as usize),
    ];
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(_, f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f, _)) = differs {
        return Err(format!(
            "{name} at title+{:#x} is not the code the table names (stream pager): the layer serves streamed memory \
             only through its allocator in the pager's place",
            f.rva
        ));
    }
    let _ = PAGER_GLOBALS.set(PagerGlobals {
        window_a: base + p.window_a,
        window_size: base + p.window_size,
        window_b: base + p.window_b,
        prereserved: base + p.prereserved,
        prereserved_size: base + p.prereserved_size,
        readback: p.readback_calls,
        base,
    });
    larp_hle::pager::install(
        larp_hle::pager::Title {
            lock: base + p.lock,
            lock_fn: base + p.lock_fn,
            unlock_fn: base + p.unlock_fn,
            used: base + p.used,
            budget: base + p.budget,
            starved: base + p.starved,
            peak: base + p.peak,
            pause: base + p.pause,
        },
        larp_hle::modules::dstorage::destinations_in_flight,
    );
    for (name, f, hook) in replacements {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        match unsafe { larp_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => (),
            // With some replaced and not all, hand-outs and releases would
            // go to two allocators.
            Err(e) => panic!("{name} at title+{:#x} not replaced after its entry was compared: {e}; the pager would be \
                              half replaced", f.rva),
        }
    }
    Ok(())
}

/// `frame_render_phases_create` as it was.
static PHASES_CREATE: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_render_phases_create()`: the function, which ends
/// with the title's own wait for all its pipeline jobs, then the layer's
/// wait for the host pipelines of what it created
/// (`larp_gpu::pipeline`, `make::wait_until_all_made`).
extern "system" fn phases_created() -> u64 {
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(PHASES_CREATE.load(Ordering::Acquire)) };
    let result = original();
    larp_hle::modules::d3d12x::wait_until_all_made();
    result
}

/// Detours the routine that builds the title's render phases in the image
/// at `base`, if it is a build we have it for: the title then waits there
/// for the host pipelines too, and its world does not start before they
/// are made. Call before the title runs.
pub fn render_phases_create(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a first run's world starts while its pipelines are still being made";
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.render_phases_create) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, phases_created as *const () as usize, &PHASES_CREATE) } {
        Ok(()) => {}
        Err(e) => tracing::warn!("hook: frame_render_phases_create at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

/// `frame_game_state_ingame_tick_q` as it was.
static INGAME_TICK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_game_state_ingame_tick_q(state)`: the function,
/// between the driver's sleep with the start of a frame's simulation and
/// that simulation's end (`larp_gpu::reflex`), with a reading of the pads
/// taken after the sleep (`larp_hle::modules::gameinput::before_tick`).
extern "system" fn ingame_ticking(state: usize) -> usize {
    // SAFETY: the function as it was; its caller passes the state alone.
    let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(INGAME_TICK.load(Ordering::Acquire)) };
    larp_hle::reflex::tick_begin();
    // The pads read now, not up to a poll period ago.
    larp_hle::modules::gameinput::before_tick();
    let result = original(state);
    larp_hle::reflex::tick_end();
    result
}

/// `frame_post_frame_token` as it was.
static POST_FRAME_TOKEN: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_post_frame_token(token)`, which the render thread
/// calls as it begins a frame: the frame takes its number
/// (`larp_gpu::reflex`), a change of upscaler not yet taken asks for the
/// title's frame reset (`larp_gpu::dlss` `render_frame_begins`), then
/// the function, which posts the item the submit thread runs.
extern "system" fn frame_token_posting(token: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(POST_FRAME_TOKEN.load(Ordering::Acquire)) };
    larp_hle::reflex::frame_posted(token);
    larp_hle::dlss::render_frame_begins();
    original(token)
}

/// Detours the title's in-game tick and its render thread's posting of a
/// frame's token item in the image at `base`, if it is a build we have them
/// for: the driver's low latency mode then decides when a frame's
/// simulation starts, the frame's number goes with it to its present, and
/// the render thread's frame begin is where the upscaler asks for a frame reset
/// (the third place, the frame heaps' flip, is a heap event's hook). Call
/// before the title runs.
pub fn reflex(blake3_hex: &str, base: usize) {
    let hooks = larp_game::hooks::hooks(blake3_hex);
    const NO_TICK: &str = "Reflex's markers have no simulation and its sleep is not called";
    const NO_POST: &str = "no present carries its tick's frame number, and a change of upscaler waits for the next start";
    let places = [
        ("frame_game_state_ingame_tick_q", hooks.and_then(|h| h.ingame_tick), ingame_ticking as *const () as usize, &INGAME_TICK, NO_TICK),
        ("frame_post_frame_token", hooks.and_then(|h| h.post_frame_token), frame_token_posting as *const () as usize, &POST_FRAME_TOKEN, NO_POST),
    ];
    for (name, function, replacement, original, without) in places {
        let Some(f) = function else {
            continue;
        };
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, replacement, original) } {
            Ok(()) => {
                if std::ptr::eq(original, &POST_FRAME_TOKEN) {
                    larp_hle::dlss::render_thread_hooked();
                }
            }
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; {without}", f.rva),
        }
    }
}

/// The two functions that bind a global block's shared table, as they
/// were; where the title's byte per block is and how many blocks there are;
/// a lock a block, which one thread holds while that block's table is
/// rewritten. Every recording thread begins its phase by binding its pass's
/// blocks, so under one lock over every block they stood in line for blocks
/// none of them shared (the build has 62 blocks; one past the locks shares
/// a lock).
static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_LOCKS: [std::sync::Mutex<()>; 64] = [const { std::sync::Mutex::new(()) }; 64];
thread_local! {
    /// The locks this thread holds, a bit a lock (a block's setter may bind
    /// another block).
    static GLOBAL_TABLE_HELD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How long a bind inside a block's setter waits for another block's lock.
const GLOBAL_TABLE_INNER_WAIT: std::time::Duration = std::time::Duration::from_millis(2);

/// In place of `desc_global_table_bind_gfx_q(context, block)` and
/// `desc_global_table_bind_compute_q(context, block)`: the function, with
/// one thread at a time in it for a block while the block's byte says its
/// table is not written this frame. The first thread rewrites the table and
/// sets the byte; the others that bind the same block wait, find the byte
/// set and bind the address alone, so no thread rewrites a table that
/// another already records draws from (`larp_game::hooks::GlobalTables`).
/// A bind that finds the byte set takes no lock: the byte is set after the
/// last entry is written. Threads that bind other blocks do not wait.
///
/// A block's own setter binding it again runs as the title has it. A bind
/// inside another block's setter takes the second block's lock too, but
/// waits for it [`GLOBAL_TABLE_INNER_WAIT`] at most (two threads that each
/// held a block and waited for the other's would stand for good); past
/// that it goes on as the title does, with no lock.
///
/// The title takes no lock here: two threads that find the byte clear both
/// rewrite the table, and a rewrite first writes the entry of the render
/// slot's state as the null view and then puts a view of a fresh copy
/// there. The console's card reads the entries when the lists run, after
/// every rewrite; the layer reads them as each draw is recorded
/// (`larp_gpu` `table_lists`), where a draw on one thread met another
/// thread's rewrite and read that entry as null for one frame.
fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: the function as it was, two integer arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    let written = index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
        // SAFETY: the title's array of a byte per block, in its image.
        && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0;
    let outer = GLOBAL_TABLE_HELD.get();
    let bit = 1u64 << (index % GLOBAL_TABLE_LOCKS.len());
    if written || outer & bit != 0 {
        return original(context, block);
    }
    wait_for_rings();
    let lock = &GLOBAL_TABLE_LOCKS[index % GLOBAL_TABLE_LOCKS.len()];
    let held = match lock.try_lock() {
        Ok(held) => Some(held),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) if outer == 0 => Some(lock.lock().unwrap_or_else(|e| e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => {
            let until = std::time::Instant::now() + GLOBAL_TABLE_INNER_WAIT;
            loop {
                match lock.try_lock() {
                    Ok(held) => break Some(held),
                    Err(std::sync::TryLockError::Poisoned(e)) => break Some(e.into_inner()),
                    Err(std::sync::TryLockError::WouldBlock) if std::time::Instant::now() < until => std::thread::yield_now(),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !SAID.swap(true, Ordering::Relaxed) {
                            tracing::warn!(
                                "global tables: a bind inside a block's setter waited {GLOBAL_TABLE_INNER_WAIT:?} for block \
                                 {index}, which another thread rewrites; it goes on without the lock (said once)"
                            );
                        }
                        break None;
                    }
                }
            }
        }
    };
    GLOBAL_TABLE_HELD.set(outer | bit);
    let result = original(context, block);
    GLOBAL_TABLE_HELD.set(outer);
    drop(held);
    result
}

/// `desc_rings_create` as it was, whether it is detoured, whether it has
/// returned, and whether a bind gave up waiting for it.
static RINGS_CREATE: AtomicUsize = AtomicUsize::new(0);
static RINGS_HOOKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static RINGS_MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static RINGS_GAVE_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How long a block's first bind waits for the descriptor rings.
const RINGS_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(20);

/// In place of `desc_rings_create(settings, a, b)`: the function, and then
/// the rings are there for the binds that wait for them.
extern "system" fn rings_created(settings: u64, a: u64, b: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RINGS_CREATE.load(Ordering::Acquire)) };
    let result = original(settings, a, b);
    rings_made();
    result
}

/// The title's descriptor rings are made: binds that wait for them go on.
/// Also called by the record pools' detour of the same function
/// (`crate::record_pools`), which then stands in for ours.
pub fn rings_made() {
    RINGS_MADE.store(true, Ordering::Release);
}

/// A block's first bind in a frame rewrites its table into the descriptor
/// rings: it waits here until the title's renderer start-up has made them,
/// as the console's order has it. After the start-up this is one load. If
/// the rings are not there within [`RINGS_WAIT_LIMIT`], the bind goes on as
/// the title has it, and no later bind waits.
fn wait_for_rings() {
    if RINGS_MADE.load(Ordering::Acquire) || !RINGS_HOOKED.load(Ordering::Acquire) || RINGS_GAVE_UP.load(Ordering::Relaxed) {
        return;
    }
    let since = std::time::Instant::now();
    let mut pause = std::time::Duration::from_micros(50);
    while !RINGS_MADE.load(Ordering::Acquire) {
        let waited = since.elapsed();
        if waited >= RINGS_WAIT_LIMIT {
            RINGS_GAVE_UP.store(true, Ordering::Relaxed);
            tracing::warn!(
                "global tables: a frame's first bind went on without the descriptor rings after {} ms: they may \
                 still be empty",
                waited.as_millis()
            );
            return;
        }
        std::thread::sleep(pause.min(RINGS_WAIT_LIMIT - waited));
        pause = (pause * 2).min(std::time::Duration::from_millis(2));
    }
}

extern "system" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

extern "system" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

/// Detours the two functions that bind a global block's shared table in
/// the image at `base`, if it is a build we have them for, so that one
/// thread rewrites a block's table in a frame and no other thread records
/// from it meanwhile. Call before the title runs.
pub fn global_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "threads that record may rewrite a shared table of views while another reads it";
    let Some(tables) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.global_tables) else {
        return;
    };
    GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Ordering::Relaxed);
    GLOBAL_TABLE_WRITTEN[1].store(tables.blocks, Ordering::Relaxed);
    let binds = [
        ("desc_global_table_bind_gfx_q", global_table_bound_gfx as *const () as usize),
        ("desc_global_table_bind_compute_q", global_table_bound_compute as *const () as usize),
    ];
    for (((name, hook), f), original) in binds.into_iter().zip(&tables.binds).zip(&GLOBAL_TABLE_BINDS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; {WITHOUT} (global tables)", f.rva),
        }
    }
    let Some(rings) = tables.rings else {
        return;
    };
    // The record pools detour the same function first (`desc_rings_create`
    // is their `frameheap_layout_init`) and tell us when it has run.
    if crate::record_pools::layout_hooked() {
        RINGS_HOOKED.store(true, Ordering::Release);
        return;
    }
    // SAFETY: as above.
    match unsafe { larp_loader::detour(base + rings.rva, rings.entry, rings.rip_relative, rings_created as *const () as usize, &RINGS_CREATE) } {
        Ok(()) => RINGS_HOOKED.store(true, Ordering::Release),
        Err(e) => tracing::warn!(
            "hook: desc_rings_create at title+{:#x} not placed: {e}; a frame's first bind may come before the \
             descriptor rings exist (global tables)",
            rings.rva
        ),
    }
}

/// The two fill functions as they were (graphics, async compute).
static TABLE_FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// In place of a descriptor table fill `fn(binding block, layout, table)`:
/// the function fills the table, then the layer is told the table and its
/// layout, for the bind that follows on this thread
/// (`larp_gpu::tablefill`).
fn table_filled<const N: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments; it returns
    // nothing, and `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TABLE_FILLS[N].load(Ordering::Acquire)) };
    let result = original(block, layout, table);
    larp_hle::tablefill::filled(table, layout);
    result
}

extern "system" fn table_filled_gfx(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<0>(block, layout, table)
}

extern "system" fn table_filled_compute(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<1>(block, layout, table)
}

/// Detours the two functions that fill a transient descriptor table in the
/// image at `base`, and places the title's array of persistent tables, so
/// that the layer is told what each table a draw binds holds. Without them
/// (another build, or a detour not placed) no transient table is described
/// and every draw or dispatch that reads one is dropped: the layer has no
/// other way to a table's contents. Call before the title runs.
pub fn descriptor_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "every draw or dispatch that reads a transient descriptor table is dropped";
    let Some(tables) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.descriptor_tables) else {
        return;
    };
    larp_hle::tablefill::persistent_tables(
        base + tables.objects,
        tables.count,
        base + tables.made,
        tables.layout_at,
        tables.table_at,
    );
    let fills = [
        ("descriptor_table_fill", table_filled_gfx as *const () as usize),
        ("cctx_descriptor_table_fill_impl", table_filled_compute as *const () as usize),
    ];
    for (((name, hook), f), original) in fills.into_iter().zip(&tables.fills).zip(&TABLE_FILLS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => tracing::error!("hook: {name} at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
        }
    }
}

static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
static RING_FILL: AtomicUsize = AtomicUsize::new(0);
static BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);
/// The functions that make rings whose members are taken, as they were.
static TAKEN_RINGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// The functions that make rings whose members are buffer objects, as they
/// were.
static OBJECT_RINGS: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];

/// A title buffer's fields the write-combined heap's events need, as
/// `larp_game::hooks::WcHeapWrites` lays them out, and its bind flags
/// (+0xE, two bytes).
///
/// # Safety
/// `resource` is a resource object the title passed to one of its
/// functions, alive for the call.
pub(crate) unsafe fn resource_at(resource: *const u8) -> larp_hle::wcheap::Resource {
    // SAFETY: by the contract, the object's header.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = (resource.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
        larp_hle::wcheap::Resource {
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count * stride,
        }
    }
}

/// A title lock as it is now (`rage_tex_lock`).
///
/// # Safety
/// `lock` is a lock the title passed to one of its functions, alive for
/// the call; its resource, if not null, is alive too.
pub(crate) unsafe fn lock_at(lock: *const u8) -> larp_hle::wcheap::Lock {
    // SAFETY: by the contract, the lock's 64 bytes and its resource.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        larp_hle::wcheap::Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| resource_at(resource)),
        }
    }
}

/// In place of `tex_unlock(lock)`: the end of the write window is told,
/// then the function runs with the lock's mode left for the Unmap it makes
/// (the texture events take it there: `tex_lock` never passes the mode to
/// the API), and the mode is taken back after it.
extern "system" fn tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: as above, one argument; `rax` is passed back as it comes.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    // SAFETY: the lock the title passed, alive for this call.
    let l = unsafe { lock_at(lock) };
    larp_hle::wcheap::unlocking(l);
    larp_hle::texevents::unlocking(Some(l.mode));
    let result = original(lock);
    larp_hle::texevents::unlocking(None);
    result
}

/// In place of `gbuf_release(buffer)`: a buffer on borrowed memory is told
/// released (one that owns its memory is told by `gbuf_release_parts`,
/// which this calls) and a buffer over streamed memory ended, its piece
/// with it (`larp_gpu::pieces`: this is where the title ends a buffer
/// object's resource, from every class's destructor and for an object it
/// makes again); then the function runs.
extern "system" fn buffer_released(buffer: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(BUFFER_RELEASE.load(Ordering::Acquire)) };
    // SAFETY: the buffer the title passed, alive for this call.
    let resource = unsafe { resource_at(buffer) };
    larp_hle::pieces::ended(buffer as usize);
    larp_hle::wcheap::buffer_releasing(resource);
    original(buffer)
}

/// In place of `gbuf_ring_fill(ring, flags, factory) -> bool`: the buffers
/// created while it runs on this thread are ring members.
extern "system" fn ring_filled(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
    // SAFETY: as above, three arguments; `rax` passed back.
    let original: extern "system" fn(*mut u8, u32, *const u8) -> u64 =
        unsafe { std::mem::transmute(RING_FILL.load(Ordering::Acquire)) };
    larp_hle::wcheap::ring_filling(true);
    let result = original(ring, flags, factory);
    larp_hle::wcheap::ring_filling(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// taken (at most three arguments; the four argument registers are passed
/// as found): the ring members made while it runs on this thread are the
/// GPU's.
extern "system" fn taken_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TAKEN_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::taken_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::taken_rings_making(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// buffer objects despite their bind (at most three arguments; the four
/// argument registers are passed as found): the ring members made while it
/// runs on this thread are in the CPU-written class.
extern "system" fn object_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(OBJECT_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::object_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::object_rings_making(false);
    result
}

/// In place of `gbuf_release_parts(parts)`: the buffer's memory is told
/// released, then the function gives it back.
extern "system" fn buffer_parts_released(parts: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_PARTS.load(Ordering::Acquire)) };
    // SAFETY: the parts record the title passed, alive for this call.
    let (memory, cpu_kind) =
        unsafe { (parts.add(0x18).cast::<u64>().read_unaligned() as usize, parts.add(0x10).read()) };
    larp_hle::wcheap::released(memory, cpu_kind);
    original(parts)
}

/// Detours the write-combined heap's write windows (`gbuf_ring_lock_write`,
/// `tex_unlock`) and its buffers' release in the image at `base`, if it is
/// a build we have them for, and has the replacements of `tex_lock` and
/// `gbuf_create_resource` tell their events (`crate::pieces`): what they
/// say makes buffers there final for the host copies
/// (`larp_gpu::wcheap`). Call before the title runs.
pub fn wcheap_final(blake3_hex: &str, base: usize) {
    let Some(writes) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.wcheap) else {
        return;
    };
    // The ends first: the release (without it a range would stay final
    // over memory handed to another owner), the unlock, then the lock's
    // event and the ring fill, then the creation's event. A failure leaves
    // the rest unplaced, and what is placed makes nothing final without
    // what follows it. The ring fill goes before the creation's event:
    // without it a ring member could not be told apart from a buffer the GPU
    // is given, and no creation is seen.
    let detours = [
        ("gbuf_release_parts", &writes.release, buffer_parts_released as *const () as usize, &RELEASE_PARTS),
        ("tex_unlock", &writes.unlock, tex_unlocking as *const () as usize, &TEX_UNLOCK),
        ("gbuf_ring_fill", &writes.ring_fill, ring_filled as *const () as usize, &RING_FILL),
    ];
    for (i, (name, f, hook, original)) in detours.into_iter().enumerate() {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; the hooks after it are not placed \
                     (write-combined heap)",
                    f.rva
                );
                if i == 2 {
                    crate::pieces::wcheap_hooked(false);
                }
                return;
            }
        }
    }
    crate::pieces::wcheap_hooked(true);
    // The rings whose members are taken: without a hook its rings'
    // members are mirrored ring members, as every other ring's.
    let hooks = [
        taken_rings_made::<0> as *const () as usize,
        taken_rings_made::<1> as *const () as usize,
        taken_rings_made::<2> as *const () as usize,
        taken_rings_made::<3> as *const () as usize,
    ];
    for ((f, hook), original) in writes.taken_rings.iter().zip(hooks).zip(&TAKEN_RINGS) {
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => tracing::warn!(
                "hook: a creation of taken rings at title+{:#x} not placed: {e}; its rings' members are \
                 mirrored (write-combined heap)",
                f.rva
            ),
        }
    }
    // The rings whose members are buffer objects: without a hook its rings'
    // members are mirrored ring members, as every other ring's with a
    // copy-destination bind.
    let hooks = [object_rings_made::<0> as *const () as usize];
    for ((f, hook), original) in writes.object_rings.iter().zip(hooks).zip(&OBJECT_RINGS) {
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => tracing::warn!(
                "hook: a creation of object rings at title+{:#x} not placed: {e}; its rings' members are \
                 mirrored (write-combined heap)",
                f.rva
            ),
        }
    }
    // The release of a buffer on borrowed memory: without it no such
    // buffer is registered (`larp_gpu::wcheap::created_borrowed`), and
    // a piece ends only when its object is made again or the allocator
    // takes its memory back (so too where a failure above left this
    // unplaced).
    let f = &writes.buffer_release;
    let hook = buffer_released as *const () as usize;
    // SAFETY: as above.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &BUFFER_RELEASE) } {
        Ok(()) => {
            larp_hle::wcheap::borrowed_releases_seen();
        }
        Err(e) => tracing::warn!(
            "hook: gbuf_release at title+{:#x} not placed: {e}; no buffer on borrowed memory is registered \
             (write-combined heap), and no piece ends with its buffer object",
            f.rva
        ),
    }
}

/// The title's upscaler pick as it was, and where its caps are.
static PICK_MODE: AtomicUsize = AtomicUsize::new(0);
static UPSCALER_CAPS: AtomicUsize = AtomicUsize::new(0);

/// Maps the title's native upscaler mode pick using its capability byte and whether
/// a PC upscaler (DLSS/FSR) is answering in this run. Without one, a
/// FidelityFX pick (7), which the title makes by itself only as a Series S,
/// becomes its own upscaler (6): nothing here runs the console's FidelityFX.
fn map_upscaler_mode(picked: u32, caps: u8, pc_upscaler_answers: bool) -> u32 {
    if pc_upscaler_answers {
        if picked == 6 && caps & 0x40 != 0 { 7 } else { picked }
    } else if picked == 7 {
        6
    } else {
        picked
    }
}

/// In place of `frame_upscaler_pick_mode() -> u32`: the function itself,
/// then where it picked the title's own upscaler (6) on a device that is
/// not a Series S, FidelityFX (7) under the same condition on the caps as
/// its Series S branch (0x40), read after the call (it fills them on first
/// use), while the settings have DLSS or FSR as the title last took them
/// (`larp_gpu::dlss` `answers`). FidelityFX is then answered by that.
extern "system" fn upscaler_mode_picked() -> u32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns the mode in eax.
    let original: extern "system" fn() -> u32 = unsafe { std::mem::transmute(PICK_MODE.load(Ordering::Acquire)) };
    let picked = original();
    // SAFETY: the title's global, a byte in its mapped image.
    let caps = unsafe { (UPSCALER_CAPS.load(Ordering::Relaxed) as *const u8).read_volatile() };
    let mode = map_upscaler_mode(picked, caps, larp_hle::dlss::answers());
    // Any pick but FidelityFX renders at a size the layer did not give.
    if mode != 7 {
        larp_hle::dlss::render_size_unknown();
    }
    mode
}

/// The calling thread's block of the title's static thread-local data.
/// The title's code reads it as slot 0 of the thread's TLS array (it was
/// built as the process's executable); the loader maps the title as a
/// library with a TLS index of its own and redirects those loads
/// (`larp_loader::title_tls_index`), so code of ours that does what a
/// title function does takes the block from that index. Slot 0 is another
/// module's block: a write at a title offset there lands past its end, in
/// whatever the heap put behind it.
pub(crate) fn title_tls_block() -> usize {
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    let index = larp_loader::title_tls_index().unwrap_or(0) as usize;
    // SAFETY: the array has a slot for every TLS index of the process.
    unsafe { ((array + index * 8) as *const usize).read() }
}

/// The title's viewport records, as addresses ([`camera_source`]).
static VIEWPORTS: std::sync::OnceLock<(larp_game::hooks::Viewports, usize)> = std::sync::OnceLock::new();

/// The camera of the frame the calling thread draws, from the title's
/// viewport record: the one `pass_postfx_chain_q` takes its upscaler's
/// planes and field of view from, picked as it picks it (by the thread's
/// flags). For frame generation (`larp_gpu::dlssfg`), which checks it
/// against the dispatch, and for DLSS (`larp_gpu::dlss`), which holds a
/// dispatch the title asks a history reset with against the one before;
/// called only while frame generation is on or at such a dispatch.
fn camera() -> Option<larp_hle::dlssfg::Camera> {
    let (v, base) = VIEWPORTS.get()?;
    let block = title_tls_block();
    if block == 0 {
        return None;
    }
    // SAFETY: the title's static block of the calling thread (the dispatch
    // is recorded by a thread of the title's); the title's globals in its
    // mapped image, the index bounded so that the record read is inside it.
    unsafe {
        let flags = ((block + v.thread_flags) as *const u32).read_unaligned();
        let index = ((base + v.index[usize::from(flags & v.thread_mask != 0)]) as *const i32).read_volatile();
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] = ((record + v.perspective) as *const [f32; 4]).read_volatile();
        Some(larp_hle::dlssfg::Camera { matrix, near, far, fov_degrees, aspect })
    }
}

/// Gives frame generation the title's camera, if this build's viewport
/// records are known; false if not. Call before the title runs.
pub fn camera_source(blake3_hex: &str, base: usize) -> bool {
    let Some(viewports) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.viewports) else {
        return false;
    };
    let _ = VIEWPORTS.set((viewports, base));
    larp_hle::dlssfg::set_camera_source(camera);
    true
}

/// The FidelityFX object's render size as it was.
static FSR_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);

/// The render size last given to the title, high half the width; 0 before
/// the first.
static LAST_RENDER: AtomicU64 = AtomicU64::new(0);

/// The frame reset's callback that sets the sizes, as it was.
static RESET_SIZES: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_reset_cb_output_render_size()`: what the settings ask
/// of the upscaler is taken (`larp_gpu::dlss` `resetting`), then the function
/// itself, which asks the upscaler's pick and render size, as does every
/// callback of the reset after it.
extern "system" fn reset_sizes() {
    larp_hle::dlss::resetting();
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns nothing.
    let original: extern "system" fn() = unsafe { std::mem::transmute(RESET_SIZES.load(Ordering::Acquire)) };
    original()
}

/// In place of `frame_upscaler_fsr_render_size`: the function itself, then
/// a render size of ours over its results. On a device that is not a
/// Series S the function gives the output size, which no state of the
/// title renders at (its own upscaler renders at 0.6667 of the output on
/// both consoles, its Series S branch here too) and whose render targets
/// the title's write-combined heap has no room for.
/// The render size on the path DLSS or FSR answers is the part of the output size
/// the settings ask for, on the title's grid (`larp_gpu::dlss`
/// `render_size`); the title's own on its consoles is 0.6667, DLSS Quality.
extern "system" fn fsr_render_size(fsr: usize, width: *mut i32, height: *mut i32, out_width: i32, out_height: i32) -> i32 {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was.
    let original: Original = unsafe { std::mem::transmute(FSR_RENDER_SIZE.load(Ordering::Acquire)) };
    original(fsr, width, height, out_width, out_height);
    let (w, h) = larp_hle::dlss::render_size(out_width, out_height);
    // A new render size while the title runs: it makes its renderer's
    // targets again, and none of the old size may still be held in flight
    // (a shadow mask left at the old size draws nothing).
    let size = (w as u32 as u64) << 32 | h as u32 as u64;
    let last = LAST_RENDER.swap(size, Ordering::AcqRel);
    if last != 0 && last != size {
        larp_hle::renderer_resetting();
    }
    // SAFETY: the two results the title's function has just written.
    unsafe {
        width.write(w);
        height.write(h);
    }
    h
}

/// Detours only the title's upscaler pick in the image at `base`, for a
/// Series S where DLSS cannot answer in this run: its FidelityFX pick (7)
/// becomes the title's own upscaler (6, [`map_upscaler_mode`]). Nothing if
/// [`upscaler_mode`] placed the detour already.
pub fn upscaler_mode_pick_only(base: usize, mode: &larp_game::hooks::UpscalerMode) {
    if PICK_MODE.load(Ordering::Acquire) != 0 {
        return;
    }
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    if let Err(e) = unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        tracing::warn!("upscaler: frame_upscaler_pick_mode at title+{:#x} not placed: {e}", f.rva);
    }
}

/// Detours the title's upscaler pick in the image at `base` so that the
/// FidelityFX path is taken (for DLSS), and that path's render size;
/// false if not placed, which leaves the pick as it was. Call before the
/// title runs.
pub fn upscaler_mode(base: usize, mode: &larp_game::hooks::UpscalerMode) -> bool {
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    // The render size first: the path is not taken without it.
    let f = &mode.render_size;
    let entry = fsr_render_size as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &FSR_RENDER_SIZE) } {
        Ok(()) => (),
        Err(e) => {
            println!("dlss           not used: frame_upscaler_fsr_render_size at title+{:#x} not placed: {e}", f.rva);
            larp_hle::dlss::not_used();
            return false;
        }
    }
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        Ok(()) => {
            // The frame reset last: a change of the settings while the
            // title runs needs it, the start does not.
            let f = &mode.reset_sizes;
            let entry = reset_sizes as *const () as usize;
            // SAFETY: as above.
            match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &RESET_SIZES) } {
                Ok(()) => {
                    larp_hle::dlss::reset_hooked(base + mode.reset_request);
                }
                Err(e) => tracing::warn!(
                    "upscaler: frame_reset_cb_output_render_size at title+{:#x} not placed: {e}; a change of upscaler \
                     or its render size waits for the next start",
                    f.rva
                ),
            }
            true
        }
        Err(e) => {
            println!("dlss           not used: frame_upscaler_pick_mode at title+{:#x} not placed: {e}", f.rva);
            larp_hle::dlss::not_used();
            false
        }
    }
}

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer's card address
/// (`larp_gpu::bvh::structure_block`), or what the function as it was makes, a block of the
/// write-combined heap.
extern "system" fn bvh_alloc(size: u64) -> u64 {
    larp_hle::bvh::structure_block(size, |size| {
        // SAFETY: the function as it was, which takes the size and returns the address.
        let original: extern "system" fn(u64) -> u64 =
            unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
        original(size)
    })
}

/// In place of `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`larp_gpu::bvh::structure_freed`), then the function as it was gives the memory back
/// unless it was a buffer of the layer's. The function returns nothing (it ends in jumps to
/// the two frees, or returns what a test left in `rax`; the callers read in the database call
/// it for nothing back), so 0 stands for it when it does not run.
extern "system" fn bvh_freed(memory: u64) -> u64 {
    if !larp_hle::bvh::structure_freed(memory) {
        return 0;
    }
    // SAFETY: the function as it was, which takes the address; its `rax` is passed back.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// Detours `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` in the image at `base`, both or
/// neither (both entries compared first), and gives `larp_gpu::bvh` the structure arena's
/// global. True when both are in place: only then may the
/// builder's imports be hooked (`run.rs` `bvh_builder`), so that the title's structure memory
/// is the layer's buffers exactly when the layer builds the title's structures. Until the
/// imports are hooked the detours run the functions as they were. Call before the title runs.
pub fn bvh_memory(blake3_hex: &str, base: usize) -> bool {
    let hooks = larp_game::hooks::hooks(blake3_hex);
    let (Some(alloc), Some(free), Some(arena)) =
        (hooks.and_then(|h| h.bvh_alloc), hooks.and_then(|h| h.bvh_free), hooks.and_then(|h| h.bvh_arena))
    else {
        return false;
    };
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = [("xmem_alloc_wc_256_or_break", alloc), ("xmem_free_bvh", free)]
        .into_iter()
        .find(|(_, f)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f)) = differs {
        tracing::warn!("hook: {name} at title+{:#x} is not the code the table names", f.rva);
        return false;
    }
    larp_hle::bvh::arena_at(base + arena);
    let placed = [
        ("xmem_alloc_wc_256_or_break", alloc, bvh_alloc as *const () as usize, &BVH_ALLOC),
        ("xmem_free_bvh", free, bvh_freed as *const () as usize, &BVH_FREE),
    ];
    for (name, f, hook, original) in placed {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, its entry
        // compared above, and no title code runs yet. A detour placed before the other fails
        // runs the function as it was until the imports are hooked, which they then are not.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => (),
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                return false;
            }
        }
    }
    true
}

/// `desc_view_pool_free` as it was.
static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `desc_view_pool_free(slot)`: the layer is told that the
/// slot is no texture's any more; the slot's record is made to read as no
/// view and the slot is held back from the title's pool until no list in
/// flight can name it, when the function as it was pushes it
/// (`larp_gpu::slotfree`); then the layer is told that the slot holds no
/// view (`larp_gpu::descriptor`). The function's `rax` was its
/// compare-and-exchange's leftover, which no caller reads:
/// `desc_view_free_slot` and `gbuf_release_parts` return nothing, and
/// `desc_view_free_slot_nocheck` leaves `rax` as it came when the view has
/// no slot.
extern "system" fn view_pool_freed(slot: u64) -> u64 {
    larp_hle::view_slot_freeing(slot);
    larp_hle::slotfree::defer(slot);
    larp_hle::view_slot_freed(slot);
    0
}

/// Detours `desc_view_pool_free` in the image at `base`, if it is a build
/// we have it for: a view slot the title frees is told to the layer, which
/// no device call does. Call before the title runs.
pub fn view_pool_free(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a freed view slot is found by the sweep of the buffer views picked by index";
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.view_pool_free) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, view_pool_freed as *const () as usize, &VIEW_POOL_FREE) } {
        Ok(()) => {
            larp_hle::slotfree::placed(VIEW_POOL_FREE.load(Ordering::Acquire));
        }
        Err(e) => tracing::warn!("hook: desc_view_pool_free at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

/// `frame_settings_mgr_apply` and `frame_settings_mgr_update` as they were.
static SETTINGS_APPLY: AtomicUsize = AtomicUsize::new(0);
/// `frame_settings_mgr_needs_update` as it was.
static SETTINGS_ASK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_settings_mgr_apply(manager, settings, flag)`: the
/// layer's settings go into the block (`larp_hle::settings`), then the
/// function applies it. Every reader of the settings reads them from the
/// block this makes current.
extern "system" fn settings_applied(manager: usize, settings: usize, flag: u32) -> u64 {
    // SAFETY: the title's settings block, 0x6F8 bytes, which it is about to
    // read whole on this thread.
    unsafe { larp_hle::settings::applying(settings as *mut u8) };
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { std::mem::transmute(SETTINGS_APPLY.load(Ordering::Acquire)) };
    original(manager, settings, flag)
}

/// In place of `frame_settings_mgr_needs_update(manager)`, the condition
/// of the update's node: a change of the layer's settings that takes
/// effect in this run goes to the manager's set first
/// (`larp_hle::settings::asking`), then the condition answers with what
/// the set left pending. One argument in rcx; `al` returned.
extern "system" fn settings_asked(manager: usize) -> u64 {
    // SAFETY: the title's settings manager, at the entry of its update's
    // condition.
    unsafe { larp_hle::settings::asking(manager) };
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_ASK.load(Ordering::Acquire)) };
    original(manager)
}

/// `pass_rain_collision_render_prepare_q` as it was.
static RAIN_PREPARE: AtomicUsize = AtomicUsize::new(0);

/// In place of `pass_rain_collision_render_prepare_q(phase)`: the function
/// copies the phase's view for its depth draws, then the layer copies the
/// height range that goes with that view (`larp_hle::rainrange`).
extern "system" fn rain_collision_prepared(phase: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(RAIN_PREPARE.load(Ordering::Acquire)) };
    let result = original(phase);
    // SAFETY: the rain collision phase object, whose prepare this is.
    unsafe { larp_hle::rainrange::prepared(phase) };
    result
}

/// In place of `pass_rain_collision_phase_get()` at the height map build's
/// two calls: the load after each reads the copy's top or bottom.
extern "system" fn rain_height_range_read() -> usize {
    larp_hle::rainrange::read()
}

/// Detours the rain collision phase's prepare and retargets the height
/// map build's two reads of the phase's height range in the image at
/// `base`, if it is a build we have them for: the build then turns a
/// frame's depth into heights with the range that depth was drawn with,
/// not with what the next tick has made of it (`larp_hle::rainrange`).
/// Call before the title runs.
pub fn rain_height_range(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the height map's build reads the range as the tick leaves it (heights off for a frame when it changes)";
    let Some(r) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.rain_height_range.as_ref()) else {
        return;
    };
    for site in &r.reads {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`.
        if unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, 5) } != site.bytes {
            tracing::warn!("hook: the height map build's call at title+{:#x} is not the code the table names: {WITHOUT}", site.rva);
            return;
        }
    }
    larp_hle::rainrange::hooked(r);
    let f = &r.prepare;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, rain_collision_prepared as *const () as usize, &RAIN_PREPARE)
    } {
        Ok(()) => (),
        Err(e) => {
            tracing::warn!("hook: pass_rain_collision_render_prepare_q at title+{:#x} not placed: {e}; {WITHOUT}", f.rva);
            return;
        }
    }
    for site in &r.reads {
        // SAFETY: a direct call of this exact image, compared above; the hook has the called
        // function's signature; no title code runs yet.
        match unsafe { larp_loader::call_site(base + site.rva, &site.bytes, rain_height_range_read as *const () as usize) } {
            Ok(()) => (),
            Err(e) => panic!(
                "the height map build's call at title+{:#x} not changed after it was compared: {e}; its two reads would \
                 be of different ranges",
                site.rva
            ),
        }
    }
}

/// Detours the title's settings apply and its settings manager's update
/// in the image at `base`, if it is a build we have them for: the layer's
/// settings (the settings file and the menu, `larp_hle::settings`,
/// among them the frame-rate cap) reach the title
/// at its own points. Call before the title runs, after the settings are
/// loaded.
pub fn settings(blake3_hex: &str, base: usize) {
    let Some(m) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.settings.as_ref()) else {
        return;
    };
    let f = &m.apply;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_applied as *const () as usize, &SETTINGS_APPLY)
    } {
        Ok(()) => (),
        Err(e) => {
            tracing::warn!("settings: frame_settings_mgr_apply at title+{:#x} not placed: {e}; the title's settings are not changed", f.rva);
            return;
        }
    }
    let f = &m.needs_update;
    // SAFETY: as above.
    let live = match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_asked as *const () as usize, &SETTINGS_ASK)
    } {
        Ok(()) => {
            true
        }
        Err(e) => {
            tracing::warn!("settings: frame_settings_mgr_needs_update at title+{:#x} not placed: {e}; every change waits for the next start", f.rva);
            false
        }
    };
    larp_hle::settings::hooked(m, live);
}

/// Holds the title's world LOD scale at the value the layer's `lod_scale`
/// option asked for, in the image at `base`, if it is a build we have them
/// for (`larp_game::hooks::LodScale`). The title's LOD start-up stores 1.0
/// into it (+0x1df504d) and a subsystem init stores 0.0 (+0x5c7c855), and
/// its per-frame consumer divides by it, so either would leave the setting
/// ignored (or the distances infinite) for the rest of the session. The
/// check runs inside the settings manager update's condition, which the
/// title asks every frame in the world. The metres global beside it (+0x6b520b0) is
/// only written by the title's own settings apply and never clobbered, so
/// the hold never writes it. Call before the title runs, after
/// `settings`.
pub fn lod_scale(blake3_hex: &str, base: usize) {
    let Some(r) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.lod_scale.as_ref()) else {
        return;
    };
    larp_hle::settings::lod_scale_at(base + r.scale);
}

/// Tells the layer where the title keeps its mip job limits
/// (`larp_game::hooks::Hooks::tex_job_limits`): they then follow the
/// frame rate (`larp_gpu::texjobs`). Call before the title runs.
pub fn tex_job_limits(blake3_hex: &str, base: usize) {
    let Some(limits) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.tex_job_limits) else {
        return;
    };
    larp_hle::texjobs::install(base + limits);
}

/// From SAS CNF LARP LAUNCHER 1.4.2 (SASKOMANDO, GPL-3.0, 3c3ed03):
/// takes out the title's limit on the camera's turn between two frames,
/// which made the motion vectors of fast turns far too short
/// (`larp_game::hooks::Hooks::turn_limit`).
/// Call before the title runs.
pub fn turn_limit(blake3_hex: &str, base: usize) {
    let Some(l) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.turn_limit) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet; the bytes are checked before they are changed.
    match unsafe { larp_loader::patch(base + l.rva, l.old, l.new) } {
        Ok(()) => (),
        Err(e) => tracing::warn!("hook: the turn limit at title+{:#x} not patched: {e}; the motion vectors of fast turns stay short", l.rva),
    }
}

/// Has the title make the box around a character's hair that sends the hair's tiles to
/// the sun's hair shadow programs, at any `rt_local_shadows` setting
/// (`larp_game::hooks::Hooks::hair_box`). Call before the title runs.
pub fn hair_box(blake3_hex: &str, base: usize) {
    let Some(l) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.hair_box) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet; the bytes are checked before they are changed.
    match unsafe { larp_loader::patch(base + l.rva, l.old, l.new) } {
        Ok(()) => (),
        Err(e) => tracing::warn!("hook: the hair's box at title+{:#x} not patched: {e}; hair in the sun glows through", l.rva),
    }
}

/// The title's heat haze question as it was (`larp_game::hooks::Hooks::heat_haze`).
static HEAT_HAZE_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// In place of the title's question whether a view's heat haze is active: no while the
/// `heat_haze` option is off, else the function's own answer.
extern "system" fn heat_haze_active(view: usize) -> u8 {
    if !larp_hle::settings::heat_haze() {
        return 0;
    }
    // SAFETY: the function as it was; its callers pass the view alone and read a byte.
    let original: extern "system" fn(usize) -> u8 = unsafe { std::mem::transmute(HEAT_HAZE_ACTIVE.load(Ordering::Acquire)) };
    original(view)
}

/// From PengVIn 16fff0c: detours the title's question whether a view's heat haze is active
/// in the image at `base`, if it is a build we have it for: the `heat_haze` option then
/// turns the haze off and on while the title runs. Call before the title runs.
pub fn heat_haze(blake3_hex: &str, base: usize) {
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.heat_haze) else {
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, heat_haze_active as *const () as usize, &HEAT_HAZE_ACTIVE) } {
        Ok(()) => (),
        Err(e) => tracing::warn!("hook: the heat haze question at title+{:#x} not placed: {e}; the heat_haze option does nothing", f.rva),
    }
}

/// The teardown of the reflections' tile lists as it was, and the two pairs of list arrays
/// (`larp_game::hooks::Reflections`).
static REFLECTION_TEARDOWN: AtomicUsize = AtomicUsize::new(0);
static REFLECTION_LISTS: std::sync::OnceLock<[[usize; 2]; 2]> = std::sync::OnceLock::new();

/// In place of the teardown of the reflections' tile lists: a layer whose first pair of
/// lists is the second's (borrowed, with the direct resolve) has the first cleared, so the
/// function frees each list once; then the function.
extern "system" fn reflection_teardown() -> usize {
    if let Some(&[first, second]) = REFLECTION_LISTS.get() {
        for layer in 0..3 {
            // SAFETY: the title's arrays of three list pointers, on the thread that tears
            // them down.
            unsafe {
                let slots = first.map(|a| (a as *mut usize).add(layer));
                if slots.map(|p| p.read()) == second.map(|a| (a as *const usize).add(layer).read()) {
                    for p in slots {
                        p.write(0);
                    }
                }
            }
        }
    }
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "system" fn() -> usize = unsafe { std::mem::transmute(REFLECTION_TEARDOWN.load(Ordering::Acquire)) };
    original()
}

/// From fablinoo/kelvaroq@0.3.1-test.46 (`apps/kelvaroq-engine/src/hooks/reflections.rs`,
/// `crates/kelvaroq-gpu/src/raytracing/reflections.rs`, its "spec lattice fix";
/// GPL-3.0-or-later, the Kelvaroq contributors): with `global_illumination_quality` ultra at
/// the start, the title traces its reflections at the screen's size and still brings the
/// result to the screen by its upscale from a coarser grid, which shows as a grid pattern.
/// The upscale's selector is set to 0 (the direct resolve) in the image at `base`, and the
/// title's own store of it is made to store 0; the grid's shifts are left as they are. Only
/// for a Series X, only if the build's grid and selector are the ones this was made for, and
/// only with ultra written at the start: the option then takes effect at the next start
/// (`larp_hle::settings::ultra_gi_kept_for_run`). Call after the settings are loaded and
/// before the title runs.
pub fn reflections(blake3_hex: &str, base: usize, series_s: bool) {
    if series_s || !larp_hle::settings::ultra_gi_at_start() {
        return;
    }
    let Some(sites) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.reflections) else {
        return;
    };
    const WITHOUT: &str = "the reflections keep the title's grid and upscale";
    let upscale = (base + sites.upscale) as *mut u8;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`: its data.
    let grid = unsafe { (sites.shifts.map(|rva| ((base + rva) as *const [u32; 3]).read()), upscale.read()) };
    if grid != ([[1; 3], [1; 3], [1; 3], [0; 3]], 1) {
        tracing::warn!("hook: the reflections' direct resolve not placed: the image's grid is {grid:?}; {WITHOUT}");
        return;
    }
    // The store, `seta byte [rip + disp]`, must aim at the selector; it becomes
    // `mov byte [rip + disp], 0`, whose displacement counts from the same place.
    let (at, old) = sites.update;
    let [0x0F, 0x97, 0x05, a, b, c, d] = old else {
        return;
    };
    if (at + 7).checked_add_signed(i32::from_le_bytes([a, b, c, d]) as isize) != Some(sites.upscale) {
        tracing::warn!("hook: the reflections' direct resolve not placed: the store at title+{at:#x} is not the selector's; {WITHOUT}");
        return;
    }
    let f = sites.teardown;
    // SAFETY: as above, and no title code runs yet.
    let placed = unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, reflection_teardown as *const () as usize, &REFLECTION_TEARDOWN)
            .and_then(|()| larp_loader::patch(base + at, &old, &[0xC6, 0x05, a, b, c, d, 0]))
    };
    match placed {
        Ok(()) => {
            REFLECTION_LISTS.get_or_init(|| sites.lists.map(|row| row.map(|rva| base + rva)));
            // SAFETY: the selector's byte, in the image's data.
            unsafe { upscale.write(0) };
            larp_hle::settings::ultra_gi_kept_for_run();
        }
        Err(e) => tracing::warn!("hook: the reflections' direct resolve not placed: {e}; {WITHOUT}"),
    }
}

/// The post-processing settings build as it was, and where its values are
/// (`larp_game::hooks::Hooks::screen_fx`).
static SCREEN_FX_BUILD: AtomicUsize = AtomicUsize::new(0);
static SCREEN_FX_AT: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();

/// In place of the title's once-a-frame post-processing settings build: with
/// the `film_grain` or `lens_flare` option off, its time-of-day value is 0
/// (no grain, no flares) while the build runs, and the title's value is put
/// back after it unless the title wrote a new one meanwhile.
extern "system" fn screen_fx_build() {
    // SAFETY: stored before the detour is placed and never changed.
    let build: extern "system" fn() = unsafe { std::mem::transmute(SCREEN_FX_BUILD.load(Ordering::Acquire)) };
    let Some(&(grain, flare)) = SCREEN_FX_AT.get() else { return build() };
    let zeroed = [(grain, !larp_hle::settings::film_grain()), (flare, !larp_hle::settings::lens_flare())]
        .map(|(at, off)| off.then(|| {
            // SAFETY: f32s of the title's values array, checked against the builder's reads.
            unsafe {
                let was = std::ptr::read_volatile(at as *const f32);
                std::ptr::write_volatile(at as *mut f32, 0.0);
                (at, was)
            }
        }));
    build();
    for (at, was) in zeroed.into_iter().flatten() {
        // SAFETY: as above.
        unsafe {
            if std::ptr::read_volatile(at as *const f32) == 0.0 {
                std::ptr::write_volatile(at as *mut f32, was);
            }
        }
    }
}

/// From larpcity/larp's screenfx.rs (v1.3.1): detours the title's
/// post-processing settings build in the image at `base`, if it is a build we
/// have it for and the builder still reads the two values where the table
/// says, so the `film_grain` and `lens_flare` options turn them off and on
/// while the title runs. Call before the title runs.
pub fn screen_fx(blake3_hex: &str, base: usize) {
    let Some(fx) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.screen_fx) else {
        return;
    };
    let slots = [fx.film_grain, fx.lens_flare].map(|i| fx.values + 4 * i);
    let reads_ok = fx.reads.iter().zip(slots).all(|(u, slot)| {
        // SAFETY: inside the mapped image, whose code the table names.
        let b = unsafe { std::slice::from_raw_parts((base + u.rva) as *const u8, u.len) };
        let d = u.op.len();
        let disp = i32::from_le_bytes([b[d], b[d + 1], b[d + 2], b[d + 3]]);
        b.starts_with(u.op) && (u.rva as i64 + u.len as i64 + i64::from(disp)) as usize == slot && u.target == slot
    });
    if !reads_ok {
        tracing::warn!("hook: the post-processing build does not read its values where expected; the film_grain and lens_flare options do nothing");
        return;
    }
    let _ = SCREEN_FX_AT.set((base + slots[0], base + slots[1]));
    let f = fx.builder;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`; the entry bytes
    // are whole instructions with no rip-relative operand, compared by the detour; no title
    // code runs yet.
    if let Err(e) = unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, screen_fx_build as *const () as usize, &SCREEN_FX_BUILD) } {
        tracing::warn!("hook: the post-processing build at title+{:#x} not placed: {e}; the film_grain and lens_flare options do nothing", f.rva);
    }
}

/// The title's aim vignette blocks (`larp_game::hooks::Hooks::aim_vignette`) and the image's
/// base, once placed; and whether they are skipped now.
static AIM_VIGNETTE: std::sync::Mutex<Option<([larp_game::hooks::Load; 2], usize, bool)>> = std::sync::Mutex::new(None);

/// Keeps (true) or skips the title's aim vignette blocks: the `aim_vignette` option.
fn aim_vignette_switch(on: bool) {
    let mut held = AIM_VIGNETTE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((loads, base, skipped)) = held.as_mut() else {
        return;
    };
    if *skipped == !on {
        return;
    }
    for l in loads.iter() {
        let (old, new) = if on { (l.new, l.old) } else { (l.old, l.new) };
        // SAFETY: the table is for this exact image (its hash), mapped at `base`; the bytes are
        // checked before they are changed, and only a `jne rel8` becomes `jmp rel8` or back,
        // one byte, which a thread running there reads whole.
        if let Err(e) = unsafe { larp_loader::patch(*base + l.rva, old, new) } {
            tracing::warn!("hook: the aim vignette at title+{:#x} not switched: {e}", l.rva);
            return;
        }
    }
    *skipped = !on;
}

/// From ZiZc3's VI-Patch (Frontier 9f414d8): places the title's aim vignette blocks in the image
/// at `base`, if it is a build we have them for, so the `aim_vignette` option turns them off
/// and on while the title runs. Call before the title runs.
pub fn aim_vignette(blake3_hex: &str, base: usize) {
    let Some(loads) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.aim_vignette) else {
        return;
    };
    *AIM_VIGNETTE.lock().unwrap_or_else(|e| e.into_inner()) = Some((loads, base, false));
    larp_hle::settings::set_aim_vignette_switch(aim_vignette_switch);
}

/// The population getters as they were (`larp_game::hooks::Population`).
static PED_DESIRED_SCALE: AtomicUsize = AtomicUsize::new(0);
static PED_DENSITY: AtomicUsize = AtomicUsize::new(0);
static PED_SCENARIO_DENSITY: AtomicUsize = AtomicUsize::new(0);
static VEHICLE_DENSITY: AtomicUsize = AtomicUsize::new(0);
static VEHICLE_PARKED_DENSITY: AtomicUsize = AtomicUsize::new(0);

/// In place of a population getter (vodka's, skuza-oss 225e47f8): the
/// getter as it was, then its f32 in xmm0 times the scale
/// (`larp_hle::density`; 1.0, the title's own, unless asked). The getters
/// take no argument and touch no register but xmm0 (and the flags, kept
/// here); the stack is on 16 bytes with shadow space at the call.
macro_rules! density_hook {
    ($name:ident, $original:ident, $scale:path) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            core::arch::naked_asm!(
                "pushfq",
                "sub rsp, 0x20",
                "call qword ptr [rip + {original}]",
                "vmulss xmm0, xmm0, dword ptr [rip + {scale}]",
                "add rsp, 0x20",
                "popfq",
                "ret",
                original = sym $original,
                scale = sym $scale,
            )
        }
    };
}

density_hook!(ped_desired_scale_hook, PED_DESIRED_SCALE, larp_hle::density::CROWD_POOL);
density_hook!(ped_density_hook, PED_DENSITY, larp_hle::density::CROWD);
density_hook!(ped_scenario_density_hook, PED_SCENARIO_DENSITY, larp_hle::density::CROWD);
density_hook!(vehicle_density_hook, VEHICLE_DENSITY, larp_hle::density::TRAFFIC);
density_hook!(vehicle_parked_density_hook, VEHICLE_PARKED_DENSITY, larp_hle::density::TRAFFIC);

/// Detours the title's population density getters in the image at `base`
/// so the crowd and traffic density options scale its people and vehicles
/// (`larp_hle::density`), when a density other than 100% is set at the
/// start: at 100% nothing is placed, the title's code as it was. A group
/// (people, vehicles) whose getters are not all placed stays at the
/// title's own. vodka (skuza-oss) 225e47f8, from larpcity/larp PR #2563.
/// Call before the title runs, after the settings are loaded.
pub fn population(blake3_hex: &str, base: usize) {
    if !larp_hle::density::placing() {
        return;
    }
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.population.as_ref()) else {
        tracing::warn!("hook: none for this build (population): crowd and traffic density stay the title's own");
        return;
    };
    let place = |name: &str, f: &larp_game::hooks::Function, hook: usize, original: &AtomicUsize| {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
        // code runs yet; `detour` compares the entry's bytes before it writes anything.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; its group stays the title's own", f.rva);
                false
            }
        }
    };
    // A group stops at its first getter not placed: scaled all or not at all.
    let crowd = place("people pool share", &p.ped_desired_scale, ped_desired_scale_hook as *const () as usize, &PED_DESIRED_SCALE)
        && place("people density", &p.ped_density, ped_density_hook as *const () as usize, &PED_DENSITY)
        && place("scenario people density", &p.ped_scenario_density, ped_scenario_density_hook as *const () as usize, &PED_SCENARIO_DENSITY);
    let traffic = place("vehicle density", &p.vehicle_density, vehicle_density_hook as *const () as usize, &VEHICLE_DENSITY)
        && place("parked vehicle density", &p.vehicle_parked_density, vehicle_parked_density_hook as *const () as usize, &VEHICLE_PARKED_DENSITY);
    larp_hle::density::hooked(crowd, traffic);
}

/// `tex_bink_writeback_frame_planes` as it was, and where its player's
/// fields are (`larp_game::hooks::VideoPlanes`).
static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

/// In place of `tex_bink_writeback_frame_planes(player)`: the function
/// itself (it only writes cache lines back), then, as it decides, the
/// present planes of the set just decoded are told to the texture events
/// (`larp_gpu::texevents::video_written`) with their window-A pointers,
/// or why it did nothing. Wrapped: one argument in rcx, nothing read above
/// its return address; the other argument registers are passed on as they
/// come and `rax` is passed back.
extern "system" fn planes_written_back(player: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WRITEBACK.load(Ordering::Acquire)) };
    let result = original(player, b, c, d);
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [no_textures_at, state_at, playing, set_at, sets_at, set_stride, plane_stride, sets, planes] =
        std::array::from_fn(field);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    // SAFETY: the player the title passed, alive through its own call; the
    // offsets are the build's (`VideoPlanes`).
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 {
        return result;
    }
    if usize::from(state) != playing {
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        return result;
    }
    let mut present = [0usize; 8];
    let mut count = 0usize;
    for plane in 0..planes.min(present.len()) {
        // SAFETY: as above: the set's planes, 16 bytes each.
        let (buffer, allocate) = unsafe {
            let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
            (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
        };
        if allocate != 0 && buffer != 0 {
            present[count] = buffer as usize;
            count += 1;
        }
    }
    larp_hle::texevents::video_written(pager_windows(), &present[..count]);
    result
}

/// Detours the video player's write-back of a decoded frame's planes in
/// the image at `base`, if it is a build we have it for (the plane
/// pointers are window-A addresses): each plane of the set just decoded
/// goes up whole into the host textures at its window-B address
/// (`larp_gpu::texevents`). Call after `streamed_final`, before the
/// title runs.
pub fn video_planes(blake3_hex: &str, base: usize) {
    let Some(v) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.video_planes) else {
        return;
    };
    let fields = [
        v.no_textures_at,
        v.state_at,
        usize::from(v.playing),
        v.set_at,
        v.sets_at,
        v.set_stride,
        v.plane_stride,
        v.sets as usize,
        v.planes as usize,
    ];
    for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
        slot.store(value, Ordering::Relaxed);
    }
    let f = &v.writeback;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, planes_written_back as *const () as usize, &WRITEBACK)
    } {
        Ok(()) => (),
        Err(e) => tracing::warn!(
            "hook: tex_bink_writeback_frame_planes at title+{:#x} not placed: {e}; video planes get no \
             statement of their write-back (texture events)",
            f.rva
        ),
    }
}


