//! The title's sleeping workers are woken as its frame thread joins a job
//! graph with jobs still queued.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46
//! (`apps/kelvaroq-engine/src/hooks/fence_wait/task_graph.rs`,
//! `task_graph/pool.rs`; GPL-3.0-or-later, the Kelvaroq contributors),
//! without its report mode and counters. The frame thread's join runs jobs
//! itself and then waits; workers of the title's two pools that went to
//! sleep before the jobs were queued stay asleep meanwhile, with the jobs
//! in the queues. The join's detour looks at both pools first and calls the
//! title's own signal for as many workers as there are jobs ready, no more
//! than the pool has. The frame thread's wait for a descriptor another
//! thread is making does the same, and jobs of the first pool past its
//! workers are asked of the pool its workers also take jobs for (from
//! clearfieldswimming.com/leonida/mandy@a37d3872f and 33471335a,
//! `apps/leonida/src/join_wake.rs`, without its count mode, report lines and
//! main thread priority).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

/// A pool's descriptor, a queue level and a queue's tickets
/// (`larp_game::hooks::TaskGraph`).
const STRIDE: usize = 0x40;
const RING_BYTES: usize = 0x6008;
const CAPACITY: u32 = 2048;
/// In the first pool's descriptor, the descriptor of the pool its workers
/// also take jobs for (one of the four, 0x40 apart).
const LINK: usize = 0x28;
/// The jobs ready counted in a pool at most: what it and the pool linked to
/// it can have workers for.
const MOST_READY: u32 = 128;

struct Binding {
    /// Where the frame function's call of the join returns to.
    frame_return: usize,
    pools: usize,
    signal: unsafe extern "system" fn(usize, u32),
    /// The title's wait for an event, which the descriptor wait calls.
    event_wait: unsafe extern "system" fn(usize) -> u32,
}

static BINDING: OnceLock<Binding> = OnceLock::new();
/// The join as it was.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The thread the frame function's join came from first.
static FRAME_THREAD: AtomicU32 = AtomicU32::new(0);

#[derive(Default, Clone, Copy)]
struct Pool {
    workers: u32,
    busy: u32,
    ready: u32,
}

/// A pool as it is now, or an empty one when a field is not what the layout
/// says: its workers, how many are busy, and how many jobs are ready in its
/// queues (counted up to [`MOST_READY`]).
///
/// # Safety
/// `base` is the title's pool table. Both descriptors and what they point
/// at are made at the title's start and stay mapped; the title alone writes
/// their aligned words.
unsafe fn snapshot(base: usize, index: usize) -> Pool {
    let descriptor = base + index * STRIDE;
    let word = |at: usize| unsafe { AtomicU32::from_ptr(at as *mut u32) }.load(Ordering::Acquire);
    let pointer = |at: usize| unsafe { (at as *const usize).read_volatile() };
    let workers = word(descriptor + 0x14);
    let last = word(descriptor + 0x18);
    let flags = pointer(descriptor);
    let queues = pointer(descriptor + 8);
    if word(descriptor + 0x20) != 1
        || word(descriptor + 0x10) != index as u32
        || !(1..=64).contains(&workers)
        || last > 6
        || flags == 0
        || queues == 0
        || (flags | queues) & 3 != 0
    {
        return Pool::default();
    }
    let mut busy = 0;
    for worker in 0..workers as usize {
        match word(flags + worker * 0x40 + 0x10) {
            0 => (),
            1 => busy += 1,
            _ => return Pool::default(),
        }
    }
    let mut ready = 0;
    for level in 0..=last as usize {
        let queue = queues + level * RING_BYTES;
        let head = word(queue + 4);
        let count = word(queue).wrapping_sub(head);
        if count > CAPACITY {
            continue;
        }
        for offset in 0..count.min(MOST_READY - ready) {
            let ticket = head.wrapping_add(offset);
            let slot = (ticket % CAPACITY) as usize;
            if word(queue + 8 + slot * 4) != ticket.wrapping_add(1) {
                break;
            }
            ready += 1;
        }
        if ready == MOST_READY {
            break;
        }
    }
    Pool { workers, busy, ready }
}

/// The pool the first pool's workers also take jobs for, and its index (not
/// the first).
///
/// # Safety
/// As [`snapshot`]; the four descriptors lie side by side from `base`.
unsafe fn linked(base: usize) -> Option<(usize, Pool)> {
    let link = unsafe { ((base + LINK) as *const usize).read_volatile() };
    let index = (1..4).find(|i| base + i * STRIDE == link)?;
    Some((index, unsafe { snapshot(base, index) }))
}

/// Where a pool has jobs ready and workers asleep, the title's signal for
/// it, as long as `wanted` says so: each of the two pools for its own jobs,
/// and the pool the first is linked to for the jobs the first has no worker
/// left for.
///
/// # Safety
/// The binding's table was checked at install.
unsafe fn wake(binding: &Binding, wanted: impl Fn() -> bool) {
    let pools = unsafe { [snapshot(binding.pools, 0), snapshot(binding.pools, 1)] };
    let mut plan: [Option<(usize, u32)>; 3] = [None; 3];
    for (index, pool) in pools.iter().enumerate() {
        let target = (pool.busy + pool.ready).min(pool.workers);
        if target > pool.busy {
            plan[index] = Some((index, target));
        }
    }
    let rest = (pools[0].busy + pools[0].ready).saturating_sub(pools[0].workers);
    if rest > 0
        && let Some((index, pool)) = unsafe { linked(binding.pools) }
    {
        // (the second pool's signal counts its own ready jobs too)
        let (slot, own) = if index == 1 { (1, pool.ready) } else { (2, 0) };
        let target = (pool.busy + own + rest).min(pool.workers);
        if target > pool.busy {
            plan[slot] = Some((index, target));
        }
    }
    if plan.iter().all(Option::is_none) {
        return;
    }
    // The signal sets events: the title's last error is kept.
    let saved = unsafe { GetLastError() };
    for (index, target) in plan.into_iter().flatten() {
        if wanted() {
            // SAFETY: the title's own signal, with its pool and a count no more than its workers.
            unsafe { (binding.signal)(binding.pools + index * STRIDE, target) };
        }
    }
    unsafe { SetLastError(saved) };
}

/// In place of the join: [`joining`], given the join's caller (the return
/// address on top of the stack).
#[unsafe(naked)]
unsafe extern "system" fn entry(_graph: usize) -> usize {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {}", sym joining);
}

/// The join of `graph`. On the frame's thread and with jobs of the graph
/// unfinished: if a pool has jobs ready and workers asleep, the title's
/// signal for that pool first.
unsafe extern "system" fn joining(graph: usize, caller: usize) -> usize {
    // SAFETY: the join as it was; it takes the graph alone.
    let original: unsafe extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let Some(binding) = BINDING.get() else {
        return unsafe { original(graph) };
    };
    let thread = unsafe { GetCurrentThreadId() };
    if caller == binding.frame_return && FRAME_THREAD.load(Ordering::Relaxed) == 0 {
        let _ = FRAME_THREAD.compare_exchange(0, thread, Ordering::Relaxed, Ordering::Relaxed);
    }
    if thread != FRAME_THREAD.load(Ordering::Relaxed) {
        return unsafe { original(graph) };
    }
    // SAFETY: the graph is the caller's, live until its join returns.
    let unfinished = || unsafe { AtomicU32::from_ptr((graph + 0x48) as *mut u32) }.load(Ordering::Acquire) as i32 > 0;
    if unfinished() {
        // SAFETY: the table checked at install.
        unsafe { wake(binding, unfinished) };
    }
    unsafe { original(graph) }
}

/// In place of the title's wait for an event, at the one call that waits for
/// a descriptor another thread is making: on the frame's thread, the wake of
/// [`joining`] first.
unsafe extern "system" fn descriptor_wait(event: usize) -> u32 {
    let binding = BINDING.get().expect("placed after the binding");
    if FRAME_THREAD.load(Ordering::Relaxed) == unsafe { GetCurrentThreadId() } {
        // SAFETY: the table checked at install.
        unsafe { wake(binding, || true) };
    }
    // SAFETY: the function the call named, its code compared at install, with its own argument.
    unsafe { (binding.event_wait)(event) }
}

/// Detours the title's job graph join in the image at `base`, if it is a
/// build we have it for and every range of the table is the image's bytes.
/// Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    let Some(table) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.task_graph) else {
        return;
    };
    const WITHOUT: &str = "the frame's thread joins its job graphs with workers asleep, as before";
    let ranges = [table.finish, table.frame_call, table.signal, (table.descriptor_wait.0, &table.descriptor_wait.1[..]), table.event_wait]
        .into_iter()
        .chain(table.layout);
    for (rva, bytes) in ranges {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            tracing::warn!("hook: the job graph join not placed: other code at title+{rva:#x}; {WITHOUT}");
            return;
        }
    }
    let binding = Binding {
        frame_return: base + table.frame_call.0 + table.frame_call.1.len(),
        pools: base + table.pools,
        // SAFETY: the title's signal, its code compared above.
        signal: unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize, u32)>(base + table.signal.0) },
        // SAFETY: the title's wait, its code compared above.
        event_wait: unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u32>(base + table.event_wait.0) },
    };
    let _ = BINDING.set(binding);
    // SAFETY: as above, and no title code runs yet. The first five bytes
    // are `push rsi` and `sub rsp, 20h`.
    if let Err(e) = unsafe { larp_loader::detour(base + table.finish.0, &table.finish.1[..5], &[], entry as *const () as usize, &ORIGINAL) } {
        tracing::warn!("hook: the job graph join at title+{:#x} not placed: {e}; {WITHOUT}", table.finish.0);
        return;
    }
    // SAFETY: as above; the call's five bytes are one instruction.
    if let Err(e) = unsafe { larp_loader::call_site(base + table.descriptor_wait.0, table.descriptor_wait.1, descriptor_wait as *const () as usize) } {
        tracing::warn!("hook: the descriptor wait at title+{:#x} not placed: {e}", table.descriptor_wait.0);
    }
}
