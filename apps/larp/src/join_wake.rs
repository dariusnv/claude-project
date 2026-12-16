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
//! than the pool has.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

/// A pool's descriptor, a queue level and a queue's tickets
/// (`larp_game::hooks::TaskGraph`).
const STRIDE: usize = 0x40;
const RING_BYTES: usize = 0x6008;
const CAPACITY: u32 = 2048;

struct Binding {
    /// Where the frame function's call of the join returns to.
    frame_return: usize,
    pools: usize,
    signal: unsafe extern "system" fn(usize, u32),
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
/// queues (counted up to the workers).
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
        for offset in 0..count.min(workers - ready) {
            let ticket = head.wrapping_add(offset);
            let slot = (ticket % CAPACITY) as usize;
            if word(queue + 8 + slot * 4) != ticket.wrapping_add(1) {
                break;
            }
            ready += 1;
        }
        if ready == workers {
            break;
        }
    }
    Pool { workers, busy, ready }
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
        let pools = unsafe { [snapshot(binding.pools, 0), snapshot(binding.pools, 1)] };
        if pools.iter().any(|pool| pool.ready != 0 && pool.busy < pool.workers) {
            // The signal sets events: the title's last error is kept.
            let saved = unsafe { GetLastError() };
            for (index, pool) in pools.into_iter().enumerate() {
                let target = (pool.busy + pool.ready).min(pool.workers);
                if target > pool.busy && unfinished() {
                    // SAFETY: the title's own signal, with its pool and a count no more than its workers.
                    unsafe { (binding.signal)(binding.pools + index * STRIDE, target) };
                }
            }
            unsafe { SetLastError(saved) };
        }
    }
    unsafe { original(graph) }
}

/// Detours the title's job graph join in the image at `base`, if it is a
/// build we have it for and every range of the table is the image's bytes.
/// Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    let Some(table) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.task_graph) else {
        return;
    };
    const WITHOUT: &str = "the frame's thread joins its job graphs with workers asleep, as before";
    let ranges = [table.finish, table.frame_call, table.signal].into_iter().chain(table.layout);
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
    };
    let _ = BINDING.set(binding);
    // SAFETY: as above, and no title code runs yet. The first five bytes
    // are `push rsi` and `sub rsp, 20h`.
    if let Err(e) = unsafe { larp_loader::detour(base + table.finish.0, &table.finish.1[..5], &[], entry as *const () as usize, &ORIGINAL) } {
        tracing::warn!("hook: the job graph join at title+{:#x} not placed: {e}; {WITHOUT}", table.finish.0);
    }
}
