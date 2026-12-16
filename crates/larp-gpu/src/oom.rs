//! An allocation of the layer's own that the heap refuses is asked again
//! while the layer gives memory back, instead of ending the run at once.
//!
//! The process allocator returns null when the system has no commit left
//! for it, and Rust then aborts. Most such moments pass: an emptied buffer
//! heap released or kept upload heaps trimmed (`crate::ahead`) frees
//! commit within a few tens of milliseconds. [`AskAgain`] wraps the
//! process allocator: a refused request wakes that give-back and is asked
//! again every [`PAUSE`] for up to [`MOST`], and only then is null handed
//! on.
//!
//! Ported from Kelvaroq 0.3.1-test.46 (`kelvaroq-gpu/src/out_of_memory.rs`,
//! Copyright (C) 2026 the Kelvaroq contributors, GPL-3.0-or-later).

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::time::{Duration, Instant};

/// How long a refused request is asked again before null is handed on.
const MOST: Duration = Duration::from_secs(5);

/// The pause between two asks, for the give-back to free something.
const PAUSE: Duration = Duration::from_millis(50);

/// The process allocator `A`, a refused request asked again (see the
/// module).
pub struct AskAgain<A>(pub A);

thread_local! {
    /// This thread is asking again: a request made meanwhile is not.
    static ASKING: Cell<bool> = const { Cell::new(false) };
}

/// Whether a request of `size` bytes is one the system could ever meet: at
/// most its whole commit limit. A larger one is a mistake of the caller's,
/// and waiting does not help it.
fn possible(size: usize) -> bool {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data, all zeros valid.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a struct of ours with its length set.
    let known = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    !known || size as u64 <= m.ullTotalPageFile
}

/// `first`, or, if the heap refused it, what `ask` gives while the layer
/// gives memory back: null when [`MOST`] passes with every ask refused.
/// Nothing here allocates.
fn served(size: usize, first: *mut u8, mut ask: impl FnMut() -> *mut u8) -> *mut u8 {
    if !first.is_null() {
        return first;
    }
    // (No thread-local left: the thread is ending.)
    if ASKING.try_with(|a| a.replace(true)).unwrap_or(true) {
        return first;
    }
    let mut got = first;
    if possible(size) {
        let began = Instant::now();
        while got.is_null() && began.elapsed() < MOST {
            crate::ahead::want_now(crate::ahead::Job::Release);
            crate::ahead::want_now(crate::ahead::Job::Stats);
            std::thread::sleep(PAUSE);
            got = ask();
        }
    }
    let _ = ASKING.try_with(|a| a.set(false));
    got
}

// SAFETY: every request is `A`'s own, made once or more with the same
// layout; what is returned is what `A` returned.
unsafe impl<A: GlobalAlloc> GlobalAlloc for AskAgain<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        served(layout.size(), unsafe { self.0.alloc(layout) }, || unsafe { self.0.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        served(layout.size(), unsafe { self.0.alloc_zeroed(layout) }, || unsafe { self.0.alloc_zeroed(layout) })
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on (a refused realloc
        // leaves `at` as it was, so it may be asked again).
        served(size, unsafe { self.0.realloc(at, layout, size) }, || unsafe { self.0.realloc(at, layout, size) })
    }
}
