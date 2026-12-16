//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes through
//! `xmem_extheap_alloc_vfn`. Nothing of the title's needs a byte of the
//! heap outside a live allocation, and none relies on an allocation's
//! memory being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and
//! `xmem_extheap_alloc_vfn` is detoured: an allocation's 64 KiB chunks are
//! committed the first time they are touched ([`allocated`]) and stay
//! committed for the rest of the run, tracked in a lock-free chunk bitmap.
//! On 32 GB RAM, keeping touched chunks committed avoids per-free
//! `VirtualFree(MEM_DECOMMIT)` cross-core TLB shootdowns and `LIVE` lock
//! contention while bounding commit strictly to the reservation high-water
//! mark (never more than the reservation).
//!
//! A read or write of an uncommitted chunk of the reservation outside
//! `xmem_extheap_alloc_vfn` faults into the vectored handler installed at
//! reservation time, which commits that 64 KiB chunk and resumes execution.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, VirtualAlloc};

/// The host's page.
const PAGE: usize = 4096;
/// Commit granularity and fault window: 64 KiB.
const CHUNK_SHIFT: usize = 16;
const WINDOW: usize = 1 << CHUNK_SHIFT;
/// 65,536 chunks of 64 KiB = 4 GiB coverage (above the 3.75 GiB `WC_HEAP`
/// reservation), stored in an 8 KiB lock-free bitmap.
const MAX_CHUNKS: usize = 65_536;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation `[base, end)` and the protection its pages are
/// committed with, zeros until [`reserved`]. `RANGE[0]` is published with
/// `Release` after `RANGE[1]` and `PROTECT`.
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// Bit `i` is set once chunk `i` (`[base + i*64K, base + (i+1)*64K)`) has
/// been committed via `VirtualAlloc(MEM_COMMIT)`.
static COMMITTED: [AtomicU64; MAX_CHUNKS / 64] = [const { AtomicU64::new(0) }; MAX_CHUNKS / 64];

/// The detour on `xmem_extheap_alloc_vfn` is in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Release);
    install();
}

#[inline]
fn bounds() -> Option<(usize, usize)> {
    let base = RANGE[0].load(Acquire);
    if base == 0 {
        return None;
    }
    Some((base, RANGE[1].load(Relaxed)))
}

#[inline]
fn word_mask(lo: usize, hi: usize) -> u64 {
    (!0u64 << lo) & (!0u64 >> (63 - hi))
}

#[inline]
fn all_committed(first: usize, last: usize) -> bool {
    let first_w = first >> 6;
    let last_w = last >> 6;
    let mut w = first_w;
    while w <= last_w {
        let lo = if w == first_w { first & 63 } else { 0 };
        let hi = if w == last_w { last & 63 } else { 63 };
        let mask = word_mask(lo, hi);
        if COMMITTED[w].load(Acquire) & mask != mask {
            return false;
        }
        w += 1;
    }
    true
}

#[inline]
fn is_committed(chunk: usize) -> bool {
    (COMMITTED[chunk >> 6].load(Acquire) & (1u64 << (chunk & 63))) != 0
}

fn mark_committed(first: usize, last: usize) {
    let first_w = first >> 6;
    let last_w = last >> 6;
    let mut w = first_w;
    while w <= last_w {
        let lo = if w == first_w { first & 63 } else { 0 };
        let hi = if w == last_w { last & 63 } else { 63 };
        COMMITTED[w].fetch_or(word_mask(lo, hi), Release);
        w += 1;
    }
}

/// The allocator object `allocator` handed out `[at, at + len)`: any
/// uncommitted 64 KiB chunks covering it are committed before the caller
/// has the address, and kept committed thereafter.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) {
        return;
    }
    let Some((base, end)) = bounds() else {
        return;
    };
    if at < base || at >= end {
        return;
    }
    let len = len.max(1);
    let clamped_end = at.saturating_add(len).min(end);
    let first = (at - base) >> CHUNK_SHIFT;
    let last = (clamped_end - 1 - base) >> CHUNK_SHIFT;
    if last < MAX_CHUNKS {
        if all_committed(first, last) {
            return;
        }
        let protect = PROTECT.load(Relaxed) as u32;
        let mut c = first;
        while c <= last {
            while c <= last && is_committed(c) {
                c += 1;
            }
            if c > last {
                break;
            }
            let run_start = c;
            while c <= last && !is_committed(c) {
                c += 1;
            }
            let run_last = c - 1;
            let from = base + (run_start << CHUNK_SHIFT);
            let to = (base + (c << CHUNK_SHIFT)).min(end);
            // SAFETY: pages strictly inside the heap's reservation; committing
            // an already-committed page is an idempotent no-op.
            let done = unsafe { commit_pages(from, to - from, protect) };
            if done.is_null() {
                let error = std::io::Error::last_os_error();
                tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
            } else {
                mark_committed(run_start, run_last);
            }
        }
        return;
    }
    let from = (at & !(PAGE - 1)).max(base);
    let to = clamped_end.next_multiple_of(PAGE).min(end);
    // SAFETY: pages strictly inside the heap's reservation.
    let done = unsafe { commit_pages(from, to - from, PROTECT.load(Relaxed) as u32) };
    if done.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
    }
}

/// How often a commit the system refused for its commit limit is asked again, each time after
/// the layer gave back what it may do without (`crate::commit::short`).
const COMMIT_RETRIES: u32 = 3;

/// `VirtualAlloc(MEM_COMMIT)` of `bytes` at `from`; null with the system's last error set where
/// it was refused, at the commit limit after [`COMMIT_RETRIES`] more asks (larpcity #6784).
///
/// # Safety
/// Pages strictly inside the heap's reservation.
unsafe fn commit_pages(from: usize, bytes: usize, protect: u32) -> *mut std::ffi::c_void {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, VirtualAlloc};
    let mut asked = 0;
    loop {
        // SAFETY: the caller's.
        let done = unsafe { VirtualAlloc(from as *const _, bytes, MEM_COMMIT, protect) };
        if !done.is_null() || asked == COMMIT_RETRIES || !crate::commit::spent_code(crate::commit::last_code()) {
            return done;
        }
        asked += 1;
        crate::commit::short(crate::commit::ARENA_WAIT);
    }
}

/// Installs the handler for an access of an uncommitted chunk of the heap
/// reservation outside `xmem_extheap_alloc_vfn`, once.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let Some((base, end)) = bounds() else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        if at < base || at >= end {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let chunk = (at - base) >> CHUNK_SHIFT;
        let from = base + (chunk << CHUNK_SHIFT);
        let to = (from + WINDOW).min(end);
        // SAFETY: pages strictly inside the heap's reservation; committing a
        // committed page leaves it as it is.
        if unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if chunk < MAX_CHUNKS {
            mark_committed(chunk, chunk);
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}
