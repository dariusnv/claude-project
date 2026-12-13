//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range, thousands a frame in the refresh phase.
//!
//! Here the bytes are copied by one AVX2 routine, only where the source is
//! known readable from our own notes, decided before the copy
//! (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory and its guard
//! page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error in the routine's copy sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

const _: () = assert!(
    cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512bw")
        && cfg!(target_feature = "bmi2")
);

std::arch::global_asm!(
    ".section .text,\"xr\"",
    // Hybrid AVX2/AVX-512 streaming copy into write-combined (UPLOAD) and
    // write-back host memory on Zen 4:
    // - <= 64 B (and tails): fault-safe masked AVX-512BW vmovdqu8 (1 load + 1 store)
    // - 65..16383 B: 32B-aligned AVX2 128 B/iter loop (fastest in L1)
    // - >= 16384 B: 64B-aligned AVX-512 256 B/iter loop (fastest in L2 / WC)
    // Avoids Zen 4 `rep movsb` WC degradation. Uses only volatile Windows x64 regs.
    // Args: rcx = dst, rdx = src, r8 = len. Returns 0 on success, 1 on fault.
    ".p2align 4",
    ".globl larp_read_in_place_avx2",
    ".def larp_read_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx2",
    "larp_read_in_place_avx2:",
    ".seh_endprologue",
    ".globl larp_read_in_place_avx2_begin",
    "larp_read_in_place_avx2_begin:",
    "cmp r8, 64",
    "jbe 4f",
    "cmp r8, 16384",
    "jae 5f",
    // Medium (65..16383 B): AVX2 128 B/iter
    "cmp r8, 128",
    "jb 3f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "mov rax, rcx",
    "and rax, 31",
    "mov r9, 32",
    "sub r9, rax",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    "cmp r8, 128",
    "jb 3f",
    ".p2align 4",
    "2:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae 2b",
    "3:",
    "cmp r8, 64",
    "jbe 4f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    // Tail / small copy (0..=64 B): single fault-safe masked AVX-512BW move.
    "4:",
    "test r8, r8",
    "jz 8f",
    "mov rax, -1",
    "bzhi rax, rax, r8",
    "kmovq k1, rax",
    "vmovdqu8 zmm0 {{k1}}{{z}}, zmmword ptr [rdx]",
    "vmovdqu8 zmmword ptr [rcx] {{k1}}, zmm0",
    "jmp 8f",
    // Large (>= 16384 B): 64B-aligned AVX-512 256 B/iter
    ".p2align 4",
    "5:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "mov rax, rcx",
    "and rax, 63",
    "mov r9, 64",
    "sub r9, rax",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    ".p2align 4",
    "6:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqa64 zmmword ptr [rcx], zmm0",
    "vmovdqa64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqa64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqa64 zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "cmp r8, 256",
    "jae 6b",
    "7:",
    "cmp r8, 64",
    "jbe 4b",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jmp 7b",
    ".globl larp_read_in_place_avx2_end",
    "larp_read_in_place_avx2_end:",
    "8:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx2_fault",
    "larp_read_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
);

unsafe extern "C" {
    /// Copies `len` bytes from `src` to `dst`; 0 if done, 1 if a page
    /// faulted (part of `dst` may be written).
    fn larp_read_in_place_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// The copy's instructions, and where a fault in them goes on.
    static larp_read_in_place_avx2_begin: u8;
    static larp_read_in_place_avx2_end: u8;
    static larp_read_in_place_avx2_fault: u8;
}

/// Every supported host has AVX2 (an RTX card's PC: x86-64-v3).
#[inline]
unsafe fn copy_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    unsafe { larp_read_in_place_avx2(dst, src, len) }
}

fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            if code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let avx2_begin = std::ptr::addr_of!(larp_read_in_place_avx2_begin) as usize;
            let avx2_end = std::ptr::addr_of!(larp_read_in_place_avx2_end) as usize;
            if rip >= avx2_begin && rip < avx2_end {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_avx2_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted on our copy instruction to that routine's failure return.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

/// Copies `len` bytes of title memory at `src` to `dst` with the routine's
/// one instruction and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes.
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    install();
    // SAFETY: `dst` is the caller's mapped writable memory of `len`
    // bytes; a fault reading the source goes to the failure return.
    unsafe { copy_in_place(dst, src, len) == 0 }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, or the runtime is changing
/// the range's mapping): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes.
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells)
/// and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range.
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    install();
    // A heap the title committed at its reservation: no view of the
    // runtime's, so nothing there is remapped or guarded and neither is
    // asked.
    if crate::regions::in_committed_heap(src as usize, len) {
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source is committed readable memory of the
        // title's for the run (a fault goes to the failure return).
        return unsafe { copy_in_place(dst, src, len) } == 0;
    }
    // While the runtime cannot change what the range shows; if it is
    // changing it now, the kernel reads it (and waits for it there).
    let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else { return false };
    // A source that views the runtime mapped show whole, asked while
    // the mapping holds still: a step's or any other reader's.
    let shown = crate::titleviews::shown(src as usize, len);
    if !shown {
        // Known readable, asked while the mapping holds still.
        if crate::watch::read_only_why(src as usize, len) != 0 {
            return false;
        }
    }
    // SAFETY: `dst` is the caller's mapped writable memory of `len`
    // bytes; the source's pages are committed and read-only by our
    // hand, or shown by views the runtime mapped committed, and stay
    // committed while `_held` is held.
    unsafe { copy_in_place(dst, src, len) == 0 }
}

