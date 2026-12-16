//! A guard for build 1.0.2.1 against a child entity that no longer exists.
//!
//! The title's composite entity (children in an array at `+0x170`, their
//! count at `+0x16c`) passes its state on to each child with a virtual call
//! (`+0xdab0f1: call [rax+0x28]`, `rax = [child]`), and later asks each
//! child what it is (`+0xdab162`, `call [rax+0x90]`). When the child's
//! first eight bytes are zero (the object is gone and its memory has been
//! given back or cleared, which the console, where freed memory keeps its
//! contents, never shows), both read a null vtable and the title faults with
//! `0xc0000005 (read 0x28)`.
//!
//! This skips such a child instead: nothing is called on it and nothing is
//! written to it. The image's BLAKE3 hash is checked, and the bytes of each
//! site before anything is written.
//!
//! From gimzzy/GimzzyLarp@d9fd3b1 (`crates/larp-hle/src/crashguard.rs`), on
//! by default there behind `LARP_CHILD_GUARD`; no switch here.

/// The supported build's BLAKE3 hash.
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `mov rax, [r15]` / `call [rax+0x28]`, in the loop that passes state on.
const PASS_ON: usize = 0x00da_b0ee;
const PASS_ON_OLD: [u8; 6] = [0x49, 0x8b, 0x07, 0xff, 0x50, 0x28];
/// Stand-in: a null vtable skips the child (the return goes on to the loop's
/// test, `+0xdab11f`, past the copy of the state into the child); any other
/// child gets the call as before (a jump, so the callee returns where the
/// call would have).
///
/// ```text
/// mov rax, [r15]; test rax, rax; jz skip
/// jmp [rax+0x28]
/// skip: add qword [rsp], 0x2c; ret
/// ```
const PASS_ON_STUB: [u8; 17] = [
    0x49, 0x8b, 0x07, 0x48, 0x85, 0xc0, 0x74, 0x03, 0xff, 0x60, 0x28, 0x48, 0x83, 0x04, 0x24, 0x2c, 0xc3,
];

/// `mov edx, 0x1d458290`, the first of the three type questions asked of each
/// child (`+0xdab162` and on).
const ASK: usize = 0x00da_b157;
const ASK_OLD: [u8; 5] = [0xba, 0x90, 0x82, 0x45, 0x1d];
/// Stand-in: a null vtable skips the child (the return goes on to
/// `+0xdab196`, the next child).
///
/// ```text
/// cmp qword [rdi], 0; je skip
/// mov edx, 0x1d458290; ret
/// skip: add qword [rsp], 0x3a; ret
/// ```
const ASK_STUB: [u8; 18] = [
    0x48, 0x83, 0x3f, 0x00, 0x74, 0x06, 0xba, 0x90, 0x82, 0x45, 0x1d, 0xc3, 0x48, 0x83, 0x04, 0x24, 0x3a, 0xc3,
];

/// Places both stand-ins in the image at `base` if it is build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    for (at, old, stub) in [(PASS_ON, &PASS_ON_OLD[..], &PASS_ON_STUB[..]), (ASK, &ASK_OLD[..], &ASK_STUB[..])] {
        // SAFETY: the caller's promise; `call_stub` compares the site's bytes
        // before it writes anything, and each stub keeps every register the
        // code after the site reads.
        if let Err(e) = unsafe { larp_loader::call_stub(base + at, old, stub) } {
            tracing::warn!("child guard: title+{at:#x} not placed: {e}; a child entity that is gone crashes the game");
        }
    }
}
