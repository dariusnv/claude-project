//! Changes to the title's own instructions that give the same results in
//! fewer cycles, for the one build they were read in. Placed before the
//! title runs.

/// The build these are for (1.0.2.1).
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Rewrites the title's compare-and-swap loops that add a constant to a
/// word as one locked add (`larp_loader::add_loops`), each where what the
/// loop leaves in registers and flags is not read after it. They take and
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
