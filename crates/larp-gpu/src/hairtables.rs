//! The hair's colour textures take their rows when the title records the
//! copy, not at its submission.
//!
//! The title fills two small textures from a buffer every frame, a row for
//! each character's hair, and a character's row changes as others come and
//! go. It may write the next frame's rows into that buffer before it submits
//! this frame's copy: read then, this frame's row numbers meet the next
//! frame's colours and hair flashes grey. The hair resolve's table says which
//! textures they are ([`note`]); the uploads into them after that are read at
//! once (`crate::list`).

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::descriptor::View;

/// The hair resolve's programs (`CS_ResolveToGBufferTiled_0` to `_7`).
const RESOLVE: [&str; 8] = [
    "1c8165626a581de4",
    "0ccc14877cbec21e",
    "a83a0864ccef9b67",
    "738350c1a01b713a",
    "d240837d597ce9d1",
    "f7fecc64e2b98ed5",
    "0c0380d9ec648626",
    "54bcc8478432ba15",
];

/// Where the resolve's first table holds their views, in bytes.
pub(crate) const VIEWS_AT: [u64; 2] = [31 * 32, 32 * 32];

/// The two textures as the last resolve named them (0: none yet).
static TABLES: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Whether the program `hash` is one of the hair resolve's.
pub(crate) fn resolves(hash: &str) -> bool {
    RESOLVE.contains(&hash)
}

/// The hair resolve runs with `views` at [`VIEWS_AT`].
pub(crate) fn note(views: [Option<View>; 2]) {
    for (table, view) in TABLES.iter().zip(views) {
        if let Some(View::Shader(resource, _)) = view {
            table.store(resource, Relaxed);
        }
    }
}

/// Whether the object `resource` is one of the two.
pub(crate) fn holds(resource: usize) -> bool {
    TABLES.iter().any(|t| t.load(Relaxed) == resource)
}

/// The title released the object `resource`: another at its address is not a
/// colour table until a resolve names it.
pub(crate) fn forget(resource: usize) {
    for table in &TABLES {
        let _ = table.compare_exchange(resource, 0, Relaxed, Relaxed);
    }
}
