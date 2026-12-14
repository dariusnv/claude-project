//! Offline conversion of the user's game data into host formats.
//!
//! Everything here runs on the user's machine, reads the user's files and
//! writes into the user's cache. Nothing produced here is ever committed:
//! derived data is still game data.
//!
//! Results are stored in a content-addressed [`Cache`] keyed by the
//! conversion's name, its version and the input bytes, so that after a game
//! update or a fix to a conversion only what changed is made again.

mod cache;

pub use cache::{Cache, CacheKey};
