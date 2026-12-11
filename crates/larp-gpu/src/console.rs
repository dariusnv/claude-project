//! The console the title runs on: an Xbox Series X. Titles pick settings
//! (resolution, memory budgets) by it.

const GIB: usize = 1 << 30;

/// Title memory in bytes: (GPU-optimal, standard), in the advanced
/// configuration.
pub const TITLE_MEMORY: (usize, usize) = (10 * GIB, 7 * GIB / 2);

pub const NAME: &str = "Xbox Series X";
