//! Bench mode (`larp run --bench`): the run takes none of the layer's
//! shortcuts that the "4-Gate Benchmark Integrity" check names, and logs
//! the counters of each gate. Off, which is the default, the layer runs as
//! it does without this module: every gate's code is behind [`on`], one
//! byte read once at the start and tested where a path differs.

use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the run is in bench mode ([`set_bench`]).
static BENCH: AtomicBool = AtomicBool::new(false);

/// Sets bench mode for the run: called once, from the command line, before
/// the title is loaded (so before anything is translated or recorded).
pub fn set_bench(on: bool) {
    BENCH.store(on, Ordering::Relaxed);
    if on {
        tracing::info!("bench mode: on (the gates' shortcuts are off, their counters are logged as `gates:` lines)");
    }
}

/// Whether the run is in bench mode.
#[inline]
pub fn on() -> bool {
    BENCH.load(Ordering::Relaxed)
}
