// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! What the title lets go at its frame reset, held for a while.
//!
//! A frame reset (an upscaler or render-size change, `crate::dlss`) makes
//! the title release its render-size targets and the buffers that go with
//! them and make them again. Their host copies used to retire as soon as
//! the submissions then running had finished, while the title still had
//! frames under way that were built before the reset. From a reset on, the
//! host copies of the targets and of the layer's own buffer copies the
//! title lets go are kept here for [`HELD_FRAMES`] frames and retire
//! together when those have passed. At most a quarter of the card's budget
//! is held; what does not fit retires as it always did.
//!
//! After `presentation/upscale/reset.rs` of Kelvaroq 0.3.1-test.46, with
//! its switches at the values it ships with.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Frames from a reset during which what the title lets go is held.
const HELD_FRAMES: u64 = 120;

/// The frame of the reset whose hold is running; 0: none.
static RESET_FRAME: AtomicU64 = AtomicU64::new(0);

struct Held {
    resources: Vec<Box<dyn std::any::Any + Send>>,
    bytes: u64,
}

static HELD: Mutex<Held> = Mutex::new(Held { resources: Vec::new(), bytes: 0 });

fn within(reset: u64, now: u64) -> bool {
    reset != 0 && now >= reset && now - reset < HELD_FRAMES
}

/// The title's frame reset begins: what it lets go from here on is held.
pub(crate) fn begin() {
    RESET_FRAME.store(crate::frame::current().max(1), Ordering::Release);
}

/// A reset's hold is running.
pub(crate) fn running() -> bool {
    RESET_FRAME.load(Ordering::Acquire) != 0
}

/// Keeps `object` (`bytes` of the card's memory) until the hold ends; gives
/// it back when no hold is running or it does not fit.
pub(crate) fn hold<T: Send + 'static>(object: T, bytes: u64) -> Result<(), T> {
    if !running() {
        return Err(object);
    }
    let cap = crate::cardmem::figures().map_or(1 << 30, |f| f.budget / 4);
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if !within(RESET_FRAME.load(Ordering::Acquire), crate::frame::current().max(1))
        || held.bytes.saturating_add(bytes) > cap
    {
        return Err(object);
    }
    held.resources.push(Box::new(object));
    held.bytes += bytes;
    Ok(())
}

/// The title's render thread begins frame `now`: once the hold's frames
/// have passed, what was held retires.
pub(crate) fn advance(now: u64) {
    let reset = RESET_FRAME.load(Ordering::Acquire);
    if reset == 0 || within(reset, now) {
        return;
    }
    let ready = {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        let _ = RESET_FRAME.compare_exchange(reset, 0, Ordering::AcqRel, Ordering::Acquire);
        held.bytes = 0;
        std::mem::take(&mut held.resources)
    };
    for object in ready {
        crate::host::retire(object);
    }
}
