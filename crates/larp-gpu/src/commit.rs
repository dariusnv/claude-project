// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A commit the system refuses for its limit. Video memory carries commit
//! charge, so the card's 16 GB plus the title's own memory can reach the
//! PC's limit (its RAM plus the page file) while RAM is still free; a
//! refusal was a failed hand-out of streamed memory or a failed allocation
//! of the title's, at once. Here the layer first gives back what it may do
//! without ([`give_back`], on the thread of memory made ahead: the kept mip
//! textures, the empty upload heaps past the spare, the process heap's free
//! pages) and the commit is asked again: a slow load, not a failed one.
//!
//! Nothing of that runs before a refusal.
//!
//! **Before a refusal** (larpcity #123): the commit the system still has to give is sampled
//! every few seconds (`crate::ahead`), and held as a level ([`level`]). Tight, under 3 GiB
//! (left at 5): the kept mip textures are held to half of what was kept then. Critical, under
//! 1.5 GiB (left at 2.5): none is kept, and the empty upload heaps past the spare go. At
//! normal nothing changes. What is dropped streams back when the title asks for it.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// How long a commit of the streamed arena waits for a give-back, under the
/// arena's lock, before it is asked once more.
pub(crate) const ARENA_WAIT: Duration = Duration::from_millis(100);
/// A title allocation is asked this often at most, over this long at most,
/// with a wait for the give-back and a pause before each ask.
const TITLE_ASKS: u32 = 12;
const TITLE_MOST: Duration = Duration::from_secs(10);
const TITLE_WAIT: Duration = Duration::from_millis(250);
/// No give-back starts this soon after the last ended: it has nothing new
/// to give.
const GAP: Duration = Duration::from_millis(250);

/// [`level`]'s values.
pub(crate) const NORMAL: u8 = 0;
pub(crate) const TIGHT: u8 = 1;
pub(crate) const CRITICAL: u8 = 2;
/// The commit left under which a level is entered, and at which it is left.
const TIGHT_UNDER: u64 = 3 << 30;
const TIGHT_LEFT: u64 = 5 << 30;
const CRITICAL_UNDER: u64 = 3 << 29;
const CRITICAL_LEFT: u64 = 5 << 29;

static LEVEL: AtomicU8 = AtomicU8::new(NORMAL);

/// How short the system's commit is by the last sample.
pub(crate) fn level() -> u8 {
    LEVEL.load(Relaxed)
}

/// The level after a sample of `left` bytes of commit, the level being `was`.
fn level_after(was: u8, left: u64) -> u8 {
    if left < CRITICAL_UNDER || (was == CRITICAL && left < CRITICAL_LEFT) {
        CRITICAL
    } else if left < TIGHT_UNDER || (was != NORMAL && left < TIGHT_LEFT) {
        TIGHT
    } else {
        NORMAL
    }
}

/// `crate::ahead`'s sample of the commit the system has left (none: not known, the level
/// stands). A level that rose is acted on at once, not at the next keep.
pub(crate) fn sampled(left: Option<u64>) {
    let Some(left) = left else { return };
    let was = LEVEL.load(Relaxed);
    let now = level_after(was, left);
    if now == was {
        return;
    }
    LEVEL.store(now, Relaxed);
    tracing::warn!(
        left_mb = left >> 20,
        "commit: the system has {} MB of commit left; kept mip textures: {}",
        left >> 20,
        match now {
            NORMAL => "as the card's budget allows again",
            TIGHT => "half of those kept now",
            _ => "none",
        }
    );
    if now > was {
        crate::mips::commit_pressed();
        if now == CRITICAL {
            while crate::heaps::trim_one() {}
        }
    }
}

/// Whether the system's error `code` says its commit limit or its memory is
/// spent (`ERROR_COMMITMENT_LIMIT`, `ERROR_NOT_ENOUGH_MEMORY`,
/// `ERROR_OUTOFMEMORY`).
pub fn spent_code(code: i32) -> bool {
    matches!(code, 1455 | 8 | 14)
}

/// The calling thread's last system error.
pub fn last_code() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// Give-backs asked and done, and when the last ended.
struct Giver {
    asked: u64,
    done: u64,
    ended: Option<Instant>,
}

static GIVER: Mutex<Giver> = Mutex::new(Giver { asked: 0, done: 0, ended: None });
static DONE: Condvar = Condvar::new();

fn giver() -> std::sync::MutexGuard<'static, Giver> {
    GIVER.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A commit was refused: a give-back is asked (unless one ended within
/// [`GAP`]) and waited for, `wait` at most. The caller may hold locks the
/// give-back wants: it then gets what it can without them, and the wait
/// ends by its time.
pub(crate) fn short(wait: Duration) {
    let target = {
        let mut g = giver();
        if g.asked == g.done {
            if g.ended.is_some_and(|at| at.elapsed() < GAP) {
                return;
            }
            g.asked += 1;
        }
        g.asked
    };
    if !crate::ahead::want(crate::ahead::Job::GiveBack) {
        // No thread to give back on (before the host is up): nothing to
        // wait for.
        giver().done = target;
        return;
    }
    drop(DONE.wait_timeout_while(giver(), wait, |g| g.done < target).unwrap_or_else(std::sync::PoisonError::into_inner));
}

/// `crate::ahead`'s job: what the layer may do without goes back to the
/// system, and the askers are woken.
pub(crate) fn give_back() -> crate::ahead::Step {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
    let target = giver().asked;
    // The kept mip textures: their heaps go back as they empty, once the
    // card is done with them.
    crate::mips::give_back();
    // Empty upload heaps past the spare.
    while crate::heaps::trim_one() {}
    // SAFETY: the process's own heap.
    unsafe { HeapCompact(GetProcessHeap(), 0) };
    let mut g = giver();
    g.done = g.done.max(target);
    g.ended = Some(Instant::now());
    DONE.notify_all();
    crate::ahead::Step::Done
}

/// The pause before ask `k` of a title allocation (from 1): 20 ms doubling
/// to 500.
fn pause(k: u32) -> Duration {
    Duration::from_millis(20u64 << k.saturating_sub(1).min(5)).min(Duration::from_millis(500))
}

/// `once`, a commit of `bytes` the title asked for (`what`: its call), and
/// its answer; an error is the system's code. One the system refuses for
/// its limit ([`spent_code`]) is asked again after a give-back, the title
/// waiting ([`TITLE_ASKS`], [`TITLE_MOST`]), before it gets the failure
/// its call foresees.
pub fn for_title<T>(what: &'static str, bytes: u64, mut once: impl FnMut() -> Result<T, i32>) -> Result<T, i32> {
    let mut code = match once() {
        Ok(v) => return Ok(v),
        Err(code) => code,
    };
    if !spent_code(code) {
        return Err(code);
    }
    tracing::warn!(
        bytes,
        code,
        "commit: {what}: refused by the system for its commit limit; the layer gives memory back and the title waits, asking again"
    );
    let began = Instant::now();
    let mut asks = 1;
    while asks < TITLE_ASKS && began.elapsed() < TITLE_MOST {
        short(TITLE_WAIT);
        std::thread::sleep(pause(asks));
        asks += 1;
        match once() {
            Ok(v) => return Ok(v),
            Err(c) if spent_code(c) => code = c,
            Err(c) => return Err(c),
        }
    }
    tracing::error!(
        bytes,
        code,
        asks,
        waited_ms = began.elapsed().as_millis() as u64,
        "commit: {what}: still refused by the system for its commit limit after the layer gave back what it may do without; the title gets the failure its call foresees"
    );
    Err(code)
}
