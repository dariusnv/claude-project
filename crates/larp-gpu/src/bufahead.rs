//! Buffers' host copies made ahead of the draws that use them.
//!
//! A buffer view the title writes is made at its first draw
//! (`crate::descriptor::host::HostHeap::make_from`, later), and the
//! buffer's host copy with it (`crate::shadow::find`): a recording thread
//! that meets a buffer with no copy yet waits for the copy's making. The
//! range a written buffer view covers is handed here ([`written`]), and a
//! thread below normal priority makes the copy ahead of the draw, so the
//! draw finds it made. What it makes is bounded: at most [`FRAME_BYTES`]
//! and [`FRAME_COPIES`] a frame, and at most [`IDLE_BYTES_MOST`] of copies
//! it made in the last [`AGE_FRAMES`] frames still standing.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, Weak};

use crate::shadow::Shadow;

/// A range a thread hands again within this many frames (2 s at the 90 fps
/// cap) is not queued again.
const REHAND_FRAMES: u64 = 180;
/// Ranges a thread remembers for [`REHAND_FRAMES`]; past this many,
/// forgotten all.
const MOST_NOTED: usize = 32_768;
/// Ranges waiting; past this many, a range handed is dropped.
const MOST_QUEUED: usize = 4_096;
/// Bytes of copies made in one frame.
const FRAME_BYTES: u64 = 32 << 20;
/// Copies made in one frame.
const FRAME_COPIES: u64 = 32;
/// Bytes of copies made here in the last [`AGE_FRAMES`] still standing.
const IDLE_BYTES_MOST: u64 = 128 << 20;
/// Frames after which a copy made here no longer counts.
const AGE_FRAMES: u64 = 300;

thread_local! {
    /// The ranges this thread handed lately: start, end and frame.
    static NOTED: RefCell<HashMap<u64, (u64, u64)>> = RefCell::new(HashMap::new());
}
static QUEUE: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());
static WAKE: Condvar = Condvar::new();

/// The copies made here that count: the copy, its bytes, its frame.
static AHEAD: Mutex<Vec<(Weak<Shadow>, u64, u64)>> = Mutex::new(Vec::new());
static IDLE_BYTES: AtomicU64 = AtomicU64::new(0);

/// The title wrote a buffer view over `[address, address + len)` and the
/// view is made at its first draw: its copy is made ahead.
pub(crate) fn written(address: u64, len: u64) {
    if address == 0 || len == 0 {
        return;
    }
    let frame = crate::frame::current();
    let end = address.saturating_add(len);
    let fresh = NOTED.with_borrow_mut(|noted| {
        if noted.get(&address).is_some_and(|&(e, at)| e == end && frame.saturating_sub(at) < REHAND_FRAMES) {
            return false;
        }
        if noted.len() >= MOST_NOTED {
            noted.clear();
        }
        noted.insert(address, (end, frame));
        true
    });
    if !fresh {
        return;
    }
    start_worker();
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.len() >= MOST_QUEUED {
        return;
    }
    queue.push_back((address, len));
    drop(queue);
    WAKE.notify_one();
}

fn start_worker() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-bufahead".into()).spawn(worker) {
            tracing::warn!(%e, "buffer copies ahead: no thread");
        }
    });
}

fn worker() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // Below the recording threads, which make copies they need now.
    // SAFETY: the current thread's pseudo handle.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let (mut frame, mut frame_bytes, mut frame_copies) = (0, 0u64, 0u64);
    loop {
        let (address, len) = {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(item) = queue.pop_front() {
                    break item;
                }
                queue = WAKE.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        let now = crate::frame::current();
        if now != frame {
            (frame, frame_bytes, frame_copies) = (now, 0, 0);
            age(now);
        }
        if frame_bytes.saturating_add(len) > FRAME_BYTES
            || frame_copies >= FRAME_COPIES
            || IDLE_BYTES.load(Relaxed) > IDLE_BYTES_MOST
        {
            continue;
        }
        crate::shadow::MADE.set(false);
        let Some(copy) = crate::shadow::find(address, len) else {
            continue;
        };
        if crate::shadow::MADE.get() {
            frame_bytes = frame_bytes.saturating_add(len);
            frame_copies += 1;
            IDLE_BYTES.fetch_add(len, Relaxed);
            AHEAD.lock().unwrap_or_else(|e| e.into_inner()).push((std::sync::Arc::downgrade(&copy), len, now));
        }
    }
}

/// Copies made here that are gone, or older than [`AGE_FRAMES`] at
/// `frame`, no longer count.
fn age(frame: u64) {
    AHEAD.lock().unwrap_or_else(|e| e.into_inner()).retain(|(copy, bytes, made)| {
        let counts = copy.strong_count() > 0 && frame.saturating_sub(*made) <= AGE_FRAMES;
        if !counts {
            IDLE_BYTES.fetch_sub(*bytes, Relaxed);
        }
        counts
    });
}
