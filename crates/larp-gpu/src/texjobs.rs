//! The title's mip job limits, kept in step with the frame rate.
//!
//! The title fills a mip job once a frame and refuses a texture's request
//! for the job once the job holds its limit of fresh loads or of entries
//! (`tex_mip_request_eligible_q`, `larp_game::hooks::Hooks::tex_job_limits`;
//! the title sets 128 fresh loads, 512 entries and 1024 pages): limits a
//! frame, sized for the frame rate it runs at on the console. Below that
//! rate the same limits pass fewer requests a second while the view moves
//! as fast, and textures come in later than the title meant.
//!
//! So the two limits are the title's own times the frames it misses: the
//! frame time measured here (from one frame's start to the next,
//! smoothed) over the interval the title runs at, in steps of a quarter,
//! never under its own and at most [`MOST`] percent of them. At its
//! interval nothing changes. The page limit, the third, is left: it bounds
//! what a job's entries take.
//!
//! The limits are plain numbers in the title's image that it writes when it
//! starts and reads from then on. They are written here once a frame, from
//! what the title itself last put there: a value of its own that differs
//! from what was written here is taken as its new one.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The two limits' address in the image (fresh loads, then entries 4 bytes on).
static AT: OnceLock<usize> = OnceLock::new();

/// The most the limits are raised to, in percent of the title's own.
const MOST: u64 = 400;
/// The percentage moves in steps of this many.
const STEP: u64 = 25;

/// The frame time, smoothed (microseconds; 0 before the first frame's).
static SMOOTHED: AtomicU64 = AtomicU64::new(0);
/// When the last frame began (microseconds since [`START`]; 0 before it).
static LAST: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();
/// Per limit: the title's own value, and what was last written there.
static OWN: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static WROTE: [AtomicU32; 2] = [const { AtomicU32::new(u32::MAX) }; 2];

/// Where the title keeps its limits (`at`: the first, in the mapped image).
/// Call before the title runs.
pub fn install(at: usize) {
    let _ = AT.set(at);
}

/// The percentage for a frame time over the title's interval (both in
/// microseconds): whole steps, from 100 to [`MOST`].
fn percent_for(interval_us: u64, step_us: u64) -> u64 {
    if interval_us == 0 {
        return 100;
    }
    (step_us * 100 / interval_us / STEP * STEP).clamp(100, MOST)
}

/// At each frame's start (`crate::frame::wait`): measures the frame that
/// ended and holds both limits at the title's own times its percentage.
pub(crate) fn frame() {
    let Some(&at) = AT.get() else { return };
    let now = START.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1;
    let last = LAST.swap(now, Relaxed);
    if last != 0 {
        // A second at most (a load screen's frame), weighed a sixteenth.
        let step = (now - last).min(1_000_000);
        let before = SMOOTHED.load(Relaxed);
        SMOOTHED.store(if before == 0 { step } else { before - before / 16 + step / 16 }, Relaxed);
    }
    let percent = percent_for(crate::frame::interval_us(), SMOOTHED.load(Relaxed));
    for i in 0..2 {
        let address = at + 4 * i;
        // SAFETY: the title's limit, a u32 in its image that its streaming
        // reads (the table names it for this exact build).
        let now = unsafe { std::ptr::read_volatile(address as *const u32) };
        let own = if now == WROTE[i].load(Relaxed) { OWN[i].load(Relaxed) } else { now };
        OWN[i].store(own, Relaxed);
        let want = (u64::from(own) * percent / 100).min(u64::from(u32::MAX - 1)) as u32;
        if want != now {
            // SAFETY: as above; the same width and alignment the title
            // stores it with.
            unsafe { std::ptr::write_volatile(address as *mut u32, want) };
        }
        WROTE[i].store(want, Relaxed);
    }
}
