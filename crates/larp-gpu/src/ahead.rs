//! One thread, `larp-gpu-ahead`, that makes GPU memory before a thread that
//! must not wait needs it, lets go of memory whose release waits in the
//! driver, and samples figures whose reading takes locks the presenting
//! thread must not wait on.
//!
//! A caller only asks ([`want`]): it notes the time of its ask and unparks
//! the thread. No lock is taken and no thread is spawned, so it may ask under
//! any lock of the layer's. An ask is never lost: one made while its job
//! waits out a back-off is run once the back-off ends.
//!
//! Moving a driver call here does not make it free: it still takes the
//! driver's lock, and a recorder entering the driver meanwhile waits behind
//! it. The jobs exist to make fewer such calls on the threads that wait
//! (memory made once, ahead, and kept), not to move them.
//!
//! The thread runs in every run (its make-ahead jobs only under their
//! switches), so that runs with the switches off and on take the same
//! samples. The counters of what was made ahead, inline and committed are
//! said in one line every few seconds ([`line`]), switches on or off.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};
use std::time::{Duration, Instant};

/// The jobs, in priority order (their numbers are their places in [`JOBS`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Job {
    /// The next heap for copies of title memory (`crate::ownedslab`): title threads wait for it.
    CopiesHeap = 0,
    /// The next upload arena of `crate::texevents`, placed in an upload heap there is.
    Arena = 1,
    /// A heap of upload memory of `crate::heaps`, made ahead.
    UploadHeap = 2,
    /// An emptied upload heap released (`crate::heaps`), one a pass.
    Release = 3,
    /// Sample the figures the line says, and the host's RAM state (and trim kept upload heaps
    /// below its floor).
    Stats = 4,
}

/// What a job did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    /// All done.
    Done,
    /// More to do: asked again.
    More,
    /// Not allowed now (a budget refusal): run again after [`LATER`].
    Later,
    /// A driver call failed (or the job panicked): run again after
    /// [`BACK_OFF`].
    Failed,
}

/// How long a job waits after `Step::Later`.
const LATER: Duration = Duration::from_millis(100);
/// How long a job waits after `Step::Failed`.
const BACK_OFF: Duration = Duration::from_secs(1);
/// An ask older than this goes before the priority order (the oldest
/// first), so that no job waits for good behind others asked again and again.
const OVERDUE_MS: u64 = 250;

/// The jobs and what runs them, in priority order: copies first (title
/// threads wait for them), then the storage workers' upload memory, then
/// releases and figures.
const JOBS: [(Job, fn() -> Step); 5] = [
    (Job::CopiesHeap, crate::ownedslab::make_ahead),
    (Job::Arena, crate::texevents::make_ahead),
    (Job::UploadHeap, crate::heaps::make_upload_ahead),
    (Job::Release, crate::heaps::release_one),
    (Job::Stats, sample),
];
const N: usize = JOBS.len();

/// Per job, the only "asked" mark: the ms since the start ([`now_ms`]) of
/// its first ask not yet taken up (0: not asked). [`want`] sets it from 0;
/// the thread takes it up with a swap to 0 and measures the wait from it.
static PENDING: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// Jobs asked by a caller that must not wait out a `Later` back-off (bit
/// per job); never a `Failed` one.
static URGENT: AtomicU32 = AtomicU32::new(0);
static WORKER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();

fn now_ms() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Whether the thread runs (it may have failed to start).
pub(crate) fn running() -> bool {
    matches!(WORKER.get(), Some(Some(_)))
}

/// Asks for `job`. `false` without the thread: the caller then does what it
/// did before it.
pub(crate) fn want(job: Job) -> bool {
    let Some(Some(t)) = WORKER.get() else { return false };
    if PENDING[job as usize].compare_exchange(0, now_ms(), AcqRel, Relaxed).is_ok() {
        t.unpark();
    }
    true
}

/// [`want`], for an ask that may skip a `Later` back-off of the job (it
/// always unparks: the job may be asked already).
pub(crate) fn want_now(job: Job) -> bool {
    let Some(Some(t)) = WORKER.get() else { return false };
    URGENT.fetch_or(1 << job as usize, AcqRel);
    let _ = PENDING[job as usize].compare_exchange(0, now_ms(), AcqRel, Relaxed);
    t.unpark();
    true
}

/// [`start`], once: called by `crate::host::host` on every call after the host is published (one
/// check after the first); other callers wait for the first. A panic in it is caught inside the
/// `Once`, which so is never poisoned; without the thread, `running()` is false and the callers
/// do as before.
pub(crate) fn start_once() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = catch_unwind(start);
    });
}

/// Starts the thread (once, [`start_once`]).
fn start() {
    // Each switch says itself here, outside any lock.
    let _ = (
        true,
        true,
        true,
    );
    sample_ram();
    let _ = now_ms();
    WORKER.get_or_init(|| match std::thread::Builder::new().name("larp-gpu-ahead".into()).spawn(run) {
        Ok(h) => Some(h.thread().clone()),
        Err(e) => {
            tracing::warn!("memory made ahead: no thread for it ({e}): memory is made where it is needed, as before");
            None
        }
    });
    want(Job::Stats);
    // The first heap for copies, before the first burst of them.
    want(Job::CopiesHeap);
}

/// What runs next.
#[derive(Debug, PartialEq, Eq)]
enum Pick {
    Run(usize),
    SleepUntil(Instant),
    Sleep,
}

/// Which job runs: among the jobs asked whose `Failed` back-off is over and
/// whose `Later` back-off is over (or that are urgent), an overdue one (the
/// oldest ask first, then by priority), else the first by priority. With
/// none ready, sleep until the earliest of the asked jobs is, or until an
/// ask.
fn next_job(
    asked: &[u64; N],
    urgent: u32,
    later_until: &[Option<Instant>; N],
    failed_until: &[Option<Instant>; N],
    now: Instant,
    now_ms: u64,
) -> Pick {
    let ready = |i: usize| {
        asked[i] != 0
            && failed_until[i].is_none_or(|t| now >= t)
            && (later_until[i].is_none_or(|t| now >= t) || urgent & (1 << i) != 0)
    };
    let overdue = (0..N)
        .filter(|&i| ready(i) && now_ms.saturating_sub(asked[i]) >= OVERDUE_MS)
        .min_by_key(|&i| (asked[i], i));
    if let Some(i) = overdue.or_else(|| (0..N).find(|&i| ready(i))) {
        return Pick::Run(i);
    }
    // When each asked job is ready: its `Failed` back-off, and its `Later`
    // one unless urgent, whichever ends last.
    let ready_at = |i: usize| {
        let later = if urgent & (1 << i) != 0 { None } else { later_until[i] };
        match (failed_until[i], later) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    };
    match (0..N).filter(|&i| asked[i] != 0).filter_map(ready_at).min() {
        Some(t) => Pick::SleepUntil(t),
        None => Pick::Sleep,
    }
}

/// Puts a job of the thread's own back as asked (no unpark: it is this
/// thread).
fn rearm(i: usize) {
    let _ = PENDING[i].compare_exchange(0, now_ms(), AcqRel, Relaxed);
}

fn run() {
    let mut later_until = [None::<Instant>; N];
    let mut failed_until = [None::<Instant>; N];
    let mut failures = [0u32; N];
    loop {
        let now = Instant::now();
        let asked: [u64; N] = std::array::from_fn(|i| PENDING[i].load(Acquire));
        let i = match next_job(&asked, URGENT.load(Acquire), &later_until, &failed_until, now, now_ms()) {
            Pick::Run(i) => i,
            Pick::SleepUntil(t) => {
                std::thread::park_timeout(t.saturating_duration_since(now));
                continue;
            }
            Pick::Sleep => {
                std::thread::park();
                continue;
            }
        };
        let asked_at = PENDING[i].swap(0, AcqRel);
        URGENT.fetch_and(!(1 << i), AcqRel);
        let step = catch_unwind(AssertUnwindSafe(JOBS[i].1)).unwrap_or_else(|_| {
            static SAID: [std::sync::Once; N] = [const { std::sync::Once::new() }; N];
            SAID[i].call_once(|| tracing::warn!(job = ?JOBS[i].0, "memory made ahead: a job panicked: retried later (said once)"));
            Step::Failed
        });
        note(i, asked_at, step);
        match step {
            Step::Done => {
                (later_until[i], failed_until[i]) = (None, None);
                failures[i] = 0;
            }
            Step::More => {
                later_until[i] = None;
                failures[i] = 0;
                rearm(i);
            }
            Step::Later => {
                later_until[i] = Some(Instant::now() + LATER);
                rearm(i);
            }
            Step::Failed => {
                failed_until[i] = Some(Instant::now() + BACK_OFF);
                // Tried again after the back-off, a few times; then only a new ask tries again.
                failures[i] += 1;
                if failures[i] < RETRIES {
                    rearm(i);
                }
            }
        }
    }
}

/// How many times in a row a failed job is tried again with no new ask.
const RETRIES: u32 = 3;

/// Per job: runs, the sum and the most of the ms from an ask to its run's
/// end, and failures.
static RUNS: [[AtomicU64; 4]; N] = [const { [const { AtomicU64::new(0) }; 4] }; N];

fn note(i: usize, asked_at: u64, step: Step) {
    let r = &RUNS[i];
    r[0].fetch_add(1, Relaxed);
    // 0: no time (an ask landed between a look and the claim).
    if asked_at != 0 {
        let ms = now_ms().saturating_sub(asked_at);
        r[1].fetch_add(ms, Relaxed);
        r[2].fetch_max(ms, Relaxed);
    }
    if step == Step::Failed {
        r[3].fetch_add(1, Relaxed);
    }
}

// ---- The host's RAM, sampled off the lock-holding threads.

/// Whether the host's free RAM is above its floor (`crate::host::host_ram_ok`)
/// at the last sample: no until the first.
static RAM_OK: AtomicBool = AtomicBool::new(false);

/// [`RAM_OK`]: for decisions made under a lock, where the system call is
/// not made.
pub(crate) fn ram_ok() -> bool {
    RAM_OK.load(Relaxed)
}

/// Samples the RAM state; returns whether it went from not ok to ok.
fn sample_ram() -> bool {
    let ok = crate::host::host_ram_ok();
    !RAM_OK.swap(ok, Relaxed) && ok
}

// ---- Counters, said in one line.

/// Counted where it happens, read by [`line`]; cumulative from the start.
pub(crate) mod counter {
}



/// `Job::Stats`: the figures whose reading takes locks (D3D12 Memory
/// Allocator's pools, the card's budget), taken here so that the presenting
/// thread's line only reads them.
fn sample() -> Step {
    // RAM found again: an arena waiting for an upload heap the floor held back asks again.
    if sample_ram() && crate::texevents::arena_waiting() {
        want(Job::UploadHeap);
    }
    // Below the floor: kept empty upload heaps go, one a pass.
    let trimmed = !ram_ok() && crate::heaps::trim_one();
    if trimmed { Step::More } else { Step::Done }
}

/// Asks the worker for its next sample (the RAM floor, kept upload heaps
/// trimmed below it): every few seconds, from the frame meter.
pub(crate) fn sample_soon() {
    want(Job::Stats);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_are_in_their_numbers_places() {
        for (i, (job, _)) in JOBS.iter().enumerate() {
            assert_eq!(*job as usize, i);
        }
    }

    fn at(base: Instant, ms: u64) -> Option<Instant> {
        Some(base + Duration::from_millis(ms))
    }

    #[test]
    fn nothing_asked_sleeps() {
        let now = Instant::now();
        assert_eq!(next_job(&[0; N], 0, &[None; N], &[None; N], now, 1000), Pick::Sleep);
    }

    #[test]
    fn an_asked_job_runs() {
        let now = Instant::now();
        assert_eq!(next_job(&[900; N], 0, &[None; N], &[None; N], now, 1000), Pick::Run(0));
    }

    #[test]
    fn a_job_backing_off_keeps_its_ask_and_wakes_when_it_ends() {
        let now = Instant::now();
        let failed = [at(now, 500); N];
        assert_eq!(next_job(&[900; N], 0, &[None; N], &failed, now, 1000), Pick::SleepUntil(now + Duration::from_millis(500)));
        let later = [at(now, 100); N];
        assert_eq!(next_job(&[900; N], 0, &later, &[None; N], now, 1000), Pick::SleepUntil(now + Duration::from_millis(100)));
        // Once over, it runs.
        let past = now + Duration::from_millis(600);
        assert_eq!(next_job(&[900; N], 0, &later, &failed, past, 1600), Pick::Run(0));
    }

    #[test]
    fn jobs_run_by_priority() {
        let now = Instant::now();
        let mut asked = [0; N];
        asked[1] = 990;
        asked[N - 1] = 995;
        assert_eq!(next_job(&asked, 0, &[None; N], &[None; N], now, 1000), Pick::Run(1));
    }

    /// Two jobs asked again and again cannot keep a later one waiting: past `OVERDUE_MS` the oldest
    /// ask goes first.
    #[test]
    fn an_overdue_ask_goes_first_the_oldest_first() {
        let now = Instant::now();
        let mut asked = [0; N];
        asked[0] = 1990; // fresh, first by priority
        asked[N - 2] = 1500; // overdue
        asked[N - 1] = 1200; // overdue, older
        assert_eq!(next_job(&asked, 0, &[None; N], &[None; N], now, 2000), Pick::Run(N - 1));
    }

    #[test]
    fn an_urgent_ask_skips_a_later_back_off_but_not_a_failed_one() {
        let now = Instant::now();
        let later = [at(now, 100); N];
        assert_eq!(next_job(&[900; N], 1, &later, &[None; N], now, 1000), Pick::Run(0));
        let failed = [at(now, 500); N];
        assert_eq!(
            next_job(&[900; N], 1, &later, &failed, now, 1000),
            Pick::SleepUntil(now + Duration::from_millis(500))
        );
    }
}
