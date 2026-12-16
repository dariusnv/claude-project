//! One thread, `larp-gpu-ahead`, that makes GPU memory before a thread that
//! must not wait needs it, lets go of memory whose release waits in the
//! driver, and samples the host's RAM off the threads that hold the
//! layer's locks.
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
    /// The next heap for the larger copies in the card's memory (`crate::ownedslab`).
    LargeCopiesHeap = 1,
    /// The next heap for title buffers' mirrored copies (`crate::ownedslab`), in the PC's memory.
    SharedCopiesHeap = 2,
    /// The next heap for their mirrored copies over 1 MiB (`crate::ownedslab`), in the PC's memory.
    SharedLargeCopiesHeap = 3,
    /// The next upload arena of `crate::texevents`, placed in an upload heap there is.
    Arena = 4,
    /// A heap of upload memory of `crate::heaps`, made ahead.
    UploadHeap = 5,
    /// A heap of the card's memory of `crate::heaps`, made ahead: recording threads wait for it.
    CardHeap = 6,
    /// The next heap of the streamed textures' pools (`crate::texheap`): the thread that places a
    /// texture waits for it.
    TextureHeap = 7,
    /// An emptied buffer heap released (`crate::heaps`), one a pass.
    Release = 8,
    /// Sample the host's RAM state (and trim kept upload heaps below its floor).
    Stats = 9,
    /// The card's memory as every program uses it and the PC's memory the system moved the
    /// process's to (`crate::cardmem::second`): once a second.
    CardRoom = 10,
    /// What the layer may do without goes back to the system, after a commit the system refused
    /// for its limit (`crate::commit::give_back`).
    GiveBack = 11,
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
/// threads wait for them), then the storage workers' upload memory, the
/// recording threads' heap in the card's memory and the textures', then releases and figures.
const JOBS: [(Job, fn() -> Step); 12] = [
    (Job::CopiesHeap, crate::ownedslab::make_ahead),
    (Job::LargeCopiesHeap, crate::ownedslab::make_large_ahead),
    (Job::SharedCopiesHeap, crate::ownedslab::make_shared_ahead),
    (Job::SharedLargeCopiesHeap, crate::ownedslab::make_shared_large_ahead),
    (Job::Arena, crate::texevents::make_ahead),
    (Job::UploadHeap, crate::heaps::make_upload_ahead),
    (Job::CardHeap, crate::heaps::make_card_ahead),
    (Job::TextureHeap, crate::texheap::make_ahead),
    (Job::Release, crate::heaps::release_one),
    (Job::Stats, sample),
    (Job::CardRoom, crate::cardmem::second),
    (Job::GiveBack, crate::commit::give_back),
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
    sample_ram();
    let _ = now_ms();
    WORKER.get_or_init(|| std::thread::Builder::new().name("larp-gpu-ahead".into()).spawn(run).ok().map(|h| h.thread().clone()));
    want(Job::Stats);
    // The first heaps for copies, before the first burst of them.
    want(Job::CopiesHeap);
    want(Job::LargeCopiesHeap);
    want(Job::SharedCopiesHeap);
    want(Job::SharedLargeCopiesHeap);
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
    let mut warmed = false;
    loop {
        let now = Instant::now();
        let asked: [u64; N] = std::array::from_fn(|i| PENDING[i].load(Acquire));
        let i = match next_job(&asked, URGENT.load(Acquire), &later_until, &failed_until, now, now_ms()) {
            Pick::Run(i) => i,
            // Idle the first time: the pipeline of the dispatch split, made
            // before a recording thread needs it.
            _ if !warmed => {
                warmed = true;
                let _ = catch_unwind(crate::indirect::warm);
                continue;
            }
            Pick::SleepUntil(t) => {
                std::thread::park_timeout(t.saturating_duration_since(now));
                continue;
            }
            Pick::Sleep => {
                std::thread::park();
                continue;
            }
        };
        PENDING[i].swap(0, AcqRel);
        URGENT.fetch_and(!(1 << i), AcqRel);
        let step = catch_unwind(AssertUnwindSafe(JOBS[i].1)).unwrap_or(Step::Failed);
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

// ---- The host's RAM, sampled off the lock-holding threads.

/// Whether the host's free RAM is above its floor (`crate::host::host_ram_ok_for`)
/// at the last sample: no until the first.
static RAM_OK: AtomicBool = AtomicBool::new(false);

/// Last sampled available physical RAM in bytes (`u64::MAX` = not sampled or unknown).
static AVAIL_PHYS: AtomicU64 = AtomicU64::new(u64::MAX);
/// Last sampled commit headroom in bytes (`u64::MAX` = not sampled or unknown).
static AVAIL_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);

/// [`RAM_OK`]: for decisions made under a lock, where the system call is
/// not made.
pub(crate) fn ram_ok() -> bool {
    RAM_OK.load(Relaxed)
}

/// Last sampled available physical RAM in bytes, read off the lock-holding
/// and frame-submitting threads (`None` before the first sample or if the
/// OS query failed).
pub(crate) fn available_ram() -> Option<u64> {
    let v = AVAIL_PHYS.load(Relaxed);
    (v != u64::MAX).then_some(v)
}

/// Last sampled available physical RAM and commit headroom in bytes, read
/// lock-free from the off-thread sample (`None` before the first sample or
/// if the OS query failed).
pub(crate) fn available_ram_and_commit() -> Option<(u64, u64)> {
    let phys = AVAIL_PHYS.load(Relaxed);
    let commit = AVAIL_COMMIT.load(Relaxed);
    (phys != u64::MAX && commit != u64::MAX).then_some((phys, commit))
}

/// Samples the RAM state; returns whether it went from not ok to ok.
fn sample_ram() -> bool {
    let measured = crate::host::available_ram_and_commit();
    let phys = measured.map(|(p, _)| p);
    let commit = measured.map(|(_, c)| c);
    AVAIL_PHYS.store(phys.unwrap_or(u64::MAX), Relaxed);
    AVAIL_COMMIT.store(commit.unwrap_or(u64::MAX), Relaxed);
    crate::commit::sampled(commit);
    let ok = crate::host::host_ram_ok_for(phys);
    !RAM_OK.swap(ok, Relaxed) && ok
}

/// `Job::Stats`: the host's RAM state, read here so that no thread holding
/// a lock makes the system call.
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

