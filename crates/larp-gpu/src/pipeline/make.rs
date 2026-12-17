//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making.
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! By default, a graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code in
//! the host's memory for the whole run (gigabytes, the size of the blobs
//! on disk), for the few thousand a session draws with.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
#[derive(Default)]
struct MadeSlot(RwLock<Option<Option<Arc<HostPipeline>>>>);

impl MadeSlot {
    const fn new() -> Self {
        Self(RwLock::new(None))
    }

    fn is_some(&self) -> bool {
        self.0.read().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    fn is_none(&self) -> bool {
        !self.is_some()
    }

    fn get_cloned(&self) -> Option<Option<Arc<HostPipeline>>> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set(&self, value: Option<Arc<HostPipeline>>) -> Result<(), Option<Arc<HostPipeline>>> {
        let mut guard = self.0.write().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return Err(value);
        }
        *guard = Some(value);
        Ok(())
    }

    fn evict(&self) -> bool {
        let mut guard = self.0.write().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, Some(Some(_))) {
            *guard = None;
            true
        } else {
            false
        }
    }
}

struct LruEntry {
    pending: std::sync::Weak<Pending>,
    last_frame: u64,
}

static LRU_ENTRIES: Mutex<Vec<LruEntry>> = Mutex::new(Vec::new());

/// The most graphics pipelines draws have asked for that are kept before
/// the coldest go (the owner's machine has 32 GiB of RAM). More than the
/// runs have drawn with so far (5,556 in `drawn-pipelines.txt`), so none
/// goes in play: one let go is made again and waited for at its next draw.
const LRU_MAX_GRAPHICS_PSOS: usize = 8192;

fn lru_record(p: &Arc<Pending>, frame: u64) {
    let prev = p.last_lru_frame.load(Ordering::Relaxed);
    if prev != u64::MAX && frame.saturating_sub(prev) < 16 {
        return;
    }
    if p.computes || p.lasting {
        return;
    }
    if p.last_lru_frame
        .compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    // Entered once: the exchange from `u64::MAX` (never recorded, or
    // evicted, which takes the entry out) has one winner. Later records
    // only move the pipeline's own frame.
    if prev == u64::MAX {
        let mut entries = LRU_ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
        entries.push(LruEntry {
            pending: Arc::downgrade(p),
            last_frame: frame,
        });
    }
}

fn lru_evict_cold(target_keep: usize, current_frame: u64) {
    let mut entries = LRU_ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    entries.retain(|e| e.pending.strong_count() > 0);
    if entries.len() <= target_keep {
        return;
    }
    // The frame each was last recorded in.
    for e in entries.iter_mut() {
        if let Some(p) = e.pending.upgrade() {
            e.last_frame = p.last_lru_frame.load(Ordering::Relaxed);
        }
    }
    entries.sort_by_key(|e| e.last_frame);
    let mut excess = entries.len().saturating_sub(target_keep);
    let mut i = 0usize;
    while i < entries.len() && excess > 0 {
        // Never evict PSOs touched in the last 120 frames (~4 s at 30 FPS).
        if current_frame.saturating_sub(entries[i].last_frame) < 120 {
            i += 1;
            continue;
        }
        if let Some(p) = entries[i].pending.upgrade()
            && p.made.evict()
        {
            // Not made any more: a draw that asks again waits for the
            // remake as for a first making (its budget), not dropped at
            // once, frame after frame, on a `done` left from before.
            p.done.store(false, Ordering::SeqCst);
            p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            p.last_lru_frame.store(u64::MAX, Ordering::Relaxed);
            excess -= 1;
            entries.swap_remove(i);
            continue;
        }
        i += 1;
    }
}

pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    /// [`Pending::computes`] and [`Pending::lasting`], which follow from
    /// `shaders` alone.
    computes: bool,
    lasting: bool,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is ([`Queue::pop`] sets it, the worker clears it when done): whose
    /// priority a thread that waits for it raises ([`boost_maker`]).
    maker: AtomicU32,
    made: MadeSlot,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// The newest frame a budgeted wait dropped a draw or dispatch with this
    /// pipeline in ([`NO_DROPPED_FRAME`]: none yet). A later frame's ask
    /// waits longer ([`effective_wait_budget`]), so a one-time draw unknown
    /// to [`Pending::lasting`] is not lost frame after frame (#335); another
    /// ask in that same frame does not wait again (larpcity #1642).
    dropped_frame: AtomicU64,
    /// When ([`crate::host::now_ms`]) a budgeted wait first dropped it
    /// (`u64::MAX`: never), and in how many frames since: its grace
    /// ([`in_drop_grace`]).
    first_dropped_ms: AtomicU64,
    dropped_frames: AtomicU32,
    /// When ([`crate::host::now_ms`]) a draw with this cold pipeline was
    /// first skipped while a worker made it ([`skips_new`]); `u64::MAX`
    /// before that.
    skipped_since: AtomicU64,
    /// A wait for it in play ran to its limit ([`wait_for`]): later asks
    /// wait within the frame's budget and leave its making to the workers.
    slow: AtomicBool,
    /// Set (`SeqCst`) immediately after [`made`] is populated, paired with
    /// [`Pending::waiters`] so [`notify_done`] skips locking [`DONE`] with zero
    /// missed wakeups.
    done: AtomicBool,
    /// Title threads sleeping on [`DONE`] until it is made ([`DoneWaiter`]),
    /// updated with `SeqCst`: its completion wakes them, and only them.
    waiters: AtomicU32,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
    /// The last frame it was recorded in for `LRU_ENTRIES`, which reads
    /// it there (`u64::MAX` = never / evicted).
    last_lru_frame: AtomicU64,
    /// Created by the title during its world's load (after the menu's hold,
    /// before the render phases, [`in_world_load`]): made and kept, as if a
    /// draw had asked for it, since the world's first frames draw with it.
    world: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let described = graphics.as_deref().map(GraphicsState::describe);
        Self::new_described(shaders, graphics, described.as_deref().unwrap_or(""))
    }

    pub(crate) fn new_described(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        described: &str,
    ) -> Pending {
        let key = key_of_described(shaders.iter().map(|s| (s.stage, s.hash.as_str())), described);
        let computes = matches!(shaders.as_slice(), [only] if only.stage == "compute");
        let lasting = computes
            || shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()));
        Pending {
            shaders,
            computes,
            lasting,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: MadeSlot::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            first_dropped_ms: AtomicU64::new(u64::MAX),
            dropped_frames: AtomicU32::new(0),
            skipped_since: AtomicU64::new(u64::MAX),
            slow: AtomicBool::new(false),
            done: AtomicBool::new(false),
            waiters: AtomicU32::new(0),
            base: None,
            last_lru_frame: AtomicU64::new(u64::MAX),
            world: AtomicBool::new(false),
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            computes: base.computes,
            lasting: base.lasting,
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made: MadeSlot::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            first_dropped_ms: AtomicU64::new(u64::MAX),
            dropped_frames: AtomicU32::new(0),
            skipped_since: AtomicU64::new(u64::MAX),
            slow: AtomicBool::new(false),
            done: AtomicBool::new(false),
            waiters: AtomicU32::new(0),
            base: Some(base.clone()),
            last_lru_frame: AtomicU64::new(u64::MAX),
            world: AtomicBool::new(false),
        }
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self) {
        if self.made.is_some() {
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::with_replacements(&self.shaders, self.graphics.as_deref(), false).map(Arc::new),
            Some(base) => {
                let made = HostPipeline::with_replacements(&self.shaders, base.graphics.as_deref(), true);
                made.map(Arc::new)
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk`): at a start after the
        // first, the listed ones were all read and created from their blobs
        // and released again, a hundred thousand in the menu's hold
        // (gigabytes of blobs read). A draw asking for it
        // since makes it now; one asking later finds it released.
        // One kept resident is made even when its blob is there, a quad mask
        // variant too. Graphics pipelines that draws asked for in earlier
        // runs (`drawn-pipelines.txt`) are kept resident unless Windows
        // commit headroom is low.
        let compute = self.computes();
        let keep_drawn = !compute && keep_drawn_pipeline(&self.key);
        // A quad mask variant is kept once made, under the same commit
        // guard as the drawn ones: the runs list a few hundred
        // (`super::created::note_quad`) and make them while the title is
        // held; released there, each was made again at its first draw, and
        // drawn whole with its base pipeline until then ([`ready`]), which
        // shows (dithered clouds flickering).
        let keep_quad = !compute && keeps_quad_variant(self.base.is_some(), DRAWN_COMMIT_LOW.load(Ordering::Relaxed));
        // Loading draw history for the first time can publish a commit pause.
        // (Upstream larpcity/larp `8f49177b`, #4499, by hand.)
        let commit_low = DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
        // One the title created during its world's load is made and kept
        // too, under the same commit guard ([`mark_for_world_load`]). Read
        // again under the queue's lock before it is let go
        // ([`Pending::release_if_unasked`]): the title may mark it while the
        // driver builds it.
        let world = !compute && self.world.load(Ordering::Relaxed);
        let guarded = keep_drawn || keep_quad || world;
        let keep_resident = compute || kept_under_commit_guard(guarded, commit_low);
        let warming = self.needs_blob_only(keep_resident);
        // A pipeline made only for its blob, whose blob the warm manifest
        // names and is on disk, is passed over without being described
        // (`super::manifest`): no translation, no root signature.
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let skip = expected.as_deref().is_some_and(super::blobs::on_disk);
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
                if made.is_some() || passed {
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                (made, passed)
            },
            || self.release_if_unasked(keep_resident),
            || {
                forget_described();
                let made = host();
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                made
            },
        );
        let Some(made) = warmed else {
            notify_done(self);
            return;
        };
        // A worker or the progress thread can pause retention while the driver builds.
        // A draw that asked meanwhile still wins under the queue lock in release_if_unasked.
        let keep_finished = compute
            || (made.is_some()
                && retain_built_graphics(guarded, &GUARDED_BUILDS, &DRAWN_COMMIT_LOW, lru_trim));
        let kept = made.is_none() || !self.release_if_unasked(keep_finished);
        // A worker binds a graphics pipeline it keeps on its own list before
        // any draw can have it, so the driver's work at a pipeline's first
        // bind is not a recorder's in a frame (`super::firstbind`). Its
        // list is reset when this returns, after the waiting are told.
        let _first_bind = if kept { made.as_ref().and_then(super::firstbind::bind) } else { None };
        if kept {
            let unmakeable = made.is_none();
            let _ = self.made.set(made);
            if unmakeable && !compute {
                // One that cannot be made keeps no place of the world's load.
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                return_world_place(self);
            }
            self.done.store(true, Ordering::SeqCst);
        } else {
            drop(made);
        }
        notify_done(self);
    }

    /// Leaves a disk-warmed pipeline available to be queued by its first
    /// draw. An ask racing the warmup observes this change under QUEUE.
    pub(super) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        // One the world's load marked since the caller read it
        // ([`mark_for_world_load`], under this lock) is kept after all.
        if self.asked.load(Ordering::Relaxed) != u64::MAX
            || kept_under_commit_guard(self.world.load(Ordering::Relaxed), DRAWN_COMMIT_LOW.load(Ordering::Relaxed))
        {
            return false;
        }
        self.warmed.store(true, Ordering::Relaxed);
        // Let go after all (low commit headroom, or retention paused): a
        // later creation of its key is as any other released one's, left
        // to its first draw, not made again from its blob. Its place in the
        // world's load goes to another.
        return_world_place(self);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        true
    }

    pub(super) fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !keep_resident && self.asked.load(Ordering::Relaxed) == u64::MAX
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        self.computes
    }

    fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]):
    /// the shared container (never freed), and the low bit for a quad mask
    /// variant's pixel stage, which is a program of its own.
    fn stage_keys(&self) -> impl Iterator<Item = usize> + '_ {
        let quad = self.base.is_some();
        self.shaders
            .iter()
            .map(move |s| Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel"))
    }


    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped: a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.lasting
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and a preformatted `GraphicsState::describe()` string.
pub(crate) fn key_of_described<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    described: &str,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(described.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;

static GUARDED_BUILDS: AtomicU64 = AtomicU64::new(0);
/// Never set: nothing stores to it (the commit headroom only cut the cache
/// of drawn pipelines, [`lru_trim`], and does not any
/// more), so what it guards is always kept.
static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);

/// Count only candidates subject to the commit guard. An ordinary draw on every
/// stride boundary of the overall graphics counter used to suppress every
/// sample. (Upstream larpcity/larp `8f49177b`, #4499, by hand.)
fn retain_built_graphics(
    guarded: bool,
    builds: &AtomicU64,
    low: &AtomicBool,
    refresh: impl FnOnce(),
) -> bool {
    if !guarded || low.load(Ordering::Relaxed) {
        return false;
    }
    let previous = builds.fetch_add(1, Ordering::Relaxed);
    if previous % DRAWN_COMMIT_CHECK_STRIDE == DRAWN_COMMIT_CHECK_STRIDE - 1 {
        refresh();
    }
    !low.load(Ordering::Relaxed)
}

/// Lets the coldest drawn pipelines go past [`LRU_MAX_GRAPHICS_PSOS`].
///
/// Not fewer when memory is short. This cut the kept ones to 1,024 while
/// the Windows commit headroom was under 4 GiB or free RAM under the host's
/// floor, at every 64th kept making and, with the headroom low, every 30 s
/// from the progress thread. In play that headroom is low on the owner's
/// PC (the cut first ran at 240 s and at 360 s of two sessions, on the
/// 30 s step), and a scene draws with more than 1,024: every pipeline not
/// drawn for 120 frames was let go, the next turn of the camera asked for
/// it again, a worker made it again from its blob and the draw waited (285
/// waits a minute of about 5 ms, 44,680 in a session that drew with 5,556
/// pipelines), and each 64 of those makings ran the cut again. It freed
/// nothing for longer than that: what a session draws is kept from the
/// next start on anyway ([`drawn_before`]).
fn lru_trim() {
    lru_evict_cold(LRU_MAX_GRAPHICS_PSOS, crate::frame::current());
}

fn drawn_before(key: &str) -> bool {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN
        .get_or_init(|| {
            lru_trim();
            super::created::drawn()
        })
        .contains(key)
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
///
/// `skip`: the warm manifest passes it over (`super::manifest`)
/// without describing it; otherwise `describe` makes it, loads it or passes
/// it over for its blob on disk (`super::blobs::unless_on_disk`), returning
/// what it made and whether it passed it over. Passed over either way, it is
/// released only if nothing asked for it meanwhile: the warming decision was
/// taken before (`Pending::needs_blob_only`), and a draw that asked since
/// then, under the queue's lock, makes `release` refuse, so the pipeline is
/// made here (`host`) rather than left unmade for a draw waiting for it.
fn warm_or_make<T>(
    skip: bool,
    describe: impl FnOnce() -> (Option<T>, bool),
    release: impl FnOnce() -> bool,
    host: impl FnOnce() -> Option<T>,
) -> Option<Option<T>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if !passed {
        return Some(made);
    }
    if release() {
        return None;
    }
    Some(host())
}

/// Forgets what this thread's last description left for the warm manifest
/// (`super::blobs::take_last_name`, `super::samplers::take_run_own`), before
/// [`Pending::make`] describes a pipeline: what it notes is that pipeline's.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// Whether a quad mask variant is kept resident once made: yes, unless the
/// Windows commit headroom fell below the drawn-pipeline floor
/// ([`DRAWN_COMMIT_LOW`], which nothing sets), which pauses this retention as it does
/// the drawn pipelines'.
fn keeps_quad_variant(is_quad_variant: bool, commit_low: bool) -> bool {
    kept_under_commit_guard(is_quad_variant, commit_low)
}

/// Whether a pipeline `wanted` resident is kept: not while the Windows
/// commit headroom is below the drawn-pipeline floor
/// ([`DRAWN_COMMIT_LOW`], which nothing sets). The one guard of the quad mask variants
/// ([`keeps_quad_variant`]).
fn kept_under_commit_guard(wanted: bool, commit_low: bool) -> bool {
    wanted && !commit_low
}

fn keep_drawn_pipeline(key: &str) -> bool {
    !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

/// Signalled whenever a worker has made a pipeline a title thread waits
/// for.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// A title thread sleeping on [`DONE`] until a pipeline is made, counted in
/// its [`Pending::waiters`] (`SeqCst`, before it looks at `done`) so
/// [`notify_done`] skips locking [`DONE`] when 0 without losing a wakeup.
struct DoneWaiter<'a>(&'a AtomicU32);

impl<'a> DoneWaiter<'a> {
    fn enter(p: &'a Pending) -> Self {
        p.waiters.fetch_add(1, Ordering::SeqCst);
        Self(&p.waiters)
    }
}

impl Drop for DoneWaiter<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// `p` was made (or its making ended): the title threads waiting for it
/// wake. A completion no thread waits for takes no lock and wakes none.
fn notify_done(p: &Pending) {
    if p.waiters.load(Ordering::SeqCst) != 0 {
        let (lock, cond) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        cond.notify_all();
    }
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// [`Pending::dropped_frame`] of a pipeline no budgeted wait has dropped.
const NO_DROPPED_FRAME: u64 = u64::MAX;

/// How long an ask in frame `frame` may wait for `p` (none: without a
/// limit): 6 ms at first; 1 ms in the frames after one whose wait dropped
/// it while its grace lasts ([`in_drop_grace`]), 20 ms after that;
/// nothing more in the frame that dropped it (or one before it, for a
/// thread still recording that). The second draw of a frame with a
/// pipeline its first draw had waited 6 ms for and dropped waited the 14 ms
/// more of the longer budget in that same frame: 26 frames of the owner's
/// 3.4 hours in the city stalled 9 to 21 ms that way, four of them past
/// 33 ms. A lasting graphics pipeline whose wait in play ran to its limit
/// ([`Pending::slow`]) has these budgets too.
fn effective_wait_budget(p: &Pending, frame: u64) -> Option<Duration> {
    if holding_input() || p.computes() || (p.lasting() && !p.slow.load(Ordering::Relaxed)) {
        return None;
    }
    let dropped = p.dropped_frame.load(Ordering::Relaxed);
    Some(Duration::from_millis(if dropped == NO_DROPPED_FRAME {
        6
    } else if frame <= dropped {
        0
    } else if in_drop_grace(
        p.first_dropped_ms.load(Ordering::Relaxed),
        p.dropped_frames.load(Ordering::Relaxed),
        crate::host::now_ms(),
    ) {
        1
    } else {
        20
    }))
}

/// How long a pipeline a budgeted wait dropped is left out of draws while
/// the workers make it, at least ([`in_drop_grace`]); in frames too, so a
/// few long frames do not use it up; and the longest, whatever the frames.
/// Before, the frame after a drop waited up to 20 ms for it, a hitch of its
/// own for a pipeline that takes longer to make.
const DROP_GRACE_MS: u64 = 3000;
const DROP_GRACE_FRAMES: u32 = 8;
const DROP_GRACE_MOST_MS: u64 = 10 * DROP_GRACE_MS;

/// Whether a pipeline first dropped at `first_ms` (`u64::MAX`: never), in
/// `frames` frames since, is still in its grace at `now_ms`.
fn in_drop_grace(first_ms: u64, frames: u32, now_ms: u64) -> bool {
    let passed = now_ms.saturating_sub(first_ms);
    first_ms != u64::MAX && passed < DROP_GRACE_MOST_MS && (passed < DROP_GRACE_MS || frames < DROP_GRACE_FRAMES)
}

/// A budgeted wait in frame `frame` ended with `p` not made: its
/// [`Pending::dropped_frame`] is the newest such frame, and a frame newer
/// than the last counts toward its grace.
fn note_dropped(p: &Pending, frame: u64) {
    let newer = p.dropped_frame.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |at| {
        (at == NO_DROPPED_FRAME || frame > at).then_some(frame)
    });
    if newer.is_ok() {
        let _ = p.first_dropped_ms.compare_exchange(u64::MAX, crate::host::now_ms(), Ordering::Relaxed, Ordering::Relaxed);
        p.dropped_frames.fetch_add(1, Ordering::Relaxed);
    }
}

/// How long draws with a cold non-storing graphics pipeline may be skipped
/// from its first skip before falling back to [`effective_wait_budget`].
const SKIP_NEW_LIMIT_MS: u64 = 2000;

/// Per-frame wait budget (all threads) for cold pipelines on their first ask
/// so a driver-cache hit (~1 ms) still draws in the same frame.
const SKIP_NEW_WAIT: Duration = Duration::from_millis(4);

/// Waits up to [`SKIP_NEW_WAIT`] per title frame (shared across threads,
/// counting time spent at the queue lock) for a worker to finish `p`.
fn wait_skip_new(p: &Pending, frame: u64, asked: Instant) {
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, SKIP_NEW_WAIT, frame, |left| {
        let _time = crate::perf::timed(crate::perf::Work::Stall, crate::perf::Count::Stalls);
        until_made(p, left.saturating_sub(asked.elapsed()));
    });
}

/// Whether skipping a draw with `p` is allowed at `now_ms` when its first
/// skip was `first_ms` (`u64::MAX`: none yet) and skips last `limit_ms`.
fn skip_window_open(first_ms: u64, now_ms: u64, limit_ms: u64) -> bool {
    first_ms == u64::MAX || now_ms.saturating_sub(first_ms) < limit_ms
}

/// Whether a draw with `p` (not made yet) may be skipped while a worker
/// compiles it for the first time: in play (after render phases are built,
/// not held at menu, with workers running), not a quad variant (already
/// handled by `SkipQuadVariant`), new to the cache (neither warmed nor in
/// the warm manifest), not lasting, and no shader stage can store to
/// buffers, textures or title memory by address.
fn skips_new(p: &Pending) -> bool {
    if p.base.is_some() || holding_input() || !PHASES_DONE.load(Ordering::Relaxed) || !workers() {
        return false;
    }
    if !may_skip(p) {
        return false;
    }
    skip_window_open(p.skipped_since.load(Ordering::Relaxed), crate::host::now_ms(), SKIP_NEW_LIMIT_MS)
}

/// Whether a draw with `p` is eligible to be skipped while compiled for the
/// first time: not lasting, not warmed, no shader stage stores outside its
/// render targets, and no blob is named by the warm manifest. Note: render
/// target / depth outputs consumed by a later pass or draws inside an open
/// occlusion query are still skipped while compiling, which is why this
/// patch is OWNER / A/B-only.
fn may_skip(p: &Pending) -> bool {
    !p.lasting()
        && !p.warmed.load(Ordering::Relaxed)
        && !p.shaders.iter().any(|s| s.stores_anything())
        && super::manifest::expected(&p.key).is_none()
}

/// Records the first skip timestamp for `p` to start its skip window.
fn note_skipped(p: &Pending) {
    let now = crate::host::now_ms();
    let _ = p.skipped_since.compare_exchange(u64::MAX, now, Ordering::Relaxed, Ordering::Relaxed);
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<Arc<HostPipeline>> {
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
        if !p.computes() {
            // The next start keeps it resident once made ([`drawn_before`]).
            super::created::note_drawn(&p.key);
        }
    }
    if let Some(cached) = p.made.get_cloned() {
        if cached.is_some() {
            lru_record(p, frame);
        }
        return cached;
    }
    let asked = Instant::now();
    start(p, REQUESTED);
    if crate::gates::on() {
        // Bench mode: the draw or dispatch waits until its pipeline is made,
        // however long that takes ([`wait_for`]): none is skipped while its
        // pipeline compiles (no skip of one new to the cache, no wait budget
        // that drops the draw when it runs out), and a quad mask variant is
        // waited for too, so its draw does not run whole with the base
        // pipeline meanwhile. `None` only for a pipeline that cannot be
        // made, and, counted, should the wait ever end with nothing made.
        wait_for(p);
        let Some(made) = p.made.get_cloned() else {
            crate::gates::count(&crate::gates::G1_NOT_READY_SKIPS);
            return None;
        };
        if made.is_some() {
            lru_record(p, frame);
        }
        return made;
    }
    if p.base.is_none() && super::requires_cull_wait(&p.shaders) {
        // A pipeline of the title's culling chain (`crate::cullfirst`): its
        // first use waits until it is made, with no skip while it is new to
        // the cache and outside the frame's wait budget. A pass of the chain
        // that does not run leaves the draws after it reading another
        // frame's visibility. Not its quad mask variant, which keeps the
        // frame's budget: its draw runs whole with the base pipeline.
        wait_for(p);
        let made = p.made.get_cloned()?;
        if made.is_some() {
            lru_record(p, frame);
        }
        return made;
    }
    if skips_new(p) {
        // New to the cache: a worker makes it, asked ahead of the queue
        // (`start` above). On the first ask, wait briefly (shared 4 ms per
        // frame) so a pipeline in the driver's own cache (~1 ms) draws in
        // the same frame; on a real first compile, skip without stalling
        // later frames until the worker finishes or the window expires.
        if p.skipped_since.load(Ordering::Relaxed) == u64::MAX {
            wait_skip_new(p, frame, asked);
        }
        if let Some(made) = p.made.get_cloned() {
            if made.is_some() {
                lru_record(p, frame);
            }
            return made;
        }
        note_skipped(p);
        return None;
    }
    // One whose wait in play ran to its limit ([`wait_for`]) is waited for
    // within the frame's budget from then on, its quad mask variant too:
    // only a lasting one is ever marked so, and that one's draw is not run
    // whole with the base pipeline ([`budgeted_wait`]).
    let slow = p.slow.load(Ordering::Relaxed);
    match budgeted_wait(p.lasting() && !slow, p.base.is_some() && !slow, effective_wait_budget(p, frame)) {
        BudgetedWait::SkipQuadVariant => {}
        BudgetedWait::Wait(budget) => {
            wait_budgeted(p, frame, budget, asked);
            if p.made.is_none() {
                note_dropped(p, frame);
            }
        }
        BudgetedWait::DefaultPath => wait_for(p),
    }
    let out = p.made.get_cloned()?.as_ref().cloned();
    if out.is_some() {
        lru_record(p, frame);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetedWait {
    SkipQuadVariant,
    Wait(Duration),
    DefaultPath,
}

/// A quad mask variant that is not lasting is never waited for: a variant
/// not made yet would be made on the thread that waits for it, the
/// title's, a graphics compile of seconds with the
/// whole frame held. Its draw has the base pipeline meanwhile
/// (`draw::State::quad_pipeline`), covering the pixels the mask would leave
/// out for the frames until the workers have made the variant. A lasting
/// one (its pixel program bakes into a target kept across frames) keeps the
/// default wait: drawn whole there, the pixels the mask leaves out would
/// stay.
fn budgeted_wait(lasting: bool, is_quad_variant: bool, budget: Option<Duration>) -> BudgetedWait {
    if lasting {
        return BudgetedWait::DefaultPath;
    }
    if is_quad_variant {
        return BudgetedWait::SkipQuadVariant;
    }
    // The budget is per frame, not per pipeline: a prior dropped draw must
    // not make later frames wait without a limit.
    match budget {
        Some(d) => BudgetedWait::Wait(d),
        None => BudgetedWait::DefaultPath,
    }
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
///
/// In play (the render phases built, not bench mode) two things differ
/// (skuza-oss/vodka@a40d8cf8). It is made here only once the driver has its
/// own cache mapped (`crate::drivercache`): the first pipeline the driver
/// compiles maps it, for seconds, and a driver call on this thread cannot
/// be given up. And the wait for a worker ends after [`PLAY_WAIT_LIMIT`]
/// for a graphics pipeline, which is then marked [`Pending::slow`]: its draw
/// is dropped, and later asks wait within the frame's budget
/// ([`effective_wait_budget`]). A compute pipeline is waited for without a
/// limit as before: a dispatch of the title's culling chain that is dropped
/// leaves its indirect draws reading another frame's counts, and nothing
/// here tells those dispatches from the others.
fn wait_for(p: &Arc<Pending>) {
    let _time = crate::perf::timed(crate::perf::Work::Stall, crate::perf::Count::Stalls);
    feeder();
    IN_WAIT.fetch_add(1, Ordering::Relaxed);
    let play = PHASES_DONE.load(Ordering::Relaxed) && !holding_input() && !crate::gates::on();
    let here = (!play || crate::drivercache::mapped()) && claim(p);
    if here {
        make_here(p);
    } else {
        // A worker took it ([`claim`] saw it taken, and [`Queue::pop`] set
        // its maker under the same lock): it runs below normal, this thread
        // does not, so it is raised for as long as it makes it. (One left
        // queued above is taken by the next worker free, ahead of the
        // queue, which raises itself: [`boost_on_pop`].)
        boost_maker(p);
        let limit = (play && !p.computes()).then_some(PLAY_WAIT_LIMIT);
        let started = Instant::now();
        let mut expired = false;
        let (lock, done) = &DONE;
        if !p.is_done() {
            let _waiter = DoneWaiter::enter(p);
            let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !p.is_done() {
                let mut step = Duration::from_secs(1);
                if let Some(limit) = limit {
                    step = step.min(limit.saturating_sub(started.elapsed()));
                    if step.is_zero() {
                        expired = true;
                        break;
                    }
                }
                held = done.wait_timeout(held, step).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
        if expired && !p.slow.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                key = %p.key,
                shaders = ?p.shaders,
                "pipeline: not made within the longest wait in play; its draws are dropped until it is"
            );
        }
    }
    IN_WAIT.fetch_sub(1, Ordering::Relaxed);
}

/// The longest a draw in play waits for a worker to make a graphics
/// pipeline that is otherwise waited for without a limit ([`wait_for`]: a
/// lasting one). vodka's limit for these.
const PLAY_WAIT_LIMIT: Duration = Duration::from_secs(10);

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (seconds
/// with every pipeline loaded from its blob; with the blobs refused and
/// compiled anew, past the watchdog's 30 s with no wait of ours under
/// way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed))
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (title
/// threads can make the last ones of world entry).
fn make_here(p: &Pending) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    p.make();
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    finished();
}

/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed. At each wake the worker
/// making it, once one has taken it, is raised above normal priority
/// ([`boost_maker`]), outside `DONE`'s lock; `made` is looked at under the
/// lock before each wait, and set before the lock is taken to notify, so no
/// notification is missed. A pipeline still queued when the wait begins has
/// no maker to raise, and the next wake may be its own completion: the
/// worker that takes it raises itself to normal then, the ask being made
/// before ([`boost_on_pop`]).
fn until_made(p: &Pending, left: Duration) {
    until_made_in(p, left, &DONE, boost_maker);
}

fn until_made_in(p: &Pending, left: Duration, done: &(Mutex<()>, Condvar), mut boost: impl FnMut(&Pending)) {
    if left.is_zero() || p.is_done() {
        return;
    }
    let started = Instant::now();
    let (lock, cond) = done;
    let _waiter = DoneWaiter::enter(p);
    loop {
        boost(p);
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.is_done() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        let _ = cond.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner());
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Hands `p` to the workers unless it is queued or made.
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it,
    // unless the title created it during its world's load: a blob on disk
    // is not a live pipeline, so that one is made and kept now.
    if p.warmed.load(Ordering::Relaxed) && !p.world.load(Ordering::Relaxed) {
        return;
    }
    if !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    let p = shared(p);
    // The world's load (after the menu's hold, before the render phases):
    // kept once made. Otherwise these are made and let go with nothing
    // asking, or passed over for their blobs, and the world's first frames
    // make them again at their draws, on the threads that draw.
    if !p.computes()
        && in_world_load(
            HOLD.load(Ordering::Relaxed),
            PHASES_DONE.load(Ordering::Relaxed),
            HOLD_ENDED_MS.load(Ordering::Relaxed),
            crate::host::now_ms(),
        )
    {
        mark_for_world_load(&p);
    }
    queue(&p);
    p
}

/// The fewest creations the world's load marks to keep, and the most when
/// the Windows commit headroom is under every one of [`WORLD_LOAD_TIERS`] or
/// unread.
const WORLD_LOAD_FLOOR: u64 = 256;

/// One of [`WORLD_LOAD_TIERS`]: from this much Windows commit headroom,
/// installed RAM and available RAM (bytes), at most `cap` creations.
struct WorldLoadTier {
    commit_headroom: u64,
    installed: u64,
    available: u64,
    cap: u64,
}

/// The larger caps, the highest first. (With 1,024 kept the source's process
/// held 0.35 GB more.) Those past 1,024 ask for physical RAM as well, so
/// that a large page file on a small PC does not reach them: a world load
/// that marked more than 1,024 creations made the rest, let them go and made
/// them again at their first draws. The 2,048 tier asks for no more commit
/// headroom than the 1,024 one (LarpCity's asks for 32 GiB, which a 32 GB
/// PC with the title loaded has only with a page file of some 20 GB).
const WORLD_LOAD_TIERS: [WorldLoadTier; 4] = [
    WorldLoadTier { commit_headroom: 48 << 30, installed: 46 << 30, available: 16 << 30, cap: 4096 },
    WorldLoadTier { commit_headroom: 16 << 30, installed: 30 << 30, available: 12 << 30, cap: 2048 },
    WorldLoadTier { commit_headroom: 16 << 30, installed: 0, available: 0, cap: 1024 },
    WorldLoadTier { commit_headroom: 8 << 30, installed: 0, available: 0, cap: 512 },
];

/// The most creations the world's load marks to keep, for the installed
/// RAM, available RAM and Windows commit headroom when the menu's hold
/// ended (`crate::host::ram_and_commit`): the cap of the first of
/// [`WORLD_LOAD_TIERS`] they reach, else (or unread) [`WORLD_LOAD_FLOOR`].
fn world_load_cap(memory: Option<(u64, u64, u64)>) -> u64 {
    memory
        .and_then(|(installed, available, headroom)| {
            WORLD_LOAD_TIERS
                .iter()
                .find(|t| headroom >= t.commit_headroom && installed >= t.installed && available >= t.available)
        })
        .map_or(WORLD_LOAD_FLOOR, |t| t.cap)
}

/// [`world_load_cap`] as read when the hold ended ([`note_hold_ended`]).
static WORLD_LOAD_CAP: AtomicU64 = AtomicU64::new(WORLD_LOAD_FLOOR);

/// The places the world's load has taken ([`mark_for_world_load`]): those
/// marked, less those given back ([`return_world_place`]).
static WORLD_LOAD_MARKED: AtomicU64 = AtomicU64::new(0);

/// Marks one more creation in the world's load to keep, if there is a place
/// for it: not past [`WORLD_LOAD_CAP`], and not once Windows commit headroom
/// is low (the 4 GiB floor that pauses the drawn pipelines' retention). One
/// that is made already, or that a draw of an earlier run asked for (kept
/// anyway, [`keep_drawn_pipeline`]), takes no place: the places go to those
/// that would be let go.
///
/// The place is taken and the mark set under the queue's lock, where a
/// worker decides whether to let a pipeline go
/// ([`Pending::release_if_unasked`]): a worker that began making this one
/// before it was marked, and read it as not marked, finds the mark there
/// and keeps it. Marked without the lock, such a pipeline was let go on the
/// worker's earlier reading and its place stayed taken: the world's first
/// frames made it again at its draw, on a thread that draws.
fn mark_for_world_load(p: &Pending) {
    if p.world.load(Ordering::Relaxed) || p.made.is_some() || drawn_before(&p.key) {
        return;
    }
    let cap = WORLD_LOAD_CAP.load(Ordering::Relaxed);
    // (Before the queue's lock: the trim takes the kept pipelines' own.)
    if world_load_trims(WORLD_LOAD_MARKED.load(Ordering::Relaxed), cap) {
        lru_trim();
    }
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.world.load(Ordering::Relaxed) || p.made.is_some() || DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
        return;
    }
    if WORLD_LOAD_MARKED.load(Ordering::Relaxed) < cap {
        WORLD_LOAD_MARKED.fetch_add(1, Ordering::Relaxed);
        p.world.store(true, Ordering::Relaxed);
    }
}

/// Gives back the place `p` holds in the world's load, if it holds one. With
/// the queue's lock held, as [`mark_for_world_load`] takes it.
fn return_world_place(p: &Pending) {
    if p.world.swap(false, Ordering::Relaxed) {
        WORLD_LOAD_MARKED.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Whether [`mark_for_world_load`] trims the kept pipelines first: at every
/// [`DRAWN_COMMIT_CHECK_STRIDE`]th place, and not once the cap is reached.
/// There the count stands still, at a multiple of the stride as every cap
/// is, and each creation of the rest of the load would trim: the title's
/// shader-loading threads queued on the lock of the kept ones for it.
fn world_load_trims(marked: u64, cap: u64) -> bool {
    marked < cap && marked.is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE)
}

/// When (host ms) the menu's hold ended; 0 while it has not.
static HOLD_ENDED_MS: AtomicU64 = AtomicU64::new(0);

/// The longest the world-load window stays open after the hold, in case the
/// render phases are never built (a title left at its menu).
const WORLD_LOAD_WINDOW_MS: u64 = 600_000;

/// The menu's hold ended: sets the world load's cap for the commit headroom
/// now and opens the world-load window ([`in_world_load`]).
fn note_hold_ended() {
    // One `GlobalMemoryStatusEx`: the call that lists the whole system's
    // counts (`K32GetPerformanceInfo`) takes milliseconds on a busy PC.
    WORLD_LOAD_CAP.store(world_load_cap(crate::host::ram_and_commit()), Ordering::Relaxed);
    HOLD_ENDED_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    crate::drivercache::trim_after_menu(|| WAITING.load(Ordering::Relaxed) != 0);
}

/// Whether a creation now falls in the world's load: the hold is over, the
/// render phases are not built yet ([`wait_until_all_made`]), and the hold
/// ended less than [`WORLD_LOAD_WINDOW_MS`] ago.
fn in_world_load(hold: bool, phases_done: bool, hold_ended_ms: u64, now_ms: u64) -> bool {
    !hold && !phases_done && hold_ended_ms != 0 && now_ms.saturating_sub(hold_ended_ms) < WORLD_LOAD_WINDOW_MS
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    // The driver maps its own cache now, beside the menu, not at the first
    // pipeline it compiles in the world.
    crate::drivercache::start();
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        // Before any listed pipeline is queued: those it names are then
        // passed over undescribed (`Pending::make`).
        super::manifest::load();
        let with_variant = super::created::quads();
        // What is read here is also what the first save of the list needs
        // of the files (`super::created::seed`), so that the blobs' writer
        // does not read and key them again; only when both read whole.
        let read = super::blobs::dir().map(|dir| super::created::read_listed(dir, |pending| {
            let p = shared(pending);
            queue(&p);
            // The quad mask variants an earlier run's draw asked for, made here
            // and kept (`keeps_quad_variant`), so they are ready at their first
            // fade-in draw instead of drawn whole with the base pipeline until
            // the workers make them. Only those: #109 narrowed the startup
            // prewarm to the variants used before, as guessed ones caused real
            // creations on warm starts.
            if p.graphics.is_some() && with_variant.contains(p.key()) {
                queue(&shared(Pending::quad_of(&p)));
            }
            p
        }));
        match read {
            Some(Ok(read)) => {
                super::created::seed(read);
            }
            Some(Err(e)) => {
                tracing::warn!(error = %e, "pipelines: the listed creations could not be read");
            }
            None => {}
        }
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if spawned.is_err() {
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
static HOLD: AtomicBool = AtomicBool::new(false);

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub fn holding_input() -> bool {
    HOLD.load(Ordering::Acquire)
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// The title's render phases are built ([`wait_until_all_made`] returned):
/// its creations from then are in play, and the world-load window is closed.
static PHASES_DONE: AtomicBool = AtomicBool::new(false);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    feeder();
    AT_PHASES.store(true, Ordering::Relaxed);
    while WAITING.load(Ordering::Relaxed) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    // The world does not start while the driver still maps its own cache
    // (started at the menu, so over by now but for a start straight into
    // the world); 15 s at the longest, as in vodka.
    crate::drivercache::wait(Duration::from_secs(15));
    AT_PHASES.store(false, Ordering::Relaxed);
    PHASES_DONE.store(true, Ordering::Relaxed);
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
fn finished() {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    WAITING.fetch_sub(1, Ordering::Relaxed);
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
        let mut batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64, bool, u64, Option<u64>)> = None;
        // When the shown batch began, and its samples of the last 15 s
        // ([`time_left`]).
        let mut began: Option<Instant> = None;
        let mut samples: std::collections::VecDeque<Sample> = std::collections::VecDeque::new();
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let compiled = super::blobs::MADE.load(Ordering::Relaxed).saturating_sub(batch_made_from);
            let loaded = super::blobs::LOADED.load(Ordering::Relaxed).saturating_sub(batch_loaded_from);
            let loading_cache = loaded > 0 && loaded >= compiled;
            let hold = HOLD.load(Ordering::Relaxed);
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    note_hold_ended();
                    publish_phase_flag(&QUEUE, &AVAILABLE, &HOLD, false);
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
                    batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    began = None;
                    samples.clear();
                    continue;
                }
            } else {
                empty_since = None;
            }
            if hold || of >= SHOWN_FROM {
                let elapsed = began.get_or_insert_with(Instant::now).elapsed();
                let now = (elapsed, made, of);
                let age = |s: &Sample| elapsed.saturating_sub(s.0);
                while samples.len() > 1 && samples.get(1).is_some_and(|s| age(s) >= Duration::from_secs(15)) {
                    samples.pop_front();
                }
                let recent = samples.iter().rev().find(|s| age(s) >= Duration::from_secs(5)).or(samples.front());
                let left = samples.front().zip(recent).and_then(|(&start, &recent)| time_left(now, start, recent, waiting));
                samples.push_back(now);
                let key = Some((made, of, loading_cache, elapsed.as_secs(), left));
                if shown != key {
                    shown = key;
                    crate::overlay::show_at_top(progress_panel(made, of, loading_cache, elapsed.as_secs(), left));
                }
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        note_hold_ended();
        publish_phase_flag(&QUEUE, &AVAILABLE, &HOLD, false);
    }
}

/// A sample of the shown batch: when (from its start), how many of it were
/// made, how many it had in all.
type Sample = (Duration, u64, u64);

/// Seconds left for `waiting` pipelines from samples of the batch: `now`,
/// the oldest of the last 15 s (`start`) and the newest at least 5 s old
/// (`recent`). None until the rate is steady (10 s of samples, 20 made,
/// some in the last 5 s, a batch that is not growing, two rates within a
/// factor of two); the slower of the two rates, so a fast pass over the
/// cache does not hide a slow compile tail; rounded, so a long estimate
/// does not claim the second.
fn time_left(now: Sample, start: Sample, recent: Sample, waiting: u64) -> Option<u64> {
    let span = now.0.saturating_sub(start.0).as_secs_f64();
    let short = now.0.saturating_sub(recent.0).as_secs_f64();
    let done = now.1.saturating_sub(start.1);
    let last = now.1.saturating_sub(recent.1);
    if span < 10.0 || short < 4.0 || done < 20 || last == 0 || now.2.abs_diff(start.2) > (done / 20).max(2) {
        return None;
    }
    let (rate, latest) = (done as f64 / span, last as f64 / short);
    if rate.max(latest) > 2.0 * rate.min(latest) {
        return None;
    }
    let seconds = (waiting as f64 / rate.min(latest)).ceil() as u64;
    let unit = match seconds {
        0..=10 | 56..=59 => 1,
        11..=55 => 5,
        60..=300 => 15,
        _ => 30,
    };
    Some(seconds.div_ceil(unit) * unit)
}

/// `seconds` as minutes and seconds.
fn clock(seconds: u64) -> String {
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// The progress panel: the count, a bar under it, and the time the batch
/// has taken with the time it has left, once that is known ([`time_left`]).
fn progress_panel(made: u64, of: u64, loading_cache: bool, elapsed: u64, left: Option<u64>) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let title = if loading_cache { "Loading cached pipelines" } else { "Compiling pipelines" };
    let count = format!("{made} / {of}");
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: COLUMNS.saturating_sub(count.len() as u16), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], thick: 4 }, spans: Vec::new() },
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: clock(elapsed), tone: Tone::Text },
                    Span {
                        column: COLUMNS.saturating_sub(left.map_or(0, |s| clock(s).len() as u16 + 5)),
                        text: left.map_or_else(String::new, |s| format!("{} left", clock(s))),
                        tone: Tone::Value,
                    },
                ],
            },
        ],
    }
}


/// The frame a wait budget belongs to (none before the first wait) and what
/// was waited of it, or is taken by a thread waiting now.
type FrameSpent = (Option<u64>, Duration);

/// Runs `f` with what is left of frame `frame`'s `budget`.
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made.
///
/// The budget is the newest frame's: a thread still recording an older
/// frame when a newer one has begun gets nothing. Reset for it, the count
/// went back to that older frame, the next thread on the newer frame reset
/// it again, and each of them waited a whole budget (#4270).
fn run_with_frame_budget(
    spent_lock: &Mutex<FrameSpent>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        match spent.0 {
            Some(newest) if frame < newest => Duration::ZERO,
            Some(newest) if frame == newest => {
                let left = budget.saturating_sub(spent.1);
                spent.1 += left;
                left
            }
            // No frame yet, or a newer one: its budget begins, taken whole.
            _ => {
                *spent = (Some(frame), budget);
                budget
            }
        }
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let whole = started.elapsed();
    let waited = whole.min(left);
    let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
    // A frame that began meanwhile has its own budget.
    if spent.0 == Some(frame) {
        spent.1 = spent.1.saturating_sub(left - waited);
    }
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
/// The time since `asked` counts against the wait: putting the pipeline
/// ahead of the queue ([`start`]) takes the queue's lock, which a worker
/// (below normal priority, so set aside with it held when every core is
/// busy) may keep for milliseconds, and the wait began whole after that
/// (vodka PR #1762: 7 ms at the queue and a 12 ms wait made 19 ms).
fn wait_budgeted(p: &Pending, frame: u64, budget: Duration, asked: Instant) {
    if budget.is_zero() {
        return;
    }
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        let _time = crate::perf::timed(crate::perf::Work::Stall, crate::perf::Count::Stalls);
        until_made(p, left.saturating_sub(asked.elapsed()));
    });
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load (a model of the queue over its
/// 22,882 pipelines left 441 such starts at 64, 4 at 256).
const GRAPHICS_SCAN: usize = 256;

struct Queue {
    /// Compute pipelines, made ahead of the graphics variants: the slowest
    /// to make start with every worker free, not as the last few. (Each
    /// lane in the order queued: largest shaders first took a quarter
    /// longer, 2,164 s against 1,731 s for the whole set made anew.)
    compute_queued: VecDeque<Arc<Pending>>,
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Every shader a popped pipeline had ([`Pending::stage_keys`]): the
    /// first pipeline with one has the driver compile it.
    started: BTreeSet<usize>,
    /// Of those, the ones the first pipeline is still being made with, and
    /// by which worker: until that worker pops again ([`Queue::done`]).
    compiling: Vec<(usize, usize)>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            compute_queued: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            started: BTreeSet::new(),
            compiling: Vec::new(),
        }
    }

    /// Worker `worker` made what it popped last (or leaves).
    fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// The next pipeline for worker `worker` to make, marked as being made
    /// by it ([`Pending::maker`]) under the queue's lock.
    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.pop_for(worker, !reserved(worker))
    }

    /// [`Queue::pop`], for a worker that takes queued pipelines
    /// (`background`) or only those a draw asked for ([`reserved`]).
    fn pop_for(&mut self, worker: usize, background: bool) -> Option<Arc<Pending>> {
        self.done(worker);
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        // A queued entry can have been asked for since, and claimed.
        let p = requested
            .or_else(|| {
                background
                    .then(|| {
                        std::iter::from_fn(|| self.compute_queued.pop_front())
                            .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
                    })
                    .flatten()
            })
            .or_else(|| if background { self.pop_graphics() } else { None })?;
        for key in p.stage_keys() {
            if self.started.insert(key) {
                self.compiling.push((worker, key));
            }
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.maker.store(worker_id(worker), Ordering::Release);
        Some(p)
    }

    /// The first queued graphics pipeline none of whose shaders another
    /// worker is compiling for the first time, within [`GRAPHICS_SCAN`] of
    /// the front; else the front one. The host driver compiles each new
    /// shader at the pipeline it first comes with and reuses it whatever
    /// the partner or state (NVIDIA, cold cache: 5.0 s for a pipeline with
    /// a new mesh and pixel shader, 37 ms with both compiled), and the title
    /// creates a material's variants one after another. Taken in order, 12
    /// workers started 5,943 of the world load's 22,882 pipelines while one
    /// of their shaders was being compiled elsewhere, and the driver compiled
    /// it again: 8,354 s of process time; 7 such starts and 7,164 s (-14 %)
    /// with this (2,000 of them: 1,151-1,177 s against 856-907 s).
    /// Only the order changes, never what is made.
    fn pop_graphics(&mut self) -> Option<Arc<Pending>> {
        // A queued entry can have been asked for since, and claimed.
        while self.queued.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            self.queued.pop_front();
        }
        let compiling = &self.compiling;
        let at = if compiling.is_empty() {
            0
        } else {
            self.queued
                .iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|k| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        self.queued.remove(at)
    }
}
static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();
/// What the reserved workers ([`reserved`]) wait on: a pipeline a draw
/// asked for.
static URGENT: Condvar = Condvar::new();

/// Workers kept for pipelines a draw asks for once the world is in play
/// ([`PHASES_DONE`]): the last of [`WORKERS`]. Before, a draw's pipeline
/// went to the front of the queue but waited for a worker to finish what
/// it was making, and with every worker on queued pipelines (a cold run's
/// warm, the title's creations in play) that took up to a pipeline's
/// whole compile, seconds for a new shader. The world's load keeps every
/// worker: then nothing draws.
const URGENT_RESERVE: usize = 2;

/// Whether worker `worker` takes only pipelines a draw asked for.
fn reserved(worker: usize) -> bool {
    worker >= WORKERS - URGENT_RESERVE && PHASES_DONE.load(Ordering::Relaxed)
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]). Not an ask
    // that finds it asked for already: the push would change nothing then,
    // and every later draw of a pipeline not made yet asks again.
    let state = p.queue_state.load(Ordering::Relaxed);
    let nothing_to_do = if priority == REQUESTED { state == REQUESTED } else { state >= priority };
    if nothing_to_do {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            WAITING.fetch_add(1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
        if priority == REQUESTED {
            URGENT.notify_one();
        }
    }
}

/// Publishes `flag = value` while holding `queue` and wakes every worker
/// sleeping on `available` so no waiter can miss the phase transition before
/// entering `available.wait` (and no retiring worker can swallow a later
/// `notify_one()`).
fn publish_phase_flag<Q>(queue: &Mutex<Q>, available: &Condvar, flag: &AtomicBool, value: bool) {
    let _q = queue.lock().unwrap_or_else(|e| e.into_inner());
    flag.store(value, Ordering::Release);
    available.notify_all();
}

/// The next pipeline for worker `worker` to make, waited for.
fn next(worker: usize) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop(worker) {
            return p;
        }
        queue = if reserved(worker) {
            // A wake for a queued pipeline, which it does not take, goes on
            // to a worker that does.
            AVAILABLE.notify_one();
            URGENT.wait(queue).unwrap_or_else(|e| e.into_inner())
        } else {
            AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner())
        };
    }
}

/// How many workers make pipelines: three quarters of the 7800X3D's 16
/// threads.
const WORKERS: usize = 12;

/// Starts the workers ([`WORKERS`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        for i in 0..WORKERS {
            let builder = std::thread::Builder::new().name(format!("larp-pipelines-{i}"));
            let spawned = builder.spawn(move || {
                    register_worker(i);
                    super::firstbind::own_thread();
                    // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a
                    // worker past them has its own, which no waiter raises by.
                    let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
                    let (lock, mark) = match (PRIORITY_LOCKS.get(i), BOOSTED.get(i)) {
                        (Some(lock), Some(mark)) => (lock, mark),
                        _ => (&spare.0, &spare.1),
                    };
                    let mut raised: Option<bool> = None;
                    loop {
                        let p = next(i);
                        // title thread may be waiting for it since it was
                        // queued, and found no maker to raise then
                        // ([`until_made`] raises at each wake, and the next
                        // wake may be this pipeline made). Raised from the
                        // start, and set back after it ([`after_made`]).
                        boost_on_pop(lock, mark, &p, || set_own_thread_priority(true));
                        // Below the title's own threads (loading, recording);
                        // not over a raise a waiter made meanwhile
                        // ([`set_own_priority`]).
                        raised = set_own_priority(lock, mark, raised, false, |normal| {
                            set_own_thread_priority(normal);
                        });
                        {
                            // Cleared however `make` ends: no stale maker
                            // for a waiter to raise.
                            let _making = Making::new(&p.maker, worker_id(i));
                            p.make();
                        }
                        // Raised by a waiter: only the worker sets itself
                        // back, at its next pipeline ([`after_made`]).
                        raised = after_made(lock, mark, raised);
                        finished();
                    }
                });
            if spawned.is_ok() {
                running = true;
            }
        }
        running
    })
}

/// Workers a waiting thread can raise ([`boost_maker`]); any past these
/// keep their own priority throughout.
const BOOSTABLE: usize = 64;

/// Each worker's thread, duplicated with only the rights to set and read
/// its priority ([`register_worker`]); 0 before it starts or if that
/// failed. Never closed: a waiter may hold one it just read, and a closed
/// handle's value can be reused for another object; a thread that left
/// keeps a valid handle its priority calls fail on.
static WORKER_HANDLES: [AtomicUsize; BOOSTABLE] = [const { AtomicUsize::new(0) }; BOOSTABLE];

/// Boost state per worker in [`BOOSTED`]: unboosted, provisionally
/// checking ownership under [`PRIORITY_LOCKS`], raised to normal priority
/// (it took a pipeline a draw had asked for, [`boost_on_pop`]), or raised
/// above normal (a thread waits for the pipeline it makes, [`boost_maker`]).
/// In rising order: a raise is skipped only by a worker marked that high
/// already, so a waiter still raises one that raised itself to normal.
/// Separating `BOOST_CHECKING` from the raised marks keeps `after_made`
/// lock-free when unboosted without letting a stale waiter's provisional
/// check make a live waiter (or `boost_on_pop`) skip raising on its
/// lock-free fast path.
const BOOST_NONE: u8 = 0;
const BOOST_CHECKING: u8 = 1;
const BOOST_RAISED: u8 = 2;
const BOOST_WAITED: u8 = 3;

/// Workers raised for the pipeline they make ([`boost_on_pop`],
/// [`boost_maker`]), until they set themselves back
/// ([`after_made`]). Set and cleared only under the worker's lock
/// ([`PRIORITY_LOCKS`]); read without it only to skip taking it.
static BOOSTED: [AtomicU8; BOOSTABLE] = [const { AtomicU8::new(BOOST_NONE) }; BOOSTABLE];

/// Taken around each change of worker `i`'s priority and of its mark in
/// [`BOOSTED`], by the worker and by the threads that raise it: every
/// priority call on one worker is ordered by it, so a worker never sets
/// itself back over a raise it has not seen, and a raise never lands after
/// the worker is done with the pipeline it was for. Not taken by a worker
/// whose priority stays as it knows it, nor by a waiter that finds it marked.
static PRIORITY_LOCKS: [Mutex<()>; BOOSTABLE] = [const { Mutex::new(()) }; BOOSTABLE];

/// Worker `i`'s id in [`Pending::maker`]: its index plus one.
fn worker_id(i: usize) -> u32 {
    u32::try_from(i + 1).unwrap_or(u32::MAX)
}

/// Sets the calling worker's own priority: normal, or below normal.
/// Whether it was set.
fn set_own_thread_priority(normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let priority = if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
    // SAFETY: a plain call on our own thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

/// Keeps worker `i`'s thread handle for [`boost_maker`] (on the worker's own thread).
fn register_worker(i: usize) {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    let Some(slot) = WORKER_HANDLES.get(i) else { return };
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates this thread's pseudo handle into a real one, for
    // this process, with no options.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            0,
        )
    } != 0;
    if duplicated {
        slot.store(handle as usize, Ordering::Release);
    }
}

/// The worker a thread waiting for a pipeline raises: the one making it
/// (`maker`, its index plus one, [`Pending::maker`]), unless it is made or
/// past [`BOOSTABLE`].
fn boost_target(maker: u32, made: bool) -> Option<usize> {
    let i = usize::try_from(maker).ok()?.checked_sub(1)?;
    (!made && i < BOOSTABLE).then_some(i)
}

/// Raises a worker (`raise`) and marks it raised to `level` (`mark`,
/// [`BOOST_RAISED`] or [`BOOST_WAITED`]), under its lock (`lock`), if it is
/// not marked that high yet and still makes the pipeline the raise is for
/// (`still_making`): whether it raised it. A `raise` that fails (false)
/// leaves the mark as it was. Once at most a level, never retried: the worker
/// clears the mark and sets itself back only under the same lock
/// ([`after_made`], [`set_own_priority`]), so no raise lands unmarked after
/// it set itself back, and none outlasts the pipeline it was for.
///
/// `BOOST_CHECKING` is stored before `still_making` looks, as the worker
/// gives the pipeline up ([`Making`]) before it looks at the mark
/// ([`after_made`]), all sequentially consistent: either the worker sees
/// `!= BOOST_NONE` and waits for the lock to clear it, or `still_making`
/// sees the pipeline given up and the mark returns to `BOOST_NONE` with no
/// raise (a worker marked raised already takes the lock at [`after_made`]
/// whatever this stores). Because the lock-free fast path only skips on a
/// raised mark, a stale waiter checking an already-finished pipeline never
/// causes a concurrent live waiter or `boost_on_pop` to skip raising.
fn raise_marked(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    level: u8,
    still_making: impl FnOnce() -> bool,
    raise: impl FnOnce() -> bool,
) -> bool {
    if mark.load(Ordering::Acquire) >= level {
        return false;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    // Unboosted or raised to normal: the checking mark is only ever set
    // and replaced under this lock.
    let before = mark.load(Ordering::Relaxed);
    if before >= level {
        return false;
    }
    if before == BOOST_NONE {
        mark.store(BOOST_CHECKING, Ordering::SeqCst);
    }
    if still_making() && raise() {
        mark.store(level, Ordering::SeqCst);
        return true;
    }
    mark.store(before, Ordering::SeqCst);
    false
}

/// A worker's priority as it knows it (`raised`, [`raised_now`]) after a
/// pipeline: forgotten if a waiter raised it meanwhile (`mark`), so the
/// worker sets it again before its next pipeline. Waiters only raise; only
/// the worker lowers itself. Its lock (`lock`) is taken only when
/// `mark != BOOST_NONE`.
fn after_made(lock: &Mutex<()>, mark: &AtomicU8, raised: Option<bool>) -> Option<bool> {
    if mark.load(Ordering::SeqCst) == BOOST_NONE {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.swap(BOOST_NONE, Ordering::SeqCst) >= BOOST_RAISED { None } else { raised }
}

/// Sets a worker's own priority (`set`, normal if true) to `want` for its
/// next pipeline, unless it has it already as it knows it (`raised`), or a
/// waiter raised it (`mark`): raised, it stays so until [`after_made`].
/// The priority it knows then. Under its lock (`lock`) only to change it,
/// so no waiter's raise falls between the look at the mark and the change.
fn set_own_priority(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    raised: Option<bool>,
    want: bool,
    set: impl FnOnce(bool),
) -> Option<bool> {
    if raised == Some(want) {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) >= BOOST_RAISED {
        return raised;
    }
    set(want);
    Some(want)
}

/// Raises a worker that just took `p` ([`Queue::pop`]) itself (`raise`), if
/// a draw asked for `p` before ([`ready`] marks the ask before it queues it,
/// under the queue's lock): whether it did ([`raise_marked`]). To normal
/// only: a thread that waits for `p` and looks at its maker later
/// ([`boost_maker`]) raises it the rest of the way.
fn boost_on_pop(lock: &Mutex<()>, mark: &AtomicU8, p: &Pending, raise: impl FnOnce() -> bool) -> bool {
    p.asked.load(Ordering::Relaxed) != u64::MAX && raise_marked(lock, mark, BOOST_RAISED, || true, raise)
}

/// Raises the worker making `p` (`raise`, given its index), through its
/// lock and mark in `locks` and `marks` ([`raise_marked`]): whether it did.
/// Its maker is looked at again under the lock, so a worker that finished
/// `p` or gave it up to another meanwhile is left as it is.
fn boost_maker_in(p: &Pending, locks: &[Mutex<()>], marks: &[AtomicU8], raise: impl FnOnce(usize) -> bool) -> bool {
    let target = || boost_target(p.maker.load(Ordering::SeqCst), p.made.is_some());
    let Some(i) = target() else { return false };
    let (Some(lock), Some(mark)) = (locks.get(i), marks.get(i)) else { return false };
    raise_marked(lock, mark, BOOST_WAITED, || target() == Some(i), || raise(i))
}

/// Raises the worker making `p` above normal priority, for a thread that
/// waits for it: a below-normal worker is otherwise preempted by the
/// title's own threads while the title's render thread waits on it
/// (priority inversion), and one at normal still takes turns with the
/// storage workers and the title's loading threads, which are busiest
/// while the world streams in at speed. Once per worker until it sets
/// itself back ([`after_made`]); never one that is done with `p`
/// ([`boost_maker_in`]).
fn boost_maker(p: &Pending) {
    boost_maker_in(p, &PRIORITY_LOCKS, &BOOSTED, |i| {
        let handle = WORKER_HANDLES[i].load(Ordering::Acquire);
        // SAFETY: a handle of ours with the right to set the priority, never closed.
        handle != 0
            && unsafe {
                use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
                SetThreadPriority(handle as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_ABOVE_NORMAL) != 0
            }
    });
}

/// Gives up a pipeline's maker (`slot`, [`Pending::maker`]) when the worker
/// whose id it holds (`id`, [`worker_id`]) is done with it, however
/// [`Pending::make`] ends. Left to another worker that took it since: one
/// released unasked ([`Pending::release_if_unasked`]) can be asked for,
/// queued and taken again before the worker that released it gets here.
struct Making<'a> {
    slot: &'a AtomicU32,
    id: u32,
}

impl<'a> Making<'a> {
    fn new(slot: &'a AtomicU32, id: u32) -> Self {
        Self { slot, id }
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        // Sequentially consistent, before the worker looks at its mark
        // ([`raise_marked`]).
        let _ = self.slot.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_world_load_trims_no_more() {
        let cap = WORLD_LOAD_FLOOR;
        assert!(world_load_trims(0, cap));
        assert!(world_load_trims(DRAWN_COMMIT_CHECK_STRIDE, cap));
        assert!(!world_load_trims(DRAWN_COMMIT_CHECK_STRIDE + 1, cap));
        // Every cap is a multiple of the stride: at the cap the count stands still.
        for tier in &WORLD_LOAD_TIERS {
            assert!(tier.cap.is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE));
            assert!(!world_load_trims(tier.cap, tier.cap));
        }
        assert!(!world_load_trims(cap, cap));
    }

    #[test]
    fn the_world_load_cap_follows_commit_headroom_and_ram() {
        const GIB: u64 = 1 << 30;
        assert_eq!(world_load_cap(None), WORLD_LOAD_FLOOR);
        assert_eq!(world_load_cap(Some((32 * GIB, 20 * GIB, 4 * GIB))), WORLD_LOAD_FLOOR);
        assert_eq!(world_load_cap(Some((16 * GIB, 8 * GIB, 8 * GIB))), 512);
        // A large page file on a 16 GB PC reaches 1,024 and no more.
        assert_eq!(world_load_cap(Some((16 * GIB, 10 * GIB, 64 * GIB))), 1024);
        // A 32 GB PC reports a little under 32 GiB installed.
        assert_eq!(world_load_cap(Some((31 * GIB + GIB / 2, 14 * GIB, 18 * GIB))), 2048);
        assert_eq!(world_load_cap(Some((31 * GIB + GIB / 2, 11 * GIB, 18 * GIB))), 1024);
        assert_eq!(world_load_cap(Some((63 * GIB, 40 * GIB, 60 * GIB))), 4096);
    }

    #[test]
    fn a_dropped_pipeline_keeps_its_grace_for_its_time_and_frames() {
        assert!(!in_drop_grace(u64::MAX, 0, 5));
        assert!(in_drop_grace(1000, 1, 1000 + DROP_GRACE_MS - 1));
        // Past the time but in fewer frames: still in it, up to the longest.
        assert!(in_drop_grace(1000, DROP_GRACE_FRAMES - 1, 1000 + DROP_GRACE_MS));
        assert!(!in_drop_grace(1000, DROP_GRACE_FRAMES, 1000 + DROP_GRACE_MS));
        assert!(!in_drop_grace(1000, 1, 1000 + DROP_GRACE_MOST_MS));
        let p = Pending::new(Vec::new(), None);
        note_dropped(&p, 4);
        note_dropped(&p, 4);
        note_dropped(&p, 5);
        assert_eq!(p.dropped_frames.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_time_left_waits_for_a_steady_rate_and_is_rounded() {
        let s = |secs: u64, made: u64, of: u64| (Duration::from_secs(secs), made, of);
        // 100 made in 20 s, 25 of them in the last 5 s: 5 a second, 300 left.
        assert_eq!(time_left(s(20, 100, 400), s(0, 0, 400), s(15, 75, 400), 300), Some(60));
        // Too soon, or a batch that grows.
        assert_eq!(time_left(s(8, 100, 400), s(0, 0, 400), s(3, 75, 400), 300), None);
        assert_eq!(time_left(s(20, 100, 900), s(0, 0, 400), s(15, 75, 900), 800), None);
        // The slower rate: 3 a second lately against 5 overall.
        assert_eq!(time_left(s(20, 100, 400), s(0, 0, 400), s(15, 85, 400), 7), Some(3));
        assert_eq!(clock(75), "1:15");
    }

    #[test]
    fn a_reserved_worker_takes_only_what_a_draw_asked_for() {
        let mut queue = Queue::new();
        let (queued, asked) = (Arc::new(Pending::new(Vec::new(), None)), Arc::new(Pending::new(Vec::new(), None)));
        queue.push(&queued, QUEUED);
        assert!(queue.pop_for(11, false).is_none());
        queue.push(&asked, REQUESTED);
        assert!(queue.pop_for(11, false).is_some_and(|p| Arc::ptr_eq(&p, &asked)));
        assert!(queue.pop_for(0, true).is_some_and(|p| Arc::ptr_eq(&p, &queued)));
    }

    #[test]
    fn a_pipeline_marked_while_it_is_made_is_not_let_go() {
        let p = Pending::new(Vec::new(), None);
        let before = WORLD_LOAD_MARKED.load(Ordering::Relaxed);
        // A worker read it as not marked and is about to let it go; the
        // title marks it first.
        mark_for_world_load(&p);
        assert!(p.world.load(Ordering::Relaxed));
        assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), before + 1);
        assert!(!p.release_if_unasked(false));
        assert!(!p.warmed.load(Ordering::Relaxed));
        // Marked once only, and its place comes back when it is given up.
        mark_for_world_load(&p);
        assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), before + 1);
        return_world_place(&p);
        assert_eq!(WORLD_LOAD_MARKED.load(Ordering::Relaxed), before);
        assert!(p.release_if_unasked(false));
    }
}
