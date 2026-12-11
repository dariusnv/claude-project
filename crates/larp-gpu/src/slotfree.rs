//! The title's view slots go back to its pool only when no list in flight
//! can name them, and their host slots keep what they showed until then.
//!
//! The title gives a view slot back with `desc_view_pool_free`, a lock-free
//! push onto a list that is last in, first out, with no frame count and no
//! fence: the slot freed last is the next one handed out.
//! Two of its paths free a slot
//! while frames in flight still pick it by the index in their data (a
//! material's parameter change, the mip record's release): lists recorded
//! before the free, and for the mip record's release lists of the frame
//! being recorded at the free, recorded after it, carry the index (the same
//! section). On the console that shows nothing: at most one frame is in
//! flight, and a slot handed out again names nothing until its texture's
//! reads are complete, then complete memory. Here the slot's next view is of
//! a host texture whose bytes are copied in at the next submission, and a
//! list sent before reads the texture's piece of the heap as it was left.
//!
//! So the push waits: [`defer`] (from the detour of `desc_view_pool_free`,
//! on the title's thread) queues the slot, and it is pushed ([`send`], and
//! at each later free) when [`FRAMES`] frames have begun since and every
//! submission started by then has finished. The frames counted are the
//! title's submit thread's (`crate::frame::current`: the frame-begin items it
//! has processed), not its render thread's, and a frame's lists are all
//! submitted once the submit thread begins the next frame. While the render
//! thread records frame M, the last frame whose lists can name the slot is
//! M, and the count is M-2 at least: the render thread waits for the present
//! before the last, no more.
//! Once it has recorded M, that last frame is M+1, which the update thread
//! builds then and whose draw data may name the slot, and the count is M-1
//! at least. Either way the count rises by three before every such list is
//! submitted. Until the
//! push no view can be written in the slot: the pool does not have it. The
//! layer's own state is as before: the detour tells it at the title's call
//! that the slot is freed (`crate::descriptor` `view_slot_freeing`,
//! `view_slot_freed`), and its record reads as no view from then
//! ([`defer`] clears the word the push will overwrite with the list's link;
//! no title code reads a freed slot's record).
//!
//! The same wait keeps the host slot: a slot freed while it showed a texture
//! of `crate::texevents`' registry keeps showing it while the slot waits here
//! (`crate::texevents::freed_held`), and buffer and other non-registry slots
//! likewise keep their host descriptor, kept resource, and stride entry while
//! waiting (`waits`), for the lists above, which may run up to the push. Just
//! before the push [`send`] ends both holds, and the host slot is made from
//! its record, null (`crate::texevents::slot_returning`,
//! `crate::descriptor::view_slot_returning`): after the push the pool may give
//! the slot to a view on any thread at once, and that view's making must find
//! the hold over. So no record is ever written in a slot whose hold stands,
//! and one clock, this module's, ends both.
//!
//! The pool has no count of its own and `desc_view_pool_alloc` returns 0
//! from an empty list, untested by its callers. More than [`LIMIT`] slots
//! waiting is taken as a fault of this module's: the oldest are pushed
//! early, their holds ended first all the same, counted and said once.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread.

use std::collections::{HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

/// Frames the submit thread must have begun since a free before its stamp
/// is taken (module comment).
const FRAMES: u64 = 3;

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

struct Waiting {
    slot: u64,
    /// The frame of the free.
    frame: u64,
    /// The last submission started when [`FRAMES`] frames had begun since
    /// the free; 0 until then.
    stamp: u64,
}

struct Queue {
    entries: VecDeque<Waiting>,
    /// Length of the stamped prefix `entries[0..stamped]` whose entries all
    /// have `stamp != 0`; every entry at `stamped..` still has `stamp == 0`.
    /// Advancing this cursor avoids rescanning thousands of already-stamped
    /// entries on every `defer` / `send`.
    stamped: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            stamped: 0,
        }
    }

    fn push(&mut self, slot: u64, frame: u64) {
        self.entries.push_back(Waiting { slot, frame, stamp: 0 });
    }

    /// Stamps newly eligible entries starting at `self.stamped` and drains all
    /// entries whose wait is over (or that exceed `LIMIT`).
    fn take_ready(&mut self, frame: u64, started: u64, finished: u64) -> (Vec<u64>, u64, u64) {
        if self.entries.is_empty() {
            return (Vec::new(), 0, 0);
        }
        // Oldest first, so the frames and the stamps rise along the queue.
        let stamp_value = started.max(1);
        while let Some(w) = self.entries.get_mut(self.stamped) {
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = stamp_value;
            self.stamped += 1;
        }
        let mut ready = Vec::new();
        let mut early = 0u64;
        let mut waited_frames = 0u64;
        while let Some(w) = self.entries.front() {
            let over = self.entries.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            let was_stamped = w.stamp != 0;
            early += u64::from(over && (!was_stamped || finished < w.stamp));
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            self.entries.pop_front();
            if was_stamped {
                self.stamped -= 1;
            }
        }
        (ready, early, waited_frames)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
/// Lock-free mirror of `!QUEUE.entries.is_empty()` so [`send`] skips locking
/// `QUEUE` when idle.
static HAS_WAITING: AtomicBool = AtomicBool::new(false);

/// `desc_view_pool_free` as it was (`apps/larp` `hooks`), as an address;
/// 0 until the detour is placed.
static PUSH: AtomicUsize = AtomicUsize::new(0);

const DEFERRED: usize = 0;
const PUSHED: usize = 1;
const EARLY: usize = 2;
const WAITED_FRAMES: usize = 3;
/// Host slots made null while their slot waits here: of texture and other
/// views (must be 0: `crate::texevents::freed_held` and [`waits`] keep them
/// until [`send`]), and of buffer views (expected 0: [`waits`] keeps freed
/// buffer slots intact while in-flight lists may still read them).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const NULLED_WAITING: usize = 4;
const COUNTS: usize = 6;
static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MOST: AtomicU64 = AtomicU64::new(0);
static EARLY_SAID: AtomicU64 = AtomicU64::new(0);
/// The slots in [`QUEUE`], by their record's address, so host descriptor
/// mirroring keeps showing a freed slot's view (including buffer views) until
/// [`send`] finishes waiting for in-flight GPU submissions.
static WAITING: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Fast-path count of entries in [`WAITING`] to avoid locking when empty.
static WAITING_COUNT: AtomicUsize = AtomicUsize::new(0);

/// The submit thread's frame count (module comment), as this module reads
/// it; the tests drive their own (`tests::CLOCK`).
fn frame_now() -> u64 {
    #[cfg(test)]
    if let Some((frame, _, _)) = tests::clock() {
        return frame;
    }
    crate::frame::current()
}

/// The last submission started and the last finished, read in that order.
fn submissions() -> (u64, u64) {
    #[cfg(test)]
    if let Some((_, started, finished)) = tests::clock() {
        return (started, finished);
    }
    (crate::host::started(), crate::host::finished())
}

/// Whether the `desc_view_pool_free` detour is installed and holding freed
/// view slots back until in-flight GPU work finishes.
pub(crate) fn active() -> bool {
    PUSH.load(Relaxed) != 0
}

/// Whether the slot at `slot` (its record's address) waits here for its push
/// back to the title's pool.
pub(crate) fn waits(slot: u64) -> bool {
    if WAITING_COUNT.load(Acquire) == 0 {
        return false;
    }
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&slot))
}

/// The detour is placed: `push` is `desc_view_pool_free` as it was.
pub fn placed(push: usize) {
    PUSH.store(push, Relaxed);
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// (module comment). The slots that can go back now do.
pub fn defer(slot: u64) {
    // Register in WAITING before clearing the record's tag word so a concurrent
    // HostHeap::make_from that sees tag == 0 always observes waits(slot) == true
    // and preserves the live host descriptor until in-flight GPU work finishes.
    //
    // The record's stripe orders the two, not x86 store order. WAITING_COUNT's
    // own Release pairs with the `fetch_sub` in `finish_send`; it is not what
    // carries this. The insert and the increment are sequenced before the tag
    // store below, which is made under `crate::descriptor::writing`: its guard
    // counts the write done with a Release. `make_from` reads the tag through
    // `crate::descriptor::read_record`, which returns only a stripe value with
    // no write under way and none begun before its Acquire re-check. So a 0 it
    // returns was read at or after this guard's Release, and the insert and
    // the increment happen-before its `waits(slot)`.
    if WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(slot)
    {
        WAITING_COUNT.fetch_add(1, Release);
    }
    // A write of the record, counted as the layer's writes are
    // (`crate::descriptor::writing`).
    {
        let _writing = crate::descriptor::writing(slot);
        // SAFETY: the slot's record, which the title gave up with this call
        // and which no thread writes until the pool hands the slot out
        // again; the push writes this word.
        unsafe { (slot as *mut u32).write_unaligned(0) };
    }
    FRAME[DEFERRED].fetch_add(1, Relaxed);
    let push = PUSH.load(Relaxed);
    let (ready, early, waited_frames) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let frame = frame_now();
        q.push(slot, frame);
        MOST.fetch_max(q.entries.len() as u64, Relaxed);
        let out = if push != 0 {
            let (started, finished) = submissions();
            q.take_ready(frame, started, finished)
        } else {
            (Vec::new(), 0, 0)
        };
        HAS_WAITING.store(!q.entries.is_empty(), Release);
        out
    };
    if push != 0 {
        finish_send(push, ready, early, waited_frames);
    }
}

/// Pushes the slots whose wait is over (module comment), each after the
/// layer's hold on its host slot is ended; from [`defer`] and once a
/// submission (`Host::submit`). The holds are ended outside the queue's
/// lock: ending one takes the registry's lock and makes the host slot.
pub(crate) fn send() {
    let push = PUSH.load(Relaxed);
    if push == 0 || !HAS_WAITING.load(Acquire) {
        return;
    }
    let (ready, early, waited_frames) = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
            return;
        }
        let frame = frame_now();
        let (started, finished) = submissions();
        let out = q.take_ready(frame, started, finished);
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
        }
        out
    };
    finish_send(push, ready, early, waited_frames);
}

fn finish_send(push: usize, ready: Vec<u64>, early: u64, waited_frames: u64) {
    if waited_frames > 0 {
        FRAME[WAITED_FRAMES].fetch_add(waited_frames, Relaxed);
    }
    if early > 0 {
        FRAME[EARLY].fetch_add(early, Relaxed);
        if EARLY_SAID.swap(1, Relaxed) == 0 {
            tracing::warn!(
                "freed view slots: more than {LIMIT} wait to go back to the title's pool; the oldest go back before \
                 their lists have finished (said once; counted in the periodic line)"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    FRAME[PUSHED].fetch_add(ready.len() as u64, Relaxed);
    if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let mut removed = 0usize;
        for &slot in &ready {
            if w.remove(&slot) {
                removed += 1;
            }
        }
        if removed > 0 {
            WAITING_COUNT.fetch_sub(removed, Release);
        }
    }
    // SAFETY: `desc_view_pool_free(slot)` as it was, for a slot the title
    // freed and nothing has taken since; a compare-and-exchange loop on the
    // pool's list, on any thread.
    let push: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    for slot in ready {
        // Before the push: once the pool has the slot, a view written there
        // on another thread is made at once and must find no hold.
        crate::texevents::slot_returning(slot);
        crate::descriptor::view_slot_returning(slot);
        push(slot);
    }
}

/// Diagnostics: the host slot of the title slot at `handle` was made null;
/// `buffer`: it held a buffer view. Counted if the slot waits here; of
/// texture and other views, counted by `what` it showed (the texture's
/// description) for the periodic line, and the first [`SAID`] since the
/// start or the title's last frame reset ([`frame_reset`]) said with `how`
/// (who made it null). What it showed, if it was so counted.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
pub(crate) fn nulled(handle: u64, buffer: bool, what: impl FnOnce() -> String, how: impl FnOnce() -> String) -> Option<String> {
    #[cfg(feature = "diagnostics")]
    if PUSH.load(Relaxed) != 0
        && WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&handle))
    {
        FRAME[NULLED_WAITING + usize::from(buffer)].fetch_add(1, Relaxed);
        if !buffer {
            let what = what();
            if NULLED_SAID.fetch_add(1, Relaxed) < SAID {
                tracing::trace!(
                    "freed view slots: the host slot of {handle:#x} made null while the slot is held back: it showed \
                     {what}; {} (frame {})",
                    how(),
                    crate::frame::current()
                );
            }
            *NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(what.clone()).or_insert(0) += 1;
            return Some(what);
        }
    }
    None
}

/// The title's frame reset begins (`crate::dlss::resetting`): diagnostics
/// builds say the next [`SAID`] nulls of [`nulled`] again, those of what the
/// reset releases.
pub(crate) fn frame_reset() {
    #[cfg(feature = "diagnostics")]
    {
        NULLED_SAID.store(0, Relaxed);
        tracing::debug!("freed view slots: the title's frame reset begins (frame {})", crate::frame::current());
    }
}

/// The nulls [`nulled`] says at most, from the start and from each frame
/// reset.
#[cfg(feature = "diagnostics")]
const SAID: u64 = 200;
#[cfg(feature = "diagnostics")]
static NULLED_SAID: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the nulls [`nulled`] counted of texture and other
/// views, by what the slot showed.
#[cfg(feature = "diagnostics")]
static NULLED_BY: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The periodic line (diagnostics builds): per frame, the frees held back
/// and the slots pushed, how long they waited, those pushed early for the
/// limit (must be 0), and the host slots made null while they waited
/// ([`nulled`]), then those of texture and other views by what they showed.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64);
        let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
        if c[DEFERRED] > 0.0 || waiting > 0 {
            tracing::debug!(
                "freed view slots per frame: {:.1} held back from the title's pool, {:.1} given back (after {:.1} frames \
                 on average), {:.2} given back early for the limit of {LIMIT} waiting (expected 0); host slots made \
                 null while their slot was held back: of texture and other views {:.2} (expected 0), of buffer views \
                 {:.2}; now {waiting} wait, the most since the start {}",
                c[DEFERRED] / frames,
                c[PUSHED] / frames,
                if c[PUSHED] > 0.0 { c[WAITED_FRAMES] / c[PUSHED] } else { 0.0 },
                c[EARLY] / frames,
                c[NULLED_WAITING] / frames,
                c[NULLED_WAITING + 1] / frames,
                MOST.load(Relaxed),
            );
        }
        let by = NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        if !by.is_empty() {
            let mut by: Vec<(String, u64)> = by.into_iter().collect();
            by.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let kinds = by.len();
            let most: Vec<String> = by.iter().take(16).map(|(what, n)| format!("{n} of {what}")).collect();
            tracing::debug!(
                "freed view slots: host slots of texture and other views made null while held back since the last \
                 line, by what they showed ({kinds} kinds, the 16 most): {}",
                most.join("; ")
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicPtr, Ordering::SeqCst};

    /// The tests' own clock for this module, on while [`CLOCK_ON`]: the
    /// frame, the last submission started, the last finished.
    static CLOCK_ON: AtomicBool = AtomicBool::new(false);
    static CLOCK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    pub(super) fn clock() -> Option<(u64, u64, u64)> {
        let at = |i: usize| CLOCK[i].load(SeqCst);
        CLOCK_ON.load(SeqCst).then(|| (at(0), at(1), at(2)))
    }

    /// The tests that queue slots share this module's globals (the queue,
    /// [`WAITING`], the push): one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn ref_take_ready(
        q: &mut VecDeque<Waiting>,
        frame: u64,
        started: u64,
        finished: u64,
    ) -> (Vec<u64>, u64, u64) {
        if q.is_empty() {
            return (Vec::new(), 0, 0);
        }
        for w in q.iter_mut() {
            if w.stamp != 0 {
                continue;
            }
            if frame < w.frame.saturating_add(FRAMES) {
                break;
            }
            w.stamp = started.max(1);
        }
        let mut ready = Vec::new();
        let mut early = 0u64;
        let mut waited_frames = 0u64;
        while let Some(w) = q.front() {
            let over = q.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
            waited_frames += frame.saturating_sub(w.frame);
            ready.push(w.slot);
            q.pop_front();
        }
        (ready, early, waited_frames)
    }

    #[test]
    fn queue_stamp_cursor_matches_full_scan_and_limit_eviction() {
        let mut fast = Queue::new();
        let mut reference: VecDeque<Waiting> = VecDeque::new();
        let mut slot = 0x1000u64;
        let mut frame = 1u64;
        let mut started = 1u64;
        let mut finished = 0u64;

        let check_invariant = |q: &Queue, r: &VecDeque<Waiting>| {
            assert_eq!(q.entries.len(), r.len());
            assert!(q.stamped <= q.entries.len());
            for (i, (a, b)) in q.entries.iter().zip(r.iter()).enumerate() {
                assert_eq!((a.slot, a.frame, a.stamp), (b.slot, b.frame, b.stamp));
                if i < q.stamped {
                    assert_ne!(a.stamp, 0, "prefix index {i} must be stamped");
                } else {
                    assert_eq!(a.stamp, 0, "suffix index {i} must be unstamped");
                }
            }
        };

        // Steady-state frames with staggered submissions & finishes.
        for step in 0..400u64 {
            if step % 20 == 0 {
                frame += 1;
            }
            if step % 7 == 0 {
                started += 1;
            }
            if step % 11 == 0 && finished < started {
                finished += 1;
            }
            for _ in 0..5 {
                slot += 0x20;
                fast.push(slot, frame);
                reference.push_back(Waiting { slot, frame, stamp: 0 });
                let got = fast.take_ready(frame, started, finished);
                let exp = ref_take_ready(&mut reference, frame, started, finished);
                assert_eq!(got, exp);
                check_invariant(&fast, &reference);
            }
        }

        // Drain everything.
        frame += FRAMES + 1;
        started += 1;
        finished = started;
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert!(fast.entries.is_empty());
        assert_eq!(fast.stamped, 0);

        // Exceed LIMIT while stamped == 0 (all unstamped -> early eviction must not underflow stamped).
        for _ in 0..=LIMIT + 10 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
        }
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.1, 11);
        assert_eq!(fast.stamped, 0);
        check_invariant(&fast, &reference);

        // Exceed LIMIT with a mix of stamped (unfinished) and unstamped entries.
        frame += FRAMES;
        started += 10;
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(fast.stamped, LIMIT);
        for _ in 0..5 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
        }
        let got = fast.take_ready(frame, started, finished);
        let exp = ref_take_ready(&mut reference, frame, started, finished);
        assert_eq!(got, exp);
        assert_eq!(got.1, 5);
        assert_eq!(fast.stamped, LIMIT - 5);
        check_invariant(&fast, &reference);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_slotfree_cursor_vs_full_scan() {
        use std::time::Instant;

        // Driven run: ~2,800 frees/frame x 3+ frames queued (~8,400 entries, first 2,800 stamped waiting on GPU finish).
        let mut fast = Queue::new();
        let mut old: VecDeque<Waiting> = VecDeque::new();
        for f in 1..=4u64 {
            for i in 0..2_800u64 {
                let s = (f << 20) + i * 32;
                fast.push(s, f);
                old.push_back(Waiting { slot: s, frame: f, stamp: 0 });
            }
        }
        // Frame 4: frame-1 entries get stamped with stamp=10 (still in flight, finished=9).
        let _ = fast.take_ready(4, 10, 9);
        let _ = ref_take_ready(&mut old, 4, 10, 9);

        let defers = 2_800u64;
        let t0 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            old.push_back(Waiting { slot: s, frame: 4, stamp: 0 });
            let (ready, _, _) = ref_take_ready(&mut old, 4, 10, 9);
            std::hint::black_box(ready);
        }
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        for i in 0..defers {
            let s = (5u64 << 20) + i * 32;
            fast.push(s, 4);
            let (ready, _, _) = fast.take_ready(4, 10, 9);
            std::hint::black_box(ready);
        }
        let new_dt = t1.elapsed();

        eprintln!(
            "{defers} defers in one frame (2,800 stamped + 8,400 queued): old(O(N^2) rescan)={:.3} ms -> new(O(1) cursor)={:.3} ms, speedup={:.1}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }

    #[test]
    fn defer_registers_slot_in_waiting_before_clearing_tag() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut record = [0xDEAD_BEEFu32; 8];
        let slot = record.as_mut_ptr() as u64;
        assert!(!waits(slot));
        defer(slot);
        assert_eq!(record[0], 0, "defer must clear the tag word");
        assert!(waits(slot), "slot must remain held in WAITING while queued");

        // Clean up global queue/waiting state for this test slot.
        {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            q.entries.retain(|w| w.slot != slot);
            q.stamped = q.stamped.min(q.entries.len());
            HAS_WAITING.store(!q.entries.is_empty(), Release);
        }
        if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
            && w.remove(&slot)
        {
            WAITING_COUNT.fetch_sub(1, Release);
        }
        assert!(!waits(slot));
    }

    /// Records in the churn below, and the title threads freeing them.
    const CHURN_SLOTS: usize = 1024;
    const CHURN_TITLES: usize = 4;
    /// Frees per title thread, and the slots each holds at most.
    const CHURN_FREES: usize = 20_000;
    const CHURN_HELD: usize = 24;
    /// Frames of [`Churn::began`] kept: far more than any slot waits.
    const CHURN_RING: usize = 1 << 16;
    /// A slot's phase in [`Churn::state`], under its generation (`<< 2`).
    const IN_POOL: u64 = 0;
    const LIVE: u64 = 1;
    const HELD_BACK: u64 = 2;

    /// The churn's model of the title's view pool and of the lists that may
    /// name a slot it frees.
    struct Churn {
        base: u64,
        /// Per slot: its generation and phase.
        state: Box<[AtomicU64]>,
        /// Per slot: the frame read just before its last free.
        freed_at: Box<[AtomicU64]>,
        /// The title's pool: last in, first out, as `desc_view_pool_free`'s.
        pool: Mutex<Vec<u64>>,
        /// By frame (modulo [`CHURN_RING`]): the last submission started
        /// when it began. A slot freed in frame F may be named by lists
        /// submitted up to frame F + 2 (module comment), so all of those
        /// have finished once `began[F + FRAMES]` has.
        began: Box<[AtomicU64]>,
        deferred: AtomicU64,
        pushed: AtomicU64,
        faults: Mutex<Vec<String>>,
    }

    static CHURN: AtomicPtr<Churn> = AtomicPtr::new(std::ptr::null_mut());

    /// The churn's `desc_view_pool_free`.
    extern "system" fn churn_push(slot: u64) -> u64 {
        // SAFETY: placed only while the churn's `Churn` lives.
        let churn = unsafe { &*CHURN.load(SeqCst) };
        churn.returned(slot);
        0
    }

    fn next(rng: &mut u64) -> u64 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng
    }

    impl Churn {
        fn slot(&self, i: usize) -> u64 {
            self.base + (i * 32) as u64
        }

        fn index(&self, slot: u64) -> usize {
            ((slot - self.base) / 32) as usize
        }

        /// The last submission that may name a slot freed at frame `at`.
        fn last_naming(&self, at: u64) -> u64 {
            self.began[(at + FRAMES) as usize % CHURN_RING].load(SeqCst)
        }

        fn fault(&self, what: String) {
            let mut faults = self.faults.lock().unwrap_or_else(|e| e.into_inner());
            if faults.len() < 16 {
                faults.push(what);
            }
        }

        /// The title's pool hands out `slot`.
        fn handed_out(&self, slot: u64) {
            let i = self.index(slot);
            let s = self.state[i].load(SeqCst);
            if s & 3 != IN_POOL {
                self.fault(format!("slot {i} handed out while not in the pool (phase {})", s & 3));
            }
            if waits(slot) {
                self.fault(format!("slot {i} handed out while still held back"));
            }
            let generation = (s >> 2) + 1;
            self.state[i].store(generation << 2 | LIVE, SeqCst);
            // SAFETY: a record of the churn's, live and so this thread's.
            unsafe { (slot as *mut u32).write_unaligned(generation as u32 | 1) };
        }

        /// The title frees `slot`: through [`defer`], as the detour does.
        fn free(&self, slot: u64) {
            let i = self.index(slot);
            let live = self.state[i].load(SeqCst);
            self.freed_at[i].store(CLOCK[0].load(SeqCst), SeqCst);
            self.deferred.fetch_add(1, SeqCst);
            defer(slot);
            // Pushed already (only if its wait was over), or held back now.
            let _ = self.state[i].compare_exchange(live, (live & !3) | HELD_BACK, SeqCst, SeqCst);
        }

        /// `slot` goes back to the pool ([`churn_push`]). Records nothing
        /// it cannot judge: a panic here would cross `extern "system"`.
        fn returned(&self, slot: u64) {
            if !(self.base..self.slot(CHURN_SLOTS)).contains(&slot) {
                self.fault(format!("{slot:#x}, not a slot of the churn's, pushed"));
                return;
            }
            let i = self.index(slot);
            let s = self.state[i].load(SeqCst);
            if s & 3 == IN_POOL {
                self.fault(format!("slot {i} pushed twice (generation {})", s >> 2));
            }
            if waits(slot) {
                self.fault(format!("slot {i} pushed while still in WAITING"));
            }
            let at = self.freed_at[i].load(SeqCst);
            let (frame, finished) = (CLOCK[0].load(SeqCst), CLOCK[2].load(SeqCst));
            if frame - at >= CHURN_RING as u64 {
                self.fault(format!("slot {i} waited {} frames, past the churn's ring", frame - at));
            }
            let naming = self.last_naming(at);
            if finished < naming {
                self.fault(format!(
                    "slot {i} freed at frame {at} pushed at frame {frame} with submissions finished to {finished}, \
                     before submission {naming}, which may name it"
                ));
            }
            self.state[i].store((s & !3) | IN_POOL, SeqCst);
            self.pushed.fetch_add(1, SeqCst);
            self.pool.lock().unwrap_or_else(|e| e.into_inner()).push(slot);
        }

        /// What `HostHeap::make_from` relies on, from another thread: a
        /// slot held back reads as waiting until its lists have finished,
        /// and a slot in the pool never does.
        fn look(&self, i: usize) {
            let slot = self.slot(i);
            let before = self.state[i].load(SeqCst);
            let at = self.freed_at[i].load(SeqCst);
            let held = waits(slot);
            let finished = CLOCK[2].load(SeqCst);
            if self.state[i].load(SeqCst) != before {
                return;
            }
            match before & 3 {
                HELD_BACK if !held && finished < self.last_naming(at) => self.fault(format!(
                    "slot {i} freed at frame {at} no longer reads as waiting with submissions finished to \
                     {finished}, before submission {}, which may name it",
                    self.last_naming(at)
                )),
                IN_POOL if held => self.fault(format!("slot {i} in the pool reads as waiting")),
                _ => {}
            }
        }
    }

    /// Slot reuse under churn: title threads take slots from a last in,
    /// first out pool and free them through [`defer`] while a submit thread
    /// begins frames, starts and finishes submissions and calls [`send`],
    /// and other threads ask [`waits`] as host descriptor making does. No
    /// slot goes back to the pool, or stops reading as waiting, before every
    /// submission that may name it has finished; none goes back twice or is
    /// handed out while held; and once the frees stop every slot goes back
    /// and the queue and [`WAITING`] are empty.
    #[test]
    fn freed_slots_are_reused_only_after_every_list_that_may_name_them_finished() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(PUSH.load(SeqCst), 0, "no push placed outside this test");
        assert!(
            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.is_empty()
                && WAITING_COUNT.load(SeqCst) == 0,
            "no slot left waiting by another test"
        );
        for c in &CLOCK {
            c.store(0, SeqCst);
        }
        CLOCK_ON.store(true, SeqCst);
        let early_before = FRAME[EARLY].load(SeqCst);

        let records: *mut [[u32; 8]] =
            Box::into_raw(vec![[0u32; 8]; CHURN_SLOTS].into_boxed_slice());
        let base = records.cast::<u32>() as u64;
        let churn = Box::new(Churn {
            base,
            state: (0..CHURN_SLOTS).map(|_| AtomicU64::new(IN_POOL)).collect(),
            freed_at: (0..CHURN_SLOTS).map(|_| AtomicU64::new(0)).collect(),
            pool: Mutex::new((0..CHURN_SLOTS).rev().map(|i| base + (i * 32) as u64).collect()),
            began: (0..CHURN_RING).map(|_| AtomicU64::new(0)).collect(),
            deferred: AtomicU64::new(0),
            pushed: AtomicU64::new(0),
            faults: Mutex::new(Vec::new()),
        });
        CHURN.store(std::ptr::from_ref(churn.as_ref()).cast_mut(), SeqCst);
        placed(churn_push as *const () as usize);

        let titles_done = AtomicBool::new(false);
        let looking = AtomicBool::new(true);
        let frames = std::thread::scope(|scope| {
            let churn = churn.as_ref();
            let (titles_done, looking) = (&titles_done, &looking);
            let submit = scope.spawn(move || {
                let mut rng = 0x9E37_79B9_7F4A_7C15u64;
                let mut frame = 0u64;
                loop {
                    let done = titles_done.load(SeqCst);
                    if done && churn.pushed.load(SeqCst) == churn.deferred.load(SeqCst) {
                        return frame;
                    }
                    assert!(frame < 50_000_000, "the churn does not drain");
                    // A frame begins: the lists of the frames before it are
                    // all started.
                    frame += 1;
                    churn.began[frame as usize % CHURN_RING].store(CLOCK[1].load(SeqCst), SeqCst);
                    CLOCK[0].store(frame, SeqCst);
                    for _ in 0..1 + next(&mut rng) % 3 {
                        let started = CLOCK[1].fetch_add(1, SeqCst) + 1;
                        // The card finishes up to three submissions behind,
                        // and catches up once the frees stop.
                        let behind = if done { 0 } else { next(&mut rng) % 4 };
                        CLOCK[2].fetch_max(started.saturating_sub(behind), SeqCst);
                        send();
                    }
                    std::thread::yield_now();
                }
            });
            for t in 0..2u64 {
                scope.spawn(move || {
                    let mut rng = 0xD1B5_4A32_D192_ED03u64 ^ (t + 1);
                    while looking.load(SeqCst) {
                        churn.look(next(&mut rng) as usize % CHURN_SLOTS);
                    }
                });
            }
            let titles: Vec<_> = (0..CHURN_TITLES as u64)
                .map(|t| {
                    scope.spawn(move || {
                        let mut rng = 0x2545_F491_4F6C_DD1Du64.wrapping_mul(t + 1);
                        let mut live: Vec<u64> = Vec::with_capacity(CHURN_HELD);
                        let mut frees = 0;
                        while frees < CHURN_FREES {
                            let take = live.is_empty() || next(&mut rng) & 1 == 0;
                            if live.len() < CHURN_HELD && take {
                                let mut pool = churn.pool.lock().unwrap_or_else(|e| e.into_inner());
                                let taken = pool.pop();
                                drop(pool);
                                if let Some(slot) = taken {
                                    churn.handed_out(slot);
                                    live.push(slot);
                                    continue;
                                }
                                if live.is_empty() {
                                    std::thread::yield_now();
                                    continue;
                                }
                            }
                            let slot = live.swap_remove(next(&mut rng) as usize % live.len());
                            churn.free(slot);
                            frees += 1;
                        }
                        for slot in live {
                            churn.free(slot);
                        }
                    })
                })
                .collect();
            for title in titles {
                title.join().expect("a title thread");
            }
            titles_done.store(true, SeqCst);
            let frames = submit.join().expect("the submit thread");
            looking.store(false, SeqCst);
            frames
        });

        PUSH.store(0, SeqCst);
        CLOCK_ON.store(false, SeqCst);
        CHURN.store(std::ptr::null_mut(), SeqCst);
        let faults = std::mem::take(&mut *churn.faults.lock().unwrap_or_else(|e| e.into_inner()));
        let (deferred, pushed) = (churn.deferred.load(SeqCst), churn.pushed.load(SeqCst));
        let in_pool = churn.state.iter().filter(|s| s.load(SeqCst) & 3 == IN_POOL).count();
        let queued = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
        let waiting_count = WAITING_COUNT.load(SeqCst);
        drop(churn);
        // SAFETY: from `Box::into_raw` above; no thread holds a slot now.
        drop(unsafe { Box::from_raw(records) });

        assert!(faults.is_empty(), "{} faults, the first: {faults:#?}", faults.len());
        let frees = (CHURN_TITLES * CHURN_FREES) as u64;
        let most = frees + (CHURN_TITLES * CHURN_HELD) as u64;
        assert!((frees..=most).contains(&deferred), "{deferred} frees");
        assert_eq!(pushed, deferred, "every freed slot goes back once");
        assert_eq!(in_pool, CHURN_SLOTS, "every slot back in the pool");
        assert_eq!(queued, 0, "the queue drained");
        assert_eq!(waiting_count, 0, "WAITING drained");
        assert!(!HAS_WAITING.load(SeqCst));
        assert_eq!(FRAME[EARLY].load(SeqCst), early_before, "none pushed early for the limit");
        assert!(frames > FRAMES, "frames went by ({frames})");
    }
}
