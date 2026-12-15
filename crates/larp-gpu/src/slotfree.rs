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
//! early, their holds ended first all the same.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread. So [`send`] hands a large batch, holds and pushes, to a thread of
//! this module's, off the submitting thread: the slots go back a little
//! later, each still after its holds are ended.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

/// Frames the submit thread must have begun since a free before its stamp
/// is taken (module comment).
const FRAMES: u64 = 3;

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

/// Ready slots from which [`send`] hands the batch to [`returner`]'s thread.
const AWAY: usize = 64;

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
    fn take_ready(&mut self, frame: u64, started: u64, finished: u64) -> Vec<u64> {
        if self.entries.is_empty() {
            return Vec::new();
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
        while let Some(w) = self.entries.front() {
            let over = self.entries.len() > LIMIT;
            if !over && (w.stamp == 0 || finished < w.stamp) {
                break;
            }
            let was_stamped = w.stamp != 0;
            ready.push(w.slot);
            self.entries.pop_front();
            if was_stamped {
                self.stamped -= 1;
            }
        }
        ready
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
/// Lock-free mirror of `!QUEUE.entries.is_empty()` so [`send`] skips locking
/// `QUEUE` when idle.
static HAS_WAITING: AtomicBool = AtomicBool::new(false);

/// `desc_view_pool_free` as it was (`apps/larp` `hooks`), as an address;
/// 0 until the detour is placed.
static PUSH: AtomicUsize = AtomicUsize::new(0);

/// The slots in [`QUEUE`], by their record's address, so host descriptor
/// mirroring keeps showing a freed slot's view (including buffer views) until
/// [`send`] finishes waiting for in-flight GPU submissions.
static WAITING: Mutex<Option<crate::host::FastSet<u64>>> = Mutex::new(None);
/// Fast-path count of entries in [`WAITING`] to avoid locking when empty.
static WAITING_COUNT: AtomicUsize = AtomicUsize::new(0);
/// The entries of [`WAITING`] by [`bucket`], raised and lowered with
/// [`WAITING_COUNT`]: a slot whose bucket is 0 does not wait.
static BUCKETS: [AtomicU16; 1 << 16] = [const { AtomicU16::new(0) }; 1 << 16];

/// The slot's place in [`BUCKETS`] (its record's index, records being 32
/// bytes, modulo their number). Slots that share one lie 2 MiB apart, so a
/// count stays far below `u16::MAX`.
fn bucket(slot: u64) -> &'static AtomicU16 {
    &BUCKETS[(slot >> 5) as usize & 0xFFFF]
}

/// Whether the `desc_view_pool_free` detour is installed and holding freed
/// view slots back until in-flight GPU work finishes.
pub(crate) fn active() -> bool {
    PUSH.load(Relaxed) != 0
}

/// Whether the slot at `slot` (its record's address) waits here for its push
/// back to the title's pool.
pub(crate) fn waits(slot: u64) -> bool {
    if WAITING_COUNT.load(Acquire) == 0 || bucket(slot).load(Acquire) == 0 {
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
    // the increment happen-before its `waits(slot)`. The same holds for the
    // slot's bucket, raised with them.
    {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        if waiting.get_or_insert_with(Default::default).insert(slot) {
            bucket(slot).fetch_add(1, Release);
            WAITING_COUNT.fetch_add(1, Release);
        }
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
    let push = PUSH.load(Relaxed);
    let ready = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let frame = crate::frame::current();
        q.push(slot, frame);
        let out = if push != 0 {
            let (started, finished) = crate::host::submissions();
            q.take_ready(frame, started, finished)
        } else {
            Vec::new()
        };
        HAS_WAITING.store(!q.entries.is_empty(), Release);
        out
    };
    if push != 0 {
        finish_send(push, ready);
    }
}

/// Pushes the slots whose wait is over (module comment), each after the
/// layer's hold on its host slot is ended; from [`defer`] and once a
/// submission (`Host::submit`). The holds are ended outside the queue's
/// lock: ending one takes the registry's lock and makes the host slot. Here
/// a batch of [`AWAY`] slots or more is ended and pushed on [`returner`]'s
/// thread.
pub(crate) fn send() {
    let push = PUSH.load(Relaxed);
    if push == 0 || !HAS_WAITING.load(Acquire) {
        return;
    }
    let ready = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
            return;
        }
        let frame = crate::frame::current();
        let (started, finished) = crate::host::submissions();
        let out = q.take_ready(frame, started, finished);
        if q.entries.is_empty() {
            HAS_WAITING.store(false, Release);
        }
        out
    };
    if ready.len() >= AWAY
        && let Some(away) = returner()
    {
        if let Err(std::sync::mpsc::SendError((push, ready))) = away.send((push, ready)) {
            finish_send(push, ready);
        }
        return;
    }
    finish_send(push, ready);
}

/// The thread that ends the holds of [`send`]'s large batches and pushes
/// their slots ([`finish_send`]), one batch after another in the order sent;
/// `None` if it could not be made (the batches are done where they are).
fn returner() -> Option<&'static std::sync::mpsc::Sender<(usize, Vec<u64>)>> {
    static TX: std::sync::OnceLock<Option<std::sync::mpsc::Sender<(usize, Vec<u64>)>>> = std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<u64>)>();
        std::thread::Builder::new()
            .name("larp-slot-return".into())
            .spawn(move || {
                while let Ok((push, ready)) = rx.recv() {
                    let _span = crate::prof::span(crate::prof::Site::SlotReturn);
                    finish_send(push, ready);
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

fn finish_send(push: usize, ready: Vec<u64>) {
    if ready.is_empty() {
        return;
    }
    if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let mut removed = 0usize;
        for &slot in &ready {
            if w.remove(&slot) {
                bucket(slot).fetch_sub(1, Release);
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

