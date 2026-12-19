// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The order the recording threads take a frame's render phases in, and the
//! priority they record the critical ones at.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46
//! (`apps/kelvaroq-engine/src/hooks/subrender/phases.rs`,
//! `phases/schedule.rs`), with its switches fixed at what it ships
//! (dynamic order, the raise on from 16 processors) and without its
//! counters and its log line.
//!
//! The recording threads take a frame's jobs, a render phase each, from one
//! queue in the order the render thread queued them, and the render thread
//! sends the lists in that order whoever recorded them when. The heaviest
//! phase (the lights) is queued late: a thread began it when the others were
//! nearly done and recorded alone for half the frame. Each phase's time is
//! kept ([`run_job`]), from a table of starting times on, and:
//!
//! - As the render thread queues a wave, its wakes of the recording threads
//!   are held ([`hold_wake`]) until it next locks the queue
//!   ([`wave_locked`]). There the heavy phases that can start ([`HEAVY_US`])
//!   go to the front, heaviest first: as many as there are threads woken
//!   but two, which keep the title's order (the light phases at the front
//!   keep reaching the sender), less the ones still recording a phase put
//!   ahead, and [`MOST_AHEAD`] at most. Then the wakes are set.
//! - A thread back for more ([`take_locked`]) takes the head, or, once the
//!   wave's first takes are done and there is room, the heaviest phase
//!   queued that can start, when the head still waits for what it draws to
//!   be gathered or that phase takes [`PICK_US`] or more and longer than the
//!   head.
//! - The lights' phase and the ray tracing structures' are recorded at
//!   above normal ([`RAISED`]) by a thread below it, put back after. The
//!   layer raises a recording thread to highest at its first list
//!   (`larp_gpu`'s `list::recording_priority`), so this only acts on a
//!   thread that has not reset a list yet.
//!
//! The lights' phase and the water's are queued in parts
//! (`crate::phase_split`, from LarpCity): a part has a time of its own,
//! and the job's call says which part its thread records. The lights' first
//! and second parts are weighed with the parts that wait on them in a chain,
//! so the first goes ahead of the frame's other phases.

use std::cell::Cell;
use std::cmp::Reverse;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use larp_game::mips::CallSite;
use larp_game::subrender::JobQueue;
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};

/// The priority a critical phase is recorded at (`THREAD_PRIORITY_ABOVE_NORMAL`),
/// and what `GetThreadPriority` answers when it fails.
const RAISED: i32 = 1;
const UNREAD: i32 = i32::MAX;
/// A phase that takes this long (microseconds) or longer and can start goes
/// ahead in its wave.
const HEAVY_US: u32 = 1_200;
/// A phase that takes this long or longer, and longer than the head, is
/// picked over the head by a thread back for more.
const PICK_US: u32 = 3_000;
const MOST_AHEAD: usize = 6;
/// Threads of a wave that keep the title's order.
const IN_ORDER: u32 = 2;
const MOST_THREADS: u32 = 8;
const MOST_SLOTS: usize = 128;
const MOST_QUEUED: usize = 120;
const DURATION_SLOTS: usize = 499;
/// A sample longer than this (microseconds) counts as this.
const SAMPLE_CAP_US: u32 = 50_000;
/// Where a phase has the count it waits on (pointer, or null) and its
/// function (`larp_game::subrender::JobQueue`).
const PHASE_WAIT: usize = 0;
const PHASE_FUNCTION: usize = 8;

struct Bound {
    base: usize,
    queue_lock: extern "system" fn(usize) -> usize,
    set_event: extern "system" fn(usize) -> usize,
    run_job: extern "system" fn(usize, usize, usize) -> u64,
    table: &'static JobQueue,
    threads: u32,
}

static BOUND: OnceLock<Bound> = OnceLock::new();

/// Whether the waves are ordered: the three calls of [`order`] are placed.
static ORDERING: AtomicBool = AtomicBool::new(false);

/// Per render phase, the microseconds a recording thread takes over a job
/// of it: an average that follows the last eight or so. A phase is known by
/// its function and its number ([`duration_key`]): several phases have one
/// number, and one function serves several. An open table.
static DURATION_KEYS: [AtomicU64; DURATION_SLOTS] = [const { AtomicU64::new(0) }; DURATION_SLOTS];
static DURATIONS: [AtomicU32; DURATION_SLOTS] = [const { AtomicU32::new(0) }; DURATION_SLOTS];

static AHEAD: Ahead = Ahead::new();

thread_local! {
    /// This thread's job was put ahead or picked: [`Ahead::finished`] is owed.
    static RUNS_AHEAD: Cell<bool> = const { Cell::new(false) };
}

/// The wakes held for the wave being queued: the events, and how many.
const MOST_HELD: usize = 16;
static HELD: [AtomicUsize; MOST_HELD] = [const { AtomicUsize::new(0) }; MOST_HELD];
static HELD_LEN: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy)]
struct Phase {
    /// Its record's address.
    at: usize,
    /// Nothing it draws is still being gathered.
    ready: bool,
    function: usize,
    id: u32,
}

/// The phase of a job, none for a job without one.
///
/// # Safety
/// `job` is a job of the title's queue: its phase at +0, whose count it
/// waits on, when not null, is an aligned i32 (below 0: gathered).
unsafe fn phase_of(job: usize, id_at: usize) -> Option<Phase> {
    // SAFETY: by contract.
    unsafe {
        let phase = (job as *const usize).read_unaligned();
        if phase == 0 {
            return None;
        }
        let wait = ((phase + PHASE_WAIT) as *const usize).read_unaligned();
        let ready = wait == 0 || AtomicI32::from_ptr(wait as *mut i32).load(Ordering::Acquire) < 0;
        let function = ((phase + PHASE_FUNCTION) as *const usize).read_unaligned();
        let id = ((phase + id_at) as *const u32).read_unaligned();
        Some(Phase { at: phase, ready, function, id })
    }
}

fn smoothed(last: u32, sample_us: u64) -> u32 {
    let sample = sample_us.min(u64::from(SAMPLE_CAP_US));
    if last == 0 {
        return sample as u32;
    }
    ((u64::from(last) * 7 + sample) / 8) as u32
}

fn duration_key(function_rva: usize, id: u32) -> u64 {
    (1 << 63) | ((function_rva as u64 & 0x7FFF_FFFF) << 32) | u64::from(id)
}

/// The place of `key` in the table, taken for it if `claim` and it has none.
fn duration_slot(key: u64, claim: bool) -> Option<usize> {
    let len = DURATION_SLOTS;
    let start = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % len;
    for probe in 0..len {
        let slot = (start + probe) % len;
        let found = DURATION_KEYS[slot].load(Ordering::Acquire);
        if found == key {
            return Some(slot);
        }
        if found != 0 {
            continue;
        }
        if !claim {
            return None;
        }
        match DURATION_KEYS[slot].compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(slot),
            Err(other) if other == key => return Some(slot),
            Err(_) => {}
        }
    }
    None
}

impl Bound {
    /// The title's ring, under its lock.
    ///
    /// # Safety
    /// The caller holds the queue's lock.
    unsafe fn ring(&self) -> Ring<'static> {
        let q = self.table;
        // SAFETY: the title's static ring and its three indices.
        unsafe {
            Ring {
                slots: std::slice::from_raw_parts_mut((self.base + q.ring) as *mut usize, MOST_SLOTS),
                read: ((self.base + q.read) as *const u32).read_volatile() as usize,
                write: ((self.base + q.write) as *const u32).read_volatile() as usize,
                count: ((self.base + q.count) as *const u32).read_volatile() as usize,
            }
        }
    }

    /// What a phase's time is kept under, and its starting time when it
    /// is a part of a split phase (`crate::phase_split`).
    fn timed_as(&self, p: &Phase, part: crate::phase_split::Part) -> (u64, Option<u32>) {
        match crate::phase_split::estimate(part) {
            Some((key, us)) => (duration_key(key, 0), Some(us)),
            None => (duration_key(p.function.wrapping_sub(self.base), p.id), None),
        }
    }

    /// The time kept for a phase, or its starting time while none is. A
    /// part the lights' later parts wait on in a chain carries their times
    /// too (`crate::phase_split::behind`): the lights end that much after
    /// it starts, so the first part goes ahead of every other phase (as in
    /// LMB #245) and the second, once it can start, ahead of the third.
    fn weight(&self, p: &Phase, part: crate::phase_split::Part) -> u32 {
        let own = self.own_weight(p, part);
        crate::phase_split::behind(part).iter().fold(own, |sum, &after| sum + self.own_weight(p, after))
    }

    /// The time kept for a phase or part alone, or its starting time while
    /// none is.
    fn own_weight(&self, p: &Phase, part: crate::phase_split::Part) -> u32 {
        let (key, part_us) = self.timed_as(p, part);
        let measured = duration_slot(key, false).map_or(0, |slot| DURATIONS[slot].load(Ordering::Relaxed));
        if measured > 0 {
            return measured;
        }
        if let Some(us) = part_us {
            return us;
        }
        let (rva, id) = (p.function.wrapping_sub(self.base), p.id);
        let q = self.table;
        if let Some(&(_, _, us)) = q.weights_by_id.iter().find(|&&(f, n, _)| f == rva && n == id) {
            return us;
        }
        q.weights.iter().find(|&&(f, _)| f == rva).map_or(0, |&(_, us)| us)
    }

    /// # Safety
    /// As [`phase_of`].
    unsafe fn queued(&self, job: usize) -> Queued {
        // SAFETY: by contract.
        match unsafe { phase_of(job, self.table.phase_id) } {
            None => Queued { ready: true, weight: 0 },
            Some(p) => {
                let part = crate::phase_split::part_of(p.at);
                Queued { ready: p.ready && !crate::phase_split::waits(part), weight: self.weight(&p, part) }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Queued {
    ready: bool,
    weight: u32,
}

impl Queued {
    /// A phase still waiting for what it draws counts as no time: the
    /// thread that took its job would wait with it.
    fn ahead_weight(self) -> u32 {
        if self.ready { self.weight } else { 0 }
    }
}

struct Ring<'a> {
    slots: &'a mut [usize],
    read: usize,
    write: usize,
    count: usize,
}

impl Ring<'_> {
    fn slot(&self, k: usize) -> usize {
        (self.read + 1 + k) & (self.slots.len() - 1)
    }

    fn job(&self, k: usize) -> usize {
        self.slots[self.slot(k)]
    }

    fn orderable(&self) -> bool {
        let len = self.slots.len();
        (2..=MOST_QUEUED).contains(&self.count) && (self.read + self.count) % len == self.write % len
    }

    /// The jobs queued up to the first null (a run's end).
    fn wave(&self) -> usize {
        let queued = self.count.min(self.slots.len());
        (0..queued).take_while(|&k| self.job(k) != 0).count()
    }
}

/// The order of a wave in `order`: its heavy ready phases first, heaviest
/// first and `ahead` at most, then the others as they were. How many went
/// ahead.
fn order_wave(queued: &[Queued], ahead: usize, order: &mut [u8; MOST_SLOTS]) -> usize {
    let n = queued.len().min(MOST_SLOTS);
    let mut heavy = [0u8; MOST_SLOTS];
    let mut heavies = 0;
    for (i, job) in queued[..n].iter().enumerate() {
        if job.ahead_weight() >= HEAVY_US {
            heavy[heavies] = i as u8;
            heavies += 1;
        }
    }
    heavy[..heavies].sort_unstable_by_key(|&i| (Reverse(queued[usize::from(i)].ahead_weight()), i));
    let went = heavies.min(ahead);
    order[..went].copy_from_slice(&heavy[..went]);
    let mut next = went;
    for i in 0..n as u8 {
        if !heavy[..went].contains(&i) {
            order[next] = i;
            next += 1;
        }
    }
    went
}

/// Orders the wave queued behind its first `pinned` jobs (put ahead before
/// and not yet taken). How many went ahead; none when the ring is not one
/// to order.
fn reorder_wave(ring: &mut Ring<'_>, pinned: usize, ahead: usize, queued: impl Fn(usize) -> Queued) -> Option<usize> {
    if !ring.orderable() {
        return None;
    }
    let wave = ring.wave();
    let pinned = pinned.min(wave);
    let n = wave - pinned;
    let mut jobs = [0usize; MOST_SLOTS];
    let mut seen = [Queued { ready: false, weight: 0 }; MOST_SLOTS];
    for k in 0..n {
        jobs[k] = ring.job(pinned + k);
        seen[k] = queued(jobs[k]);
    }
    let mut order = [0u8; MOST_SLOTS];
    let went = order_wave(&seen[..n], ahead, &mut order);
    for k in 0..n {
        let slot = ring.slot(pinned + k);
        ring.slots[slot] = jobs[usize::from(order[k])];
    }
    Some(went)
}

/// The place of the job a thread back for more takes in place of the head,
/// if any: the heaviest that can start, when the head cannot or that job is
/// heavy enough and heavier than the head.
fn pick(ring: &Ring<'_>, queued: impl Fn(usize) -> Queued) -> Option<usize> {
    let head = queued(ring.job(0));
    let mut best: Option<(usize, u32)> = None;
    for k in 1..ring.count.min(ring.slots.len()) {
        let job = ring.job(k);
        if job == 0 {
            break;
        }
        let weight = queued(job).ahead_weight();
        if weight > best.map_or(0, |(_, w)| w) {
            best = Some((k, weight));
        }
    }
    let (place, weight) = best?;
    (!head.ready || (weight >= PICK_US && weight > head.weight)).then_some(place)
}

/// The job at place `k` goes to the head; the ones before it keep their order.
fn bring_to_head(ring: &mut Ring<'_>, k: usize) {
    let job = ring.job(k);
    for j in (1..=k).rev() {
        let (to, from) = (ring.slot(j), ring.slot(j - 1));
        ring.slots[to] = ring.slots[from];
    }
    let head = ring.slot(0);
    ring.slots[head] = job;
}

enum Take {
    /// One of the jobs put ahead at the wave's start.
    Ahead,
    InOrder,
    MayPick,
}

/// The count of a wave's takes, of the jobs put ahead that are not taken
/// yet, and of the jobs put ahead or picked that are still being recorded.
struct Ahead {
    takes: AtomicU32,
    granted: AtomicU32,
    running: AtomicU32,
    threads: AtomicU32,
}

impl Ahead {
    const fn new() -> Self {
        Self { takes: AtomicU32::new(0), granted: AtomicU32::new(0), running: AtomicU32::new(0), threads: AtomicU32::new(0) }
    }

    fn room(threads: u32, running: u32) -> usize {
        threads.saturating_sub(IN_ORDER).saturating_sub(running) as usize
    }

    /// A wave begins with `woken` threads: how many of its jobs may go
    /// ahead, and how many put ahead before are still at the front.
    fn hand_out(&self, woken: usize, threads: u32) -> (usize, usize) {
        let taken = self.takes.swap(0, Ordering::AcqRel);
        let threads = woken.min(threads as usize).min(MOST_THREADS as usize) as u32;
        self.threads.store(threads, Ordering::Relaxed);
        let pinned = self.granted.load(Ordering::Relaxed).saturating_sub(taken);
        self.granted.store(pinned, Ordering::Relaxed);
        let room = Self::room(threads, self.running.load(Ordering::Acquire));
        (room.min(MOST_AHEAD), pinned as usize)
    }

    fn put_ahead(&self, went: usize) {
        self.granted.fetch_add(went as u32, Ordering::Relaxed);
        self.running.fetch_add(went as u32, Ordering::AcqRel);
    }

    /// A thread takes a job with `count` queued.
    fn take(&self, count: usize) -> Take {
        let taken = self.takes.fetch_add(1, Ordering::Relaxed);
        let threads = self.threads.load(Ordering::Relaxed);
        let running = self.running.load(Ordering::Acquire);
        if taken < self.granted.load(Ordering::Relaxed) {
            Take::Ahead
        } else if count <= 1 || count > MOST_QUEUED || taken < threads || Self::room(threads, running) == 0 {
            Take::InOrder
        } else {
            Take::MayPick
        }
    }

    fn picked(&self) {
        self.running.fetch_add(1, Ordering::AcqRel);
    }

    fn finished(&self) {
        let _ = self.running.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
    }
}

/// In place of the call that records the job a recording thread took: the
/// call, timed for the job's phase, and one step above the thread's
/// priority for the lights' phase and the ray tracing structures'.
extern "system" fn run_job(job: usize, context: usize, async_context: usize) -> u64 {
    let Some(b) = BOUND.get() else { return 0 };
    let q = b.table;
    // SAFETY: the job the title's call is given.
    let phase = if job == 0 { None } else { unsafe { phase_of(job, q.phase_id) } };
    let critical = phase.is_some_and(|p| {
        let rva = p.function.wrapping_sub(b.base);
        rva == q.lighting || (rva, p.id) == q.rt_bvh
    });
    // SAFETY: this thread's own priority.
    let before = if critical { unsafe { GetThreadPriority(GetCurrentThread()) } } else { UNREAD };
    let raised = before != UNREAD && before < RAISED && unsafe { SetThreadPriority(GetCurrentThread(), RAISED) } != 0;
    // The part of a split phase this thread records; the water's second
    // part waits here for its first, outside the time kept.
    let timed = phase.map(|p| b.timed_as(&p, crate::phase_split::part_of(p.at)).0);
    let part = phase.map(|p| crate::phase_split::enter(p.at));
    let started = std::time::Instant::now();
    let result = (b.run_job)(job, context, async_context);
    let took = started.elapsed();
    if let Some(part) = part {
        crate::phase_split::leave(part);
    }
    if raised {
        // SAFETY: as above; the title's last error is kept.
        unsafe {
            let error = GetLastError();
            SetThreadPriority(GetCurrentThread(), before);
            SetLastError(error);
        }
    }
    if let Some(key) = timed
        && let Some(slot) = duration_slot(key, true)
    {
        let micros = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        DURATIONS[slot].store(smoothed(DURATIONS[slot].load(Ordering::Relaxed), micros), Ordering::Relaxed);
    }
    if RUNS_AHEAD.replace(false) {
        AHEAD.finished();
    }
    result
}

/// In place of the render thread's wake of a recording thread: the event is
/// kept until the wave is ordered ([`wave_locked`], or the end of
/// `frame_run_render_phases`).
extern "system" fn hold_wake(event: usize) -> usize {
    let Some(b) = BOUND.get() else { return 0 };
    let held = HELD_LEN.load(Ordering::Relaxed);
    if !ORDERING.load(Ordering::Acquire) || held >= MOST_HELD {
        return (b.set_event)(event);
    }
    HELD[held].store(event, Ordering::Relaxed);
    HELD_LEN.store(held + 1, Ordering::Release);
    1
}

/// Sets the wakes held. The render thread's, which alone holds any.
pub fn set_held_wakes() {
    let held = HELD_LEN.swap(0, Ordering::AcqRel);
    let Some(b) = BOUND.get().filter(|_| held > 0) else {
        return;
    };
    for slot in &HELD[..held.min(MOST_HELD)] {
        let event = slot.swap(0, Ordering::Relaxed);
        if event != 0 {
            (b.set_event)(event);
        }
    }
}

/// In place of the render thread's lock of the queue after it queued a
/// wave: the lock, then the wave ordered and its held wakes set.
extern "system" fn wave_locked(mutex: usize) -> usize {
    let Some(b) = BOUND.get() else { return 0 };
    let result = (b.queue_lock)(mutex);
    let woken = HELD_LEN.load(Ordering::Acquire);
    if ORDERING.load(Ordering::Acquire) && woken > 0 {
        let (ahead, pinned) = AHEAD.hand_out(woken, b.threads);
        if ahead != 0 {
            // SAFETY: the title's queue, under its lock, just taken.
            let mut ring = unsafe { b.ring() };
            if let Some(went) = reorder_wave(&mut ring, pinned, ahead, |job| unsafe { b.queued(job) }) {
                AHEAD.put_ahead(went);
            }
        }
        set_held_wakes();
    }
    result
}

/// In place of the call that locks the queue before a recording thread
/// takes its next job: the lock, then the job it takes at the head.
extern "system" fn take_locked(mutex: usize) -> usize {
    let Some(b) = BOUND.get() else { return 0 };
    let result = (b.queue_lock)(mutex);
    if !ORDERING.load(Ordering::Acquire) {
        return result;
    }
    // SAFETY: the title's queue, under its lock, just taken.
    let mut ring = unsafe { b.ring() };
    if ring.count == 0 || ring.job(0) == 0 {
        return result;
    }
    match AHEAD.take(ring.count) {
        Take::Ahead => RUNS_AHEAD.set(true),
        Take::InOrder => {}
        Take::MayPick => {
            if let Some(place) = pick(&ring, |job| unsafe { b.queued(job) }) {
                bring_to_head(&mut ring, place);
                AHEAD.picked();
                RUNS_AHEAD.set(true);
            }
        }
    }
    result
}

/// The function a direct call of the title's names, by offset in the image.
fn target(call: &CallSite) -> usize {
    let rel = i32::from_le_bytes([call.bytes[1], call.bytes[2], call.bytes[3], call.bytes[4]]);
    (call.rva + 5).wrapping_add_signed(rel as isize)
}

/// Places the hooks in the image at `base` for `threads` recording threads:
/// the job's call always (times, the raise); the three of the order only if
/// `order`, which says `frame_run_render_phases` is detoured and sets the
/// wakes still held at its end. Call before the title runs.
pub fn install(q: &'static JobQueue, base: usize, threads: usize, order: bool) -> Result<(), String> {
    let callees = [
        ("the call that records a job", q.record, q.run_job),
        ("the wave's queue lock", q.wave_lock, q.queue_lock),
        ("the wake of a recording thread", q.wake, q.set_event),
        ("a recording thread's queue lock", q.take_lock, q.queue_lock),
    ];
    if let Some((name, call, callee)) = callees.iter().find(|(_, call, callee)| target(call) != *callee) {
        return Err(format!("{name} at title+{:#x} calls title+{:#x}, not +{callee:#x}", call.rva, target(call)));
    }
    // SAFETY: the title's functions the calls above name.
    let bound = unsafe {
        Bound {
            base,
            queue_lock: std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(base + q.queue_lock),
            set_event: std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(base + q.set_event),
            run_job: std::mem::transmute::<usize, extern "system" fn(usize, usize, usize) -> u64>(base + q.run_job),
            table: q,
            threads: threads as u32,
        }
    };
    if BOUND.set(bound).is_err() {
        return Err("already placed".to_owned());
    }
    // SAFETY (every call below): the table is for this exact image (its
    // hash), mapped at `base`; a call's bytes are compared before they
    // change, and no title code runs yet.
    let place = |name: &str, call: &CallSite, hook: usize| {
        unsafe { larp_loader::call_site(base + call.rva, &call.bytes, hook) }.map_err(|e| format!("{name} at title+{:#x} not replaced: {e}", call.rva))
    };
    place(callees[0].0, &q.record, run_job as *const () as usize)?;
    // The job's call says the part a thread records: the split phases' parts may be made.
    crate::phase_split::activate();
    if !order {
        return Err("frame_run_render_phases is not detoured: the phases are timed and raised, in the title's order".to_owned());
    }
    // All three or none: a wake held with no lock hook to set it would wait
    // for the function's end.
    let group = [(1, wave_locked as *const () as usize), (2, hold_wake as *const () as usize), (3, take_locked as *const () as usize)];
    for (n, &(k, hook)) in group.iter().enumerate() {
        if let Err(why) = place(callees[k].0, &callees[k].1, hook) {
            for &(done, _) in group[..n].iter().rev() {
                let call = &callees[done].1;
                // SAFETY: as above; the call gets its own bytes back.
                unsafe {
                    let now = ((base + call.rva) as *const [u8; 5]).read_unaligned();
                    let _ = larp_loader::patch(base + call.rva, &now, &call.bytes);
                }
            }
            return Err(why);
        }
    }
    ORDERING.store(true, Ordering::Release);
    Ok(())
}
