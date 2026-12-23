// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The calls to the card's queues, on a thread of their own.
//!
//! `ExecuteCommandLists`, `Signal` and `Wait` are each a round through the
//! driver, and a submission sent ahead made them on the title's submit
//! thread with the submission lock held. Inside such a submission
//! ([`Section`]) they are lined up instead, and one thread makes them in
//! the order they were lined up in. Everything a call reads is prepared
//! before it is lined up: the lists are closed, the fence value is taken,
//! and the call holds the queue, the fence and the lists.
//!
//! Every call to a queue comes through here. A thread that is not lining
//! waits for the line to be empty and makes its call in place, so the
//! order of the calls is the order they were asked for in, whichever
//! thread asks. Sections are open only under the submission lock; a call
//! made under that lock is therefore behind every call lined before it
//! and ahead of every one lined after. What must see the queues as they
//! are (a present) drains the line first ([`drain`]). Tile mappings are
//! lined up as the other calls are ([`tiles`]).
//!
//! Lists of the layer's own that a submission sends ahead of its lists (its
//! texture uploads, the readback objects' bytes) need no call of their
//! own: held ([`Holding`], [`lists_held`]), they go first in the
//! submission's next call to their queue.
//!
//! Nothing waits for a fence wrongly by this: a fence reaches a value when
//! the card has run the signal, wherever the call to signal it was made
//! from, and a list, its allocator and what it names are kept until the
//! fence behind it has been reached.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence};

/// The calls the line holds at most: a thread that lines up one more waits
/// for room.
const MOST: usize = 4096;

struct State<T> {
    calls: VecDeque<T>,
    /// The thread sleeps: the next call wakes it.
    asleep: bool,
    /// Threads waiting for calls to have run (for room, or a drain).
    waiting: usize,
}

/// Calls in the order they were put, taken by one thread, with the counts
/// of those put and of those run.
struct Line<T> {
    state: Mutex<State<T>>,
    moved: Condvar,
    ran: Condvar,
    put: AtomicU64,
    done: AtomicU64,
    most: usize,
}

impl<T> Line<T> {
    const fn new(most: usize) -> Line<T> {
        Line {
            state: Mutex::new(State { calls: VecDeque::new(), asleep: false, waiting: 0 }),
            moved: Condvar::new(),
            ran: Condvar::new(),
            put: AtomicU64::new(0),
            done: AtomicU64::new(0),
            most,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(&self, call: T) {
        let mut state = self.lock();
        if state.calls.len() >= self.most {
            state.waiting += 1;
            while state.calls.len() >= self.most {
                state = self.ran.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.waiting -= 1;
        }
        state.calls.push_back(call);
        self.put.fetch_add(1, Ordering::Release);
        // The thread is told only when it sleeps: while it runs or looks
        // for more, a call costs the lock alone.
        if state.asleep {
            state.asleep = false;
            self.moved.notify_one();
        }
    }

    /// Waits until every call put so far has run.
    fn drain(&self) {
        let target = self.put.load(Ordering::Acquire);
        if self.done.load(Ordering::Acquire) >= target {
            return;
        }
        let mut state = self.lock();
        state.waiting += 1;
        while self.done.load(Ordering::Acquire) < target {
            state = self.ran.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiting -= 1;
    }

    /// The thread's: every call in the line, into `into` (emptied by the
    /// caller before; the calls it took before have run). Sleeps while the
    /// line is empty.
    fn take(&self, into: &mut Vec<T>) {
        let mut state = self.lock();
        while state.calls.is_empty() {
            state.asleep = true;
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.asleep = false;
        into.extend(state.calls.drain(..));
    }

    /// The thread's: the `n` calls it took have run.
    fn ran(&self, n: usize) {
        if n == 0 {
            return;
        }
        let state = self.lock();
        self.done.fetch_add(n as u64, Ordering::Release);
        if state.waiting > 0 {
            self.ran.notify_all();
        }
    }
}

/// A call to a queue, with what it names held.
enum Call {
    Lists { on: ID3D12CommandQueue, lists: Vec<Option<ID3D12CommandList>> },
    Signal { on: ID3D12CommandQueue, fence: ID3D12Fence, value: u64, failed: &'static str },
    Wait { on: ID3D12CommandQueue, fence: ID3D12Fence, value: u64, failed: &'static str },
    Tiles { on: ID3D12CommandQueue, map: Box<dyn FnOnce(&ID3D12CommandQueue)> },
}

// SAFETY: queues, fences and lists are free-threaded objects of the device;
// the lists are closed and only handed to a queue; a tile mapping holds
// resources and heaps, free-threaded too, and plain values ([`tiles`]).
unsafe impl Send for Call {}

impl Call {
    fn run(self) {
        match self {
            // SAFETY: closed lists of the queue's kind, as the caller of
            // [`lists`] said, held by the call.
            Call::Lists { on, lists } => unsafe { execute(&on, &lists) },
            Call::Signal { on, fence, value, failed } => {
                // SAFETY: a queue and a fence of the device.
                if let Err(e) = unsafe { signal_now(&on, &fence, value) } {
                    crate::host::fail(format_args!("{failed} ({e})"));
                }
            }
            Call::Wait { on, fence, value, failed } => {
                // SAFETY: a queue and a fence of the device.
                if let Err(e) = unsafe { wait_now(&on, &fence, value) } {
                    crate::host::fail(format_args!("{failed} ({e})"));
                }
            }
            Call::Tiles { on, map } => map(&on),
        }
    }
}

static LINE: Line<Call> = Line::new(MOST);

thread_local! {
    /// The sections this thread has open.
    static SECTIONS: Cell<u32> = const { Cell::new(0) };
    /// This is the thread that makes the calls.
    static RUNNER: Cell<bool> = const { Cell::new(false) };
}

/// While one is open on a thread, the thread's calls to the queues are
/// lined up. Opened under the submission lock only.
pub(crate) struct Section {
    open: bool,
}

impl Section {
    /// `wanted`: the calls of what follows may be made later than they are
    /// asked for. Otherwise the line is drained, and the calls that follow
    /// are made in place (unless a section is open on this thread already).
    pub(crate) fn enter(wanted: bool) -> Section {
        if wanted && !RUNNER.get() {
            started();
            SECTIONS.set(SECTIONS.get() + 1);
            Section { open: true }
        } else {
            if !lining() {
                settle();
            }
            Section { open: false }
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        if self.open {
            SECTIONS.set(SECTIONS.get().saturating_sub(1));
        }
    }
}

fn lining() -> bool {
    SECTIONS.get() > 0 && !RUNNER.get()
}

/// Waits until every call lined up so far has been made.
fn settle() {
    if !RUNNER.get() {
        LINE.drain();
    }
}

/// Waits until every call asked for so far has been made (this thread's
/// held lists sent first): before anything that reaches a queue by another
/// way than this module.
pub(crate) fn drain() {
    flush();
    settle();
}

/// Lists held by this thread for the next call to their queue, and what is
/// to be done once that call has been asked for.
struct Held {
    on: Option<ID3D12CommandQueue>,
    lists: Vec<Option<ID3D12CommandList>>,
    then: Vec<Box<dyn FnOnce()>>,
}

thread_local! {
    static HELD: RefCell<Option<Held>> = const { RefCell::new(None) };
}

/// While one is open on a thread, [`lists_held`] holds its lists for the
/// thread's next call of lists to the same queue instead of making a call
/// for them. They are sent in a call of their own before a signal on their
/// queue (what waits for the signal's value waits for them), at a
/// [`drain`], when lists for another queue are held, and when the holding
/// ends. A wait put on their queue meanwhile is ahead of them, which only
/// has them run later.
pub(crate) struct Holding {
    open: bool,
}

impl Holding {
    pub(crate) fn enter(wanted: bool) -> Holding {
        let open = wanted
            && HELD.with_borrow_mut(|held| {
                let free = held.is_none();
                if free {
                    *held = Some(Held { on: None, lists: Vec::new(), then: Vec::new() });
                }
                free
            });
        Holding { open }
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        if self.open {
            flush();
            HELD.with_borrow_mut(|held| *held = None);
        }
    }
}

/// The lists this thread holds, taken (the holding stays open); those for
/// `on` only, if a queue is given.
fn take_held(on: Option<&ID3D12CommandQueue>) -> Option<Held> {
    HELD.with_borrow_mut(|held| {
        let held = held.as_mut()?;
        if held.lists.is_empty() || on.is_some_and(|on| held.on.as_ref() != Some(on)) {
            return None;
        }
        Some(Held { on: held.on.take(), lists: std::mem::take(&mut held.lists), then: std::mem::take(&mut held.then) })
    })
}

/// Sends the lists this thread holds, in a call of their own.
fn flush() {
    if let Some(Held { on: Some(on), lists, then }) = take_held(None) {
        issue(&on, lists);
        then.into_iter().for_each(|then| then());
    }
}

/// `on.ExecuteCommandLists(lists)`, where it is made: the pass profiler is
/// told the lists go to the queue now (`crate::gpuprof::sent`), and the
/// profiler's file of the call, as of the two below (`crate::cpuprof`).
///
/// # Safety
/// As the call's: closed lists of the queue's kind.
unsafe fn execute(on: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    crate::gpuprof::sent(on, lists);
    let start = crate::cpuprof::now();
    // SAFETY: the caller's.
    unsafe { on.ExecuteCommandLists(lists) };
    crate::cpuprof::called(crate::cpuprof::LISTS, on, lists.len(), None, 0, start);
}

/// `on.Signal(fence, value)`, where it is made.
///
/// # Safety
/// As the call's: a queue and a fence of the device.
unsafe fn signal_now(on: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    let start = crate::cpuprof::now();
    // SAFETY: the caller's.
    let made = unsafe { on.Signal(fence, value) };
    crate::cpuprof::called(crate::cpuprof::SIGNAL, on, 0, Some(fence), value, start);
    made
}

/// `on.Wait(fence, value)`, where it is made.
///
/// # Safety
/// As the call's: a queue and a fence of the device.
unsafe fn wait_now(on: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    let start = crate::cpuprof::now();
    // SAFETY: the caller's.
    let made = unsafe { on.Wait(fence, value) };
    crate::cpuprof::called(crate::cpuprof::WAIT, on, 0, Some(fence), value, start);
    made
}

fn issue(on: &ID3D12CommandQueue, lists: Vec<Option<ID3D12CommandList>>) {
    if lining() {
        LINE.put(Call::Lists { on: on.clone(), lists });
    } else {
        settle();
        // SAFETY: closed lists of the queue's kind, as the callers of
        // [`lists`] and [`lists_held`] said.
        unsafe { execute(on, &lists) };
    }
}

/// `on.ExecuteCommandLists(lists)`, in its turn, behind the lists this
/// thread holds for `on` in the same call.
///
/// # Safety
/// As the call's: closed lists of the queue's kind. They are not opened
/// again, and their allocators not reset, before the fence signalled
/// behind them has been reached.
pub(crate) unsafe fn lists(on: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    crate::reflex::submit_started();
    if let Some(Held { lists: mut all, then, .. }) = take_held(Some(on)) {
        all.extend_from_slice(lists);
        issue(on, all);
        then.into_iter().for_each(|then| then());
    } else if lining() {
        LINE.put(Call::Lists { on: on.clone(), lists: lists.to_vec() });
    } else {
        settle();
        // SAFETY: the caller's.
        unsafe { execute(on, lists) };
    }
}

/// [`lists`], or under a [`Holding`] the lists held for the thread's next
/// call of lists to `on`. `then` runs once the call that carries them has
/// been asked for: from then on any thread's call to the queue is behind
/// them.
///
/// # Safety
/// As [`lists`]; and what the lists write needs no call's end before the
/// lists they go with read it.
pub(crate) unsafe fn lists_held(on: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>], then: impl FnOnce() + 'static) {
    crate::reflex::submit_started();
    let holding = HELD.with_borrow(|held| held.is_some());
    if !holding {
        // SAFETY: the caller's.
        unsafe { self::lists(on, lists) };
        then();
        return;
    }
    // (Lists for another queue: in a call of their own first.)
    if HELD.with_borrow(|held| held.as_ref().is_some_and(|h| !h.lists.is_empty() && h.on.as_ref() != Some(on))) {
        flush();
    }
    HELD.with_borrow_mut(|held| {
        if let Some(held) = held {
            held.on = Some(on.clone());
            held.lists.extend_from_slice(lists);
            held.then.push(Box::new(then));
        }
    });
}

/// `on.Signal(fence, value)`, in its turn. A signal that fails when it is
/// made later ends the process with `failed`, as its callers do with the
/// error that comes back when it is made in place.
///
/// # Safety
/// As the call's: a queue and a fence of the device.
pub(crate) unsafe fn signal(
    on: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    failed: &'static str,
) -> windows::core::Result<()> {
    // (What waits for the value waits for the lists held for the queue.)
    if let Some(Held { lists, then, .. }) = take_held(Some(on)) {
        issue(on, lists);
        then.into_iter().for_each(|then| then());
    }
    if lining() {
        LINE.put(Call::Signal { on: on.clone(), fence: fence.clone(), value, failed });
        return Ok(());
    }
    settle();
    // SAFETY: the caller's.
    unsafe { signal_now(on, fence, value) }
}

/// `on.Wait(fence, value)`, in its turn; a failure as [`signal`]'s.
///
/// # Safety
/// As the call's: a queue and a fence of the device.
pub(crate) unsafe fn wait(
    on: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    failed: &'static str,
) -> windows::core::Result<()> {
    if lining() {
        LINE.put(Call::Wait { on: on.clone(), fence: fence.clone(), value, failed });
        return Ok(());
    }
    settle();
    // SAFETY: the caller's.
    unsafe { wait_now(on, fence, value) }
}

/// `map`, which updates tile mappings on the queue it is given, in its turn
/// on `on`, behind the lists this thread holds for `on`.
///
/// # Safety
/// `map` may run on another thread: it holds what it names, nothing but
/// objects of the device and plain values.
pub(crate) unsafe fn tiles(on: &ID3D12CommandQueue, map: impl FnOnce(&ID3D12CommandQueue) + 'static) {
    if let Some(Held { lists, then, .. }) = take_held(Some(on)) {
        issue(on, lists);
        then.into_iter().for_each(|then| then());
    }
    if lining() {
        LINE.put(Call::Tiles { on: on.clone(), map: Box::new(map) });
    } else {
        settle();
        map(on);
    }
}

fn started() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-card-calls".into()).spawn(run_line) {
            crate::host::fail(format_args!("no thread to make the submissions' calls to the card's queues: {e}"));
        }
    });
}

fn run_line() {
    RUNNER.set(true);
    // A submission's lists reach the card when this thread has run: it is
    // on the frame's path, as the threads that land flights are.
    crate::host::frame_priority();
    crate::host::priority::enter();
    let mut batch: Vec<Call> = Vec::with_capacity(64);
    loop {
        LINE.take(&mut batch);
        let n = batch.len();
        for call in batch.drain(..) {
            call.run();
        }
        LINE.ran(n);
    }
}
