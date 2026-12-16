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
//! are (a present, tile mappings) drains the line first ([`drain`]).
//!
//! Nothing waits for a fence wrongly by this: a fence reaches a value when
//! the card has run the signal, wherever the call to signal it was made
//! from, and a list, its allocator and what it names are kept until the
//! fence behind it has been reached.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence};

/// The calls the line holds at most: a thread that lines up one more waits
/// for room.
const MOST: usize = 4096;
/// How long the thread looks for the next call before it sleeps.
const SPIN: Duration = Duration::from_micros(15);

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
    /// caller before; the calls it took before have run). Looks for `spin`
    /// before it sleeps.
    fn take(&self, into: &mut Vec<T>, spin: Duration) {
        let taken = self.done.load(Ordering::Acquire);
        if self.put.load(Ordering::Acquire) <= taken && !spin.is_zero() {
            let until = Instant::now() + spin;
            while self.put.load(Ordering::Acquire) <= taken && Instant::now() < until {
                std::hint::spin_loop();
            }
        }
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
}

// SAFETY: queues, fences and lists are free-threaded objects of the device;
// the lists are closed and only handed to a queue.
unsafe impl Send for Call {}

impl Call {
    fn run(self) {
        match self {
            // SAFETY: closed lists of the queue's kind, as the caller of
            // [`lists`] said, held by the call.
            Call::Lists { on, lists } => unsafe { on.ExecuteCommandLists(&lists) },
            Call::Signal { on, fence, value, failed } => {
                // SAFETY: a queue and a fence of the device.
                if let Err(e) = unsafe { on.Signal(&fence, value) } {
                    crate::host::fail(format_args!("{failed} ({e})"));
                }
            }
            Call::Wait { on, fence, value, failed } => {
                // SAFETY: a queue and a fence of the device.
                if let Err(e) = unsafe { on.Wait(&fence, value) } {
                    crate::host::fail(format_args!("{failed} ({e})"));
                }
            }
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
                drain();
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

/// Waits until every call lined up so far has been made: before anything
/// that reaches a queue by another way than this module.
pub(crate) fn drain() {
    if !RUNNER.get() {
        LINE.drain();
    }
}

/// `on.ExecuteCommandLists(lists)`, in its turn.
///
/// # Safety
/// As the call's: closed lists of the queue's kind. They are not opened
/// again, and their allocators not reset, before the fence signalled
/// behind them has been reached.
pub(crate) unsafe fn lists(on: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    if lining() {
        LINE.put(Call::Lists { on: on.clone(), lists: lists.to_vec() });
    } else {
        drain();
        // SAFETY: the caller's.
        unsafe { on.ExecuteCommandLists(lists) };
    }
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
    if lining() {
        LINE.put(Call::Signal { on: on.clone(), fence: fence.clone(), value, failed });
        return Ok(());
    }
    drain();
    // SAFETY: the caller's.
    unsafe { on.Signal(fence, value) }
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
    drain();
    // SAFETY: the caller's.
    unsafe { on.Wait(fence, value) }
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
    let mut batch: Vec<Call> = Vec::with_capacity(64);
    loop {
        LINE.take(&mut batch, SPIN);
        let n = batch.len();
        for call in batch.drain(..) {
            call.run();
        }
        LINE.ran(n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn calls_run_in_the_order_put_and_a_drain_waits_for_them() {
        let line: Arc<Line<u32>> = Arc::new(Line::new(4));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let runner = {
            let (line, seen) = (line.clone(), seen.clone());
            std::thread::spawn(move || {
                let mut batch = Vec::new();
                let mut ran = 0;
                while ran < 100 {
                    line.take(&mut batch, Duration::from_micros(15));
                    let n = batch.len();
                    // (Slow, so that the line fills and `put` waits for room.)
                    std::thread::sleep(Duration::from_micros(200));
                    seen.lock().unwrap().extend(batch.drain(..));
                    line.ran(n);
                    ran += n;
                }
            })
        };
        for i in 0..100 {
            line.put(i);
            if i % 17 == 0 {
                line.drain();
                assert_eq!(seen.lock().unwrap().len(), i as usize + 1);
            }
        }
        line.drain();
        assert_eq!(*seen.lock().unwrap(), (0..100).collect::<Vec<_>>());
        runner.join().unwrap();
    }
}
