// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Audio work taken off the title's threads: a stream's commands (the DSP's
//! blocks, `super::dsp`; the decoder's packets, `super::apu`) wait in the
//! stream's own queue ([`Jobs`]) and a small pool of threads ([`Pool`])
//! runs them, one stream's in order and never two of one stream at once.
//! The title's submitting thread only queues; the command completes later,
//! as on the console's coprocessor.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46,
//! `crates/kelvaroq-hle/src/modules/media/offload.rs`, with its switches
//! (on by default there) fixed on. The pool's threads are audio threads like
//! the XMA decoder: time critical in the host's "Pro Audio" task
//! (`super::realtime`).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A stream whose queued commands a pool thread runs.
pub(super) trait Lane: Send + Sync + 'static {
    /// Runs the stream's next command; true if it has more waiting.
    fn run_one(&self) -> bool;
}

/// One stream's commands not yet done.
pub(super) struct Jobs<J> {
    state: Mutex<JobsState<J>>,
    done: Condvar,
}

struct JobsState<J> {
    waiting: VecDeque<J>,
    /// Queued and not finished: waiting, or running.
    in_flight: usize,
    /// The stream is in its pool's queue or on one of its threads.
    scheduled: bool,
}

impl<J> Default for Jobs<J> {
    fn default() -> Self {
        Self {
            state: Mutex::new(JobsState { waiting: VecDeque::new(), in_flight: 0, scheduled: false }),
            done: Condvar::new(),
        }
    }
}

impl<J> Jobs<J> {
    /// Queues `job`; true if the stream must be given to its pool (it was
    /// not there).
    pub(super) fn push(&self, job: J) -> bool {
        let mut s = lock(&self.state);
        s.waiting.push_back(job);
        s.in_flight += 1;
        !std::mem::replace(&mut s.scheduled, true)
    }

    pub(super) fn pop(&self) -> Option<J> {
        lock(&self.state).waiting.pop_front()
    }

    /// One command is done; true if more wait (the stream stays with its
    /// pool).
    pub(super) fn finish(&self) -> bool {
        let mut s = lock(&self.state);
        s.in_flight = s.in_flight.saturating_sub(1);
        let more = !s.waiting.is_empty();
        s.scheduled = more;
        drop(s);
        self.done.notify_all();
        more
    }

    /// Waits until fewer than `most` commands are in flight (none, for 0).
    pub(super) fn wait_below(&self, most: usize) {
        let s = lock(&self.state);
        let full = |s: &mut JobsState<J>| if most == 0 { s.in_flight > 0 } else { s.in_flight >= most };
        drop(self.done.wait_while(s, full).unwrap_or_else(|e| e.into_inner()));
    }
}

/// The threads that run streams' commands, `threads` of them, started with
/// the first stream.
pub(super) struct Pool {
    name: &'static str,
    threads: usize,
    ready: Mutex<VecDeque<Arc<dyn Lane>>>,
    wake: Condvar,
    started: Once,
}

impl Pool {
    pub(super) const fn new(name: &'static str, threads: usize) -> Self {
        Self { name, threads, ready: Mutex::new(VecDeque::new()), wake: Condvar::new(), started: Once::new() }
    }

    /// Has a thread run `lane`'s commands.
    pub(super) fn schedule(&'static self, lane: Arc<dyn Lane>) {
        self.started.call_once(|| {
            for i in 0..self.threads {
                std::thread::Builder::new()
                    .name(format!("larp {} {i}", self.name))
                    .spawn(move || self.work())
                    .expect("audio offload: a pool thread");
            }
        });
        lock(&self.ready).push_back(lane);
        self.wake.notify_one();
    }

    fn work(&'static self) {
        let mut task = super::realtime::decoder(self.name);
        super::audio::flush_denormals();
        loop {
            let lane = {
                let mut ready = lock(&self.ready);
                loop {
                    if let Some(lane) = ready.pop_front() {
                        break lane;
                    }
                    ready = self.wake.wait(ready).unwrap_or_else(|e| e.into_inner());
                }
            };
            task.retry();
            if lane.run_one() {
                lock(&self.ready).push_back(lane);
                self.wake.notify_one();
            }
        }
    }
}
