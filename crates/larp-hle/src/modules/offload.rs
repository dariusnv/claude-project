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
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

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

    /// Waits until fewer than `most` commands are in flight (none, for 0),
    /// saying so once if that takes 5 s.
    pub(super) fn wait_below(&self, most: usize, what: &str) {
        let mut s = lock(&self.state);
        let full = |s: &JobsState<J>| if most == 0 { s.in_flight > 0 } else { s.in_flight >= most };
        let begun = Instant::now();
        let mut warned = false;
        while full(&s) {
            s = self.done.wait_timeout(s, Duration::from_millis(500)).unwrap_or_else(|e| e.into_inner()).0;
            if !warned && begun.elapsed() >= Duration::from_secs(5) {
                warned = true;
                tracing::error!(in_flight = s.in_flight, "audio offload: {what} still waits after 5 s");
            }
        }
    }
}

/// The threads that run streams' commands: one for every `per` logical
/// processors, at most `most`, started with the first stream.
pub(super) struct Pool {
    name: &'static str,
    per: usize,
    most: usize,
    ready: Mutex<VecDeque<Arc<dyn Lane>>>,
    wake: Condvar,
    started: OnceLock<usize>,
}

impl Pool {
    pub(super) const fn new(name: &'static str, per: usize, most: usize) -> Self {
        Self { name, per, most, ready: Mutex::new(VecDeque::new()), wake: Condvar::new(), started: OnceLock::new() }
    }

    /// Has a thread run `lane`'s commands; false if the pool has no thread
    /// (said in the log), and the caller runs them itself.
    pub(super) fn schedule(&'static self, lane: Arc<dyn Lane>) -> bool {
        if self.start() == 0 {
            return false;
        }
        lock(&self.ready).push_back(lane);
        self.wake.notify_one();
        true
    }

    fn start(&'static self) -> usize {
        *self.started.get_or_init(|| {
            let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
            let threads = (logical / self.per.max(1)).clamp(1, self.most.max(1));
            let mut started = 0;
            for i in 0..threads {
                let spawned = std::thread::Builder::new()
                    .name(format!("larp {} {i}", self.name))
                    .spawn(move || self.work());
                match spawned {
                    Ok(_) => started += 1,
                    Err(e) => tracing::warn!(pool = self.name, "audio offload: a thread not started ({e})"),
                }
            }
            if started == 0 {
                tracing::error!(pool = self.name, "audio offload: no thread; its work stays on the title's threads");
            }
            started
        })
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
