// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A view heap's buffer-view pass (`crate::draw`'s `heap_buffers`) against
//! the lists of its frame that do not run it.
//!
//! The pass runs once a frame, on the first list of the frame that needs
//! it, and that list carries its refreshes. The frame's other lists are
//! recorded on other threads at the same time. Two things followed from
//! marking the frame as passed where the pass began: a list that came
//! while it ran could be recorded and submitted before the pass had picked
//! the heap's views, and a list that came after it could be submitted
//! ahead of the pass's own list, and read host copies the pass had not
//! brought up to date yet.
//!
//! Here a frame counts as passed when its pass has ended. A list that
//! comes while it runs is recorded at once and its submission waits for
//! the pass's end ([`HeapPass::wait_passed`]); and a submission whose
//! lists relied on a pass whose own list has not been submitted takes the
//! pass's refreshes itself ([`ahead`]).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::host::HostList;

/// What a pass refreshes: per host copy, the address and length its picked
/// views cover.
pub(crate) type Spans = Arc<[(Arc<crate::shadow::Shadow>, u64, u64)]>;

/// How long a submission waits for a pass its lists skipped.
const WAIT_LIMIT: Duration = Duration::from_secs(2);
/// The passes whose refreshes are kept for the lists that relied on them.
const KEPT: usize = 8;

/// A frame's stamp: its number plus one, so that 0 is "none".
pub(crate) fn stamp_of(frame: u64) -> u64 {
    frame.saturating_add(1)
}

/// A pass that has ended, until its own list is submitted.
struct Post {
    stamp: u64,
    refreshes: Option<Spans>,
    /// Its own list was submitted: the refreshes are on the card's queue.
    sent: bool,
    /// A submission ahead of its list took the refreshes.
    claimed: bool,
}

#[derive(Default)]
struct State {
    /// The newest stamp whose pass has ended.
    passed: u64,
    /// The newest stamp a list took the pass of.
    claimed: u64,
    /// Ended passes, by rising stamp.
    posts: VecDeque<Post>,
    /// The newest stamp whose post was dropped from `posts`.
    dropped: u64,
}

/// One view heap's passes (`HostHeap::pass`).
#[derive(Default)]
pub(crate) struct HeapPass {
    state: Mutex<State>,
    moved: Condvar,
}

/// What a list that needs the frame's pass finds.
pub(crate) enum Entry<'a> {
    /// It runs the pass.
    Run(Turn<'a>),
    /// The pass has ended.
    Passed,
    /// Another list's thread is in the pass: the list's submission waits
    /// for the pass of this stamp.
    Due(u64),
}

/// The pass of one frame, taken by a list.
pub(crate) struct Turn<'a> {
    pass: &'a HeapPass,
    stamp: u64,
    done: bool,
}

/// What a list has to do with one heap's passes (`HostList::heap_pass`),
/// each a stamp, 0 for none.
pub(crate) struct Mark {
    pub(crate) pass: Arc<HeapPass>,
    /// It was recorded while this pass ran.
    pub(crate) due: u64,
    /// It left the pass to another list.
    pub(crate) relied: u64,
    /// It ran this pass and carries its refreshes.
    pub(crate) ran: u64,
}

/// One list of a submission against one heap's passes.
#[derive(Clone, Copy, Default)]
struct Marks {
    relied: u64,
    ran: u64,
    /// Its host list is run by this submission.
    fresh: bool,
}

impl HeapPass {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A list that needs the pass of `frame`.
    pub(crate) fn enter(&self, frame: u64) -> Entry<'_> {
        let stamp = stamp_of(frame);
        let mut s = self.lock();
        if s.passed >= stamp {
            return Entry::Passed;
        }
        if s.claimed >= stamp {
            return Entry::Due(stamp);
        }
        s.claimed = stamp;
        Entry::Run(Turn { pass: self, stamp, done: false })
    }

    /// Waits for the end of the pass of `stamp`, which a list of the
    /// caller's was recorded beside: false if it was given up or is not
    /// over within [`WAIT_LIMIT`].
    pub(crate) fn wait_passed(&self, stamp: u64) -> bool {
        let mut s = self.lock();
        let until = Instant::now() + WAIT_LIMIT;
        loop {
            if s.passed >= stamp {
                return true;
            }
            // The list that took it left without ending it.
            if s.claimed < stamp {
                return false;
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        stamp,
                        "a submission waited {} ms for the heap pass its lists skipped, and goes without it (said once)",
                        WAIT_LIMIT.as_millis()
                    );
                });
                return false;
            }
            s = self.moved.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// The submission's lists against this heap's passes: the refreshes of
    /// the passes they relied on whose own list is not submitted yet and
    /// that no earlier submission took, and the list of `marks` that is to
    /// carry them.
    fn meet(&self, marks: &[Marks]) -> (Vec<Spans>, Option<usize>) {
        let mut s = self.lock();
        let mut claimed = Vec::new();
        let ran = marks.iter().map(|m| m.ran).max().unwrap_or(0);
        for stamp in marks.iter().map(|m| m.ran).filter(|&s| s != 0) {
            if let Some(post) = s.posts.iter_mut().find(|p| p.stamp == stamp) {
                post.sent = true;
                post.refreshes = None;
            }
        }
        let Some(carrier) = marks.iter().position(|m| m.fresh) else {
            return (claimed, None);
        };
        let mut relied: Vec<u64> = marks.iter().map(|m| m.relied).filter(|&s| s != 0).collect();
        relied.sort_unstable();
        relied.dedup();
        let mut seen = None;
        for stamp in relied {
            if stamp <= s.dropped {
                continue;
            }
            // The pass relied on, or the first after it: its refreshes
            // cover the earlier one's.
            let Some(i) = s.posts.iter().position(|p| p.stamp >= stamp) else {
                continue;
            };
            if seen == Some(i) {
                continue;
            }
            seen = Some(i);
            let post = &mut s.posts[i];
            if post.sent || post.claimed || ran >= post.stamp {
                continue;
            }
            if let Some(refreshes) = &post.refreshes {
                claimed.push(refreshes.clone());
                post.claimed = true;
            }
        }
        (claimed, Some(carrier))
    }
}

impl Turn<'_> {
    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    /// The pass has ended, and `refreshes` are what its list carries.
    pub(crate) fn done(mut self, refreshes: &Spans) {
        self.done = true;
        let mut s = self.pass.lock();
        let post = Post { stamp: self.stamp, refreshes: Some(refreshes.clone()), sent: false, claimed: false };
        match s.posts.iter().position(|p| p.stamp >= self.stamp) {
            Some(i) if s.posts[i].stamp == self.stamp => s.posts[i] = post,
            Some(i) => s.posts.insert(i, post),
            None => s.posts.push_back(post),
        }
        while s.posts.len() > KEPT {
            if let Some(old) = s.posts.pop_front() {
                s.dropped = s.dropped.max(old.stamp);
            }
        }
        s.passed = s.passed.max(self.stamp);
        drop(s);
        self.pass.moved.notify_all();
    }
}

impl Drop for Turn<'_> {
    /// Left without ending: the frame's next list takes the pass, and the
    /// submissions that wait for this one go on.
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let mut s = self.pass.lock();
        if s.claimed == self.stamp {
            s.claimed = s.passed;
        }
        drop(s);
        self.pass.moved.notify_all();
    }
}

/// Before a submission of `runs` is prepared, with no lock held: waits for
/// the passes its lists were recorded beside.
pub(crate) fn wait(runs: &[&HostList]) {
    for list in runs {
        let mut due = Vec::new();
        list.heap_pass_marks(|m| {
            if m.due != 0 {
                due.push((m.pass.clone(), m.due));
            }
        });
        for (pass, stamp) in due {
            pass.wait_passed(stamp);
        }
    }
}

/// In a submission of `runs`, before its lists' refreshes are looked at:
/// the refreshes of the passes its lists relied on, whose own lists come
/// later, are put on the first of `runs` that is run.
pub(crate) fn ahead(runs: &[&HostList]) {
    let mut passes: Vec<Arc<HeapPass>> = Vec::new();
    for list in runs {
        list.heap_pass_marks(|m| {
            if !passes.iter().any(|p| Arc::ptr_eq(p, &m.pass)) {
                passes.push(m.pass.clone());
            }
        });
    }
    for pass in passes {
        let marks: Vec<Marks> = runs
            .iter()
            .map(|list| {
                let mut marks = Marks { fresh: list.fresh(), ..Marks::default() };
                list.heap_pass_marks(|m| {
                    if Arc::ptr_eq(&m.pass, &pass) {
                        marks.relied = m.relied;
                        marks.ran = m.ran;
                    }
                });
                marks
            })
            .collect();
        let (claimed, carrier) = pass.meet(&marks);
        if let Some(at) = carrier {
            for refreshes in &claimed {
                runs[at].defer_heap_refreshes(refreshes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans() -> Spans {
        Arc::from(Vec::new())
    }

    #[test]
    fn a_list_beside_the_pass_is_due_and_one_after_it_has_passed() {
        let pass = HeapPass::default();
        let Entry::Run(turn) = pass.enter(4) else { panic!("the first list runs the pass") };
        assert!(matches!(pass.enter(4), Entry::Due(5)));
        turn.done(&spans());
        assert!(matches!(pass.enter(4), Entry::Passed));
        assert!(matches!(pass.enter(3), Entry::Passed));
        assert!(pass.wait_passed(5));
        assert!(matches!(pass.enter(5), Entry::Run(_)));
    }

    #[test]
    fn a_pass_given_up_is_taken_by_the_next_list() {
        let pass = HeapPass::default();
        let Entry::Run(turn) = pass.enter(1) else { panic!() };
        drop(turn);
        assert!(!pass.wait_passed(2));
        assert!(matches!(pass.enter(1), Entry::Run(_)));
    }

    #[test]
    fn refreshes_are_claimed_once_and_not_after_the_pass_list_went() {
        let pass = HeapPass::default();
        let Entry::Run(turn) = pass.enter(1) else { panic!() };
        let stamp = turn.stamp();
        turn.done(&spans());
        let relied = [Marks { relied: stamp, ran: 0, fresh: true }];
        let (claimed, carrier) = pass.meet(&relied);
        assert_eq!((claimed.len(), carrier), (1, Some(0)));
        assert_eq!(pass.meet(&relied).0.len(), 0);

        let Entry::Run(turn) = pass.enter(2) else { panic!() };
        let stamp = turn.stamp();
        turn.done(&spans());
        // The pass's own list in the same submission, or in an earlier one.
        let both = [Marks { relied: stamp, ran: 0, fresh: true }, Marks { relied: 0, ran: stamp, fresh: true }];
        assert_eq!(pass.meet(&both).0.len(), 0);
        assert_eq!(pass.meet(&both[..1]).0.len(), 0);
    }
}
