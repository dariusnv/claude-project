// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! What the flights in the air may write, as the recording threads read
//! it without a lock (`crate::host`'s `flights_write` and
//! `flights_write_only`, asked at every constant view).
//!
//! The ranges are few. A copy of them is kept in atomics behind a
//! sequence number: the one writer (under the line's lock and `IN_AIR`'s)
//! makes the number odd, stores, and makes it even; a reader that finds
//! the same even number before and after its loads has a consistent copy.
//! A reader that does not get one in a few tries, or finds more ranges
//! than are kept here, gets `None` and reads `IN_AIR` under its lock.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The ranges kept; with more, only their bounds are.
const KEPT: usize = 32;
/// The times a reader tries for a consistent copy.
const TRIES: usize = 4;

/// Whether `[from, to)` meets one of `written` (sorted, apart).
pub(crate) fn written_meets(written: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let i = written.partition_point(|r| r.1 <= from);
    i < written.len() && written[i].0 < to
}

/// Whether every range of `by_copy` (owner, from, to) that meets
/// `[from, to)` is `owner`'s.
pub(crate) fn copies_only(by_copy: &[(usize, usize, usize)], owner: usize, from: usize, to: usize) -> bool {
    by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).all(|&(o, _, _)| o == owner)
}

pub(crate) struct Published {
    seq: AtomicU64,
    written_len: AtomicUsize,
    written: [[AtomicUsize; 2]; KEPT],
    copies_len: AtomicUsize,
    copies: [[AtomicUsize; 3]; KEPT],
    /// The lowest start and the highest end (`usize::MAX` and 0 with none).
    written_bounds: [AtomicUsize; 2],
    copies_bounds: [AtomicUsize; 2],
}

impl Published {
    pub(crate) const fn new() -> Published {
        Published {
            seq: AtomicU64::new(0),
            written_len: AtomicUsize::new(0),
            written: [const { [const { AtomicUsize::new(0) }; 2] }; KEPT],
            copies_len: AtomicUsize::new(0),
            copies: [const { [const { AtomicUsize::new(0) }; 3] }; KEPT],
            written_bounds: [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)],
            copies_bounds: [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)],
        }
    }

    /// The ranges are these now. One writer at a time.
    pub(crate) fn publish(&self, written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::SeqCst);
        let bounds = |ranges: &mut dyn Iterator<Item = (usize, usize)>| {
            ranges.fold((usize::MAX, 0), |(low, high), (a, b)| (low.min(a), high.max(b)))
        };
        let (low, high) = bounds(&mut written.iter().copied());
        self.written_bounds[0].store(low, Ordering::Relaxed);
        self.written_bounds[1].store(high, Ordering::Relaxed);
        let (low, high) = bounds(&mut by_copy.iter().map(|&(_, a, b)| (a, b)));
        self.copies_bounds[0].store(low, Ordering::Relaxed);
        self.copies_bounds[1].store(high, Ordering::Relaxed);
        if written.len() <= KEPT {
            for (cell, &(a, b)) in self.written.iter().zip(written) {
                cell[0].store(a, Ordering::Relaxed);
                cell[1].store(b, Ordering::Relaxed);
            }
            self.written_len.store(written.len(), Ordering::Relaxed);
        } else {
            self.written_len.store(usize::MAX, Ordering::Relaxed);
        }
        if by_copy.len() <= KEPT {
            for (cell, &(o, a, b)) in self.copies.iter().zip(by_copy) {
                cell[0].store(o, Ordering::Relaxed);
                cell[1].store(a, Ordering::Relaxed);
                cell[2].store(b, Ordering::Relaxed);
            }
            self.copies_len.store(by_copy.len(), Ordering::Relaxed);
        } else {
            self.copies_len.store(usize::MAX, Ordering::Relaxed);
        }
        self.seq.store(seq.wrapping_add(2), Ordering::SeqCst);
    }

    fn consistent<T>(&self, mut read: impl FnMut() -> T) -> Option<T> {
        for _ in 0..TRIES {
            let before = self.seq.load(Ordering::SeqCst);
            if before & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let copy = read();
            if self.seq.load(Ordering::SeqCst) == before {
                return Some(copy);
            }
        }
        None
    }

    /// [`written_meets`] of the published ranges, if it can be told here.
    pub(crate) fn written_meets(&self, from: usize, to: usize) -> Option<bool> {
        let mut ranges = [(0usize, 0usize); KEPT];
        let (low, high, len) = self.consistent(|| {
            let (low, high) =
                (self.written_bounds[0].load(Ordering::Relaxed), self.written_bounds[1].load(Ordering::Relaxed));
            let len = self.written_len.load(Ordering::Relaxed);
            if to > low && from < high && len <= KEPT {
                for (range, cell) in ranges.iter_mut().zip(&self.written).take(len) {
                    *range = (cell[0].load(Ordering::Relaxed), cell[1].load(Ordering::Relaxed));
                }
            }
            (low, high, len)
        })?;
        if to <= low || from >= high {
            return Some(false);
        }
        (len <= KEPT).then(|| written_meets(&ranges[..len], from, to))
    }

    /// [`copies_only`] of the published ranges, if it can be told here.
    pub(crate) fn copies_only(&self, owner: usize, from: usize, to: usize) -> Option<bool> {
        let mut ranges = [(0usize, 0usize, 0usize); KEPT];
        let (low, high, len) = self.consistent(|| {
            let (low, high) =
                (self.copies_bounds[0].load(Ordering::Relaxed), self.copies_bounds[1].load(Ordering::Relaxed));
            let len = self.copies_len.load(Ordering::Relaxed);
            if to > low && from < high && len <= KEPT {
                for (range, cell) in ranges.iter_mut().zip(&self.copies).take(len) {
                    *range = (
                        cell[0].load(Ordering::Relaxed),
                        cell[1].load(Ordering::Relaxed),
                        cell[2].load(Ordering::Relaxed),
                    );
                }
            }
            (low, high, len)
        })?;
        if to <= low || from >= high {
            return Some(true);
        }
        (len <= KEPT).then(|| copies_only(&ranges[..len], owner, from, to))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_ranges_answer_as_the_lists_do() {
        let p = Published::new();
        assert_eq!(p.written_meets(0, usize::MAX), Some(false));
        assert_eq!(p.copies_only(1, 0, usize::MAX), Some(true));
        let written = [(10, 20), (40, 50)];
        let by_copy = [(1, 10, 20), (2, 40, 50)];
        p.publish(&written, &by_copy);
        for (from, to) in [(0, 10), (0, 11), (19, 20), (20, 40), (39, 41), (50, 60), (0, 100)] {
            assert_eq!(p.written_meets(from, to), Some(written_meets(&written, from, to)), "{from}..{to}");
            for owner in [1, 2] {
                assert_eq!(p.copies_only(owner, from, to), Some(copies_only(&by_copy, owner, from, to)));
            }
        }
    }

    #[test]
    fn more_ranges_than_are_kept_are_left_to_the_lock_inside_their_bounds() {
        let p = Published::new();
        let written: Vec<(usize, usize)> = (0..KEPT + 1).map(|i| (100 + i * 10, 105 + i * 10)).collect();
        p.publish(&written, &[]);
        assert_eq!(p.written_meets(0, 100), Some(false));
        assert_eq!(p.written_meets(100, 101), None);
        p.publish(&written[..2], &[]);
        assert_eq!(p.written_meets(100, 101), Some(true));
        assert_eq!(p.written_meets(105, 110), Some(false));
    }
}
