// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A batch of buffer copies cut into pieces that share no destination
//! byte, each piece holding the bytes of the last copy that wrote it: the
//! pieces need no order among them, and no byte a later copy overwrites is
//! sent.

use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Place {
    pub(super) to: usize,
    pub(super) at: u64,
    pub(super) from: usize,
    pub(super) offset: u64,
    pub(super) len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) copy: u32,
    pub(super) skip: u64,
    pub(super) len: u64,
}

#[derive(Clone, Copy)]
struct End {
    to: usize,
    at: u64,
    copy: u32,
    begins: bool,
}

pub(super) struct Planner {
    ends: Vec<End>,
    open: BinaryHeap<u32>,
    live: Vec<bool>,
}

const KEPT_ENDS: usize = 1 << 16;

impl Planner {
    pub(super) const fn new() -> Planner {
        Planner { ends: Vec::new(), open: BinaryHeap::new(), live: Vec::new() }
    }

    pub(super) fn plan(&mut self, places: &[Place], out: &mut Vec<Piece>) {
        out.clear();
        self.ends.clear();
        for (i, p) in places.iter().enumerate() {
            if p.len == 0 {
                continue;
            }
            let copy = i as u32;
            self.ends.push(End { to: p.to, at: p.at, copy, begins: true });
            self.ends.push(End { to: p.to, at: p.at.saturating_add(p.len), copy, begins: false });
        }
        self.ends.sort_unstable_by_key(|e| (e.to, e.at));
        self.live.clear();
        self.live.resize(places.len(), false);
        self.open.clear();
        let mut i = 0;
        while i < self.ends.len() {
            let (to, at) = (self.ends[i].to, self.ends[i].at);
            while let Some(&e) = self.ends.get(i)
                && e.to == to
                && e.at == at
            {
                self.live[e.copy as usize] = e.begins;
                if e.begins {
                    self.open.push(e.copy);
                }
                i += 1;
            }
            while let Some(&top) = self.open.peek()
                && !self.live[top as usize]
            {
                self.open.pop();
            }
            if let (Some(&top), Some(next)) = (self.open.peek(), self.ends.get(i)) {
                debug_assert!(next.to == to && next.at > at);
                add(out, places, top, at, next.at);
            }
        }
        if self.ends.capacity() > KEPT_ENDS {
            self.ends = Vec::new();
            self.open = BinaryHeap::new();
            self.live = Vec::new();
        }
    }
}

impl Default for Planner {
    fn default() -> Self {
        Planner::new()
    }
}

fn add(out: &mut Vec<Piece>, places: &[Place], copy: u32, from: u64, to: u64) {
    let p = &places[copy as usize];
    let skip = from - p.at;
    if let Some(last) = out.last_mut() {
        let q = &places[last.copy as usize];
        let reach = last.skip + last.len;
        if q.to == p.to && q.from == p.from && q.at + reach == from && q.offset + reach == p.offset + skip {
            last.len += to - from;
            return;
        }
    }
    out.push(Piece { copy, skip, len: to - from });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn later_copy_owns_the_shared_bytes() {
        let places = [
            Place { to: 1, at: 0, from: 7, offset: 100, len: 16 },
            Place { to: 1, at: 8, from: 7, offset: 200, len: 16 },
            Place { to: 1, at: 4, from: 8, offset: 0, len: 2 },
            Place { to: 2, at: 0, from: 7, offset: 0, len: 4 },
        ];
        let mut out = Vec::new();
        Planner::new().plan(&places, &mut out);
        assert_eq!(
            out,
            [
                Piece { copy: 0, skip: 0, len: 4 },
                Piece { copy: 2, skip: 0, len: 2 },
                Piece { copy: 0, skip: 6, len: 2 },
                Piece { copy: 1, skip: 0, len: 16 },
                Piece { copy: 3, skip: 0, len: 4 },
            ]
        );
    }
}
