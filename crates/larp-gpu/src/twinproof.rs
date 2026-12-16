// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! What a list knows about a depth texture and its colour twin: that a
//! copy it recorded made a range of the two equal, and that nothing it
//! recorded since can have changed either (`HostList::twin_copy`). The
//! title takes a depth texture into unordered access and out again around
//! passes that often write nothing between two such barriers; the copy
//! for the second is then left out, or cut to the part the first did not
//! cover.

use crate::barriers::WHOLE;

/// Mips or slices, from `start` up to `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    start: u32,
    end: u32,
}

impl Run {
    fn upto(count: u32) -> Self {
        Self { start: 0, end: count }
    }

    fn single(at: u32) -> Self {
        Self { start: at, end: at + 1 }
    }

    fn within(start: u32, count: u32, limit: u32) -> Option<Self> {
        let end = start.checked_add(count)?;
        (count > 0 && end <= limit).then_some(Self { start, end })
    }

    fn count(self) -> u32 {
        self.end - self.start
    }

    fn holds(self, inner: Self) -> bool {
        self.start <= inner.start && inner.end <= self.end
    }

    /// With `more`, which reaches past one end of it and touches it: both
    /// together, and the part of `more` past that end.
    fn grown_by(self, more: Self) -> Option<(Self, Self)> {
        let touches = more.start <= self.end && self.start <= more.end;
        match (more.start < self.start, self.end < more.end) {
            (false, true) if touches => Some((Self { end: more.end, ..self }, Self { start: self.end, end: more.end })),
            (true, false) if touches => Some((Self { start: more.start, ..self }, Self { start: more.start, end: self.start })),
            _ => None,
        }
    }
}

/// A depth texture and its twin (their interface pointers) hold the same
/// in these mips and slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Proof {
    pair: (usize, usize),
    mips: Run,
    slices: Run,
}

impl Proof {
    /// What a copy of the subresources `sub` (a barrier's range) between
    /// the pair proves, for a texture of `shape` (mips, slices, planes);
    /// none for a range it cannot name, or where the copy is followed by
    /// the plane's pass (`plane_pass`).
    pub(crate) fn of_copy(pair: (usize, usize), sub: [u32; 6], shape: [u32; 3], plane_pass: bool) -> Option<Self> {
        let [mip_total, slice_total, planes] = shape;
        if plane_pass || mip_total == 0 || slice_total == 0 {
            return None;
        }
        let (mips, slices) = match sub {
            WHOLE => (Run::upto(mip_total), Run::upto(slice_total)),
            _ if planes != 1 => return None,
            [index, 0, ..] => {
                let slice = index / mip_total;
                if slice >= slice_total {
                    return None;
                }
                (Run::single(index % mip_total), Run::single(slice))
            }
            [mip, mip_count, slice, slice_count, 0, 1] => {
                (Run::within(mip, mip_count, mip_total)?, Run::within(slice, slice_count, slice_total)?)
            }
            _ => return None,
        };
        Some(Self { pair, mips, slices })
    }

    fn covers(self, other: Self) -> bool {
        self.pair == other.pair && self.mips.holds(other.mips) && self.slices.holds(other.slices)
    }

    /// With `next`, which grows it along its mips or its slices: both
    /// together, and the range (a barrier's) of what `next` adds.
    fn extend(self, next: Self) -> Option<(Self, [u32; 6])> {
        if self.pair != next.pair {
            return None;
        }
        let (both, past) = if self.mips == next.mips {
            let (slices, part) = self.slices.grown_by(next.slices)?;
            (Self { slices, ..self }, Self { slices: part, ..next })
        } else if self.slices == next.slices {
            let (mips, part) = self.mips.grown_by(next.mips)?;
            (Self { mips, ..self }, Self { mips: part, ..next })
        } else {
            return None;
        };
        let (mips, slices) = (past.mips, past.slices);
        Some((both, [mips.start, mips.count(), slices.start, slices.count(), 0, 1]))
    }

    /// Whether it is all of a texture of `shape`.
    pub(crate) fn is_whole(self, [mips, slices, planes]: [u32; 3]) -> bool {
        planes == 1 && self.mips == Run::upto(mips) && self.slices == Run::upto(slices)
    }
}

/// The proofs a list holds, one a pair, the last [`Proofs::MOST`] pairs.
#[derive(Default, Debug)]
pub(crate) struct Proofs {
    held: Vec<Proof>,
}

impl Proofs {
    const MOST: usize = 8;

    pub(crate) fn clear(&mut self) {
        self.held.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    pub(crate) fn covers(&self, next: Proof) -> bool {
        self.held.iter().any(|p| p.covers(next))
    }

    pub(crate) fn extend(&self, next: Proof) -> Option<(Proof, [u32; 6])> {
        self.held.iter().find_map(|p| p.extend(next))
    }

    pub(crate) fn record(&mut self, proof: Proof) {
        match self.held.iter().position(|p| p.pair == proof.pair) {
            Some(at) => self.held[at] = proof,
            None => {
                if self.held.len() == Self::MOST {
                    self.held.remove(0);
                }
                self.held.push(proof);
            }
        }
    }

    /// `texture` was written: nothing is known of a pair it is in.
    pub(crate) fn forget(&mut self, texture: usize) {
        self.held.retain(|p| p.pair.0 != texture && p.pair.1 != texture);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAIR: (usize, usize) = (0x10, 0x20);
    const SHAPE: [u32; 3] = [4, 6, 1];

    #[test]
    fn a_copy_covers_the_same_range_and_its_parts_only() {
        let mut proofs = Proofs::default();
        let whole = Proof::of_copy(PAIR, WHOLE, SHAPE, false).unwrap();
        assert!(whole.is_whole(SHAPE));
        proofs.record(whole);
        // Subresource 9: mip 1 of slice 2.
        assert!(proofs.covers(Proof::of_copy(PAIR, [9, 0, 0, 0, 0, 0], SHAPE, false).unwrap()));
        assert!(proofs.covers(Proof::of_copy(PAIR, [1, 2, 3, 2, 0, 1], SHAPE, false).unwrap()));
        assert!(!proofs.covers(Proof::of_copy((0x10, 0x30), WHOLE, SHAPE, false).unwrap()));
        // A part proves nothing of the whole.
        let part = Proof::of_copy(PAIR, [0, 4, 0, 2, 0, 1], SHAPE, false).unwrap();
        proofs.record(part);
        assert!(!proofs.covers(whole));
        proofs.forget(0x20);
        assert!(proofs.is_empty());
        // No proof with a plane's pass, more planes in a range, or a range
        // outside the texture.
        assert!(Proof::of_copy(PAIR, WHOLE, SHAPE, true).is_none());
        assert!(Proof::of_copy(PAIR, [0, 0, 0, 0, 0, 0], [4, 6, 2], false).is_none());
        assert!(Proof::of_copy(PAIR, [0, 5, 0, 1, 0, 1], SHAPE, false).is_none());
        assert!(Proof::of_copy(PAIR, [24, 0, 0, 0, 0, 0], SHAPE, false).is_none());
    }

    #[test]
    fn a_copy_that_grows_a_range_is_cut_to_what_it_adds() {
        let mut proofs = Proofs::default();
        proofs.record(Proof::of_copy(PAIR, [0, 4, 0, 2, 0, 1], SHAPE, false).unwrap());
        // Slices 1 to 4 of the same mips: 2 to 4 are new.
        let next = Proof::of_copy(PAIR, [0, 4, 1, 4, 0, 1], SHAPE, false).unwrap();
        let (both, past) = proofs.extend(next).unwrap();
        assert_eq!(past, [0, 4, 2, 3, 0, 1]);
        assert_eq!(both, Proof::of_copy(PAIR, [0, 4, 0, 5, 0, 1], SHAPE, false).unwrap());
        // Other mips and other slices: no strip.
        assert!(proofs.extend(Proof::of_copy(PAIR, [1, 2, 3, 2, 0, 1], SHAPE, false).unwrap()).is_none());
        // Apart from it: no strip either.
        assert!(proofs.extend(Proof::of_copy(PAIR, [0, 4, 4, 2, 0, 1], SHAPE, false).unwrap()).is_none());
    }
}
