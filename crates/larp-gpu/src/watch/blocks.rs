// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A set of guarded blocks (`super::BLOCK`, 64 KiB of title memory) as a
//! table of bits in three levels: a test, an insert or a removal is one
//! word, and a walk of a range reads words, with nothing allocated but a
//! leaf (2 KiB for 1 GiB of memory) the first time a block of it is set.
//! The sets are read and changed under the lock the recording threads and
//! the write-fault handler share.

const LEAF_BITS: u32 = 14;
const LEVEL_BITS: u32 = 9;
const LEAF_BLOCKS: usize = 1 << LEAF_BITS;
const LEAF_WORDS: usize = LEAF_BLOCKS / 64;
const LEVEL_SLOTS: usize = 1 << LEVEL_BITS;
const DIRECTORY_BLOCKS: usize = LEAF_BLOCKS * LEVEL_SLOTS;
/// Blocks a set holds are below this: 2^48 bytes, past any address a
/// process has.
const LIMIT: usize = DIRECTORY_BLOCKS * LEVEL_SLOTS;

type Leaf = [u64; LEAF_WORDS];
type Directory = [Option<Box<Leaf>>; LEVEL_SLOTS];
type Root = [Option<Box<Directory>>; LEVEL_SLOTS];

fn made<T>(slot: &mut Option<Box<T>>, make: impl FnOnce() -> T) -> &mut T {
    slot.get_or_insert_with(|| Box::new(make()))
}

/// The bits `[from, to)` of a word, `to` at most 64 and above `from`.
fn bits_between(from: usize, to: usize) -> u64 {
    (u64::MAX << from) & (u64::MAX >> (64 - to))
}

/// The leaves `[first, last)` meets: each one's first block, and the part
/// of the range inside it as blocks of the leaf.
fn leaf_pieces(first: usize, last: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let last = last.min(LIMIT);
    let leaves = if first < last { first / LEAF_BLOCKS..last.div_ceil(LEAF_BLOCKS) } else { 0..0 };
    leaves.map(move |leaf| {
        let base = leaf * LEAF_BLOCKS;
        let lo = first.max(base) - base;
        let hi = last.min(base + LEAF_BLOCKS) - base;
        (base, lo, hi)
    })
}

/// The words of a leaf its blocks `[lo, hi)` meet, and their bits there.
fn leaf_words(lo: usize, hi: usize) -> impl Iterator<Item = (usize, u64)> {
    (lo / 64..hi.div_ceil(64)).map(move |word| {
        let base = word * 64;
        let bits = bits_between(lo.max(base) - base, hi.min(base + 64) - base);
        (word, bits)
    })
}

fn each_bit(base: usize, mut bits: u64, each: &mut impl FnMut(usize)) {
    while bits != 0 {
        let bit = bits.trailing_zeros() as usize;
        bits ^= 1 << bit;
        each(base + bit);
    }
}

/// Adds the blocks `[from, to)` to `runs`, joined to the last run if they
/// follow it.
fn run_into(runs: &mut Vec<(usize, usize)>, from: usize, to: usize) {
    match runs.last_mut() {
        Some(last) if last.1 == from => last.1 = to,
        _ => runs.push((from, to)),
    }
}

pub(super) struct BlockBits {
    root: Option<Box<Root>>,
    count: usize,
}

impl BlockBits {
    pub(super) const fn new() -> Self {
        Self { root: None, count: 0 }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn leaf(&self, block: usize) -> Option<&Leaf> {
        if block >= LIMIT {
            return None;
        }
        let leaf = block / LEAF_BLOCKS;
        let directory = self.root.as_ref()?[leaf / LEVEL_SLOTS].as_ref()?;
        directory[leaf % LEVEL_SLOTS].as_deref()
    }

    fn leaf_mut(&mut self, block: usize) -> Option<&mut Leaf> {
        if block >= LIMIT {
            return None;
        }
        let leaf = block / LEAF_BLOCKS;
        let directory = self.root.as_mut()?[leaf / LEVEL_SLOTS].as_mut()?;
        directory[leaf % LEVEL_SLOTS].as_deref_mut()
    }

    fn leaf_made(&mut self, block: usize) -> &mut Leaf {
        let leaf = block / LEAF_BLOCKS;
        let (at_root, at_directory) = (leaf / LEVEL_SLOTS, leaf % LEVEL_SLOTS);
        let root = made(&mut self.root, || [const { None }; LEVEL_SLOTS]);
        let directory = made(&mut root[at_root], || [const { None }; LEVEL_SLOTS]);
        made(&mut directory[at_directory], || [0; LEAF_WORDS])
    }

    pub(super) fn contains(&self, block: usize) -> bool {
        let Some(leaf) = self.leaf(block) else {
            return false;
        };
        (leaf[block % LEAF_BLOCKS / 64] >> (block % 64)) & 1 != 0
    }

    /// Whether `block` was not in the set.
    pub(super) fn insert(&mut self, block: usize) -> bool {
        if block >= LIMIT {
            return false;
        }
        let bit = 1u64 << (block % 64);
        let word = &mut self.leaf_made(block)[block % LEAF_BLOCKS / 64];
        let new = *word & bit == 0;
        *word |= bit;
        self.count += usize::from(new);
        new
    }

    /// Whether `block` was in the set.
    pub(super) fn remove(&mut self, block: usize) -> bool {
        let bit = 1u64 << (block % 64);
        let Some(leaf) = self.leaf_mut(block) else {
            return false;
        };
        let word = &mut leaf[block % LEAF_BLOCKS / 64];
        let had = *word & bit != 0;
        *word &= !bit;
        self.count -= usize::from(had);
        had
    }

    /// Every block of `[first, last)` joins the set.
    pub(super) fn insert_span(&mut self, first: usize, last: usize) {
        for (base, lo, hi) in leaf_pieces(first, last) {
            let leaf = self.leaf_made(base);
            let mut added = 0;
            for (word, bits) in leaf_words(lo, hi) {
                added += (bits & !leaf[word]).count_ones() as usize;
                leaf[word] |= bits;
            }
            self.count += added;
        }
    }

    /// The first block of `[first, last)` not in the set, or `last` if all
    /// are.
    pub(super) fn first_missing(&self, first: usize, last: usize) -> usize {
        if first >= last {
            return last;
        }
        for (base, lo, hi) in leaf_pieces(first, last) {
            let Some(leaf) = self.leaf(base) else {
                return base + lo;
            };
            for (word, bits) in leaf_words(lo, hi) {
                let missing = bits & !leaf[word];
                if missing != 0 {
                    return base + word * 64 + missing.trailing_zeros() as usize;
                }
            }
        }
        // (no block past the limit is held)
        if last > LIMIT { first.max(LIMIT) } else { last }
    }

    /// The runs `[from, to)` of blocks of `[first, last)` not in the set,
    /// each as long as it can be; none (and nothing allocated) if all are.
    pub(super) fn missing_runs(&self, first: usize, last: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        for (base, lo, hi) in leaf_pieces(first, last) {
            let Some(leaf) = self.leaf(base) else {
                run_into(&mut runs, base + lo, base + hi);
                continue;
            };
            for (word, bits) in leaf_words(lo, hi) {
                let mut missing = bits & !leaf[word];
                while missing != 0 {
                    let from = missing.trailing_zeros() as usize;
                    let len = (missing >> from).trailing_ones() as usize;
                    run_into(&mut runs, base + word * 64 + from, base + word * 64 + from + len);
                    missing &= !bits_between(from, from + len);
                }
            }
        }
        if last > LIMIT && first < last {
            run_into(&mut runs, first.max(LIMIT), last);
        }
        runs
    }

    /// `each` for every block of the set in `[first, last)`, in order.
    pub(super) fn walk(&self, first: usize, last: usize, mut each: impl FnMut(usize)) {
        if self.count == 0 {
            return;
        }
        for (base, lo, hi) in leaf_pieces(first, last) {
            let Some(leaf) = self.leaf(base) else {
                continue;
            };
            for (word, bits) in leaf_words(lo, hi) {
                each_bit(base + word * 64, leaf[word] & bits, &mut each);
            }
        }
    }

    /// Every block of the set in `[first, last)` leaves it, `each` called
    /// for it, in order; a leaf left empty is freed.
    pub(super) fn take_span(&mut self, first: usize, last: usize, mut each: impl FnMut(usize)) {
        let Some(root) = self.root.as_deref_mut() else {
            return;
        };
        let mut taken = 0;
        for (base, lo, hi) in leaf_pieces(first, last) {
            let leaf = base / LEAF_BLOCKS;
            let directory_slot = &mut root[leaf / LEVEL_SLOTS];
            let Some(directory) = directory_slot.as_deref_mut() else {
                continue;
            };
            let leaf_slot = &mut directory[leaf % LEVEL_SLOTS];
            let Some(words) = leaf_slot.as_deref_mut() else {
                continue;
            };
            for (word, bits) in leaf_words(lo, hi) {
                let held = words[word] & bits;
                words[word] &= !bits;
                taken += held.count_ones() as usize;
                each_bit(base + word * 64, held, &mut each);
            }
            if words.iter().all(|&word| word == 0) {
                *leaf_slot = None;
                if directory.iter().all(Option::is_none) {
                    *directory_slot = None;
                }
            }
        }
        self.count -= taken;
    }
}
