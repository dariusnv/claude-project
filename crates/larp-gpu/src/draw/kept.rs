// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Table lists kept by what their table holds.
//!
//! The title fills a transient table anew for nearly every draw, and many
//! of a list's fills hold the records of a fill some draws back, at this
//! root slot or another (materials that come round again). A list built
//! from the fill before ([`Built`]) carries the entries whose record did
//! not change, and the entries found anew are found by their record
//! (`EntryCache`); either way the list's words are written into scratch
//! memory again and every entry is looked at.
//!
//! Here a list whose entries are all ones a later fill could carry is kept
//! whole, by a number made of its layout, its size and its entries'
//! records: its words' place in scratch memory, its entries and what they
//! owe. A fill with the same records under the same ground (the part of
//! the title's list, the host list, the live serial, the view heap,
//! `stage::moved`) takes it: nothing is looked up and no word is written.
//! Its entries' work stands as a carried entry's does, by the counts the
//! kept list stood under.

use crate::host::{FastMap, Reuse};
use crate::tablefill;

use super::{Built, Counts, Lasts, OWED, Own, TableSlot};

/// The lists, entries and words kept for one ground.
const LISTS_MOST: usize = 1 << 11;
const ENTRIES_MOST: usize = 1 << 13;
const WORDS_MOST: usize = 1 << 15;

/// What of an entry its layout gives: its index in the table and its class.
const SHAPE: u32 = tablefill::INDEX | 3 << tablefill::CLASS_SHIFT;
const NONE: u32 = u32::MAX;

#[derive(Default)]
pub(super) struct KeptLists {
    /// The ground the kept lists stand on.
    under: (u64, u64, u64, usize, u64),
    /// By key, the newest list kept under it (the others by `Kept::next`).
    heads: FastMap<u64, u32>,
    lists: Vec<Kept>,
    words: Vec<u32>,
    at: Vec<u16>,
    entries: Vec<u32>,
    records: Vec<[u64; 4]>,
    bytes: Vec<TableSlot>,
    /// The records of the table a build is looking at ([`KeptLists::read`]).
    looked: Vec<[u64; 4]>,
}

#[derive(Clone, Copy)]
struct Kept {
    layout: u64,
    count: u32,
    next: u32,
    /// Where its words (and `at`), entries (and records) and bytes' slots
    /// begin, and how many entries and bytes' slots it has.
    words: u32,
    entries: u32,
    n: u32,
    bytes: u32,
    n_bytes: u32,
    /// Where its words lie in the host list's scratch memory.
    chunk: usize,
    offset: u64,
    /// The counts its entries' work stood under when it was kept.
    counts: Counts,
}

impl KeptLists {
    /// What is kept stands on `under`: anything else empties it.
    pub(super) fn under(&mut self, under: (u64, u64, u64, usize, u64)) {
        if self.under != under {
            self.under = under;
            self.forget();
        }
    }

    fn forget(&mut self) {
        self.heads.reuse();
        self.lists.reuse();
        self.words.reuse();
        self.at.reuse();
        self.entries.reuse();
        self.records.reuse();
        self.bytes.reuse();
    }

    pub(super) fn clear(&mut self) {
        self.under = (0, 0, 0, 0, 0);
        self.forget();
        self.looked.reuse();
    }

    /// The bytes its vectors hold.
    pub(super) fn retained(&self) -> usize {
        self.words.capacity() * 4
            + self.at.capacity() * 2
            + self.entries.capacity() * 4
            + (self.records.capacity() + self.looked.capacity()) * 32
            + self.bytes.capacity() * std::mem::size_of::<TableSlot>()
            + self.lists.capacity() * std::mem::size_of::<Kept>()
    }

    /// Reads the records of `entries` (as the layout gives them) of the
    /// table at `table`: the key of a list with these records.
    ///
    /// # Safety
    /// Every entry's record lies in the table's view heap.
    pub(super) unsafe fn read(&mut self, table: u64, entries: &[u32], layout: u64, count: u32) -> u64 {
        self.looked.clear();
        let mut key = Key::new(layout, count, entries.len());
        for &e in entries {
            let k = e & tablefill::INDEX;
            // SAFETY: the caller's: an entry of the table in the view heap, 32 bytes.
            let record = unsafe { ((table + u64::from(k) * 32) as *const [u64; 4]).read_unaligned() };
            key.entry(e & SHAPE, &record);
            self.looked.push(record);
        }
        key.end()
    }

    /// The record [`KeptLists::read`] read for the entry at `index`.
    pub(super) fn looked(&self, index: usize) -> [u64; 4] {
        self.looked[index]
    }

    fn find(&self, key: u64, layout: u64, count: u32, entries: &[u32]) -> Option<Kept> {
        let mut at = *self.heads.get(&key)?;
        while at != NONE {
            let kept = self.lists[at as usize];
            if kept.layout == layout && kept.count == count && kept.n as usize == entries.len() {
                let from = kept.entries as usize;
                let shape = self.entries[from..from + entries.len()].iter().zip(entries).all(|(a, b)| (a ^ b) & SHAPE == 0);
                if shape && self.records[from..from + entries.len()] == self.looked[..] {
                    return Some(kept);
                }
            }
            at = kept.next;
        }
        None
    }

    /// Makes `built` (its entries as the layout `layout` of `count` slots
    /// gives them, read by [`KeptLists::read`] to `key`) the list kept for
    /// these records, under the counts `now`: true if there is one. Its
    /// words lie where the kept list's do; an entry whose work lasted until
    /// a count that moved since the list was kept owes it again.
    pub(super) fn take(&self, key: u64, layout: u64, count: u32, now: Counts, built: &mut Built) -> bool {
        let Some(kept) = self.find(key, layout, count, &built.entries) else {
            return false;
        };
        let words = kept.words as usize..kept.words as usize + kept.count.max(1) as usize;
        let entries = kept.entries as usize..(kept.entries + kept.n) as usize;
        let bytes = kept.bytes as usize..(kept.bytes + kept.n_bytes) as usize;
        built.words.clear();
        built.words.extend_from_slice(&self.words[words.clone()]);
        built.at.clear();
        built.at.extend_from_slice(&self.at[words]);
        built.entries.clear();
        built.entries.extend_from_slice(&self.entries[entries.clone()]);
        built.records.clear();
        built.records.extend(self.records[entries].iter().copied().map(Some));
        built.bytes.clear();
        built.bytes.extend_from_slice(&self.bytes[bytes]);
        (built.chunk, built.offset) = (kept.chunk, kept.offset);
        let emptied = (kept.counts.buffers, kept.counts.textures) != (now.buffers, now.textures);
        let opened = kept.counts.objects != now.objects;
        if emptied || opened {
            for e in &mut built.entries {
                match Lasts::of(*e) {
                    Lasts::Counts if emptied => *e |= OWED,
                    Lasts::Opening if opened => *e |= OWED,
                    _ => {}
                }
            }
        }
        built.owe();
        built.found.clear();
        true
    }

    /// Keeps `built`, just built under `key` and standing under its counts,
    /// if every entry of it is one a list built from the list before would
    /// carry ([`Built`]) and there is room.
    pub(super) fn keep(&mut self, key: u64, built: &Built) {
        let n = built.entries.len();
        if self.looked.len() != n
            || built.records.len() != n
            || self.lists.len() >= LISTS_MOST
            || self.entries.len() + n > ENTRIES_MOST
            || self.words.len() + built.words.len() > WORDS_MOST
        {
            return;
        }
        // (The bytes' slots are in the entries' order.)
        let mut next_bytes = 0;
        for &e in &built.entries {
            let k = e & tablefill::INDEX;
            let bytes = built.bytes.get(next_bytes) == Some(&(k as TableSlot));
            next_bytes += usize::from(bytes);
            let carried = match Own::of(e) {
                Own::None => true,
                Own::Place => bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                Own::View | Own::Refused => false,
            };
            if !carried {
                return;
            }
        }
        let at = self.lists.len() as u32;
        let next = self.heads.insert(key, at).unwrap_or(NONE);
        self.lists.push(Kept {
            layout: built.layout,
            count: built.count,
            next,
            words: self.words.len() as u32,
            entries: self.entries.len() as u32,
            n: n as u32,
            bytes: self.bytes.len() as u32,
            n_bytes: built.bytes.len() as u32,
            chunk: built.chunk,
            offset: built.offset,
            counts: built.counts,
        });
        self.words.extend_from_slice(&built.words);
        self.at.extend_from_slice(&built.at);
        self.entries.extend_from_slice(&built.entries);
        self.records.extend_from_slice(&self.looked);
        self.bytes.extend_from_slice(&built.bytes);
    }
}

struct Key(u64);

impl Key {
    fn new(layout: u64, count: u32, n: usize) -> Self {
        let mut key = Key(0x6C69_7374);
        key.word(layout);
        key.word(u64::from(count) << 32 | n as u64);
        key
    }

    fn entry(&mut self, shape: u32, record: &[u64; 4]) {
        self.word(u64::from(shape));
        record.iter().for_each(|&w| self.word(w));
    }

    fn word(&mut self, x: u64) {
        let h = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 31);
    }

    fn end(self) -> u64 {
        let h = (self.0 ^ (self.0 >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^ (h >> 29)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROUND: (u64, u64, u64, usize, u64) = (1, 2, 3, 4, 5);

    fn table(records: &[[u64; 4]]) -> u64 {
        records.as_ptr() as u64
    }

    fn built_of(words: &[u32], lasts: Lasts, counts: Counts) -> Built {
        let mut built = Built { layout: 7, count: words.len() as u32, counts, chunk: 9, offset: 64, ..Built::default() };
        built.words.extend_from_slice(words);
        for k in 0..words.len() as u32 {
            built.entries.push(k | (lasts as u32) << super::super::LASTS_SHIFT);
            built.at.push(k as u16 + 1);
            built.records.push(None);
        }
        built
    }

    fn shape(n: u32) -> Vec<u32> {
        (0..n).collect()
    }

    #[test]
    fn a_fill_with_the_same_records_takes_the_kept_list_and_another_does_not() {
        let records = [[1, 2, 3, 4], [5, 6, 7, 8]];
        let counts = Counts { moved: 5, buffers: 1, textures: 1, objects: 1 };
        let mut kept = KeptLists::default();
        kept.under(GROUND);
        // SAFETY: two records of 32 bytes.
        let key = unsafe { kept.read(table(&records), &shape(2), 7, 2) };
        kept.keep(key, &built_of(&[40, 41], Lasts::Counts, counts));

        let mut taken = Built::default();
        taken.entries = shape(2);
        // SAFETY: as above.
        let again = unsafe { kept.read(table(&records), &shape(2), 7, 2) };
        assert_eq!(again, key);
        assert!(kept.take(again, 7, 2, counts, &mut taken));
        assert_eq!((taken.words.as_slice(), taken.chunk, taken.offset, taken.owed), (&[40, 41][..], 9, 64, 0));
        assert_eq!(taken.records, vec![Some(records[0]), Some(records[1])]);

        // A count moved since: the work that lasted until it is owed again.
        let mut owing = Built::default();
        owing.entries = shape(2);
        assert!(kept.take(again, 7, 2, Counts { buffers: 2, ..counts }, &mut owing));
        assert_eq!(owing.owed, 2);

        let other = [[1, 2, 3, 4], [5, 6, 7, 9]];
        let mut not = Built::default();
        not.entries = shape(2);
        // SAFETY: as above.
        let key = unsafe { kept.read(table(&other), &shape(2), 7, 2) };
        assert!(!kept.take(key, 7, 2, counts, &mut not));

        // Another ground: nothing is kept.
        kept.under((1, 2, 3, 4, 6));
        // SAFETY: as above.
        let key = unsafe { kept.read(table(&records), &shape(2), 7, 2) };
        assert!(!kept.take(key, 7, 2, counts, &mut taken));
    }

    #[test]
    fn a_list_with_a_slot_of_its_own_is_not_kept() {
        let records = [[1, 2, 3, 4]];
        let mut kept = KeptLists::default();
        kept.under(GROUND);
        // SAFETY: one record of 32 bytes.
        let key = unsafe { kept.read(table(&records), &shape(1), 7, 1) };
        let mut built = built_of(&[40], Lasts::List, Counts::default());
        built.entries[0] |= (Own::View as u32) << super::super::OWN_SHIFT;
        kept.keep(key, &built);
        let mut taken = Built::default();
        taken.entries = shape(1);
        assert!(!kept.take(key, 7, 1, Counts::default(), &mut taken));
    }
}
