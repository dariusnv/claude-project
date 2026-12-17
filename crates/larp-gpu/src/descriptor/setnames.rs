//! Views of per-frame memory named for their frame, not by a shape kept for
//! the run. From GimzzyLarp V5 (GPL-3.0-or-later), its
//! `descriptor/setnames.rs`.
//!
//! A placed buffer view's record names it by its address and the number of
//! its shape (`super::Views::shape`), and the shapes are kept for the run:
//! a drive makes 200-420 never-seen shapes a frame, nearly all of them views
//! of per-frame memory (memory the title hands out anew every frame, whose
//! buffers differ in length), and the table is full after minutes. Past
//! that, every placed view the title writes is an entry of the view table,
//! made under its lock by all the recording threads at once.
//!
//! Here such a view, whose shape has no number and has not been seen in
//! [`FRAMES_TO_NUMBER`] distinct frames, is named instead by a slot of a ring
//! of views and that slot's epoch: its record is of the placed kind with the
//! reserved shape number [`FRAMED_SHAPE`], and the 40 bits of the address
//! hold the slot and the epoch. The slot holds the whole view. A slot is
//! taken again only when no write or read of its view has used it for
//! [`AGE`] frames, under a new epoch: a record of the old epoch names no view
//! from then on, never another, and two records with the same words always
//! name the same view. Views outside the per-frame memory, textures and mip
//! handles keep their shapes.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};

use super::View;

/// The shape number reserved for records named by the ring (never given to
/// a shape, `super::Views::shape`).
pub(super) const FRAMED_SHAPE: u32 = (super::SHAPES - 1) as u32;
const RING_BITS: u32 = 20;
/// Views the ring can hold (about 147 MB at most); it uses [`LIMIT`] of
/// them, from 262,144 (about 37 MB), doubled when no slot near the cursor is
/// idle long enough.
const RING: usize = 1 << RING_BITS;
static LIMIT: AtomicUsize = AtomicUsize::new(1 << 18);
const EPOCH_BITS: u32 = super::PLACED_ADDRESS_BITS - RING_BITS;
/// Frames a slot's view must be unused before the slot is taken again.
const AGE: u64 = 300;
/// Distinct frames a shape of per-frame memory must be seen in before it is
/// numbered.
const FRAMES_TO_NUMBER: u64 = 8;
const PAGE: usize = 1 << 10;
/// A placed view as words: whether unordered, the resource description,
/// the view's description.
const WORDS: usize = 31;

struct Slot {
    /// The epoch times two, plus one while its view is written.
    seq: AtomicU64,
    /// The frame of the last use plus one.
    used: AtomicU64,
    words: [AtomicU32; WORDS],
}

static PAGES: [OnceLock<Box<[Slot]>>; RING / PAGE] = [const { OnceLock::new() }; RING / PAGE];
static CURSOR: AtomicU64 = AtomicU64::new(0);

fn page(n: usize) -> &'static [Slot] {
    PAGES[n].get_or_init(|| {
        (0..PAGE)
            .map(|_| Slot { seq: AtomicU64::new(0), used: AtomicU64::new(0), words: [const { AtomicU32::new(0) }; WORDS] })
            .collect()
    })
}

fn encode(view: &View) -> Option<[u32; WORDS]> {
    let View::Placed(unordered, resource, desc) = view else { return None };
    let mut w = [0u32; WORDS];
    w[0] = u32::from(*unordered);
    w[1..15].copy_from_slice(resource.as_slice());
    w[15..].copy_from_slice(desc.as_slice());
    Some(w)
}

fn decode(w: &[u32; WORDS]) -> View {
    let mut resource = [0u32; 14];
    let mut desc = [0u32; 16];
    resource.copy_from_slice(&w[1..15]);
    desc.copy_from_slice(&w[15..]);
    View::Placed(w[0] != 0, resource, desc)
}

fn now() -> u64 {
    crate::frame::current() + 1
}

/// A ring name for `view`: the 40 bits a record holds in the place of the
/// address. None if no slot near the cursor is idle long enough.
pub(super) fn name(view: &View) -> Option<u64> {
    let words = encode(view)?;
    let now = now();
    for tries in 0..192 {
        // (No idle slot in 64 looks: the ring grows, while it can.)
        if tries > 0 && tries % 64 == 0 {
            let limit = LIMIT.load(Relaxed);
            if limit >= RING {
                break;
            }
            let _ = LIMIT.compare_exchange(limit, limit * 2, Relaxed, Relaxed);
        }
        let idx = CURSOR.fetch_add(1, Relaxed) as usize % LIMIT.load(Relaxed);
        let s = &page(idx / PAGE)[idx % PAGE];
        let seq = s.seq.load(Acquire);
        if seq & 1 != 0 {
            continue;
        }
        let used = s.used.load(Relaxed);
        if used != 0 && used + AGE > now {
            continue;
        }
        let epoch = match ((seq >> 1) + 1) & ((1 << EPOCH_BITS) - 1) {
            0 => 1,
            e => e,
        };
        if s.seq.compare_exchange(seq, epoch << 1 | 1, AcqRel, Relaxed).is_err() {
            continue;
        }
        for (a, w) in s.words.iter().zip(words) {
            a.store(w, Relaxed);
        }
        s.used.store(now, Relaxed);
        s.seq.store(epoch << 1, Release);
        return Some(epoch << RING_BITS | idx as u64);
    }
    None
}

/// The view ring name `name` (40 bits) names; none if its slot was taken
/// again since.
pub(super) fn view(name: u64) -> Option<View> {
    let idx = (name & (RING as u64 - 1)) as usize;
    let epoch = name >> RING_BITS;
    let s = PAGES[idx / PAGE].get().and_then(|p| p.get(idx % PAGE))?;
    let seq = s.seq.load(Acquire);
    if seq != epoch << 1 {
        return None;
    }
    let w: [u32; WORDS] = std::array::from_fn(|k| s.words[k].load(Relaxed));
    std::sync::atomic::fence(Acquire);
    if s.seq.load(Relaxed) != seq {
        return None;
    }
    let now = now();
    if s.used.load(Relaxed) != now {
        s.used.store(now, Relaxed);
    }
    Some(decode(&w))
}

/// Of each shape hash's place, the top 32 bits of the hash, the number of
/// distinct frames it was seen in (8 bits, saturating) and the low 24 bits
/// of the frame it was last seen in, for [`recurring`].
const SEEN_BITS: u32 = 20;
static SEEN: [AtomicU64; 1 << SEEN_BITS] = [const { AtomicU64::new(0) }; 1 << SEEN_BITS];

/// Whether the shape whose hash is `h` has been seen in [`FRAMES_TO_NUMBER`]
/// distinct frames, this one included (and so is numbered as before); notes
/// it seen in this one. A collision of hashes only numbers a shape, or names
/// one more view by the ring.
pub(super) fn recurring(h: u64) -> bool {
    let place = &SEEN[(h >> 8) as usize & ((1 << SEEN_BITS) - 1)];
    let frame = crate::frame::current() & 0xFF_FFFF;
    let mine = h >> 32 << 32;
    let mut was = place.load(Relaxed);
    loop {
        let count = if was >> 32 << 32 != mine {
            1
        } else if was & 0xFF_FFFF == frame {
            (was >> 24) & 0xFF
        } else {
            (((was >> 24) & 0xFF) + 1).min(255)
        };
        match place.compare_exchange_weak(was, mine | count << 24 | frame, Relaxed, Relaxed) {
            Ok(_) => return count >= FRAMES_TO_NUMBER,
            Err(now) => was = now,
        }
    }
}
