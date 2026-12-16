//! The order of the title's render-side water disturbers against their
//! per-frame rotation, build 1.0.2.1 only, always on: foam and ripples on
//! small water bodies stop dropping out and doubling from frame to frame.
//! Any other build, or any checked byte that differs, places nothing.
//!
//! From LarpCity (larpcity/larp@ccc1262b0, #106), where it is the opt-in
//! `LARP_WATER_DISTURBER_ORDER`; here it has no switch and no measuring mode.
//!
//! **What goes wrong.** The title keeps its water disturbers in two
//! managers (A at `0xA4DC080`, B `0x220760` above it), each with two
//! banks of records and a selector (a 0/1 toggle) naming the bank writers
//! append to; readers use the other one. Writers append through `0xED0890`,
//! reached from the router's tail jump at `0xED06AA`. Once a frame a job
//! worker rotates both managers (`0x395990`, through the thunk at
//! `0x395980`, some milliseconds after the engine's frame swap `0x8DE430`):
//! it flips both selectors and empties the new write banks, and returns
//! still holding both managers' locks, which the title releases later. The
//! render-side water pass (the call at `0xA8DE37` inside `0xA8DDE0`, which
//! submits through `0x8E0B50` at `0xAA453B`, `0xAA49ED` and `0xAA4B0A`) runs
//! on a recording thread before or after that rotation with nothing ordering
//! the two. Two things then break:
//!
//! 1. A pass that runs before its frame's rotation appends into the
//!    generation that is about to be published with the previous frame's
//!    records: that generation holds two frames, the next none.
//! 2. Inside one water pass the title reads the published bank's record
//!    count (`0x62B420`) once under the manager's lock (`0x62AEF0`) and then
//!    again at seven sites without it. A rotation between the reads hands
//!    the later ones another bank's count.
//!
//! **What this does.** (1) Records the water pass submits are copied (the
//! `0xB0` bytes `0xED0890` reads) into a per-thread set instead of being
//! appended. When the pass returns the set is committed under both
//! managers' locks, taken with the title's own lock routine in the order
//! the rotation takes them (A, then B): appended at once if its frame's
//! rotation has run and the current generation holds no other pass's set,
//! else kept (one set) and appended when the next rotation returns, while
//! it still holds both locks, so no newer set can overtake it. Every record
//! still goes through the title's own `0xED0890`, which accepts or refuses
//! it as it always does. (2) Inside `0xA8DDE0`, the count read under the
//! lock is kept per manager on the thread, and the unlocked reads after it
//! get that count. Outside the pass, or before its locked read, the title's
//! own count is returned.
//!
//! **Fallbacks, each counted; the `water order:` line says the counts only
//! when one that should stay 0 moved (a record the title refused, a foreign
//! rotation, a dropped set), looked at every 150 frame swaps.** The first record past `SET_CAP` (128) commits
//! the set as it stands (in order, under both locks) and leaves the rest of
//! the pass to the title. Sets before the first rotation, while rotations
//! have stopped (two swaps without one: loads, pauses), or while a set
//! already waits are appended at once, as the title would; a waiting set
//! found by a stall is appended first. A waiting set whose rotation came
//! late is still appended into the bank it opens, and one met by a rotation
//! that did not flip both selectors (something else rotated) is appended
//! there without claiming the generation. Lock ownership or reentry that
//! does not match the title's protocol, or a panic in a hook, turns it
//! off for the run, after which everything takes the title's path; a
//! set still waiting then is counted as dropped.
//!
//! Host-side ordering of the title's own code: no GDK counterpart.

use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::DerefMut;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, MutexGuard, TryLockError};

/// BLAKE3 of build 1.0.2.1's image, the only build the offsets below describe.
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The two disturber managers, and offsets in each.
const MANAGERS: [usize; 2] = [0xa4dc080, 0xa6fc7e0];
/// The manager's guest lock: a 64-bit word whose high half is the owner's id.
const LOCK: usize = 0x40;
/// Which bank writers append to (0 or 1; readers use the other).
const SELECTOR: usize = 0x9d310;
/// Bank headers: capacity (u32) then count (u32), bank 0 and bank 1.
const BANKS: [usize; 2] = [0x2d2f0, 0x65300];
/// Bytes of a submitted record that `0xED0890` reads (its highest read is a
/// qword at `0xA0`).
const RECORD: usize = 0xb0;
/// Records one water pass may hold back; the first one past it commits the
/// set as it stands and the rest of the pass takes the title's path.
const SET_CAP: usize = 128;
/// In the title's thread-local block: the id its lock routine writes as the owner.
const GUEST_ID: usize = 0x1454;
/// Rotations are taken to have stopped once this many swaps pass without one.
const STALL_SWAPS: u64 = 2;
/// Frame swaps between two looks at the counts for the log line.
const LOG_EVERY_SWAPS: u64 = 150;

// The fields are read as atomics: each must sit at its size's alignment
// (the image base is page aligned, so the offsets carry it).
const _: () = {
    let mut i = 0;
    while i < MANAGERS.len() {
        assert!((MANAGERS[i] + LOCK).is_multiple_of(8));
        assert!((MANAGERS[i] + SELECTOR).is_multiple_of(4));
        assert!((MANAGERS[i] + BANKS[0] + 4).is_multiple_of(4));
        assert!((MANAGERS[i] + BANKS[1] + 4).is_multiple_of(4));
        i += 1;
    }
    assert!(GUEST_ID.is_multiple_of(4));
};

const PASS_FN: usize = 0x2623bd0;
const SUBMIT_FN: usize = 0x8e0b50;
const APPEND_FN: usize = 0xed0890;
const ROTATE_FN: usize = 0x395990;
const SWAP_FN: usize = 0x8de430;
const LOCK_FN: usize = 0x4b40;
const UNLOCK_FN: usize = 0x4d9dab0;
/// The water pass's caller, hooked whole: `push rbx; sub rsp, 20h`, no
/// RIP-relative operand. Its one argument is an integer in `ecx`.
const WATER_PASS_OUTER_FN: usize = 0xa8dde0;
const WATER_PASS_DISPLACED: [u8; 5] = [0x53, 0x48, 0x83, 0xec, 0x20];
/// The published bank's record count, `count(manager) -> i32`.
const COUNT_FN: usize = 0x62b420;
const COUNT_PROLOGUE: [u8; 9] = [0x56, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce];

/// A five-byte direct call (`E8`) or jump (`E9`) of the title's that a hook
/// takes over: where it is, its bytes, and the function they reach.
#[derive(Clone, Copy, Debug)]
struct Site {
    at: usize,
    bytes: [u8; 5],
    to: usize,
}

impl Site {
    /// Where the branch's 32-bit displacement takes it.
    const fn decoded(&self) -> usize {
        let b = self.bytes;
        let rel = i32::from_le_bytes([b[1], b[2], b[3], b[4]]);
        (self.at as i64 + 5 + rel as i64) as usize
    }
}

const fn call(at: usize, bytes: [u8; 5], to: usize) -> Site {
    Site { at, bytes, to }
}

/// The water pass.
const PASS_SITE: Site = call(0xa8de37, [0xe8, 0x94, 0x5d, 0xb9, 0x01], PASS_FN);
/// The pass's three submissions.
const SUBMIT_SITES: [Site; 3] = [
    call(0xaa453b, [0xe8, 0x10, 0xc6, 0xe3, 0xff], SUBMIT_FN),
    call(0xaa49ed, [0xe8, 0x5e, 0xc1, 0xe3, 0xff], SUBMIT_FN),
    call(0xaa4b0a, [0xe8, 0x41, 0xc0, 0xe3, 0xff], SUBMIT_FN),
];
/// The engine's frame swap.
const SWAP_SITE: Site = call(0x8de424, [0xe8, 0x07, 0x00, 0x00, 0x00], SWAP_FN);
/// Tail jumps: the router's into the append (`rcx` manager, `rdx` record),
/// the thunk's into the rotation (`rcx` manager A).
const ROUTE_TAIL: Site = call(0xed06aa, [0xe9, 0xe1, 0x01, 0x00, 0x00], APPEND_FN);
const ROTATE_TAIL: Site = call(0x395984, [0xe9, 0x07, 0x00, 0x00, 0x00], ROTATE_FN);
/// The count read under the manager's lock (in `0x62AE70`).
const COUNT_LOCKED_SITE: Site = call(0x62aef0, [0xe8, 0x2b, 0x05, 0x00, 0x00], COUNT_FN);
/// The count reads without it.
const COUNT_UNLOCKED_SITES: [Site; 7] = [
    call(0x62ad32, [0xe8, 0xe9, 0x06, 0x00, 0x00], COUNT_FN),
    call(0x88cf4a, [0xe8, 0xd1, 0xe4, 0xd9, 0xff], COUNT_FN),
    call(0x1534db0, [0xe8, 0x6b, 0x66, 0x0f, 0xff], COUNT_FN),
    call(0xaa3aaa, [0xe8, 0x71, 0x79, 0xb8, 0xff], COUNT_FN),
    call(0x1fe3b4e, [0xe8, 0xcd, 0x78, 0x64, 0xfe], COUNT_FN),
    call(0xd30f0e, [0xe8, 0x0d, 0xa5, 0x8f, 0xff], COUNT_FN),
    call(0xd30fcf, [0xe8, 0x4c, 0xa4, 0x8f, 0xff], COUNT_FN),
];

/// Every site a hook takes over.
fn sites() -> impl Iterator<Item = Site> {
    [PASS_SITE, SWAP_SITE, ROUTE_TAIL, ROTATE_TAIL, COUNT_LOCKED_SITE]
        .into_iter()
        .chain(SUBMIT_SITES)
        .chain(COUNT_UNLOCKED_SITES)
}

/// The lock routine's `mov rax, gs:[0x58]` at `0x4b52`, which
/// `larp_loader::tls::redirect` rewrites to `call thunk; nop4` whenever the
/// title image gets a nonzero TLS index.
const LOCK_TLS_LOAD_AT: usize = 0x4b52;
const LOCK_TLS_LOAD_RAW: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
const LOCK_TLS_LOAD_NOP4: [u8; 4] = [0x0f, 0x1f, 0x40, 0x00];

fn tls_load_matches(got: &[u8], redirected: bool) -> bool {
    if redirected {
        got.len() == LOCK_TLS_LOAD_RAW.len() && got[0] == 0xe8 && got[5..9] == LOCK_TLS_LOAD_NOP4
    } else {
        got == LOCK_TLS_LOAD_RAW
    }
}

/// The title's code that the offsets above describe, compared before
/// anything is written.
const VERIFY: [(usize, &[u8], &str); 16] = [
    (0x395980, &[0x48, 0x8b, 0x49, 0x38], "the rotation thunk's manager A"),
    (
        ROTATE_FN,
        &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x83, 0xc1, 0x40],
        "the rotation's lock of A",
    ),
    (0x3959b2, &[0x48, 0x8d, 0xbe, 0x60, 0x07, 0x22, 0x00], "the rotation's B = A + 0x220760"),
    (0x3959e0, &[0x8b, 0x81, 0x10, 0xd3, 0x09, 0x00], "the selector flip"),
    (0x395a15, &[0x48, 0x69, 0xc0, 0x10, 0x80, 0x03, 0x00], "the bank stride"),
    (
        0x395a1c,
        &[0x48, 0xc7, 0x84, 0x06, 0xf0, 0xd2, 0x02, 0x00, 0x00, 0x04, 0x00, 0x00],
        "the new write bank's reset",
    ),
    (
        0x395a30,
        &[0x89, 0xc8, 0xc1, 0xe9, 0x1f, 0x01, 0xc1, 0x83, 0xe1, 0xfe, 0x29, 0xc8, 0xc3],
        "the bank of a selector",
    ),
    (0xed08fb, &[0x48, 0x8d, 0x71, 0x40], "the append's lock at +0x40"),
    (0xed0921, &[0x42, 0x8b, 0x84, 0x37, 0xf4, 0xd2, 0x02, 0x00], "the append's count at +4"),
    (
        0xed0a40,
        &[0x8b, 0x48, 0x04, 0x8d, 0x51, 0x01, 0x48, 0x69, 0xc9, 0xe0, 0x00, 0x00, 0x00, 0x89, 0x50, 0x04],
        "the append's count increment",
    ),
    (LOCK_FN, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53], "the lock routine"),
    (
        0x4b5b,
        &[0x48, 0x89, 0xce, 0x48, 0x8b, 0x00, 0x8b, 0xb8, 0x54, 0x14, 0x00, 0x00],
        "the lock's owner id at TLS +0x1454",
    ),
    (
        0x4b70,
        &[0x48, 0x89, 0xd8, 0x48, 0xc1, 0xe8, 0x20, 0x39, 0xc7],
        "the lock owner in the high half",
    ),
    (UNLOCK_FN, &[0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a], "the unlock routine"),
    (COUNT_FN, &COUNT_PROLOGUE, "the count routine"),
    (WATER_PASS_OUTER_FN, &WATER_PASS_DISPLACED, "the water pass's caller"),
];

// ---------------------------------------------------------------------------
// The writers' order, free of guest memory.

/// What a pass's set does when the pass returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// Append now: the current generation is this pass's.
    Now,
    /// Keep it; append when the next rotation returns.
    Defer,
    /// Append now, as the title would.
    Native(Why),
    /// Rotations have stopped: append now, as the title would, after the
    /// waiting set when there was one (`flush_waiting`).
    Stalled { flush_waiting: bool },
}

/// Why a set takes the title's own order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    /// Before the first rotation.
    Unsynced,
    /// The set passed [`SET_CAP`] and was committed during the pass.
    Overflow,
    /// Another pass's set is already waiting.
    Extra,
    /// It went off for the run while the pass ran.
    Off,
}

/// What a rotation's return does with the waiting set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotated {
    Idle,
    /// Append the waiting set: it owns the generation this rotation opened.
    Replay,
    /// As [`Rotated::Replay`], for a rotation that came more than one swap
    /// after the set's pass began.
    ReplayStale,
    /// The selectors did not both flip (something else rotated): append the
    /// waiting set into the bank now open, without claiming the generation.
    FlushForeign,
}

/// What an overflow write inside a pass does under both managers' locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OverflowWrite {
    /// The rotation count (generation) receiving this write.
    generation: u64,
    /// Rotations had stopped while an older set waited: append that
    /// waiting set before this pass's records.
    flush_waiting: bool,
}

/// The set that waits for the next rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    pass: u64,
    /// Swap count when its pass began.
    began: u64,
}

/// One generation per rotation; at most one pass's set in each; at most
/// one set waiting.
#[derive(Debug)]
struct Ledger {
    rotations: u64,
    /// Swap count at the last rotation.
    rotated_at: u64,
    /// The pass that owns the current generation (0: none).
    owner: u64,
    waiting: Option<Waiting>,
    selectors: [u32; 2],
}

impl Ledger {
    const fn new() -> Self {
        Self { rotations: 0, rotated_at: 0, owner: 0, waiting: None, selectors: [0; 2] }
    }

    /// An overflowing pass is about to append directly into the bank now
    /// open at swap count `swaps`. If rotations have stopped while an older
    /// set waits, drains that waiter so it is appended before the new pass's
    /// records. Claims ownership of the current generation when it is live
    /// and unowned, and reports the generation that receives the write.
    fn overflow_write(&mut self, pass: u64, swaps: u64) -> OverflowWrite {
        if self.rotations == 0 {
            return OverflowWrite { generation: 0, flush_waiting: false };
        }
        if swaps >= self.rotated_at.saturating_add(STALL_SWAPS) {
            self.owner = 0;
            return OverflowWrite {
                generation: self.rotations,
                flush_waiting: self.waiting.take().is_some(),
            };
        }
        if self.owner == 0 {
            self.owner = pass;
        }
        OverflowWrite { generation: self.rotations, flush_waiting: false }
    }

    /// Pass `pass`, begun at swap count `began`, has returned at swap count
    /// `swaps` with a set (`overflow_gen`: when the pass overflowed and
    /// committed during the pass, the last generation that received a write).
    fn pass_end(&mut self, pass: u64, began: u64, swaps: u64, overflow_gen: Option<u64>) -> End {
        if self.rotations == 0 {
            return End::Native(Why::Unsynced);
        }
        if swaps >= self.rotated_at.saturating_add(STALL_SWAPS) {
            self.owner = 0;
            return End::Stalled { flush_waiting: self.waiting.take().is_some() };
        }
        if let Some(written) = overflow_gen {
            if written == self.rotations && self.owner == 0 {
                self.owner = pass;
            }
            return End::Native(Why::Overflow);
        }
        // A pass that began before its swap interval's rotation belongs to
        // the generation that rotation opens, never to the one still
        // current, even when that one is empty (else an early pass followed
        // by a late one leaves a generation empty).
        let early = self.rotated_at < began;
        if !early && (self.owner == 0 || self.owner == pass) {
            self.owner = pass;
            return End::Now;
        }
        if self.waiting.is_none() {
            self.waiting = Some(Waiting { pass, began });
            return End::Defer;
        }
        End::Native(Why::Extra)
    }

    /// The rotation has run at swap count `swaps`, leaving `selectors`.
    fn rotated(&mut self, swaps: u64, selectors: [u32; 2]) -> Rotated {
        let first = self.rotations == 0;
        let flipped = selectors[0] == self.selectors[0] ^ 1 && selectors[1] == self.selectors[1] ^ 1;
        self.rotations = self.rotations.saturating_add(1);
        self.rotated_at = swaps;
        self.selectors = selectors;
        self.owner = 0;
        let Some(waiting) = self.waiting.take() else {
            return Rotated::Idle;
        };
        if !first && !flipped {
            return Rotated::FlushForeign;
        }
        self.owner = waiting.pass;
        if swaps > waiting.began.saturating_add(1) { Rotated::ReplayStale } else { Rotated::Replay }
    }
}

// ---------------------------------------------------------------------------
// The readers' counts, free of guest memory.

/// One of the two disturber managers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Manager {
    A = 0,
    B = 1,
}

impl Manager {
    const BOTH: [Manager; 2] = [Manager::A, Manager::B];

    fn index(self) -> usize {
        self as usize
    }
}

/// The counts one thread's water pass has read under each manager's lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReaderCache {
    /// A water pass is running on this thread.
    active: bool,
    staged: [Option<i32>; 2],
}

/// What an unlocked count read gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Read {
    value: i32,
    /// The pass had read this manager's count under its lock.
    hit: bool,
    /// ... and the title's count has changed since.
    tear: bool,
}

impl ReaderCache {
    const IDLE: Self = Self { active: false, staged: [None; 2] };
    const ENTERED: Self = Self { active: true, staged: [None; 2] };

    /// The count read under `manager`'s lock; a later one replaces it.
    fn record(&mut self, manager: Manager, count: i32) {
        if self.active {
            self.staged[manager.index()] = Some(count);
        }
    }

    /// An unlocked read of `manager`'s count that found `live`: the count
    /// read under the lock when there is one, else `live`.
    fn resolve(&self, manager: Manager, live: i32) -> Read {
        match self.staged[manager.index()] {
            Some(staged) if self.active => Read { value: staged, hit: true, tear: live != staged },
            _ => Read { value: live, hit: false, tear: false },
        }
    }
}

// ---------------------------------------------------------------------------
// Counters (read by the log line).

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum Count {
    /// Pass sets ended under the locks.
    Sets,
    /// Records committed through the title's append.
    Records,
    /// Records the title's append refused (its bank was full).
    Rejected,
    Now,
    Deferred,
    /// Waiting sets appended at their rotation.
    Replayed,
    /// Waiting sets appended early: before a stalled pass's or by a foreign rotation.
    Recovered,
    Unsynced,
    Stalled,
    Overflow,
    Extra,
    /// Sets ended after it went off for the run.
    AfterOff,
    Stale,
    Foreign,
    /// Waiting sets left when it went off for the run (at most one).
    Dropped,
    ReaderHits,
    ReaderTears,
    Len,
}

/// A counter on a cache line of its own: they are written from several threads.
#[repr(align(64))]
struct Slot(AtomicU64);

static COUNTS: [Slot; Count::Len as usize] = [const { Slot(AtomicU64::new(0)) }; Count::Len as usize];

fn bump(c: Count) {
    bump_by(c, 1);
}

fn bump_by(c: Count, n: u64) {
    COUNTS[c as usize].0.fetch_add(n, Relaxed);
}

fn counted(c: Count) -> u64 {
    COUNTS[c as usize].0.load(Relaxed)
}

// ---------------------------------------------------------------------------
// Guest side.

/// The title image's base; stored before the first hook is placed.
static BASE: AtomicUsize = AtomicUsize::new(0);
/// The water pass's caller as it was, for its detour.
static WATER_PASS_ORIG: AtomicUsize = AtomicUsize::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);
/// Frame swaps so far: a count compared between threads, which publishes
/// no data, so every access is `Relaxed`.
static SWAPS: AtomicU64 = AtomicU64::new(0);

/// A copy of one submitted record. The title's append reads it with
/// aligned 16-byte loads, so it is 16-byte aligned.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Record([u8; RECORD]);

struct Entry {
    manager: Manager,
    record: Record,
}

const _: () = assert!(std::mem::align_of::<Record>() == 16);
const _: () = assert!(std::mem::offset_of!(Entry, record).is_multiple_of(16));

/// One pass's records, in submission order.
struct Set {
    pass: u64,
    began: u64,
    /// The set passed [`SET_CAP`] and was committed during the pass.
    overflow: bool,
    /// The last generation that received an overflow write during this pass.
    written_gen: Option<u64>,
    /// Never grows past [`SET_CAP`]: allocated once per buffer.
    entries: Vec<Entry>,
}

impl Set {
    fn new() -> Box<Self> {
        Box::new(Self {
            pass: 0,
            began: 0,
            overflow: false,
            written_gen: None,
            entries: Vec::with_capacity(SET_CAP),
        })
    }

    fn reset(&mut self, pass: u64, began: u64) {
        self.pass = pass;
        self.began = began;
        self.overflow = false;
        self.written_gen = None;
        self.entries.clear();
    }
}

thread_local! {
    /// The set of the pass open on this thread; taken out of the cell
    /// whenever it is worked on, so no reference into the cell lives across
    /// a call into the title.
    static STAGE: Cell<Option<Box<Set>>> = const { Cell::new(None) };
    /// A water pass is open on this thread.
    static OPEN: Cell<bool> = const { Cell::new(false) };
    /// The record the water pass is submitting on this thread right now.
    static INPUT: Cell<usize> = const { Cell::new(0) };
    static READER_CACHE: Cell<ReaderCache> = const { Cell::new(ReaderCache::IDLE) };
}

/// The ledger and the buffer of the one waiting set, touched only by a
/// thread that owns both managers' guest locks.
struct State {
    ledger: Ledger,
    /// The waiting set while the ledger has one; otherwise an empty buffer.
    spare: Option<Box<Set>>,
}

/// Whether a guarded state currently holds a waiting pass set.
trait HasWaiting {
    fn has_waiting(&self) -> bool;
}

impl HasWaiting for State {
    fn has_waiting(&self) -> bool {
        self.ledger.waiting.is_some()
    }
}

/// Status bits in [`SharedGate::status`]: one byte gives `active`, `waiting`,
/// and `drop_counted` a single atomic modification order (no `SeqCst` Dekker
/// pair across separate flags).
const BIT_ACTIVE: u8 = 1 << 0;
const BIT_WAITING: u8 = 1 << 1;
const BIT_DROP_COUNTED: u8 = 1 << 2;

/// The gate's atomic status word.
trait GateStatus {
    fn load_acq(&self) -> u8;
    fn fetch_update_acqrel(&self, f: impl FnMut(u8) -> Option<u8>) -> Result<u8, u8>;
}

impl GateStatus for AtomicU8 {
    fn load_acq(&self) -> u8 {
        self.load(Acquire)
    }

    fn fetch_update_acqrel(&self, f: impl FnMut(u8) -> Option<u8>) -> Result<u8, u8> {
        self.fetch_update(AcqRel, Acquire, f)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LockFail {
    WouldBlock,
    Poisoned,
}

/// The gate's non-blocking mutex.
trait GateMutex<T> {
    type Guard<'a>: DerefMut<Target = T>
    where
        Self: 'a,
        T: 'a;

    fn try_acquire(&self) -> Result<Self::Guard<'_>, LockFail>;
}

impl<T> GateMutex<T> for Mutex<T> {
    type Guard<'a>
        = MutexGuard<'a, T>
    where
        T: 'a;

    fn try_acquire(&self) -> Result<Self::Guard<'_>, LockFail> {
        self.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => LockFail::WouldBlock,
            TryLockError::Poisoned(_) => LockFail::Poisoned,
        })
    }
}

/// Side effects fired at most once when the gate latches off or detects a
/// waiting set left behind after latch-off.
trait GateSink {
    fn on_latch_off(&self, why: &str);
    fn on_dropped(&self);
}

struct ProdSink;

impl GateSink for ProdSink {
    fn on_latch_off(&self, why: &str) {
        tracing::warn!(
            "water order: {why}; off for the rest of this run, every water disturber takes the title's own path (said once)"
        );
    }

    fn on_dropped(&self) {
        bump(Count::Dropped);
        tracing::warn!(
            "water order: one held set of water disturbers was dropped when it went off; that frame may miss its ripples (said once)"
        );
    }
}

/// Win32-free synchronization gate for the shared water-order state.
///
/// Exclusive access comes from `M::try_acquire` (non-blocking `Mutex::try_lock`,
/// never waiting and never aliasing, with no `unsafe`). Lock order is always
/// title manager locks (A, then B) -> `SHARED` (non-blocking), and callers
/// drop the guard before invoking any title append.
struct SharedGate<T: HasWaiting, W: GateStatus, M: GateMutex<T>, S: GateSink> {
    state: M,
    /// Bitmask of `BIT_ACTIVE`, `BIT_WAITING`, and `BIT_DROP_COUNTED`.
    status: W,
    sink: S,
    _marker: PhantomData<fn() -> T>,
}

impl SharedGate<State, AtomicU8, Mutex<State>, ProdSink> {
    const fn new_prod() -> Self {
        Self {
            state: Mutex::new(State { ledger: Ledger::new(), spare: None }),
            status: AtomicU8::new(0),
            sink: ProdSink,
            _marker: PhantomData,
        }
    }

    /// Returns an emptied buffer to `spare` for reuse without blocking.
    fn try_return_spare(&self, spare: Box<Set>) {
        if let Ok(mut guard) = self.state.try_acquire()
            && guard.spare.is_none()
        {
            guard.spare = Some(spare);
        }
    }
}

impl<T: HasWaiting, W: GateStatus, M: GateMutex<T>, S: GateSink> SharedGate<T, W, M, S> {
    /// Acquire: pairs with `activate` and `latch_off`'s AcqRel RMWs on `status`.
    fn is_active(&self) -> bool {
        (self.status.load_acq() & BIT_ACTIVE) != 0
    }

    /// AcqRel: publishes `BASE` and the installed hooks to hook threads.
    fn activate(&self) {
        let _ = self.status.fetch_update_acqrel(|cur| Some(cur | BIT_ACTIVE));
    }

    /// Exclusive guard when the calling thread owns both managers' guest locks
    /// (`owns_locks`) and no other guard is out; otherwise turns the order off
    /// for the run.
    fn enter(&self, owns_locks: bool) -> Option<SharedGuard<'_, T, W, M, S>> {
        if !owns_locks {
            self.latch_off("the title's manager locks are not held as verified");
            return None;
        }
        match self.state.try_acquire() {
            Ok(guard) => Some(SharedGuard { gate: self, guard, _not_send: PhantomData }),
            Err(LockFail::WouldBlock) => {
                self.latch_off("its shared state was entered twice");
                None
            }
            Err(LockFail::Poisoned) => {
                self.latch_off("its shared state was poisoned by a panicked hook");
                None
            }
        }
    }

    /// Turns the order off for the rest of the run (said once) and counts a
    /// waiting set left behind (once), serialized with `SharedGuard::drop` in
    /// `status`'s single modification order.
    fn latch_off(&self, why: &str) {
        let mut latched_now = false;
        let mut counted_now = false;
        // AcqRel: pairs with `SharedGuard::drop`'s `fetch_update_acqrel` on
        // the same `status` word so `on_latch_off` and `on_dropped` each fire
        // at most once and a waiting set left at latch-off is never missed.
        let _ = self.status.fetch_update_acqrel(|cur| {
            latched_now = (cur & BIT_ACTIVE) != 0;
            let mut next = cur & !BIT_ACTIVE;
            counted_now = (next & BIT_WAITING) != 0 && (next & BIT_DROP_COUNTED) == 0;
            if counted_now {
                next |= BIT_DROP_COUNTED;
            }
            Some(next)
        });
        if latched_now {
            self.sink.on_latch_off(why);
        }
        if counted_now {
            self.sink.on_dropped();
        }
    }
}

/// Exclusive access to a [`SharedGate`]'s state.
struct SharedGuard<'a, T: HasWaiting, W: GateStatus, M: GateMutex<T>, S: GateSink> {
    gate: &'a SharedGate<T, W, M, S>,
    guard: M::Guard<'a>,
    /// The guard stays on the thread that owns the locks.
    _not_send: PhantomData<*const ()>,
}

impl<T: HasWaiting, W: GateStatus, M: GateMutex<T>, S: GateSink> SharedGuard<'_, T, W, M, S> {
    fn state(&mut self) -> &mut T {
        &mut self.guard
    }
}

impl<T: HasWaiting, W: GateStatus, M: GateMutex<T>, S: GateSink> Drop for SharedGuard<'_, T, W, M, S> {
    fn drop(&mut self) {
        let waiting = self.guard.has_waiting();
        let mut counted_now = false;
        // AcqRel: pairs with `latch_off`'s `fetch_update_acqrel` on `status`
        // while `self.guard` is still held, so no other holder can overwrite
        // `BIT_WAITING` before the mutex releases.
        let _ = self.gate.status.fetch_update_acqrel(|cur| {
            let mut next = if waiting { cur | BIT_WAITING } else { cur & !BIT_WAITING };
            counted_now = waiting && (next & BIT_ACTIVE) == 0 && (next & BIT_DROP_COUNTED) == 0;
            if counted_now {
                next |= BIT_DROP_COUNTED;
            }
            Some(next)
        });
        if counted_now {
            self.gate.sink.on_dropped();
        }
        // `self.guard` drops next (mutex Release), publishing every write to `T`
        // to any subsequent `enter`.
    }
}

static SHARED: SharedGate<State, AtomicU8, Mutex<State>, ProdSink> = SharedGate::new_prod();
type Shared = SharedGuard<'static, State, AtomicU8, Mutex<State>, ProdSink>;

fn enter_shared(id: u32) -> Option<Shared> {
    SHARED.enter(owns(Manager::A, id) && owns(Manager::B, id))
}

fn latch_off(why: &str) {
    SHARED.latch_off(why);
}

/// Runs a hook's own logic without letting a panic unwind into the
/// title's frames; a panic turns the order off for the run.
fn guarded<R>(f: impl FnOnce() -> R) -> Option<R> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => Some(r),
        Err(_) => {
            latch_off("a hook panicked");
            None
        }
    }
}

type Title1 = unsafe extern "system" fn(usize) -> usize;
type Title2 = unsafe extern "system" fn(usize, usize) -> usize;
type Title4 = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;
type CountFn = unsafe extern "system" fn(usize) -> i32;

fn base() -> usize {
    // Acquire: pairs with the Release store in `install`, made before any hook could run.
    BASE.load(Acquire)
}

fn manager(m: Manager) -> usize {
    base() + MANAGERS[m.index()]
}

/// Which manager `addr` is, if either.
fn manager_at(addr: usize) -> Option<Manager> {
    Manager::BOTH.into_iter().find(|&m| manager(m) == addr)
}

fn lock_of(m: Manager) -> usize {
    manager(m) + LOCK
}

/// Calls the title function at `rva` with the argument registers a hook received.
fn call4(rva: usize, a: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: `rva` is one of the title functions `checks` verified before
    // BASE was stored, called on the thread that reached the hook with the
    // registers it passed; none of them takes a vector or stack argument.
    unsafe { std::mem::transmute::<usize, Title4>(base() + rva)(a, b, c, d) }
}

fn call1(rva: usize, a: usize) -> usize {
    // SAFETY: as `call4`; the lock and unlock routines take one argument.
    unsafe { std::mem::transmute::<usize, Title1>(base() + rva)(a) }
}

/// The title's append of `record` to manager `m`'s write bank.
fn append(m: usize, record: usize) -> usize {
    // SAFETY: as `call4`; the append reads only `rcx` (manager) and `rdx`
    // (record), and `record` points at a whole, 16-byte aligned copy.
    unsafe { std::mem::transmute::<usize, Title2>(base() + APPEND_FN)(m, record) }
}

/// The title's count of manager `m`'s published bank.
fn count_of(m: usize) -> i32 {
    // SAFETY: as `call4`; the count reads only `rcx`.
    unsafe { std::mem::transmute::<usize, CountFn>(base() + COUNT_FN)(m) }
}

fn load_u32(addr: usize) -> u32 {
    // SAFETY: a 4-aligned field of the mapped image or of the title's
    // thread-local block (checked in `checks`); the title writes it from
    // other threads, so it is read as an atomic.
    unsafe { AtomicU32::from_ptr(addr as *mut u32) }.load(Relaxed)
}

fn load_u64(addr: usize) -> u64 {
    // SAFETY: as `load_u32`, 8-aligned (asserted on the offsets).
    unsafe { AtomicU64::from_ptr(addr as *mut u64) }.load(Relaxed)
}

fn selector(m: Manager) -> u32 {
    load_u32(manager(m) + SELECTOR)
}

/// How many records manager `m`'s write bank holds.
fn write_count(m: Manager) -> u32 {
    load_u32(manager(m) + BANKS[(selector(m) & 1) as usize] + 4)
}

/// The guest owner id of this thread, as the title's lock routine writes
/// it; 0 when this thread has no title TLS block (never owns a lock).
fn guest_id() -> u32 {
    larp_loader::title_tls_block().map_or(0, |block| load_u32(block + GUEST_ID))
}

/// The calling thread (guest id `id`) owns `m`'s lock.
fn owns(m: Manager, id: u32) -> bool {
    id != 0 && id != u32::MAX && (load_u64(lock_of(m)) >> 32) as u32 == id
}

/// Both managers' guest locks, taken A then B (the order the rotation takes
/// them) through the title's own lock routine, and released B then A, also
/// when a panic unwinds.
struct TitleLocks(());

impl TitleLocks {
    fn take() -> Self {
        call1(LOCK_FN, lock_of(Manager::A));
        call1(LOCK_FN, lock_of(Manager::B));
        Self(())
    }
}

impl Drop for TitleLocks {
    fn drop(&mut self) {
        call1(UNLOCK_FN, lock_of(Manager::B));
        call1(UNLOCK_FN, lock_of(Manager::A));
    }
}

/// Appends one record through the title's own append; counts if the title
/// refused it. The caller owns both managers' locks.
fn append_checked(m: Manager, record: usize) {
    let before = write_count(m);
    append(manager(m), record);
    if write_count(m) == before {
        bump(Count::Rejected);
    }
}

/// Appends one overflowing record and counts it. The caller owns both locks.
fn commit_one(m: Manager, record: usize) {
    append_checked(m, record);
    bump(Count::Records);
}

/// Appends a set, in order, through the title's own append; counts what it
/// refused. The caller owns both managers' locks.
fn commit(set: &Set) {
    for entry in &set.entries {
        append_checked(entry.manager, entry.record.0.as_ptr() as usize);
    }
    bump_by(Count::Records, set.entries.len() as u64);
}

/// Appends a waiting set taken out of [`SHARED`], then returns its emptied
/// buffer to `spare` for reuse. The caller owns both guest locks and does not
/// hold `SHARED`.
fn flush_waiting_set(mut waiting: Box<Set>) {
    commit(&waiting);
    waiting.entries.clear();
    SHARED.try_return_spare(waiting);
}

fn emptied(mut set: Box<Set>) -> Box<Set> {
    set.entries.clear();
    set.overflow = false;
    set.written_gen = None;
    set
}

/// A water pass open on this thread; closing it clears `OPEN`.
struct OpenPass(());

impl Drop for OpenPass {
    fn drop(&mut self) {
        OPEN.set(false);
    }
}

fn open_pass() -> Option<OpenPass> {
    if !SHARED.is_active() || OPEN.get() {
        return None;
    }
    let pass = PASSES.fetch_add(1, Relaxed) + 1;
    let began = SWAPS.load(Relaxed);
    let mut set = STAGE.try_with(Cell::take).ok()?.unwrap_or_else(Set::new);
    set.reset(pass, began);
    STAGE.try_with(|s| s.set(Some(set))).ok()?;
    OPEN.set(true);
    Some(OpenPass(()))
}

fn close_pass(open: OpenPass) {
    // OPEN is false from here: appends, ours included, take the title's path.
    drop(open);
    let Ok(Some(set)) = STAGE.try_with(Cell::take) else {
        return;
    };
    let keep = if set.entries.is_empty() && !set.overflow { Some(set) } else { end(set) };
    let _ = STAGE.try_with(|s| s.set(keep));
}

/// Commits the closed pass's `set` under both managers' locks as the ledger
/// decides; returns the buffer this thread keeps for its next pass (its
/// own, emptied, or the spare one when its set now waits).
fn end(set: Box<Set>) -> Option<Box<Set>> {
    let _locks = TitleLocks::take();
    let swaps = SWAPS.load(Relaxed);
    bump(Count::Sets);
    if set.overflow {
        bump(Count::Overflow);
    }
    let Some(mut shared) = enter_shared(guest_id()) else {
        // The lock protocol is not as verified (the order is now off): the title's own path.
        commit(&set);
        return Some(emptied(set));
    };
    let end = if SHARED.is_active() {
        shared.state().ledger.pass_end(set.pass, set.began, swaps, set.written_gen)
    } else {
        End::Native(Why::Off)
    };
    let (to_flush, to_commit, keep) = match end {
        End::Defer => {
            bump(Count::Deferred);
            (None, None, shared.state().spare.replace(set).map(emptied))
        }
        End::Stalled { flush_waiting } => {
            let waiting = flush_waiting.then(|| shared.state().spare.take()).flatten();
            (waiting, Some(set), None)
        }
        End::Now | End::Native(_) => (None, Some(set), None),
    };
    // Release the host mutex before calling into the title; `_locks` keeps
    // both guest managers serialized until `commit` returns.
    drop(shared);
    if let Some(waiting) = to_flush {
        flush_waiting_set(waiting);
        bump(Count::Recovered);
    }
    if let Some(set) = to_commit {
        commit(&set);
        match end {
            End::Stalled { .. } => bump(Count::Stalled),
            End::Now => bump(Count::Now),
            End::Native(Why::Unsynced) => bump(Count::Unsynced),
            End::Native(Why::Extra) => bump(Count::Extra),
            End::Native(Why::Off) => bump(Count::AfterOff),
            // Counted above, from the set.
            End::Native(Why::Overflow) | End::Defer => {}
        }
        Some(emptied(set))
    } else {
        keep
    }
}

/// One record arriving after [`SET_CAP`] at swap count `swaps`.
struct OverflowInput {
    manager: Manager,
    record: usize,
    swaps: u64,
}

/// Flushes an overflowing pass's stalled waiter (if any), its staged prefix
/// (if still present), and `input` in order, tracking the generation that
/// received them. Runs under both managers' locks so no rotation can
/// interleave with the writes.
fn flush_overflow<C>(
    ctx: &mut C,
    set: &mut Set,
    input: OverflowInput,
    enter_ledger: impl FnOnce(&mut C, u64, u64) -> OverflowWrite,
    flush_waiting: impl FnOnce(&mut C),
    flush_prefix: impl FnOnce(&mut C, &Set),
    flush_one: impl FnOnce(&mut C, Manager, usize),
) {
    let step = enter_ledger(ctx, set.pass, input.swaps);
    if step.flush_waiting {
        flush_waiting(ctx);
    }
    if !set.entries.is_empty() {
        flush_prefix(ctx, set);
        set.entries.clear();
    }
    flush_one(ctx, input.manager, input.record);
    set.overflow = true;
    set.written_gen = Some(step.generation);
}

/// Keeps a copy of `record` in the open pass's set. Past [`SET_CAP`], drains
/// any stalled waiting set first, commits the staged prefix (if any) and the
/// new record under both managers' locks, and records which generation
/// received the write.
fn keep(set: &mut Set, manager: Manager, record: usize) -> bool {
    if !set.overflow && set.entries.len() < SET_CAP {
        // SAFETY: `record` is the record the water pass is submitting on this
        // thread right now (INPUT matched it), which the router hands to the
        // append; RECORD covers every byte the append reads.
        let bytes = unsafe { (record as *const [u8; RECORD]).read_unaligned() };
        set.entries.push(Entry { manager, record: Record(bytes) });
        return true;
    }
    let _locks = TitleLocks::take();
    let swaps = SWAPS.load(Relaxed);
    let Some(mut shared) = enter_shared(guest_id()) else {
        if !set.entries.is_empty() {
            commit(set);
            set.entries.clear();
        }
        set.overflow = true;
        return false;
    };
    if !SHARED.is_active() {
        drop(shared);
        if !set.entries.is_empty() {
            commit(set);
            set.entries.clear();
        }
        set.overflow = true;
        return false;
    }
    let mut waiting: Option<Box<Set>> = None;
    flush_overflow(
        &mut waiting,
        set,
        OverflowInput { manager, record, swaps },
        |w, pass, sw| {
            let step = shared.state().ledger.overflow_write(pass, sw);
            if step.flush_waiting {
                *w = shared.state().spare.take();
            }
            // Release the host mutex before calling into the title.
            drop(shared);
            step
        },
        |w| {
            if let Some(waiting) = w.take() {
                flush_waiting_set(waiting);
            }
            bump(Count::Recovered);
        },
        |_, prefix| commit(prefix),
        |_, m, r| commit_one(m, r),
    );
    true
}

/// Whether the record the router hands to the append was kept (`true`) or
/// is the title's to append (`false`).
fn stage(m: usize, record: usize) -> bool {
    if record == 0 || !OPEN.get() || INPUT.get() != record || !SHARED.is_active() {
        return false;
    }
    let Some(manager) = manager_at(m) else {
        return false;
    };
    let Ok(Some(mut set)) = STAGE.try_with(Cell::take) else {
        return false;
    };
    let kept = keep(&mut set, manager, record);
    let _ = STAGE.try_with(|s| s.set(Some(set)));
    kept
}

fn rotated(m: usize) {
    if !SHARED.is_active() || manager_at(m) != Some(Manager::A) {
        return;
    }
    let swaps = SWAPS.load(Relaxed);
    let selectors = [selector(Manager::A), selector(Manager::B)];
    // The rotation returns holding both locks; `enter_shared` checks that.
    let Some(mut shared) = enter_shared(guest_id()) else {
        return;
    };
    let action = shared.state().ledger.rotated(swaps, selectors);
    let waiting = (action != Rotated::Idle).then(|| shared.state().spare.take()).flatten();
    // Release the host mutex before calling into the title; the rotation
    // still holds both guest locks.
    drop(shared);
    if let Some(waiting) = waiting {
        flush_waiting_set(waiting);
    }
    match action {
        Rotated::Idle => {}
        Rotated::Replay => bump(Count::Replayed),
        Rotated::ReplayStale => {
            bump(Count::Replayed);
            bump(Count::Stale);
        }
        Rotated::FlushForeign => {
            bump(Count::Recovered);
            bump(Count::Foreign);
        }
    }
}

/// Restores this thread's reader cache to what it was when the water pass's
/// caller was entered (nested calls included).
struct ReaderScope(ReaderCache);

impl ReaderScope {
    fn enter() -> Self {
        Self(READER_CACHE.replace(ReaderCache::ENTERED))
    }
}

impl Drop for ReaderScope {
    fn drop(&mut self) {
        READER_CACHE.set(self.0);
    }
}

/// Restores the record the outer submission was submitting.
struct InputScope(usize);

impl InputScope {
    fn enter(record: usize) -> Self {
        Self(INPUT.replace(record))
    }
}

impl Drop for InputScope {
    fn drop(&mut self) {
        INPUT.set(self.0);
    }
}

// ---------------------------------------------------------------------------
// The hooks. Each passes the title's call through whatever it decides; the
// title's function runs exactly once, outside any `catch_unwind`.

/// The water pass (replaces the call at `0xA8DE37`).
extern "system" fn pass(a: usize, b: usize, c: usize, d: usize) -> usize {
    let open = guarded(open_pass).flatten();
    let r = call4(PASS_FN, a, b, c, d);
    if let Some(open) = open {
        guarded(move || close_pass(open));
    }
    r
}

/// A submission from the water pass (replaces the three calls in `0xAA4300`).
extern "system" fn submit(record: usize, b: usize, c: usize, d: usize) -> usize {
    let _input = InputScope::enter(record);
    call4(SUBMIT_FN, record, b, c, d)
}

/// The router's tail jump into the append (replaces the jump at `0xED06AA`).
extern "system" fn route(m: usize, record: usize) -> usize {
    if guarded(|| stage(m, record)).unwrap_or(false) {
        return 0; // the water pass's submissions do not read the result
    }
    append(m, record)
}

/// The rotation (replaces the thunk's tail jump at `0x395984`); returns
/// holding both locks, as the title's rotation does.
extern "system" fn rotate(a: usize, b: usize, c: usize, d: usize) -> usize {
    let r = call4(ROTATE_FN, a, b, c, d);
    guarded(|| rotated(a));
    r
}

/// The engine's frame swap (replaces the call at `0x8DE424`).
extern "system" fn swap(a: usize, b: usize, c: usize, d: usize) -> usize {
    let r = call4(SWAP_FN, a, b, c, d);
    let n = SWAPS.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(LOG_EVERY_SWAPS) {
        guarded(log_counts);
    }
    r
}

/// The water pass's caller (detoured at `0xA8DDE0`): the span the readers'
/// counts are held for.
extern "system" fn water_pass_outer(a: usize) -> usize {
    let scope = SHARED.is_active().then(ReaderScope::enter);
    // SAFETY: `detour` stored the original's entry (Release) before it
    // patched the function, so this Acquire load sees it whenever this hook
    // runs; the title caller passes one integer argument in `ecx`.
    let r = unsafe { std::mem::transmute::<usize, Title1>(WATER_PASS_ORIG.load(Acquire))(a) };
    drop(scope);
    r
}

/// The count read under the manager's lock (replaces the call at `0x62AEF0`):
/// kept on the thread, nothing else.
extern "system" fn count_locked(m: usize) -> i32 {
    let count = count_of(m);
    if SHARED.is_active()
        && let Some(manager) = manager_at(m)
    {
        let mut cache = READER_CACHE.get();
        cache.record(manager, count);
        READER_CACHE.set(cache);
    }
    count
}

/// A count read without the lock (replaces the seven unlocked calls).
extern "system" fn count_unlocked(m: usize) -> i32 {
    let live = count_of(m);
    guarded(|| resolve_count(m, live)).unwrap_or(live)
}

fn resolve_count(m: usize, live: i32) -> i32 {
    if !SHARED.is_active() {
        return live;
    }
    let Some(manager) = manager_at(m) else {
        return live;
    };
    let read = READER_CACHE.get().resolve(manager, live);
    if read.hit {
        bump(Count::ReaderHits);
    }
    if read.tear {
        bump(Count::ReaderTears);
    }
    read.value
}

/// The sum of the counts that say something went wrong, when last logged.
static LOGGED: AtomicU64 = AtomicU64::new(0);

/// Says the counts when one that should stay 0 has moved (a record the
/// title refused, a foreign rotation, a dropped set): a healthy run is silent.
fn log_counts() {
    let sum = counted(Count::Rejected) + counted(Count::Foreign) + counted(Count::Dropped);
    if LOGGED.swap(sum, Relaxed) == sum {
        return;
    }
    let state = if SHARED.is_active() { "on" } else { "off for this run" };
    let (hits, tears) = (counted(Count::ReaderHits), counted(Count::ReaderTears));
    tracing::info!(
        "water order ({state}): {sets} pass sets since start ({records} records, {rejected} refused by the title): {now} appended at once, {deferred} held for their rotation, {replayed} replayed at it ({stale} of them late)\n  title's order kept: {unsynced} before the first rotation, {stalled} with rotations stopped, {overflow} past {SET_CAP} records, {extra} with a set already waiting, {after_off} after it went off\n  waiting sets: {recovered} appended early, {foreign} after another rotation (expected 0), {dropped} dropped (expected 0)\n  unlocked count reads held to the locked one: {hits}, {tears} of them would have read another count",
        sets = counted(Count::Sets),
        records = counted(Count::Records),
        rejected = counted(Count::Rejected),
        now = counted(Count::Now),
        deferred = counted(Count::Deferred),
        replayed = counted(Count::Replayed),
        stale = counted(Count::Stale),
        unsynced = counted(Count::Unsynced),
        stalled = counted(Count::Stalled),
        overflow = counted(Count::Overflow),
        extra = counted(Count::Extra),
        after_off = counted(Count::AfterOff),
        recovered = counted(Count::Recovered),
        foreign = counted(Count::Foreign),
        dropped = counted(Count::Dropped),
    );
}

// ---------------------------------------------------------------------------
// Installation.

/// `len` bytes of the image at `at`, if they lie inside its `size` bytes.
///
/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn image_bytes<'a>(base: usize, size: usize, at: usize, len: usize) -> Option<&'a [u8]> {
    let end = at.checked_add(len)?;
    // SAFETY: inside the mapped image (checked against its size above).
    (end <= size).then(|| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) })
}

/// Every byte, site and field above, checked against the image before
/// anything is written.
///
/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn checks(base: usize, size: usize) -> Result<(), String> {
    let tls_redirected = larp_loader::title_tls_index().is_some_and(|i| i != 0);
    // SAFETY: the caller's image.
    checks_with(size, tls_redirected, |at, len| unsafe { image_bytes(base, size, at, len) })
}

fn checks_with<'a>(
    size: usize,
    tls_redirected: bool,
    mut bytes: impl FnMut(usize, usize) -> Option<&'a [u8]>,
) -> Result<(), String> {
    for (at, want, what) in VERIFY {
        if bytes(at, want.len()) != Some(want) {
            return Err(format!("{what} at title+{at:#x} is not as verified"));
        }
    }
    if !bytes(LOCK_TLS_LOAD_AT, LOCK_TLS_LOAD_RAW.len())
        .is_some_and(|got| tls_load_matches(got, tls_redirected))
    {
        return Err(format!("the lock's TLS load at title+{LOCK_TLS_LOAD_AT:#x} is not as verified"));
    }
    for site in sites() {
        if bytes(site.at, 5) != Some(&site.bytes[..]) || site.decoded() != site.to || site.to >= size {
            return Err(format!("the branch at title+{:#x} is not the one to title+{:#x}", site.at, site.to));
        }
    }
    for m in MANAGERS {
        for (field, len) in [(LOCK, 8), (SELECTOR, 4), (BANKS[0], 8), (BANKS[1], 8)] {
            if m.checked_add(field).and_then(|f| f.checked_add(len)).is_none_or(|end| end > size) {
                return Err(format!("the manager at title+{m:#x} lies past the image"));
            }
        }
    }
    Ok(())
}

/// Takes over `site` (a call or a tail jump, by its opcode) for `hook`.
///
/// # Safety
/// As `larp_loader::call_site` and `larp_loader::jmp_site`; `hook` has the
/// signature of `site.to`.
unsafe fn take_over(base: usize, site: Site, hook: usize) -> Result<(), larp_loader::DetourError> {
    // SAFETY: the caller's promise.
    unsafe {
        if site.bytes[0] == 0xe9 {
            larp_loader::jmp_site(base + site.at, &site.bytes, hook)
        } else {
            larp_loader::call_site(base + site.at, &site.bytes, hook)
        }
    }
}

/// Places every hook, readers first; stops at the first failure.
///
/// # Safety
/// `base` is the image `checks` passed; no title thread runs yet.
unsafe fn place(base: usize) -> Result<(), larp_loader::DetourError> {
    // SAFETY: verified sites of the image (`checks`), each replacement with
    // the replaced callee's signature; no title thread runs yet.
    unsafe {
        larp_loader::detour(
            base + WATER_PASS_OUTER_FN,
            &WATER_PASS_DISPLACED,
            &[],
            water_pass_outer as *const () as usize,
            &WATER_PASS_ORIG,
        )?;
        take_over(base, COUNT_LOCKED_SITE, count_locked as *const () as usize)?;
        for site in COUNT_UNLOCKED_SITES {
            take_over(base, site, count_unlocked as *const () as usize)?;
        }
        take_over(base, PASS_SITE, pass as *const () as usize)?;
        for site in SUBMIT_SITES {
            take_over(base, site, submit as *const () as usize)?;
        }
        take_over(base, SWAP_SITE, swap as *const () as usize)?;
        take_over(base, ROUTE_TAIL, route as *const () as usize)?;
        take_over(base, ROTATE_TAIL, rotate as *const () as usize)
    }
}

/// Hooks the water disturbers' writers and readers of the image (BLAKE3
/// `blake3_hex`, `size` bytes at `base`) when it is build 1.0.2.1 with
/// every checked byte as expected; on another build nothing is read or
/// written.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs
/// yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    // SAFETY: the caller's image.
    if let Err(why) = unsafe { checks(base, size) } {
        tracing::warn!("water order: left out, nothing placed: {why}");
        return;
    }
    // Release: pairs with `base()`. Stored before the first hook is placed,
    // so if a later one fails, those already placed still reach the title.
    BASE.store(base, Release);
    // SAFETY: the image `checks` passed; no title thread runs yet.
    match unsafe { place(base) } {
        // Pairs with the hooks' Acquire loads; BASE is set.
        Ok(()) => SHARED.activate(),
        Err(e) => tracing::warn!(
            "water order: a hook could not be placed ({e}); those placed pass straight through"
        ),
    }
}
