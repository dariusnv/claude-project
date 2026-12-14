//! Readback objects: the buffers the title creates with the readback mark
//! (bit 2 of the GPU's kind, `(mem_flags >> 3) & 2`) and a GPU-write bind,
//! in either heap: the members of the readback rings `gbuf_readback_create`
//! 0x141D40F90 makes. The GPU
//! writes them
//! (shaders through UAV views, copies into the ring's write slot), the
//! title marks the write at its recording (`gbuf_readback_mark_written`,
//! a frame stamp, no fence) and reads the member 2 to 3 frames later
//! through `gbuf_readback_try_lock` (a `tex_lock` of mode 1, a Map for
//! reading) [V].
//!
//! Each is the GPU's from its creation to its release (taken at
//! `crate::wcheap::registering`): one card buffer, never refreshed from
//! title memory, never asked about, snapshotted or compared. The ranges the
//! lists of a submission declare written in it are copied behind the
//! submission ([`copies`], in the list `super::behind` records) and land at
//! the title's address once it has run ([`land`]), as the layer's own write.
//! A read lock waits for nothing: it finds the newest copy landed.
//!
//! The CPU writes one kind of them: the vfx triangle collection's members
//! (`pass_vfx_triangle_collection_create_q`, 2000 x 4 B, GPU's kind 3),
//! into which `sub_141F79B60` copies the CPU's records while it holds the
//! read lock, before `sub_1401DB890` unlocks it; the next GPU use of the
//! member reads them [V]. So at each lock's close title memory is compared
//! with what the layer last left there (the last landing, or the last
//! upload) and, where it differs, the whole member goes up to the card
//! ahead of the next submission ([`closing`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{Host, HostList};
use crate::shadow::{Shadow, joined};

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A readback object.
pub(crate) struct Readback {
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// False once released. Holds release off while a landing is writing.
    alive: Mutex<bool>,
    /// True once released: `alive`'s value, set under its lock, for a
    /// reader that need not hold release off.
    dead: AtomicBool,
    /// Read-back buffers with the submission that last used each.
    buffers: Mutex<Vec<(ID3D12Resource, u64)>>,
    /// Odd while the layer writes its title memory (a landing); moved by
    /// every landing and every upload.
    seq: AtomicU64,
    /// Its title memory as the layer last left it (a landing) or sent it
    /// up (an upload); `None` before either, or where it was not readable.
    left: Mutex<Option<Vec<u8>>>,
    /// An upload went up with no settled snapshot: the next close sends
    /// the object again whatever it finds ([`closing`]).
    resend: AtomicBool,
}

impl Readback {
    fn lock_alive(&self) -> std::sync::MutexGuard<'_, bool> {
        self.alive.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks it released, once a landing that is writing has finished
    /// (under `alive`'s lock).
    fn release(&self) {
        let mut alive = self.lock_alive();
        *alive = false;
        self.dead.store(true, Ordering::Release);
    }

    /// A read-back buffer of its size that no submission in the air uses,
    /// noted as used by `number`. One made because all were in the air is
    /// kept too: there are never more than submissions in the air.
    fn buffer(&self, host: &Host, number: u64) -> Option<ID3D12Resource> {
        let finished = crate::host::finished();
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = buffers.iter_mut().find(|(_, used)| *used <= finished) {
            b.1 = number;
            return Some(b.0.clone());
        }
        let buffer = host.read_back_buffer(self.len as u64)?;
        buffers.push((buffer.clone(), number));
        Some(buffer)
    }

    /// Marks the start of a landing write to title memory (even -> odd `seq`).
    fn begin_land(&self) {
        self.seq.fetch_add(1, Ordering::AcqRel);
        std::sync::atomic::fence(Ordering::Release);
    }

    /// Publishes `bytes` (`None`: not readable) and ends a landing write
    /// (odd -> even `seq`) under `self.left` so readers cannot compare a
    /// pre-landing byte snapshot against post-landing bytes.
    fn finish_land(&self, bytes: Option<&[u8]>) {
        let mut slot = self.left.lock().unwrap_or_else(|e| e.into_inner());
        set_left(&mut slot, bytes);
        self.seq.fetch_add(1, Ordering::Release);
    }

    /// Publishes uploaded bytes and advances `seq` by 2 under `self.left`.
    fn finish_upload(&self, bytes: &[u8]) {
        let mut slot = self.left.lock().unwrap_or_else(|e| e.into_inner());
        set_left(&mut slot, Some(bytes));
        self.seq.fetch_add(2, Ordering::Release);
    }

    /// One try at an upload's snapshot: with `seq` even, `out` filled from
    /// title memory (zeros where it is not readable) and published as what
    /// the layer left there if `seq` has not moved since. False if a landing
    /// was writing or ran meanwhile.
    fn try_snapshot(&self, out: &mut Vec<u8>) -> bool {
        let seq = self.seq.load(Ordering::Acquire);
        if seq % 2 != 0 {
            return false;
        }
        if !read_object(self, out) {
            out.fill(0);
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let mut slot = self.left.lock().unwrap_or_else(|e| e.into_inner());
        if self.seq.load(Ordering::Acquire) != seq {
            return false;
        }
        set_left(&mut slot, Some(&out[..]));
        self.seq.fetch_add(2, Ordering::Release);
        true
    }

    /// Fills `out` with its title memory and publishes those bytes as one
    /// snapshot under the `seq` seqlock ([`Self::try_snapshot`]), so a
    /// landing meanwhile neither has bytes from before it sent up over what
    /// the card wrote nor leaves them for the next close to take for a CPU
    /// write. A try that met a landing (a short copy on the completion
    /// thread) is made again; after [`Self::TRIES`] of them the last read
    /// goes up as it is and the next close sends the object again.
    fn snapshot_upload(&self, out: &mut Vec<u8>) {
        for _ in 0..Self::TRIES {
            if self.try_snapshot(out) {
                return;
            }
            std::thread::yield_now();
        }
        self.resend.store(true, Ordering::Release);
        if !read_object(self, out) {
            out.fill(0);
        }
        self.finish_upload(out);
    }

    const TRIES: usize = 8;

    /// Reads its title memory under the `seq` seqlock and compares it with
    /// `self.left` only if `seq` remained unchanged and even across both the
    /// read and the `self.left` lookup.
    fn compare_seqlocked(&self) -> Compared {
        let seq = self.seq.load(Ordering::Acquire);
        if seq % 2 != 0 {
            return Compared::NotJudged;
        }
        SCRATCH.with_borrow_mut(|now| {
            if !read_object(self, now) {
                return Compared::NotJudged;
            }
            std::sync::atomic::fence(Ordering::Acquire);
            let slot = self.left.lock().unwrap_or_else(|e| e.into_inner());
            if self.seq.load(Ordering::Acquire) != seq {
                return Compared::NotJudged;
            }
            match &*slot {
                Some(want) if want[..] == now[..] => Compared::Equal(seq),
                Some(_) => Compared::Different { seq, had_bytes: true },
                None => Compared::Different { seq, had_bytes: false },
            }
        })
    }
}

/// `slot` set to `bytes`, keeping its allocation.
fn set_left(slot: &mut Option<Vec<u8>>, bytes: Option<&[u8]>) {
    match bytes {
        Some(bytes) => {
            let left = slot.get_or_insert_with(Vec::new);
            left.clear();
            left.extend_from_slice(bytes);
        }
        None => *slot = None,
    }
}

/// Outcome of [`Readback::compare_seqlocked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compared {
    /// A landing or upload ran concurrently, or title memory was unreadable.
    NotJudged,
    /// Sample matched `self.left` at the observed even `seq`.
    Equal(u64),
    /// Sample differed from `self.left` (or `self.left` was `None`) at an
    /// uncontested even `seq`.
    Different {
        seq: u64,
        had_bytes: bool,
    },
}

/// By start; they do not overlap.
static OBJECTS: RwLock<BTreeMap<usize, Arc<Readback>>> = RwLock::new(BTreeMap::new());
/// Whether any was made (one relaxed load at every lock otherwise).
static ANY: AtomicBool = AtomicBool::new(false);

fn objects() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.read().unwrap_or_else(|e| e.into_inner())
}

fn objects_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Naming -----

/// The title's creation of `[start, start + len)`, a readback object, was
/// taken as the GPU's (`crate::wcheap::registering`). Another one still
/// standing over its bytes (its release not seen) is let go.
pub(crate) fn created(start: usize, len: usize) {
    let rb = Arc::new(Readback {
        start,
        len,
        alive: Mutex::new(true),
        dead: AtomicBool::new(false),
        buffers: Mutex::default(),
        seq: AtomicU64::new(0),
        left: Mutex::new(None),
        resend: AtomicBool::new(false),
    });
    // What the layer leaves there to begin with is what the creation left:
    // a lock closed before the card copy is made (the title's forced reads)
    // is then judged against it, not taken for a CPU write.
    let mut bytes = Vec::new();
    *rb.left.lock().unwrap_or_else(|e| e.into_inner()) = read_object(&rb, &mut bytes).then_some(bytes);
    let end = start + len;
    let mut map = objects_mut();
    let over: Vec<usize> = map.range(..end).rev().take_while(|(s, r)| *s + r.len > start).map(|(s, _)| *s).collect();
    for s in over {
        if let Some(old) = map.remove(&s) {
            old.release();
        }
    }
    map.insert(start, rb);
    ANY.store(true, Ordering::Release);
    drop(map);
}

/// The readback object that starts at `start`.
pub(crate) fn at(start: usize) -> Option<Arc<Readback>> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    objects().get(&start).cloned()
}

/// The readback object over exactly `[start, start + len)`.
pub(crate) fn of(start: usize, len: usize) -> Option<Arc<Readback>> {
    at(start).filter(|r| r.len == len)
}

/// The readback object at `start` is released (or its creation failed):
/// its name goes and copies still in the air are not written. Whether one
/// was there.
pub(crate) fn released(start: usize) -> bool {
    if !ANY.load(Ordering::Acquire) {
        return false;
    }
    let mut map = objects_mut();
    let Some(rb) = map.remove(&start) else { return false };
    rb.release();
    true
}

// ----- The copies -----

/// The guest-address ranges one list declared written in a card copy.
#[derive(Clone)]
pub(crate) struct Writes {
    pub(crate) shadow: Arc<Shadow>,
    /// Sorted, nonempty intervals. Overlapping and touching intervals are joined.
    pub(crate) ranges: Vec<(usize, usize)>,
}

impl Writes {
    pub(crate) fn insert(&mut self, from: usize, to: usize) {
        let first = self.ranges.partition_point(|&(_, end)| end < from);
        let after = self.ranges.partition_point(|&(start, _)| start <= to);
        if first == after {
            self.ranges.insert(first, (from, to));
        } else {
            self.ranges[first] = (from.min(self.ranges[first].0), to.max(self.ranges[after - 1].1));
            self.ranges.drain(first + 1..after);
        }
    }
}

/// One object's ranges to copy behind a submission, sharing a read-back buffer.
pub(super) struct Copy {
    rb: Arc<Readback>,
    /// Holds the card buffer until the copy has run.
    shadow: Arc<Shadow>,
    buffer: ID3D12Resource,
    /// Sorted, joined ranges copied, as offsets in the object.
    ranges: Vec<(usize, usize)>,
}

/// A copy recorded behind a submission, landed once it has run.
pub(crate) struct Back {
    copy: Copy,
}

/// Whether a list of `runs` declared a range of a readback object written
/// ([`copies`] would copy it behind them); nothing is taken.
pub(super) fn any_written(runs: &[&HostList]) -> bool {
    ANY.load(Ordering::Acquire)
        && runs.iter().any(|run| {
            let mut any = false;
            run.for_each_readback_write(|_| any = true);
            any
        })
}

/// The ranges of readback objects the lists of `runs` declared written
/// (`HostList::readback_writes`), joined per object generation, with one
/// read-back buffer per object.
pub(super) fn copies(host: &Host, runs: &[&HostList], number: u64) -> Vec<Copy> {
    if !ANY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut writes: Vec<(Arc<Readback>, Arc<Shadow>, Vec<_>)> = Vec::new();
    for run in runs {
        run.for_each_readback_write(|w| {
            let Some(rb) = w.shadow.readback().cloned() else { return };
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for &(a, b) in &w.ranges {
                let from = a.saturating_sub(rb.start);
                let to = b.saturating_sub(rb.start).min(rb.len);
                if from < to {
                    ranges.push((from, to));
                }
            }
            if ranges.is_empty() {
                return;
            }
            match writes.iter_mut().find(|(object, _, _)| Arc::ptr_eq(object, &rb)) {
                Some((_, _, merged)) => merged.extend(ranges),
                None => writes.push((rb, w.shadow.clone(), ranges)),
            }
        });
    }
    let mut out = Vec::with_capacity(writes.len());
    for (rb, shadow, ranges) in writes {
        if rb.dead.load(Ordering::Acquire) {
            continue;
        }
        let Some(buffer) = rb.buffer(host, number) else {
            continue;
        };
        out.push(Copy {
            rb,
            shadow,
            buffer,
            ranges: joined(ranges),
        });
    }
    out
}

/// Records `copies` on `list`, behind what the submission's shaders wrote.
pub(super) fn record(list: &ID3D12GraphicsCommandList, copies: &[Copy]) {
    if copies.is_empty() {
        return;
    }
    // SAFETY: an open list; the card buffers and read-back buffers are live
    // (the copies hold them); each range lies inside both (the read-back
    // buffer has the object's size, the card buffer at least that).
    unsafe {
        // Targeted UAV barriers per unique source card buffer (avoids a full-GPU drain).
        let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(copies.len());
        let mut seen: Vec<*mut std::ffi::c_void> = Vec::with_capacity(copies.len());
        for c in copies {
            let raw = windows::core::Interface::as_raw(&c.shadow.buffer);
            if !seen.contains(&raw) {
                seen.push(raw);
                barriers.push(crate::host::uav_barrier_for(&c.shadow.buffer));
            }
        }
        if !barriers.is_empty() {
            list.ResourceBarrier(&barriers);
        }
        for c in copies {
            for &(from, to) in &c.ranges {
                list.CopyBufferRegion(&c.buffer, from as u64, &c.shadow.buffer, from as u64, (to - from) as u64);
            }
        }
    }
}

/// `copies` are recorded behind the submission `last` ends: they land
/// with it ([`land`]).
pub(super) fn recorded(last: &HostList, copies: Vec<Copy>) {
    if copies.is_empty() {
        return;
    }
    let mut backs = Vec::with_capacity(copies.len());
    for c in copies {
        backs.push(Back { copy: c });
    }
    last.defer_readback_backs(backs);
}

thread_local! {
    /// A thread's copy of an object's title memory ([`read_object`]).
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The object's title memory now, read into `into` (resized to its
/// length); false if not readable.
fn read_object(rb: &Readback, into: &mut Vec<u8>) -> bool {
    into.resize(rb.len, 0);
    crate::host::read_title(rb.start as *const u8, into)
}

/// The copies of a submission that has run: each range written at the
/// title's address as the layer's own write.
pub(crate) fn land(backs: Vec<Back>) {
    for back in backs {
        let c = &back.copy;
        let rb = &c.rb;
        let alive = rb.lock_alive();
        if !*alive {
            continue;
        }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: c.ranges[0].0, End: c.ranges.last().unwrap().1 };
        // SAFETY: our read-back buffer, written by the submission that has
        // run; the range lies inside it.
        if unsafe { c.buffer.Map(0, Some(&read), Some(&mut data)) }.is_err() || data.is_null() {
            once!("a readback object's read-back buffer could not be mapped: not written");
            continue;
        }
        rb.begin_land();
        for &(from, to) in &c.ranges {
            let at = rb.start + from;
            let len = to - from;
            crate::watch::our_write(at, len, || {
                // SAFETY: this interval lies in the mapped range and was copied by the GPU.
                crate::host::write_mapped(at as *mut u8, unsafe { data.cast::<u8>().add(from) }, len);
            });
        }
        // SAFETY: mapped above; nothing written.
        unsafe { c.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        // The whole object as the layer leaves it: what a lock's close
        // compares title memory with.
        SCRATCH.with_borrow_mut(|now| rb.finish_land(read_object(rb, now).then_some(&now[..])));
    }
}

/// The object's title memory goes up to its card copy (`crate::shadow`'s
/// uploads): `out` is given the bytes to send (the object's length of
/// them), which are what the layer left on the card.
pub(crate) fn upload_snapshot(rb: &Readback, out: &mut Vec<u8>) {
    rb.snapshot_upload(out);
}

// ----- The title's locks -----

/// `tex_unlock` is about to run on a lock of the readback object `rb`:
/// title memory differing from what the layer last left there is a CPU
/// write, which goes up whole to the card ahead of the next submission.
pub(crate) fn closing(rb: &Readback) {
    // An upload that went up unsettled: sent again whatever is found.
    let resend = rb.resend.swap(false, Ordering::AcqRel);
    if !resend && !matches!(rb.compare_seqlocked(), Compared::Different { .. }) {
        return;
    }
    crate::shadow::readback_written(rb.start as u64);
}
