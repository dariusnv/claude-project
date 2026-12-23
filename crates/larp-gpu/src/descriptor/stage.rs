//! Host views made once per record, for the lists of view slots a draw's
//! tables are read through (`crate::draw`, `table_lists`).
//!
//! The title makes a view once, when it makes the resource, and a draw
//! copies its 32-byte record into the draw's table. None of the making of
//! the record's host view depends on the draw: here a record's host view is
//! made once, in a slot of the staged region of the shader-visible view
//! heap made first ([`use_region`]), and a list names that slot itself.
//! The staged slot holds its host resource. A list takes no hold of the
//! staged views it names: a view that ends waits, its slot and its host
//! resource kept, until every list that could have named it has ended (the
//! order of lists, below).
//!
//! A staged view is the view [`super::host::make`] makes for its record
//! until one of these, which are all there is:
//! - the title releases the resource a table entry's view names
//!   ([`forgot`]): the entry's generation moves;
//! - the host copy a buffer view found by address stops being the answer
//!   for that address ([`changed`]: a title buffer registered or
//!   unregistered there, a taken copy let go, a window made).
//!   A window of memory outside buffers and a texture's host copy are let
//!   go only when nothing holds their host resource, and a staged view
//!   holds it: they do not change under one;
//! - with `crate::texevents` or `crate::formatviews` on, the texture a
//!   placed texture's view shows changes: its entry is made, replaced or
//!   removed at the title's events, or a texture object comes to lie or
//!   lies no more at its address ([`changed`] of the address, by
//!   `crate::texevents` and `crate::resource`).
//!
//! Each is told at its event, and the views it meets answer no more from
//! then on: a bind finds none and makes the view again, in another slot
//! (the old one ends, below, when it is let go). Nothing is checked at a
//! use.
//!
//! **The order of lists.** A draw state that names staged slots is *live*
//! ([`Live`]) from its first bind of tables through lists, with a serial of
//! a count that only grows, until its submission has run or it is reset or
//! dropped (`crate::draw`'s `State`: the title's list, with every host list
//! it was cut into). A staged view ends in one of these ways, which are all
//! there are: a kept view of a table's entry let go or replaced in its
//! entry ([`sweep`], a making); a view kept by address taken out of its map
//! (a change met it, [`sweep`]); a view made at a bind that a change met
//! while it was made (it was never put where another finds it); a set of
//! views of per-frame memory let go by its thread ([`FrameSet`]). Each first
//! makes the view answer no more (the entry's word cleared or replaced and
//! its place in the entry with it, the map's entry removed, the set's slots'
//! owners cleared), and only then reads the count as its stamp and waits
//! ([`retire`]); its slots go back and its host resources are let go when no
//! live list has a serial at or below the stamp. The serial is given and the
//! stamp read under one lock ([`ORDER`]): a list made live after the stamp
//! sees the view answer no more at its first look, and every list that may
//! have looked before is live with a serial at or below the stamp. So what a
//! live list found stands until it ends: a slot it named shows the same
//! view, and the view (its record, its resolved copy or texture) is read
//! through a plain reference, with no lock and no reference count taken for
//! the list ([`take`], [`find`]). A list that stays live holds back every view that
//! ends after it was made live.
//!
//! A view the title made of no resource (its own null views, shown where a
//! pass binds nothing) is staged as the host's null view of its kind.
//!
//! Views not staged, made at a single slot of the list's own: views whose
//! making is refused (they may be made later), and views when no staging
//! slot is free.
//!
//! **Views of resources** (records of a table entry, `super::Views`) are
//! kept in a table by the entry's index: one word answers the generation
//! it was made for and its slot ([`quick`]). A record's entry is locked
//! while its view is made, so it is made once.
//!
//! **Views of placed memory whose end the layer is told** are kept the
//! same way, in a table of their own ([`PLACED_TABLE`]): shader views of
//! placed textures and of mip handles, and views of the buffers of
//! streamed memory (`crate::pieces`: a view the title makes of a buffer
//! object placed in a streamed resource names the object's piece). Their
//! records name the view whole and have no index of `super::Views`; the
//! entry is given at the title's write of the view ([`carry`], [`named`])
//! and its number and generation ride in the record's carried words, which
//! the title's fills and copies take along. A record is not written again
//! when its view's slot changes (a change of what lies at the address, the
//! view let go as idle), so it cannot carry the slot: it carries the entry,
//! whose word gives the slot of the moment. An entry ends when what lies at
//! its address leaves ([`left`]: the registry's entry removed, a mip handle
//! released, `crate::texevents`; a piece released, `crate::pieces`), which
//! is what bounds the table: a title writes views of placed memory without
//! end, and nothing else says when the last record naming one is gone. A
//! view placed at the memory of a texture object ends so only where that
//! memory is released; elsewhere its entry stays, as its texture does
//! (`crate::resource` `PLACED_TEXTURES`). A record whose entry ended names
//! its view by the path below.
//!
//! Other views of placed memory that outlive a frame (placed buffers
//! outside the graphics heap and the pieces' range, whose end nothing
//! tells; a record that carries no entry, or one that ended) are kept in
//! maps by the record's words ([`SHARED`]), and a change finds those it
//! meets by their range ([`RANGED_PLACED`]) and says so on the view. All
//! let a view go that no list used for [`IDLE_FRAMES`] frames ([`sweep`]).
//!
//! **Views of per-frame memory** are not kept so. A placed buffer view
//! whose memory lies in the title's graphics heap (the transient pool and
//! the frame heaps: memory the title hands out anew every frame, with a
//! view made over it by a device call at each use) is made when the title makes it ([`carry`]), by the
//! calling thread, in a staging slot of that thread's set for the frame
//! ([`FrameSet`]); the record carries the slot, the set and the view's
//! place in it, and a bind takes the slot, and the view there
//! ([`Heap::framed`]), while the set has it ([`Heap::owner`]). A record
//! without one (made before the staging region was, or met by a change
//! since) is made by the thread that binds it, in its set, and found again
//! by that thread in that frame only. A set ends when its thread has begun
//! another frame, and its slots wait together as a staged view's does.
//!
//! **Views of bytes of the fed heap** are not made at all: a placed shader
//! view the title describes as raw or structured, whose buffer and bytes
//! lie in the graphics heap fed in the card's memory (`crate::heapfeed`),
//! reads the fed heap's one copy at a place that stands for the run,
//! whatever the title registers or releases (`super::host::fed_bytes` says
//! why). Its record carries the bytes' address and length
//! ([`carried_bytes`]), and a table's list names them by their place in the
//! heap view (`crate::draw`'s `bytes_word`): no slot, no view, nothing to
//! end. Typed and unordered views, views outside the fed heap, and all of
//! them before the fed heap's card buffer is made keep the path above; so
//! does one whose bytes a list cannot name so, and one read
//! by a stage whose program takes its entry as a slot alone, made at a bind.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed};
use std::sync::atomic::{Ordering::Release, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use super::{KIND_SHIFT, MIP, PLACED, Record, View, view_at};
use crate::object::This;

/// Slots a thread takes from the region at a time.
const BLOCK: u32 = 256;
/// Frames after its last use at which a kept view is let go. Views the
/// title uses every few frames (shadow cascades, decals, probes, objects
/// in and out of view) keep their staged views across those frames instead
/// of being let go and made again (each time moving the lists that name
/// them, [`moved_now`]).
const IDLE_FRAMES: u64 = 32;
/// The idle window while the staged region is nearly full ([`idle_now`]):
/// views go as soon as they did before the window grew, so the long window
/// never sends views to single slots of their lists.
const PRESSED_IDLE_FRAMES: u64 = 4;
/// Stripes of the sweep: each sweep (one a frame) looks at one of them, a
/// sixteenth of the tables' pages and of the kept-by-address shards.
const SWEEP_FRAMES: u64 = 16;
// A whole cycle of stripes fits in the window: a view is looked at at
// least once before it may go, and at most a cycle after.
const _: () = assert!(SWEEP_FRAMES <= IDLE_FRAMES && SHARDS % SWEEP_FRAMES as usize == 0);
/// How often (frames) the sweep looks for threads that make views of
/// per-frame memory no more, and the frames without a view of it made after
/// which such a thread's set ends ([`sweep`]).
const SET_LOOK_FRAMES: u64 = 4;
const SET_IDLE_FRAMES: u64 = 16;
/// The views of per-frame memory a thread has in one set at most: past it
/// the thread begins another set within the frame (a title that presents
/// nothing for a long time has no frames to end one).
const FRAMED_MOST: usize = 1 << 15;
/// Changes of host copies kept for those that ask what was told since a
/// count ([`met_since`], [`changes_in`]).
///
/// The pass over the buffer views shaders pick by index (`crate::draw`'s
/// `heap_buffers`) asks once a frame for the changes since its last pass,
/// and looks at every buffer slot of the heap (83,000 to 95,000 slots)
/// when the log no longer has them all. A streaming burst (aiming:
/// thousands of placed textures a frame, each told here, beside the
/// buffers registered and let go) can tell more than 4,096 changes a
/// frame; 262,144 holds such a frame several times over. At 24 bytes an
/// entry the log holds 6 MiB once full.
const LOG: usize = 1 << 18;
/// The changes [`met_since`] reads at most: past them it answers true, as
/// it did when the log kept no more. It is asked under the log's lock at
/// every staged view a recording thread checks, so a stale stamp must not
/// read the whole log.
const MET_LOOK: u64 = 4096;
const BUFFER: u32 = 1;

/// On lines of memory of its own (64 bytes each): what recording threads
/// write, kept off the lines of what every one of them reads at each view
/// it names (a write to a line sends it from the other processors' caches).
#[repr(align(64))]
struct Apart<T>(T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

struct Heap {
    /// Held for its slots.
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: usize,
    /// The heap's slot of staging slot 0 (the region's first slot in the
    /// shader-visible view heap), and how many staging slots there are.
    base: u32,
    slots: u32,
    /// Slots never handed out start here.
    next: Apart<AtomicU32>,
    /// The heap's table of raw view shifts (`super::host::write_shift`).
    shifts: Option<Arc<super::host::Shifts>>,
    /// Where the heap's views are made before they are copied to it.
    shown: Option<Arc<super::host::Shown>>,
    /// Slots given back, handed out lowest first ([`FreeSlots`]).
    free: Apart<Mutex<FreeSlots>>,
    /// Of each staging slot, the serial of the set of views of per-frame
    /// memory ([`FrameSet`]) that has it while the view there stands; 0:
    /// none (a slot of a kept view, a free one, or a view a change met).
    owner: Box<[AtomicU64]>,
    /// Of each staging slot, the view of per-frame memory a set made there
    /// ([`FrameSet::add`], stored before the owner): what a record that
    /// carries the slot is found by while its owner is the record's set.
    /// Null once the slot went back.
    framed: Box<[AtomicPtr<Framed>]>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Heap {}
// SAFETY: as above.
unsafe impl Sync for Heap {}

/// The staging slots given back ([`Staged`]'s drop, an ended set's), a bit
/// per slot (set: free), handed out lowest first.
///
/// A plain list handed out the slots given back last first, in the order
/// views ended: kept views end one at a time and the recording threads'
/// sets end together. After a few frames every block a thread took held
/// slots from all over the region, so the views one draw's tables name,
/// made one after another on one thread, each lay on a descriptor cache
/// line of its own. Lowest first, a block is the lowest free slots in
/// ascending order: the runs a whole set gave back come back whole, and the
/// live views stay packed at the low end of the region. Which free slot is
/// handed out is free to choose: a slot is given back only once no list
/// may name it ([`retire`]).
struct FreeSlots {
    bits: Box<[u64]>,
    /// The free slots.
    len: usize,
    /// No word below this has a free slot.
    low: usize,
}

impl FreeSlots {
    fn new(slots: u32) -> Self {
        FreeSlots { bits: vec![0; (slots as usize).div_ceil(64)].into_boxed_slice(), len: 0, low: usize::MAX }
    }

    fn put(&mut self, slot: u32) {
        let (word, bit) = (slot as usize / 64, 1u64 << (slot % 64));
        let w = &mut self.bits[word];
        if *w & bit == 0 {
            *w |= bit;
            self.len += 1;
            self.low = self.low.min(word);
        }
    }

    fn extend(&mut self, slots: impl IntoIterator<Item = u32>) {
        for slot in slots {
            self.put(slot);
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Takes the lowest `most` free slots (all if fewer) onto `into`, the
    /// lowest last: popped, they come in ascending order.
    fn take(&mut self, most: usize, into: &mut Vec<u32>) {
        let from = into.len();
        let mut word = self.low;
        while into.len() - from < most && self.len > 0 {
            let w = &mut self.bits[word];
            while *w != 0 && into.len() - from < most {
                into.push(word as u32 * 64 + w.trailing_zeros());
                *w &= *w - 1;
                self.len -= 1;
            }
            if *w == 0 {
                word += 1;
            }
        }
        self.low = if self.len == 0 { usize::MAX } else { word };
        into[from..].reverse();
    }
}

/// The region of the shader-visible view heap made first
/// (`super::host::HostHeap::new`).
static REGION: Apart<OnceLock<Heap>> = Apart(OnceLock::new());

/// Staging slots `base..base + slots` of the
/// shader-visible view heap `heap` (its slot 0 at `cpu`, `step` bytes
/// apart) hold the staged views; its table of raw view shifts is
/// `shifts`. The first view heap made gives them; a later one is told
/// nothing.
pub(super) fn use_region(
    heap: &ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    base: u32,
    slots: u32,
    shifts: Option<Arc<super::host::Shifts>>,
    shown: Option<Arc<super::host::Shown>>,
) {
    let _ = REGION.set(Heap {
        _heap: heap.clone(),
        cpu: cpu + base as usize * step as usize,
        step: step as usize,
        next: Apart(AtomicU32::new(0)),
        shifts,
        shown,
        free: Apart(Mutex::new(FreeSlots::new(slots))),
        base,
        slots,
        owner: (0..slots).map(|_| AtomicU64::new(0)).collect(),
        framed: (0..slots).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect(),
    });
}

/// The staged slots' first slot and count, if `heap` is the view heap that
/// holds them: a bind takes them once for [`numbered_in`].
pub(crate) fn region_in(heap: &ID3D12DescriptorHeap) -> Option<(u32, u32)> {
    let r = REGION.get()?;
    (windows::core::Interface::as_raw(&r._heap) == windows::core::Interface::as_raw(heap)).then_some((r.base, r.slots))
}

fn heap() -> Option<&'static Heap> {
    REGION.get()
}

/// The staging slot heap slot `index` is, numbered from 0 (`crate::draw`'s
/// bits per slot), in the region of `slots` slots from `base`
/// ([`region_in`]); none outside it.
#[inline]
pub(crate) fn numbered_in(base: u32, slots: u32, index: u32) -> Option<usize> {
    index.checked_sub(base).filter(|&n| n < slots).map(|n| n as usize)
}

/// Makes staging slot `slot` show `view` by `make` (`super::host::Shown::make`).
fn show<R>(
    heap: &Heap,
    slot: u32,
    view: &View,
    make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<R>,
) -> Option<R> {
    heap.shown.as_ref()?.make(heap.base + slot, view, make)
}

/// Where staging slot `slot` is.
fn cpu(heap: &Heap, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.cpu + slot as usize * heap.step }
}

/// A host view in a staging slot, with the host resource it shows. Its
/// slot is given back and its resource let go when its kept view is
/// dropped, which only the order of lists does ([`retire`]).
pub(crate) struct Staged {
    slot: u32,
    /// The slot's index in its heap.
    index: u32,
    resource: Option<ID3D12Resource>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Staged {}
// SAFETY: as above.
unsafe impl Sync for Staged {}

impl Drop for Staged {
    fn drop(&mut self) {
        if let Some(heap) = heap() {
            // (In a burst the slots are given back together, [`let_go`].)
            let batched = SLOT_BATCH
                .try_with(|b| b.borrow_mut().as_mut().map(|b| b.push(self.slot)).is_some())
                .unwrap_or(false);
            if !batched {
                heap.free.lock().unwrap_or_else(|e| e.into_inner()).put(self.slot);
            }
        }
        // A running submission may still read it.
        if let Some(resource) = self.resource.take() {
            crate::host::retire_release(0, resource);
        }
    }
}

/// The staging slots of the views one thread made of per-frame memory
/// while it had this set (one frame of its views, or [`FRAMED_MOST`]),
/// the views, and the host resources they show, each once. The thread
/// holds its current set (and a change looking through the sets, for the
/// while it looks): when it lets go, the set ends, its slots answering no
/// more, and its slots, views and resources wait together as a staged
/// view does ([`retire`]).
pub(crate) struct FrameSet {
    /// Its number, never 0 and never another set's: what a record that
    /// carries one of its slots names it by.
    serial: u64,
    /// The memory its views lie in: from the lowest start to the highest
    /// end, as [`FRAMED_FROM`] and [`FRAMED_TO`] are for all sets.
    from: AtomicU64,
    to: AtomicU64,
    inner: Mutex<SetInner>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for FrameSet {}
// SAFETY: as above.
unsafe impl Sync for FrameSet {}

#[derive(Default)]
struct SetInner {
    slots: Vec<u32>,
    resources: Vec<ID3D12Resource>,
    /// Its views, by their place in the set (what a record carries).
    framed: Vec<Arc<Framed>>,
    /// The place in `resources` of the one a view showed last.
    last: usize,
}

static SERIALS: AtomicU64 = AtomicU64::new(1);
/// The sets not ended: what a change looks through ([`changed`]).
static OPEN_SETS: Mutex<Vec<Weak<FrameSet>>> = Mutex::new(Vec::new());
/// The memory every set's views lie in, since the start: from the lowest
/// start to the highest end. A change outside it looks through no set
/// ([`changed`]).
static FRAMED_FROM: AtomicU64 = AtomicU64::new(u64::MAX);
static FRAMED_TO: AtomicU64 = AtomicU64::new(0);

impl FrameSet {
    /// A new set, with room for as many slots, resources and views as
    /// `like` (the set it follows) holds.
    fn new(like: Option<&FrameSet>) -> Arc<Self> {
        let inner = like.map_or_else(SetInner::default, |like| {
            let like = like.inner.lock().unwrap_or_else(|e| e.into_inner());
            SetInner {
                slots: Vec::with_capacity(like.slots.len()),
                resources: Vec::with_capacity(like.resources.len()),
                framed: Vec::with_capacity(like.framed.len()),
                last: 0,
            }
        });
        let set = Arc::new(FrameSet {
            serial: SERIALS.fetch_add(1, Relaxed),
            from: AtomicU64::new(u64::MAX),
            to: AtomicU64::new(0),
            inner: Mutex::new(inner),
        });
        let mut open = OPEN_SETS.lock().unwrap_or_else(|e| e.into_inner());
        open.retain(|s| s.strong_count() > 0);
        open.push(Arc::downgrade(&set));
        set
    }

    /// The set has `framed`, in its slot, showing `resource`: its place in
    /// the set. The slot is the set's from here on ([`Heap::owner`]), and
    /// the view is found there ([`Heap::framed`], stored first: a bind
    /// that finds the owner finds the view).
    fn add(&self, heap: &Heap, framed: Framed, resource: Option<ID3D12Resource>) -> (Arc<Framed>, u32) {
        use windows::core::Interface;
        let slot = framed.slot;
        // Before it is among the set's views: a change that does not find
        // it there, or that found its memory outside all the sets' views,
        // was told before the making's check ([`Mine::frame`]).
        // (Each only ever moves outward: one that holds the range already
        // is left unwritten, as nearly every view finds it.)
        if framed.range.0 < FRAMED_FROM.load(SeqCst) {
            FRAMED_FROM.fetch_min(framed.range.0, SeqCst);
        }
        if framed.range.1 > FRAMED_TO.load(SeqCst) {
            FRAMED_TO.fetch_max(framed.range.1, SeqCst);
        }
        // (The same for this set's own memory.)
        if framed.range.0 < self.from.load(SeqCst) {
            self.from.fetch_min(framed.range.0, SeqCst);
        }
        if framed.range.1 > self.to.load(SeqCst) {
            self.to.fetch_max(framed.range.1, SeqCst);
        }
        let framed = Arc::new(framed);
        heap.framed[slot as usize].store(Arc::as_ptr(&framed).cast_mut(), Release);
        heap.owner[slot as usize].store(self.serial, Release);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.slots.push(slot);
        // (A thread's views in a row mostly show the same resource.)
        if let Some(resource) = resource
            && inner.resources.get(inner.last).is_none_or(|r| r.as_raw() != resource.as_raw())
        {
            match inner.resources.iter().position(|r| r.as_raw() == resource.as_raw()) {
                Some(at) => inner.last = at,
                None => {
                    inner.last = inner.resources.len();
                    inner.resources.push(resource);
                }
            }
        }
        inner.framed.push(framed.clone());
        (framed, inner.framed.len() as u32 - 1)
    }
}

impl Drop for FrameSet {
    /// The set ends: its slots answer no more (their owners cleared), and
    /// only then do they wait, with its views and resources ([`retire`]).
    fn drop(&mut self) {
        let inner = std::mem::take(self.inner.get_mut().unwrap_or_else(|e| e.into_inner()));
        if let Some(heap) = heap() {
            for &slot in &inner.slots {
                heap.owner[slot as usize].store(0, Release);
            }
        }
        retire(Ended::Set(inner));
    }
}

/// A view of per-frame memory in a slot of a set ([`FrameSet`]).
pub(crate) struct Framed {
    view: View,
    /// Its staging slot, and the slot's index in its heap.
    slot: u32,
    index: u32,
    /// The view's memory: a change told that meets it makes the view again.
    range: (u64, u64),
    /// [`SEQ`] when its making began.
    stamp: u64,
    /// The host copy it reads, resolved at its making after `stamp` was
    /// taken (as [`Kept::resolved`]).
    resolved: Option<Resolved>,
    /// As [`Kept::is_texture`].
    is_texture: bool,
}

/// The count of lists made live, the live lists, and what ended and waits
/// for them ([`Live`], [`retire`]; the module notes, "The order of lists").
/// The serial is given and the stamp read under this lock, which is what
/// orders a list made live against a view that ended: whichever took the
/// lock first, the other sees what it did. It is taken once per live list
/// at each end of its life, and once per staged view or set that ends;
/// what is given back is dropped after it is let go.
struct Order {
    /// The last serial given (0: none yet).
    serial: u64,
    /// The serials of the live lists.
    live: BTreeSet<u64>,
    /// What ended, with its stamp (`serial` when it ended), in the order of
    /// the stamps.
    ended: VecDeque<(u64, Ended)>,
}

static ORDER: Mutex<Order> = Mutex::new(Order { serial: 0, live: BTreeSet::new(), ended: VecDeque::new() });

impl Order {
    /// Stamps and records `ended` under `ORDER`, returning any entries whose
    /// stamp is already below every live list's serial.
    fn retire_batch(&mut self, ended: impl IntoIterator<Item = Ended>) -> Vec<Ended> {
        let stamp = self.serial;
        for ended in ended {
            self.ended.push_back((stamp, ended));
        }
        self.ready()
    }

    /// What may be given back now: what ended with a stamp below every
    /// live list's serial (no list that could have found it is live).
    fn ready(&mut self) -> Vec<Ended> {
        let oldest = self.live.first().copied().unwrap_or(u64::MAX);
        let mut ready = Vec::new();
        while self.ended.front().is_some_and(|(stamp, _)| *stamp < oldest) {
            if let Some((_, ended)) = self.ended.pop_front() {
                ready.push(ended);
            }
        }
        ready
    }
}

/// What ended and waits ([`retire`]): a kept view (its staged slot and host
/// resource go when it is dropped, [`Staged`]), or a set of views of
/// per-frame memory with its slots and resources. Dropped when the last
/// list that may name it has ended: the slots are given back and the
/// resources let go then.
enum Ended {
    Kept(#[allow(dead_code)] Arc<Kept>),
    Set(SetInner),
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Ended {}

impl Drop for Ended {
    fn drop(&mut self) {
        let Ended::Set(inner) = self else { return };
        let SetInner { slots, resources, framed, .. } = std::mem::take(inner);
        if let Some(heap) = heap()
            && !slots.is_empty()
        {
            // A slot given back still showed its view, of memory let go
            // below: a shader that picks the slot's index before it is used
            // again would read memory nobody owns (a device removal). It
            // shows a null view first, as a kept view's does ([`Kept`]'s
            // drop). Placed buffer views ([`Mine::frame`]): their null needs
            // no title object.
            for f in &framed {
                super::host::null_for(&f.view, cpu(heap, f.slot));
                heap.framed[f.slot as usize].store(std::ptr::null_mut(), Relaxed);
            }
            heap.free.lock().unwrap_or_else(|e| e.into_inner()).extend(slots);
        }
        drop(framed);
        // A running submission may still read them.
        for resource in resources {
            crate::host::retire_release(0, resource);
        }
    }
}

/// `ended`, which answers no more to any look begun from now on (the
/// caller made it so before this call: the module notes, "The order of
/// lists"), waits from now on: stamped with the last serial given, it is
/// given back once no live list has a serial at or below the stamp (at
/// once if none has). An `Arc<Kept>` that leaves the last place a look
/// finds it is let go here and nowhere else.
fn retire(ended: Ended) {
    retire_all(std::iter::once(ended));
}

/// [`retire`] of each of `ended`, under one lock.
fn retire_all(ended: impl IntoIterator<Item = Ended>) {
    let ready = {
        let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
        order.retire_batch(ended)
    };
    let_go(ready);
}

/// Lets go the ended views and sets no live list can find any more: a
/// burst (a sweep's, #889) on the releasing thread,
/// not on the thread that records or submits. The staging slots of the
/// views are given back under one lock of the heap's free list.
fn let_go(ready: Vec<Ended>) {
    // A set counts by its views: each takes a null write when it goes.
    let views: usize = ready
        .iter()
        .map(|e| match e {
            Ended::Kept(_) => 1,
            Ended::Set(inner) => inner.framed.len().max(1),
        })
        .sum();
    if views >= REAPED_FROM {
        crate::host::reap_now(0, Batched(ready));
    } else {
        drop_batched(ready);
    }
}

thread_local! {
    /// While the thread lets go of a burst ([`drop_batched`]): the slots of
    /// the staged views it dropped, to give back together.
    static SLOT_BATCH: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
}

/// Drops `ready`, giving the slots of the staged views that go with it back
/// at the end, together.
fn drop_batched(ready: Vec<Ended>) {
    // (A burst let go of while one is: given back with the outer one.)
    let outer = SLOT_BATCH.with_borrow_mut(|b| {
        let outer = b.is_none();
        if outer {
            *b = Some(Vec::new());
        }
        outer
    });
    drop(ready);
    if outer {
        let slots = SLOT_BATCH.with_borrow_mut(Option::take).unwrap_or_default();
        if !slots.is_empty()
            && let Some(heap) = heap()
        {
            heap.free.lock().unwrap_or_else(|e| e.into_inner()).extend(slots);
        }
    }
}

/// A burst the reaper lets go of ([`drop_batched`] on its thread).
struct Batched(Vec<Ended>);

impl Drop for Batched {
    fn drop(&mut self) {
        drop_batched(std::mem::take(&mut self.0));
    }
}

/// From this many at once the ended are released by the reaper ([`let_go`]).
const REAPED_FROM: usize = 32;

/// A draw state's place in the order of lists (the module notes, "The
/// order of lists"): its serial while it is live, 0 otherwise. Made live
/// at its first bind of tables through lists ([`Live::begin`], before any
/// look at a staged view), it ends when its submission has run or it is
/// reset or dropped ([`Live::end`]). While it is live, what [`take`] and
/// [`find`] gave it stands: the slots stay with their views, and the
/// views' records may be read.
#[derive(Default)]
pub(crate) struct Live(u64);

impl Live {
    /// Its serial, given now if it is not live: the next of the count, its
    /// place among the live lists taken under the same lock.
    pub(crate) fn begin(&mut self) -> u64 {
        if self.0 == 0 {
            let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
            order.serial += 1;
            self.0 = order.serial;
            let serial = self.0;
            order.live.insert(serial);
        }
        self.0
    }

    /// Its serial, 0 if it is not live.
    pub(crate) fn serial(&self) -> u64 {
        self.0
    }

    /// It is live no more: what ended and waited only for it is given back.
    pub(crate) fn end(&mut self) {
        if self.0 == 0 {
            return;
        }
        let ready = {
            let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
            order.live.remove(&self.0);
            order.ready()
        };
        self.0 = 0;
        let_go(ready);
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.end();
    }
}

/// Changes of the host copies buffer views find by address: a count, and
/// the last [`LOG`] of them as (count after it, start, end).
static SEQ: AtomicU64 = AtomicU64::new(0);
static CHANGES: Mutex<VecDeque<(u64, u64, u64)>> = Mutex::new(VecDeque::new());
/// Of [`SEQ`]'s changes, those of title memory: not those told for a mip
/// handle, whose bit 62 no address has (`crate::mips::HANDLE`). Counted
/// after [`SEQ`], under the same lock.
static MEMORY_SEQ: AtomicU64 = AtomicU64::new(0);

/// The host copy that answers for addresses in `[start, end)` may be
/// another from now on (`crate::shadow`): the staged buffer views there
/// answer no more and are made again at their next use, and the answers
/// the draw states keep (`crate::draw`'s `Memo`) are dropped. Called with
/// the copies' table locked: it takes no lock a making holds while it
/// finds a copy.
pub(crate) fn changed(start: u64, end: u64) {
    if end <= start {
        return;
    }
    {
        let mut log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
        // Under the lock: the log's counts are in order. (After the change
        // itself: a making that began after this count saw the change.)
        let seq = SEQ.fetch_add(1, SeqCst) + 1;
        if !crate::mips::is_handle(start) {
            MEMORY_SEQ.fetch_add(1, SeqCst);
        }
        if log.len() == LOG {
            log.pop_front();
        }
        log.push_back((seq, start, end));
    }
    // The kept views whose range it meets: their entries answer no more.
    // (After the count: a making that does not find this here sees it in
    // the log, [`take_kept`].)
    if let Some(ranged) = RANGED.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        ranged.meeting(start, end, |i, &generation| {
            if let Some(e) = entry_made(i) {
                let key = e.key.load(Acquire);
                if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
                    moved_now();
                }
            }
        });
    }
    // The same for the entries of placed textures and mip handles.
    if let Some(ranged) = RANGED_ENTRIES.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        ranged.meeting(start, end, |i, &generation| {
            if let Some(e) = PLACED_TABLE.made(i) {
                let key = e.key.load(Acquire);
                if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
                    moved_now();
                }
            }
        });
    }
    // The views kept by address whose range it meets: said on the view,
    // which answers no more ([`take_placed`] makes it again at its next
    // use), and counted after, as a cleared key is: a list whose word names
    // its slot is taken again at its next bind (`crate::draw`'s `Built`).
    // Once a view: one met already was counted by the change that met it.
    // (After the count, as above. Nothing is dropped here: the index lets
    // go of a view only where its map does.)
    if let Some(ranged) = RANGED_PLACED.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        ranged.meeting(start, end, |_, kept| {
            if !kept.met.swap(true, AcqRel) {
                moved_now();
            }
        });
    }
    // The views of per-frame memory it meets: their slots are their sets'
    // no more. None lies outside the memory the sets' views have lain in.
    // (Read after the count: a view made there meanwhile sees the change
    // in the log, [`FrameSet::add`].)
    if FRAMED_FROM.load(SeqCst) >= end || FRAMED_TO.load(SeqCst) <= start {
        return;
    }
    let Some(heap) = heap() else { return };
    thread_local! {
        /// The open sets one call looks through.
        static SETS: std::cell::Cell<Vec<Arc<FrameSet>>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let mut sets = SETS.take();
    sets.extend(OPEN_SETS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade));
    for set in &sets {
        // (A set whose memory the change does not meet holds no view it
        // meets: its bounds are widened before a view is among its views.)
        if set.from.load(SeqCst) >= end || set.to.load(SeqCst) <= start {
            continue;
        }
        let inner = set.inner.lock().unwrap_or_else(|e| e.into_inner());
        for f in inner.framed.iter().filter(|f| f.range.0 < end && start < f.range.1) {
            if heap.owner[f.slot as usize].compare_exchange(set.serial, 0, AcqRel, Relaxed).is_ok() {
                moved_now();
            }
        }
    }
    sets.clear();
    SETS.set(sets);
}

/// How often a record's staged slot as [`quick`] gives it, or as [`take`]
/// finds it by the record's words ([`SHARED`]), may have stopped being that
/// slot: an entry's key cleared or replaced, a slot's set owner cleared, a
/// view kept by address met by a change ([`changed`]), a view met by a
/// change while it was made (its bind's word), each counted after the
/// store. While the count is the same, a slot `quick` gave for a record
/// is the one it gives, and a view kept by address `take` found answers
/// still (`crate::draw`'s `Built`: a table's list walked again when it
/// moved). A set that ends clears its slots' owners uncounted, and a view
/// kept by address let go as idle ([`sweep`]) ends uncounted: a slot a live
/// list named shows the same view until the list ends ([`Live`]), and
/// nothing met it, so the list's word for it stands.
///
/// An entry's kept view ([`Quick::of_entry`]) never ends uncounted: its key
/// is cleared or replaced first, that is counted, and only then does the
/// view wait ([`retire`]). So a list that was live before it read the count
/// and reads the count another list's [`quick`] stood under has a serial at
/// or below the stamp of any ending since: it may name the slot that
/// `quick` gave with no look of its own (`crate::draw`'s `FrameSlots`). Not
/// so a set's slot or a view kept by address, which end uncounted.
static MOVED: AtomicU64 = AtomicU64::new(0);

fn moved_now() {
    MOVED.fetch_add(1, Release);
}

/// [`MOVED`], read before the [`quick`] loads it is to stand for.
pub(crate) fn moved() -> u64 {
    MOVED.load(Acquire)
}

/// The count of changes told ([`changed`]): an answer of `crate::shadow`'s
/// `find` taken while it was this count is what `find` gives while it still
/// is.
pub(crate) fn seq() -> u64 {
    SEQ.load(SeqCst)
}

/// The count an answer for title memory (a vertex, index or other buffer's
/// copy, found by its address) stands by: [`seq`] without the changes told
/// for mip handles. Such a change is of one texture in the place of another:
/// no range of memory meets it. The title's streaming tells some tens a
/// frame, and each emptied what every recording thread had kept. A change
/// this count shows, [`seq`] read after it shows too.
pub(crate) fn memory_seq() -> u64 {
    MEMORY_SEQ.load(SeqCst)
}

/// The changes told with counts in `(after, upto]` as (start, end); `None`
/// if the log no longer has them all. With `upto` a count read before a
/// copy was found ([`seq`]), the changes that copy does not show are those
/// of later counts.
pub(crate) fn changes_in(after: u64, upto: u64) -> Option<Vec<(u64, u64)>> {
    if upto <= after {
        return Some(Vec::new());
    }
    let log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    let first = log.front()?.0;
    if first > after + 1 {
        return None;
    }
    // The counts run on by one from the front's, so the window is found by
    // place, not by reading past the changes newer than `upto`.
    let start = usize::try_from(after + 1 - first).unwrap_or(log.len()).min(log.len());
    let end = usize::try_from(upto.saturating_sub(first).saturating_add(1)).unwrap_or(log.len()).min(log.len());
    Some(log.range(start..end).rev().map(|c| (c.1, c.2)).collect())
}

/// A buffer view's host copy as `super::host::buffer_copy` resolved it: the
/// copy, and the title range (address, bytes) the view reads there.
pub(crate) type Resolved = (Arc<crate::shadow::Shadow>, u64, u64);

/// A staged view's resolved copy (as [`Resolved`]), with the [`SEQ`] of its
/// making and the range whose changes make it again: what `readable` uses
/// in place of resolving the view again (`crate::draw`). It stands while
/// the view answers: a change that meets the range is told at its event.
pub(crate) type Answer<'a> = ((&'a Arc<crate::shadow::Shadow>, u64, u64), u64, (u64, u64));

/// Whether a change told after `stamp` met `[start, end)`; true too if the
/// log no longer has them all, or if more than [`MET_LOOK`] were told.
pub(crate) fn met_since(stamp: u64, (start, end): (u64, u64)) -> bool {
    let log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    log.back().is_some_and(|c| c.0.saturating_sub(stamp) > MET_LOOK)
        || log.front().is_some_and(|c| c.0 > stamp + 1)
        || log.iter().rev().take_while(|c| c.0 > stamp).any(|c| c.1 < end && start < c.2)
}

/// Hashes a record's two words; and the keys of the per-list maps
/// (`crate::host::FastMap`): pointers, addresses and small numbers, each
/// word mixed once via a widening 64x64->128 multiply fold (`mulx`, no SipHash).
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl KeyHasher {
    #[inline(always)]
    fn mix(&mut self, x: u64) {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let p = u128::from(self.0 ^ x).wrapping_mul(u128::from(K));
        self.0 = (p as u64) ^ ((p >> 64) as u64);
    }
}

impl Hasher for KeyHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.mix(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.mix(u64::from(u32::from_ne_bytes(bytes[..4].try_into().unwrap())));
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.mix(u64::from(b));
        }
    }
    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        self.mix(x);
    }
    #[inline(always)]
    fn write_usize(&mut self, x: usize) {
        self.mix(x as u64);
    }
    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.mix(u64::from(x));
    }
    #[inline(always)]
    fn write_u16(&mut self, x: u16) {
        self.mix(u64::from(x));
    }
    #[inline(always)]
    fn write_u8(&mut self, x: u8) {
        self.mix(u64::from(x));
    }
}

/// A kept view: a record's staged view, the one all threads name.
pub(crate) struct Kept {
    staged: Staged,
    view: View,
    /// The record's words (generation above, `i` below).
    key: u64,
    /// The addresses whose changes the view is made again for ([`range`]).
    range: Option<(u64, u64)>,
    /// [`SEQ`] when its making began: every change up to it was there for
    /// the making to see.
    stamp: u64,
    /// Kept by address ([`SHARED`]): a change told since its making met
    /// `range` ([`changed`], which finds the view in [`RANGED_PLACED`]). It
    /// answers no more.
    met: AtomicBool,
    /// Of a buffer view: the host copy it reads, resolved at its making
    /// after `stamp` was taken. It stands while the view answers. It holds
    /// the copy no longer than `staged` holds the copy's buffer (a window
    /// outside buffers goes only when nothing holds either,
    /// `crate::shadow::let_go_idle`).
    resolved: Option<Resolved>,
    /// Of a texture view: what a use of it finds it to be
    /// (`super::host::TextureUse`), found at its making after `stamp` was
    /// taken and after its host view was made. It stands while the view
    /// answers: each event that makes it another (`TextureUse` names them)
    /// makes the view again. It holds the host
    /// copy whose texture `staged` holds already, and no more: a view whose
    /// host side has a twin (an unordered view of a depth texture, whose
    /// host view is of the twin) keeps none, and its uses find it again.
    texture: Option<super::host::TextureUse>,
    /// It views a texture (`super::host::is_texture_view`), found at its
    /// making: a bind asks it of every entry it takes.
    is_texture: bool,
    /// Kept by address: the frame of its last use plus one.
    used: AtomicU64,
}

impl Drop for Kept {
    /// Before its slot goes back (`staged` is dropped after this, [`Staged`])
    /// the slot shows a null view of its kind, so a slot on the free list
    /// never shows a host resource that was let go. Typed from the host
    /// resource the slot still holds: the title object the view names may
    /// be gone. (A view of nothing is the null view already.)
    fn drop(&mut self) {
        if let Some(resource) = &self.staged.resource
            && let Some(heap) = heap()
        {
            super::host::null_for_retired(&self.view, cpu(heap, self.staged.slot), resource);
        }
    }
}

/// The kept views of table entries, by the entry's index, in pages made at
/// their first use.
#[derive(Default)]
struct Entry {
    /// The record words it answers and its slot: the generation (with
    /// [`TEXTURE`] for what it views) above, the heap slot below; 0 none.
    key: AtomicU64,
    /// The frame of its last use plus one (written at most once a frame,
    /// [`touch`]); 0: it holds no view.
    used: AtomicU64,
    /// Its kept view, made and let go under this lock.
    kept: Mutex<Option<Arc<Kept>>>,
    /// Where `kept` is, for a bind to read with no lock ([`kept_answering`]):
    /// stored before the key that names its slot, and cleared or replaced
    /// before the view is let go ([`retire`]); null none.
    view: AtomicPtr<Kept>,
    /// Of an entry of [`PLACED_TABLE`]: the generation it is given out at
    /// (0: never given), moved when it ends ([`left`]).
    generation: AtomicU32,
}
const PAGE: usize = 1 << 12;
const PAGES: usize = 1 << 10;

/// Entries by index, in pages made at their first use; and by page,
/// whether an entry of it may hold a view (set after its [`Entry::used`] is
/// written, by [`put_kept`]; cleared by the sweep before it looks through
/// the page, and set again if one is left: [`sweep_table_incremental`]).
struct Table([OnceLock<Box<[Entry]>>; PAGES], [AtomicBool; PAGES]);

impl Table {
    /// Entry `i`, its page made now if it is not yet; none past the table.
    fn entry(&self, i: u32) -> Option<&Entry> {
        let page = self.0.get(i as usize / PAGE)?.get_or_init(|| (0..PAGE).map(|_| Entry::default()).collect());
        page.get(i as usize % PAGE)
    }

    /// Entry `i`, if its page is made.
    fn made(&self, i: u32) -> Option<&Entry> {
        self.0.get(i as usize / PAGE)?.get()?.get(i as usize % PAGE)
    }
}

static TABLE: Table = Table([const { OnceLock::new() }; PAGES], [const { AtomicBool::new(false) }; PAGES]);
/// The entries of the views of placed memory whose end is told (shader
/// views of placed textures and of mip handles, views of the pieces of
/// streamed buffers), by the number their records carry ([`named`]).
static PLACED_TABLE: Table = Table([const { OnceLock::new() }; PAGES], [const { AtomicBool::new(false) }; PAGES]);
/// The flag of [`Entry::key`] in the generation's kind bits (0 for a
/// table entry): the view is of a texture.
const TEXTURE: u32 = 1 << 31;

/// The table's entry `i`, its page made now if it is not yet; none past the
/// table.
fn entry(i: u32) -> Option<&'static Entry> {
    TABLE.entry(i)
}

/// The table's entry `i`, if its page is made.
fn entry_made(i: u32) -> Option<&'static Entry> {
    TABLE.made(i)
}

/// Whether the entry key `key` answers for records of `generation`.
fn answers(key: u64, generation: u32) -> bool {
    key != 0 && (key >> 32) as u32 & !TEXTURE == generation
}

/// The ranges of the kept views that have one, for [`changed`]: by the
/// view's id (`K`, whose default is its least value) what is kept with it
/// and the range, and by the bit length of the range's size the (start, id)
/// pairs in order, so a change looks in each size only at the starts that
/// can reach it.
struct Ranged<K, T> {
    by_id: HashMap<K, (T, u64, u64), BuildHasherDefault<KeyHasher>>,
    by_start: Vec<BTreeSet<(u64, K)>>,
    /// Per class, the blocks of 2^class bytes a range of the class touches
    /// (two at most: it is shorter than a block), each with the number of
    /// ranges that touch it. A change that touches none of them meets no
    /// range of the class, and the class's starts are not searched for it:
    /// most changes meet nothing, and a search of every class at each was
    /// what a change cost.
    near: HashMap<(usize, u64), u32, BuildHasherDefault<KeyHasher>>,
}

impl<K, T> Default for Ranged<K, T> {
    fn default() -> Self {
        Ranged { by_id: HashMap::default(), by_start: Vec::new(), near: HashMap::default() }
    }
}

impl<K: Copy + Ord + std::hash::Hash + Default, T> Ranged<K, T> {
    /// A range of this class is shorter than 2^class bytes.
    fn class(from: u64, to: u64) -> usize {
        (u64::BITS - to.saturating_sub(from).max(1).leading_zeros()) as usize
    }

    /// The first and the last of `class`'s blocks that `[from, to)` touches.
    fn blocks(class: usize, from: u64, to: u64) -> (u64, u64) {
        let block = |at: u64| at.checked_shr(class as u32).unwrap_or(0);
        (block(from), block(to.saturating_sub(1).max(from)))
    }

    /// What was kept with `id` before, if it had a range.
    fn insert(&mut self, id: K, with: T, from: u64, to: u64) -> Option<T> {
        let was = self.remove(id);
        let class = Self::class(from, to);
        if self.by_start.len() <= class {
            self.by_start.resize_with(class + 1, BTreeSet::new);
        }
        self.by_start[class].insert((from, id));
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            *self.near.entry((class, block)).or_default() += 1;
        }
        self.by_id.insert(id, (with, from, to));
        was
    }

    /// What was kept with `id`, if it had a range.
    fn remove(&mut self, id: K) -> Option<T> {
        let (with, from, to) = self.by_id.remove(&id)?;
        let class = Self::class(from, to);
        self.by_start[class].remove(&(from, id));
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            if let Some(n) = self.near.get_mut(&(class, block)) {
                *n -= 1;
                if *n == 0 {
                    self.near.remove(&(class, block));
                }
            }
        }
        Some(with)
    }

    /// `f` for the ids whose range meets `[start, end)`, with what is kept
    /// with them.
    fn meeting(&self, start: u64, end: u64, mut f: impl FnMut(K, &T)) {
        /// A change over more of a class's blocks than this is not asked
        /// block by block: the class's starts are searched.
        const FEW: u64 = 4;
        for (class, starts) in self.by_start.iter().enumerate() {
            if starts.is_empty() {
                continue;
            }
            // (A range that meets the change shares an address with it, so
            // a block of the class: one counted in `near`.)
            let (first, last) = Self::blocks(class, start, end);
            if last - first < FEW && (first..=last).all(|block| !self.near.contains_key(&(class, block))) {
                continue;
            }
            let reach = 1u64.checked_shl(class as u32).map_or(u64::MAX, |b| b - 1);
            for &(_, id) in starts.range((start.saturating_sub(reach), K::default())..(end, K::default())) {
                if let Some((with, _, to)) = self.by_id.get(&id)
                    && start < *to
                {
                    f(id, with);
                }
            }
        }
    }
}
/// The table's kept views with a range: by entry index, with the generation
/// the view answers.
static RANGED: Mutex<Option<Ranged<u32, u32>>> = Mutex::new(None);
/// The same of [`PLACED_TABLE`]'s.
static RANGED_ENTRIES: Mutex<Option<Ranged<u32, u32>>> = Mutex::new(None);

/// Which records name which entries of [`PLACED_TABLE`].
#[derive(Default)]
struct Named {
    /// By the record's words (generation above, `i` below): the entry and
    /// the generation it was given out at.
    by_record: Map<(u32, u32)>,
    /// By the address the view names (a mip handle's value, for a view of
    /// one): the entries given out there, with their records' words.
    by_place: std::collections::BTreeMap<u64, Vec<(u32, u64)>>,
    free: Vec<u32>,
    /// Entries never given out start here.
    next: u32,
}
static NAMED: Mutex<Option<Named>> = Mutex::new(None);

/// The entry of [`PLACED_TABLE`] for the record words `key` of a view of
/// what lies at `place` (a placed texture, a mip handle, a piece of a
/// streamed buffer), given now if the record has none: its number and
/// generation. Called at the title's write of the
/// view; none when the table is full.
fn named(key: u64, place: u64) -> Option<(u32, u32)> {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let named = named.get_or_insert_with(Named::default);
    if let Some(&found) = named.by_record.get(&key) {
        return Some(found);
    }
    let i = match named.free.pop() {
        Some(i) => i,
        None => {
            let i = named.next;
            PLACED_TABLE.entry(i)?;
            named.next += 1;
            i
        }
    };
    let e = PLACED_TABLE.entry(i)?;
    // (Moved under this lock alone, here and in [`left`]: 1 at the first.)
    let generation = e.generation.load(Acquire).max(1);
    e.generation.store(generation, Release);
    named.by_record.insert(key, (i, generation));
    named.by_place.entry(place).or_default().push((i, key));
    Some((i, generation))
}

/// What lay in `[start, end)` lies there no more (`crate::texevents`: the
/// registry's entries there removed, a mip handle released;
/// `crate::pieces`: a piece released): the entries of [`PLACED_TABLE`]
/// given out for views that begin there end. Their numbers are given
/// out again at another generation, so a record that still carries one
/// finds it ended and names its view by its words ([`take_placed`]). Takes
/// no lock a making holds: the view an entry holds goes at the next
/// [`sweep`], or when the entry's next view is made.
pub(crate) fn left(start: u64, end: u64) {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(named) = named.as_mut() else { return };
    let places: Vec<u64> = named.by_place.range(start..end).map(|(place, _)| *place).collect();
    for place in places {
        for (i, key) in named.by_place.remove(&place).unwrap_or_default() {
            named.by_record.remove(&key);
            if let Some(e) = PLACED_TABLE.made(i) {
                // The generation first: a making that stores its view after
                // this looks at it again and clears what it stored
                // ([`take_entry`]).
                let generation = e.generation.load(Acquire);
                e.generation.store(if generation >= super::GENERATIONS { 1 } else { generation + 1 }, Release);
                if e.key.swap(0, AcqRel) != 0 {
                    moved_now();
                }
            }
            named.free.push(i);
        }
    }
}

/// The kept views of placed memory, in [`SHARDS`] maps by the record's
/// hash. A record's map is locked for writing while its view is made, so it
/// is made once; a look that finds its view reads the map under the read
/// lock.
/// The kept views of placed memory, in [`SHARDS`] cache-line-isolated maps by
/// the record's hash. A record's map is locked while its view is made, so it is
/// made once.
const SHARDS: usize = 64;
type Map<T> = HashMap<u64, T, BuildHasherDefault<KeyHasher>>;
static SHARED: [Apart<RwLock<Option<Map<Arc<Kept>>>>>; SHARDS] = [const { Apart(RwLock::new(None)) }; SHARDS];
/// The views of [`SHARED`] with a range: by the record's words, with the
/// view. A view is put here and taken out with its map locked, where it is
/// put into and taken out of the map (the map's lock first, then this one;
/// [`changed`] takes this one alone). A view taken out is let go once this
/// lock is let go, after it ended out of its map ([`retire`]).
static RANGED_PLACED: Mutex<Option<Ranged<u64, Arc<Kept>>>> = Mutex::new(None);

/// Takes the view kept under record words `key` out of [`RANGED_PLACED`],
/// for the caller to let go. Called with the record's map locked.
fn unranged(key: u64) -> Option<Arc<Kept>> {
    RANGED_PLACED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()?.remove(key)
}

/// The map of [`SHARED`] the record `key` is in.
#[inline]
fn shard(key: u64) -> &'static RwLock<Option<Map<Arc<Kept>>>> {
    let mut h = KeyHasher::default();
    h.write_u64(key);
    &SHARED[(h.finish() >> 40) as usize & (SHARDS - 1)]
}

thread_local! {
    /// Lock-free per-thread mirror of `(crate::regions::told(), graphics_heap())`
    /// so [`take_placed`] skips locking `MINE` for every placed texture and
    /// non-heap buffer view.
    static HEAP_RUNS_TLS: std::cell::RefCell<(u64, Vec<(u64, u64)>)> =
        const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
}

#[inline]
fn in_graphics_heap_tls(address: u64) -> bool {
    let told = crate::regions::told();
    HEAP_RUNS_TLS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.0 != told {
            cache.0 = told;
            cache.1 = crate::regions::graphics_heap();
        }
        within(&cache.1, address, address.saturating_add(1))
    })
}

/// Whether `[start, end)` lies in one of `runs`.
fn within(runs: &[(u64, u64)], start: u64, end: u64) -> bool {
    runs.iter().any(|&(from, to)| start >= from && end <= to)
}

/// What a record's slot is, found with no lookup: its heap slot, whether
/// it views a texture, and the slot it carries if that is what it is
/// ([`take`] and [`find`] are given it, and only look at its owner again).
#[derive(Clone, Copy)]
pub(crate) struct Quick {
    pub(crate) index: u32,
    pub(crate) texture: bool,
    carried: Option<Carried>,
}

impl Quick {
    /// Whether the slot is a kept view's, found by its entry's key
    /// ([`TABLE`], [`PLACED_TABLE`]), not one the record carries of a set: a
    /// view that ends only counted ([`MOVED`]).
    pub(crate) fn of_entry(&self) -> bool {
        self.carried.is_none()
    }
}

/// The slot of the view record `r` names, if a kept view of the table
/// answers for it or it carries the slot of a view of per-frame memory
/// whose set still has it: one load each. (A bind whose list named the
/// slot already names it so; the first use in a list asks [`take`].)
#[inline]
pub(crate) fn quick(r: &Record) -> Option<Quick> {
    match r.generation >> KIND_SHIFT {
        0 => {
            let key = entry_made(r.i)?.key.load(Acquire);
            let flags = (key >> 32) as u32;
            answers(key, r.generation).then_some(Quick {
                index: key as u32,
                texture: flags & TEXTURE != 0,
                carried: None,
            })
        }
        PLACED | MIP => {
            if r.generation >> KIND_SHIFT == PLACED
                && let Some(c) = carried(r)
            {
                return Some(Quick { index: c.index, texture: false, carried: Some(c) });
            }
            let (i, generation) = carried_entry(r)?;
            let key = PLACED_TABLE.made(i)?.key.load(Acquire);
            let flags = (key >> 32) as u32;
            answers(key, generation).then_some(Quick {
                index: key as u32,
                texture: flags & TEXTURE != 0,
                carried: None,
            })
        }
        _ => None,
    }
}

/// A slot carried in a record ([`carry`]).
#[derive(Clone, Copy)]
struct Carried {
    index: u32,
    slot: u32,
    serial: u64,
    /// Its view's place in the set (below [`FRAMED_MOST`]).
    position: u32,
}

/// The words a record carries for a view of per-frame memory: its staging
/// slot, its set's serial (two words), its place in the set, and a check of
/// them all with the record's own.
///
/// The check is two independent multiplies and one mix, not a chain of
/// three: it is worked out at each read of a carrying record, and only
/// the layer writes and reads it.
fn carried_words(r: &Record, c: &Carried) -> [u32; 5] {
    let words = [c.slot, c.serial as u32, (c.serial >> 32) as u32, c.position];
    let w0 = u64::from(r.generation) << 32 | u64::from(r.i);
    let w1 = u64::from(words[0]) | u64::from(words[1]) << 32;
    let w2 = u64::from(words[2]) | u64::from(words[3]) << 32;
    let p0 = (w0 ^ w2.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let p1 = w1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let h = (p0 ^ p1).wrapping_mul(0x94D0_49BB_1331_11EB);
    [words[0], words[1], words[2], words[3], ((h ^ (h >> 31)) >> 32) as u32 | 1]
}

/// The place a record carries for an entry of [`PLACED_TABLE`] in place of
/// a slot: the words before it are the entry's number and its generation.
/// Above a set's places.
const ENTRY: u32 = 0xFFFF_FE00;

/// The words a record carries for entry `i` of [`PLACED_TABLE`] at
/// `generation`, in the form of [`carried_words`].
fn entry_words(r: &Record, i: u32, generation: u32) -> [u32; 5] {
    carried_words(r, &Carried { index: 0, slot: i, serial: u64::from(generation), position: ENTRY })
}

/// The entry of [`PLACED_TABLE`] record `r` carries and its generation, if
/// it carries one.
fn carried_entry(r: &Record) -> Option<(u32, u32)> {
    let [i, generation, hi, position, check] = r.carried;
    if check == 0 || position != ENTRY || hi != 0 {
        return None;
    }
    (entry_words(r, i, generation)[4] == check).then_some((i, generation))
}

/// The place a record carries for bytes of the fed heap in place of a
/// slot: the words before it are their length and their address.
const BYTES: u32 = 0xFFFF_FD00;

/// The words a record carries for a view of the `len` bytes at `at` of the
/// fed heap (`super::host::fed_bytes`), in the form of [`carried_words`].
fn bytes_words(r: &Record, at: u64, len: u32) -> [u32; 5] {
    carried_words(r, &Carried { index: 0, slot: len, serial: at, position: BYTES })
}

/// The bytes of the fed heap record `r` carries, their address and length,
/// if it carries any: a list names them by their place in the heap view
/// (`crate::draw`, `larp_shader::emit::BYTES_IN_HEAP`).
pub(crate) fn carried_bytes(r: &Record) -> Option<(u64, u32)> {
    let [len, lo, hi, position, check] = r.carried;
    if check == 0 || position != BYTES {
        return None;
    }
    let at = u64::from(lo) | u64::from(hi) << 32;
    (bytes_words(r, at, len)[4] == check).then_some((at, len))
}

/// The slot record `r` carries, if it carries one whose set has it still.
fn carried(r: &Record) -> Option<Carried> {
    let [slot, lo, hi, position, check] = r.carried;
    if check == 0 || position == ENTRY || position == BYTES {
        return None;
    }
    let heap = heap()?;
    let c = Carried {
        index: heap.base.checked_add(slot)?,
        slot,
        serial: u64::from(lo) | u64::from(hi) << 32,
        position,
    };
    if carried_words(r, &c)[4] != check || c.serial == 0 {
        return None;
    }
    (heap.owner.get(slot as usize)?.load(Acquire) == c.serial).then_some(c)
}

/// What [`carried`] gives for record `r` now, where `quick` (of the same
/// record) found its words ([`Quick::carried`]): their check is of the
/// record alone, so only the owner is looked at again.
fn carried_again(r: &Record, quick: Option<&Quick>) -> Option<Carried> {
    match quick.and_then(|q| q.carried) {
        Some(c) => (heap()?.owner.get(c.slot as usize)?.load(Acquire) == c.serial).then_some(c),
        None => carried(r),
    }
}

/// A staged view's slot as a live list takes it ([`take`], [`find`]), and
/// what the view is. It is used within the bind that took it.
pub(crate) struct Taken {
    shows: Shows,
}

/// What a taken slot shows: a kept view or a view of per-frame memory by
/// where it lies, with no reference count taken. What a live list took is
/// let go only after the list ends ([`Live`]).
enum Shows {
    Kept(*const Kept),
    Framed(*const Framed),
}

/// The view at `p`, which a live list took ([`Shows`]).
fn live_ref<'a, T>(p: *const T) -> &'a T {
    // SAFETY: what a live list found is let go only after the list ends
    // (the module notes, "The order of lists"), and a [`Taken`] is used
    // within the bind that took it, while its list is live.
    unsafe { &*p }
}

impl Taken {
    fn kept(kept: &Arc<Kept>) -> Self {
        Taken { shows: Shows::Kept(Arc::as_ptr(kept)) }
    }

    fn framed(framed: *const Framed) -> Self {
        Taken { shows: Shows::Framed(framed) }
    }

    /// The slot's index in the shader-visible view heap, which a list
    /// names.
    pub(crate) fn index(&self) -> u32 {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).staged.index,
            Shows::Framed(f) => live_ref(*f).index,
        }
    }

    pub(crate) fn view(&self) -> &View {
        match &self.shows {
            Shows::Kept(k) => &live_ref(*k).view,
            Shows::Framed(f) => &live_ref(*f).view,
        }
    }

    /// Whether its view is of a texture (`super::host::is_texture_view`),
    /// as found at its making: with no look at the title's resource.
    pub(crate) fn is_texture(&self) -> bool {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).is_texture,
            Shows::Framed(f) => live_ref(*f).is_texture,
        }
    }

    /// Its resolved copy, if it has one.
    pub(crate) fn answer(&self) -> Option<Answer<'_>> {
        fn r((copy, at, len): &Resolved) -> (&Arc<crate::shadow::Shadow>, u64, u64) {
            (copy, *at, *len)
        }
        match &self.shows {
            Shows::Kept(k) => {
                let k: &Kept = live_ref(*k);
                k.resolved.as_ref().zip(k.range).map(|(c, range)| (r(c), k.stamp, range))
            }
            Shows::Framed(f) => {
                let f: &Framed = live_ref(*f);
                f.resolved.as_ref().map(|c| (r(c), f.stamp, f.range))
            }
        }
    }

    /// Of a texture view, what a use of it finds it to be, if its making
    /// kept that ([`Kept::texture`]).
    pub(crate) fn texture(&self) -> Option<&super::host::TextureUse> {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).texture.as_ref(),
            Shows::Framed(_) => None,
        }
    }
}

/// What a record's entry of a table's list is.
pub(crate) enum Got {
    /// A staged view.
    Staged(Taken),
    /// A view to make at a single slot of the list's (no staging slot).
    Direct(View),
    /// A view the host refused: a null view of its kind at a single slot.
    Refused(View),
    /// No view: the null slot.
    Gone,
    /// A view the list makes itself: a constant buffer view (its memory is
    /// the draw's own), or a sampler.
    Other(View),
}

/// The entry of a table's list for record `r` (no constant buffer view:
/// those are the draw's): its staged view, found or made now, for the list
/// being recorded, which is live ([`Live::begin`]): what it gives stands until that
/// list ends. Nothing is taken for the list: no lock of what is found, no
/// reference count. `quick`: what [`quick`] gave for `r`, if it was asked.
#[inline]
pub(crate) fn take(r: &Record, quick: Option<&Quick>) -> Got {
    match r.generation >> KIND_SHIFT {
        0 => take_kept(r.i, r.generation),
        PLACED => {
            if let Some(c) = carried_again(r, quick)
                && let Some(taken) = take_carried(&c)
            {
                return Got::Staged(taken);
            }
            take_entry(r, true)
        }
        MIP => take_entry(r, true),
        _ => Got::Gone,
    }
}

/// The staged view record `r` names, if there is one now; none made. For
/// the list being recorded, as [`take`] (and `quick` as there).
pub(crate) fn find(r: &Record, quick: Option<&Quick>) -> Option<Taken> {
    match r.generation >> KIND_SHIFT {
        0 => {
            let e = entry_made(r.i)?;
            let kept = kept_answering(e, e.key.load(Acquire), r.generation, None)?;
            Some(Taken { shows: Shows::Kept(kept) })
        }
        PLACED => match carried_again(r, quick).and_then(|c| take_carried(&c)) {
            Some(taken) => Some(taken),
            None => match take_entry(r, false) {
                Got::Staged(taken) => Some(taken),
                _ => None,
            },
        },
        MIP => match take_entry(r, false) {
            Got::Staged(taken) => Some(taken),
            _ => None,
        },
        _ => None,
    }
}

/// The view of per-frame memory in carried slot `c` of a record, whose
/// set had it at [`carried`]'s look. That look was a live list's: the slot
/// and the view there stay until the list ends ([`Live`]), so the view
/// found by the slot ([`Heap::framed`], stored before the owner) is the
/// set's.
fn take_carried(c: &Carried) -> Option<Taken> {
    let heap = heap()?;
    let framed = heap.framed.get(c.slot as usize)?.load(Acquire).cast_const();
    (!framed.is_null() && live_ref(framed).slot == c.slot).then(|| Taken::framed(framed))
}

/// The frame number a use is noted at.
fn now() -> u64 {
    crate::frame::current() + 1
}

/// A use at frame `now` noted in `used`: written only if it is another
/// frame's, so a view's word is written once a frame, not at every use.
fn touch(used: &AtomicU64, now: u64) {
    if used.load(Relaxed) != now {
        used.store(now, Relaxed);
    }
}

/// Whether kept view `k` is the one an entry whose key is `key` answers
/// with for records of `generation` (`words`: of an entry of
/// [`PLACED_TABLE`], the record's words, whose view it must be).
fn kept_answers(k: &Kept, key: u64, generation: u32, words: Option<u64>) -> bool {
    answers(key, generation)
        && k.staged.index == key as u32
        && match words {
            Some(words) => k.key == words,
            None => (k.key >> 32) as u32 == generation,
        }
}

/// The kept view entry `e` answers with, its key being `key`, as
/// [`kept_answers`]: read from the entry's place for it ([`Entry::view`])
/// with no lock. For a live list's look ([`take`], [`find`]): a view whose
/// place it read is let go only after it ends.
fn kept_answering(e: &Entry, key: u64, generation: u32, words: Option<u64>) -> Option<*const Kept> {
    if !answers(key, generation) {
        return None;
    }
    let kept = e.view.load(Acquire).cast_const();
    (!kept.is_null() && kept_answers(live_ref(kept), key, generation, words)).then_some(kept)
}

/// Puts `kept`, made under entry `e`'s lock (`held`), in the entry under
/// key `new`: its place first, then the key, so a bind that reads the key
/// finds the place. `live`: the flag of the entry's page ([`Table`]). The
/// view it replaces, if any: it answers no more once this returns, and the
/// caller retires it ([`retire`]).
fn put_kept(
    e: &Entry,
    live: &AtomicBool,
    held: &mut Option<Arc<Kept>>,
    kept: &Arc<Kept>,
    new: u64,
    now: u64,
) -> Option<Arc<Kept>> {
    let old = held.replace(kept.clone());
    e.view.store(Arc::as_ptr(kept).cast_mut(), Release);
    e.used.store(now, Relaxed);
    live.store(true, Release);
    let was = e.key.swap(new, AcqRel);
    if was != 0 && was != new {
        moved_now();
    }
    old
}

/// Makes the kept view of `view` (keyed `key`) for entry `e`, `i` at
/// `generation`, under its lock `held`, and records its range in `ranged`.
/// The entry's new key and the view, or what the bind gets instead.
fn make_and_put(
    e: &Entry,
    mut held: std::sync::MutexGuard<'_, Option<Arc<Kept>>>,
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    (i, generation): (u32, u32),
    view: View,
    key: u64,
    now: u64,
) -> Result<(u64, Arc<Kept>), Got> {
    let kept = make_kept(view, key)?;
    let flags = if kept.is_texture { TEXTURE } else { 0 };
    let new = u64::from(generation | flags) << 32 | u64::from(kept.staged.index);
    let old = {
        let mut ranged = ranged.lock().unwrap_or_else(|e| e.into_inner());
        let ranged = ranged.get_or_insert_with(Ranged::default);
        // A change told while it was made (after the stamp) that meets it:
        // this bind uses it, no other finds it, and it ends now, counted as
        // moved ([`MOVED`]: the list that takes its word is taken again at
        // its next bind). (A change told after this look finds it in
        // `ranged` and clears the key.)
        if kept.range.is_some_and(|range| SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, range)) {
            moved_now();
            retire(Ended::Kept(kept.clone()));
            return Err(Got::Staged(Taken::kept(&kept)));
        }
        match kept.range {
            Some((start, end)) => ranged.insert(i, generation, start, end),
            None => ranged.remove(i),
        };
        put_kept(e, &table.1[i as usize / PAGE], &mut held, &kept, new, now)
    };
    drop(held);
    if let Some(old) = old {
        retire(Ended::Kept(old));
    }
    Ok((new, kept))
}

/// The kept view of table entry `i` at `generation`, found or made now.
fn take_kept(i: u32, generation: u32) -> Got {
    let now = now();
    let Some(e) = entry(i) else {
        // Past the table: made at a single slot of the list's.
        return match view_at(i, generation) {
            Some(view) if is_other(&view) => Got::Other(view),
            Some(view) => Got::Direct(view),
            None => Got::Gone,
        };
    };
    if let Some(kept) = kept_answering(e, e.key.load(Acquire), generation, None) {
        touch(&e.used, now);
        return Got::Staged(Taken { shows: Shows::Kept(kept) });
    }
    // Made here, under the entry's lock (once, whoever asks meanwhile).
    let held = e.kept.lock().unwrap_or_else(|e| e.into_inner());
    let key = e.key.load(Acquire);
    if let Some(kept) = held.as_ref().filter(|k| kept_answers(k, key, generation, None)) {
        touch(&e.used, now);
        return Got::Staged(Taken::kept(kept));
    }
    let Some(view) = view_at(i, generation) else {
        return Got::Gone;
    };
    if is_other(&view) {
        return Got::Other(view);
    }
    let key = u64::from(generation) << 32 | u64::from(i);
    let (new, kept) = match make_and_put(e, held, &TABLE, &RANGED, (i, generation), view, key, now) {
        Ok(made) => made,
        Err(got) => return got,
    };
    // Its resource released while it was made (`forgot` found its key
    // not yet there): forgotten here.
    if view_at(i, generation).is_none() && e.key.compare_exchange(new, 0, AcqRel, Relaxed).is_ok() {
        moved_now();
    }
    Got::Staged(Taken::kept(&kept))
}

/// The staged view of placed record `r`, which carries no slot of a view of
/// per-frame memory: the kept view of the entry it carries
/// ([`PLACED_TABLE`]), found, or with `make` made now, as [`take_kept`]
/// does a table entry's; by the record's words ([`take_placed`]) if it
/// carries no entry or one that ended.
#[inline]
fn take_entry(r: &Record, make: bool) -> Got {
    let Some((i, generation)) = carried_entry(r) else {
        return take_placed(r.i, r.generation, make);
    };
    let Some(e) = PLACED_TABLE.made(i) else {
        return take_placed(r.i, r.generation, make);
    };
    let words = u64::from(r.generation) << 32 | u64::from(r.i);
    let now = now();
    if let Some(kept) = kept_answering(e, e.key.load(Acquire), generation, Some(words)) {
        touch(&e.used, now);
        return Got::Staged(Taken { shows: Shows::Kept(kept) });
    }
    // Made here, under the entry's lock (once, whoever asks meanwhile).
    let held = e.kept.lock().unwrap_or_else(|e| e.into_inner());
    let key = e.key.load(Acquire);
    if let Some(kept) = held.as_ref().filter(|k| kept_answers(k, key, generation, Some(words))) {
        touch(&e.used, now);
        return Got::Staged(Taken::kept(kept));
    }
    // The entry ended since the record was written ([`left`]): the record
    // names its view by its words.
    if e.generation.load(Acquire) != generation {
        drop(held);
        return take_placed(r.i, r.generation, make);
    }
    if !make {
        return Got::Gone;
    }
    let Some(view) = view_at(r.i, r.generation) else {
        return Got::Gone;
    };
    let (new, kept) = match make_and_put(e, held, &PLACED_TABLE, &RANGED_ENTRIES, (i, generation), view, words, now) {
        Ok(made) => made,
        Err(got) => return got,
    };
    // The entry ended while its view was made ([`left`] found its key not
    // yet there): forgotten here.
    if e.generation.load(Acquire) != generation && e.key.compare_exchange(new, 0, AcqRel, Relaxed).is_ok() {
        moved_now();
    }
    Got::Staged(Taken::kept(&kept))
}

/// Whether `view` is one the list makes itself ([`Got::Other`]).
fn is_other(view: &View) -> bool {
    matches!(view, View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_))
}

/// The staged view of placed record `i`, `generation` that carries no slot
/// (or one its set has no more): of per-frame memory, the binding thread's
/// own view in its set, else a kept view of placed memory; found, or with
/// `make` made now.
fn take_placed(i: u32, generation: u32, make: bool) -> Got {
    let key = u64::from(generation) << 32 | u64::from(i);
    if generation >> KIND_SHIFT == PLACED
        && let Some(address) = super::placed_address(i, generation)
        && in_graphics_heap_tls(address)
    {
        let framed = with_mine(|m| {
            m.begin();
            if !within(&m.heap, address, address + 1) {
                return None;
            }
            let heap = heap()?;
            if let Some(f) = m.fallback.get(&key)
                && heap.owner[f.slot as usize].load(Acquire) == m.set.serial
            {
                return Some(Got::Staged(Taken::framed(Arc::as_ptr(f))));
            }
            if !make {
                return Some(Got::Gone);
            }
            // Made again in another slot if a change met it (the old one stays
            // its set's until the set goes).
            let view = view_at(i, generation)?;
            let range = range(&view).filter(|r| within(&m.heap, r.0, r.1))?;
            if !matches!(&view, View::Placed(_, resource, _) if resource[0] == BUFFER) {
                return None;
            }
            Some(match m.frame(heap, view, range) {
                Ok((framed, _)) => {
                    let taken = Taken::framed(Arc::as_ptr(&framed));
                    m.fallback.insert(key, framed);
                    Got::Staged(taken)
                }
                Err(got) => got,
            })
        });
        if let Some(got) = framed {
            return got;
        }
    }
    // (A placed texture, or a view that runs past the heap: kept across
    // frames, by address.)
    let now = now();
    if let Some(shared) = shard(key).read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && let Some(found) = shared.get(&key)
        && !found.met.load(Acquire)
    {
        touch(&found.used, now);
        return Got::Staged(Taken::kept(found));
    }
    let mut shared = shard(key).write().unwrap_or_else(|e| e.into_inner());
    let shared = shared.get_or_insert_with(Map::default);
    if let Some(got) = lookup_shared(shared, key, now) {
        return got;
    }
    if !make {
        return Got::Gone;
    }
    let Some(view) = view_at(i, generation) else {
        return Got::Gone;
    };
    match make_kept(view, key) {
        Ok(kept) => cache_shared_kept(shared, kept, key, now),
        Err(got) => got,
    }
}

fn lookup_shared(shared: &mut Map<Arc<Kept>>, key: u64, now: u64) -> Option<Got> {
    if let Some(found) = shared.get(&key) {
        // (A change that met its range said so on it, [`changed`].)
        if !found.met.load(Acquire) {
            touch(&found.used, now);
            return Some(Got::Staged(Taken::kept(found)));
        }
        // Out of its map and its index, it ends.
        let stale = shared.remove(&key);
        let ranged = unranged(key);
        if let Some(stale) = stale {
            retire(Ended::Kept(stale));
        }
        drop(ranged);
    }
    None
}

fn cache_shared_kept(shared: &mut Map<Arc<Kept>>, kept: Arc<Kept>, key: u64, now: u64) -> Got {
    if let Some((start, end)) = kept.range {
        let mut ranged = RANGED_PLACED.lock().unwrap_or_else(|e| e.into_inner());
        // A change told while it was made (after the stamp) that
        // meets it: this bind uses it, no other finds it, and it
        // ends now, counted as moved ([`MOVED`]: the list that takes
        // its word is taken again at its next bind). (A change told
        // after this look finds it in `ranged` and says so on it.)
        if SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, (start, end)) {
            moved_now();
            retire(Ended::Kept(kept.clone()));
            return Got::Staged(Taken::kept(&kept));
        }
        // (One left in the index under the record's words is in no
        // map: no look finds it.)
        let was = ranged.get_or_insert_with(Ranged::default).insert(key, kept.clone(), start, end);
        drop(ranged);
        if let Some(was) = was {
            retire(Ended::Kept(was));
        }
    }
    kept.used.store(now, Relaxed);
    // (None is there: the map was found without one, under its lock.)
    if let Some(was) = shared.insert(key, kept.clone()) {
        retire(Ended::Kept(was));
    }
    Got::Staged(Taken::kept(&kept))
}

/// Makes `view`'s host view in a staging slot, as a kept view of record
/// words `key`; what the list's entry is instead if it cannot.
fn make_kept(view: View, key: u64) -> Result<Arc<Kept>, Got> {
    let Some(heap) = heap() else {
        return Err(Got::Direct(view));
    };
    let Some(slot) = with_mine(|m| m.slot(heap)) else {
        return Err(Got::Direct(view));
    };
    // Before the making: a change it does not see comes after.
    let stamp = SEQ.load(SeqCst);
    let null = of_nothing(&view);
    // With the bytes its raw view begins early by, for the slot's entry in
    // the heap's table of shifts.
    let mut on = None;
    let resource = match show(heap, slot, &view, |at| super::host::make_noting(&view, at, &mut on)) {
        Some((resource, shift)) => {
            super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, shift);
            resource
        }
        // The title's own null view: the host's null view of its kind,
        // staged like any other.
        None if null => {
            show(heap, slot, &view, |at| Some(super::host::null_for(&view, at)));
            super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, 0);
            None
        }
        None => {
            with_mine(|m| m.slots.push(slot));
            return Err(Got::Refused(view));
        }
    };
    let range = range(&view);
    let buffer = is_buffer_kept(&view, range);
    // The copy the view reads, as `readable` would resolve it now (after
    // `stamp`: a change it does not see comes after), if the memory it was
    // found by lies in `range`, whose changes make the view again (not so
    // for a view that begins past its buffer's end, found by its own
    // range).
    let resolved = match range {
        Some((start, end)) if buffer => super::host::buffer_copy_on(&view, on)
            .filter(|(_, (at, len))| *at >= start && at.saturating_add((*len).max(1)) <= end)
            .map(|((copy, at, len), _)| (copy.shared(), at, len)),
        _ => None,
    };
    // Of a texture view, what a use of it finds it to be, as `readable`
    // would find it now (after `stamp`, and after its host view made its
    // host copy): kept if it holds no host resource but the one the view's
    // own holds.
    let shows = resource.as_ref().map(windows::core::Interface::as_raw);
    let texture = if buffer || null { None } else { super::host::texture_use(&view) };
    let texture = texture.filter(|t| {
        t.side.twin.is_none()
            && t.side.copy.as_ref().is_none_or(|c| Some(windows::core::Interface::as_raw(&c.texture)) == shows)
    });
    let staged = Staged {
        slot,
        index: heap.base + slot,
        resource,
    };
    let is_texture = super::host::is_texture_view(&view);
    Ok(Arc::new(Kept {
        staged,
        view,
        is_texture,
        key,
        range,
        stamp,
        met: AtomicBool::new(false),
        resolved,
        texture,
        used: AtomicU64::new(0),
    }))
}

/// At the title's making of `view`, a placed view whose record words are
/// `i`, `generation`: a view of per-frame memory (a placed buffer view
/// whose memory lies in the graphics heap) is made now, by the calling
/// thread, in a slot of its set, unless it reads bytes of the fed heap,
/// of which none is made ([`bytes_words`]); the words its record carries
/// for either ([`super::Record::carried`]). A
/// shader view of a placed texture or of a mip handle, and a view of a
/// piece of a streamed buffer (`crate::pieces`), is given its entry of
/// [`PLACED_TABLE`], and its record carries that ([`named`]; its host view
/// is made at its first use). Zero words for any other view, or one not
/// made (no staging region yet, no slot free, refused).
pub(crate) fn carry(view: &View, i: u32, generation: u32) -> [u32; 5] {
    let View::Placed(unordered, resource, desc) = view else { return [0; 5] };
    let entry = |place: u64| {
        let r = Record { i, generation, carried: [0; 5] };
        match named(u64::from(generation) << 32 | u64::from(i), place) {
            Some((entry, at)) => entry_words(&r, entry, at),
            None => [0; 5],
        }
    };
    if resource[0] != BUFFER {
        let kind = generation >> KIND_SHIFT;
        return match range(view).filter(|_| !*unordered && (kind == PLACED || kind == MIP)) {
            Some((place, _)) => entry(place),
            None => [0; 5],
        };
    }
    if generation >> KIND_SHIFT != PLACED {
        return [0; 5];
    }
    let Some(range) = range(view) else { return [0; 5] };
    // A view of a piece: the piece's release ends it (`crate::pieces`).
    if crate::pieces::holds(range.0) {
        return entry(range.0);
    }
    // A view of bytes of the fed heap: the record carries where they lie,
    // and no view of them is made here.
    if !*unordered && let Some((at, len)) = super::host::fed_bytes(resource, desc) {
        return bytes_words(&Record { i, generation, carried: [0; 5] }, at, len);
    }
    let Some(heap) = heap() else { return [0; 5] };
    with_mine(|m| {
        m.begin();
        if !within(&m.heap, range.0, range.1) {
            return [0; 5];
        }
        let Ok((framed, position)) = m.frame(heap, view.clone(), range) else {
            return [0; 5];
        };
        let r = Record { i, generation, carried: [0; 5] };
        carried_words(
            &r,
            &Carried { index: framed.index, slot: framed.slot, serial: m.set.serial, position },
        )
    })
}

/// A thread's own: the staging slots it took and has not used, its set of
/// views of per-frame memory, and the views it made at a bind in that set.
struct Mine {
    slots: Vec<u32>,
    set: Arc<FrameSet>,
    /// The frame it began `set` in.
    framed_in: u64,
    /// The views of per-frame memory it made at a bind since it began
    /// `set`, by record words.
    fallback: Map<Arc<Framed>>,
    /// The views it made in `set`.
    made: usize,
    /// The graphics heap's runs (`crate::regions::graphics_heap`), as of
    /// `heap_told` reservations told.
    heap: Vec<(u64, u64)>,
    heap_told: u64,
}

impl Drop for Mine {
    fn drop(&mut self) {
        // Only unused slots return immediately. The set's
        // own Drop retires its views after this free-list guard is gone.
        if !self.slots.is_empty() && let Some(heap) = heap() {
            heap.free.lock().unwrap_or_else(|e| e.into_inner()).extend(self.slots.drain(..));
        }
    }
}

static MINES: Mutex<Vec<Weak<Mutex<Mine>>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Mutex<Mine>> = {
        let mine = Arc::new(Mutex::new(Mine {
            slots: Vec::new(),
            set: FrameSet::new(None),
            framed_in: 0,
            fallback: Map::default(),
            made: 0,
            heap: Vec::new(),
            heap_told: u64::MAX,
        }));
        MINES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&mine));
        mine
    };
}

/// `f` with the calling thread's own locked (by that thread, and by the
/// submitting thread's sweep, which only tries).
fn with_mine<R>(f: impl FnOnce(&mut Mine) -> R) -> R {
    MINE.with(|m| f(&mut m.lock().unwrap_or_else(|e| e.into_inner())))
}

impl Mine {
    /// Before a view of per-frame memory is made or looked for: another set
    /// at a new frame, and the graphics heap's runs as told.
    fn begin(&mut self) {
        let frame = crate::frame::current();
        if frame != self.framed_in || self.made >= FRAMED_MOST {
            self.next_set(frame);
        }
        let told = crate::regions::told();
        if told != self.heap_told {
            self.heap_told = told;
            self.heap = crate::regions::graphics_heap();
        }
    }

    /// Ends the thread's set of views of per-frame memory and begins
    /// another: the old set ends when the thread lets go of it (its slots
    /// wait for the lists that may name them, [`retire`]), and a record that
    /// carries none of the new set's is made again in it.
    fn next_set(&mut self, frame: u64) {
        self.framed_in = frame;
        if self.made == 0 {
            return;
        }
        self.made = 0;
        self.fallback.clear();
        self.set = FrameSet::new(Some(&self.set));
    }

    /// Makes `view`, a placed buffer view of per-frame memory `range`, in a
    /// slot of the thread's set: it and its place in the set; what the
    /// list's entry is instead if it cannot.
    fn frame(&mut self, heap: &Heap, view: View, range: (u64, u64)) -> Result<(Arc<Framed>, u32), Got> {
        let Some(slot) = self.slot(heap) else {
            return Err(Got::Direct(view));
        };
        // Before the making: a change it does not see comes after.
        let stamp = SEQ.load(SeqCst);
        let mut on = None;
        let Some((resource, shift)) = show(heap, slot, &view, |at| super::host::make_noting(&view, at, &mut on)) else {
            self.slots.push(slot);
            return Err(Got::Refused(view));
        };
        super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, shift);
        // As for a kept view ([`make_kept`]).
        let resolved = super::host::buffer_copy_on(&view, on)
            .filter(|(_, (at, len))| *at >= range.0 && at.saturating_add((*len).max(1)) <= range.1)
            .map(|((copy, at, len), _)| (copy.shared(), at, len));
        let framed = Framed {
            is_texture: super::host::is_texture_view(&view),
            view,
            slot,
            index: heap.base + slot,
            range,
            stamp,
            resolved,
        };
        let (framed, position) = self.set.add(heap, framed, resource);
        self.made += 1;
        // A change told while it was made that meets it: its slot is not
        // its set's. (A change told after this look finds it in its set.)
        if SEQ.load(SeqCst) != stamp && met_since(stamp, range) {
            if heap.owner[slot as usize].compare_exchange(self.set.serial, 0, AcqRel, Relaxed).is_ok() {
                moved_now();
            }
        }
        Ok((framed, position))
    }

    /// A staging slot: one of the thread's, or of a block newly taken.
    fn slot(&mut self, heap: &Heap) -> Option<u32> {
        if let Some(slot) = self.slots.pop() {
            return Some(slot);
        }
        heap.free.lock().unwrap_or_else(|e| e.into_inner()).take(BLOCK as usize, &mut self.slots);
        if self.slots.is_empty() {
            let first = heap.next.fetch_add(BLOCK, Relaxed);
            if first.checked_add(BLOCK).is_none_or(|end| end > heap.slots) {
                heap.next.fetch_sub(BLOCK, Relaxed);
                return None;
            }
            // Popped from the end: handed out ascending, as
            // [`FreeSlots::take`] leaves them.
            self.slots.extend((first..first + BLOCK).rev());
        }
        self.slots.pop()
    }
}

/// Entry `e` answers records of `generation` no more, if it did.
fn stop_answering(e: &Entry, generation: u32) {
    let key = e.key.load(Acquire);
    if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
        moved_now();
    }
}

/// The title released a resource whose views were table entries
/// (`super::forget`): entry `i`'s view of `generation` answers no more.
/// Called with the view table locked; true when the entry is made, its kept
/// view then to be let go by [`let_go_released`] once that lock is let go.
pub(crate) fn forgot(i: u32, generation: u32) -> bool {
    let Some(e) = entry_made(i) else {
        return false;
    };
    stop_answering(e, generation);
    true
}

/// The kept views of the entries a release ended ([`forgot`]), let go now
/// and not at the sweep that next comes to their page ([`sweep`], one of
/// [`SWEEP_FRAMES`] stripes of the pages a frame): each held its host copy (a
/// texture's, on the card) until then. Called with the view table's lock
/// let go: a making ([`take_kept`]) locks it while it holds an entry's. An
/// entry made again since, for a later generation, is left alone. The views
/// wait for the lists that may name them as a sweep's do ([`retire_all`]).
pub(crate) fn let_go_released(entries: &[(u32, u32)]) {
    let mut ended = Vec::new();
    for &(i, generation) in entries {
        let Some(e) = entry_made(i) else { continue };
        let mut held = e.kept.lock().unwrap_or_else(|e| e.into_inner());
        if held.as_ref().is_none_or(|kept| (kept.key >> 32) as u32 != generation) {
            continue;
        }
        // A key given since the table's lock was let go: cleared too.
        stop_answering(e, generation);
        e.used.store(0, Relaxed);
        // Its key cleared, then its place: it answers no more, and ends.
        e.view.store(std::ptr::null_mut(), Release);
        let Some(kept) = held.take() else { continue };
        // Under the entry's lock, as a making inserts its range.
        if kept.range.is_some()
            && let Some(ranged) = RANGED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            ranged.remove(i);
        }
        ended.push(Ended::Kept(kept));
    }
    if !ended.is_empty() {
        retire_all(ended);
    }
}

/// Whether `view` is one the title made of no resource: a null view of its
/// own. It keeps one for each kind of view a shader declares (shader and
/// unordered views of 1D, 2D, cube or 2D array, and 3D textures and of
/// buffers), and its tables show them where a pass binds nothing.
pub(crate) fn of_nothing(view: &View) -> bool {
    matches!(view, View::Shader(0, _) | View::Unordered(0, ..))
}

fn is_placed_texture(view: &View) -> bool {
    matches!(view, View::Placed(_, resource, _) if resource[0] != BUFFER)
}

fn is_buffer_kept(view: &View, range: Option<(u64, u64)>) -> bool {
    range.is_some() && !is_placed_texture(view)
}

/// Whether `view`, a placed buffer view, lies in the title's graphics heap
/// (per-frame memory, as [`carry`] makes its slot), for `super::setnames`.
pub(super) fn per_frame(view: &View) -> bool {
    let Some((start, end)) = range(view) else { return false };
    with_mine(|m| {
        m.begin();
        within(&m.heap, start, end)
    })
}

/// The addresses whose changes ([`changed`]) `view` is made again for: the
/// title memory a buffer view's host copy is found by; the address of a
/// placed texture (for the title's texture events, for `crate::formatviews`,
/// and for placed texture UAVs resolved via `TARGETS_AT` / `uav_texture_at`:
/// a view there may resolve to another texture or none); none for another
/// view of a texture.
fn range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Placed(_, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(1)))
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(len.max(1))))
        }
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            let (data, len) = crate::resource::buffer_bytes(*r as This)?;
            Some((data as u64, (data as u64).saturating_add(len.max(1))))
        }
        _ => None,
    }
}

/// Sweeps up to `ceil(allocated / SWEEP_FRAMES)` allocated pages of `table` starting at
/// `*cursor` (wrapping around `0..PAGES`), collecting `Ended::Kept` idle `idle` frames
/// entries into `retired` outside `e.kept` locks while synchronizing
/// `ranged.remove()` under `e.kept` only when `kept.range.is_some()`.
fn sweep_table_incremental(
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    cursor: &AtomicUsize,
    now: u64,
    idle: u64,
    retired: &mut Vec<Ended>,
) -> usize {
    let alloc_count = table.0.iter().filter(|p| p.get().is_some()).count();
    if alloc_count == 0 {
        return 0;
    }
    let budget = alloc_count.div_ceil(SWEEP_FRAMES as usize);
    let start = cursor.load(Relaxed) % PAGES;
    let mut swept = 0usize;
    let mut next_cursor = start;
    for offset in 0..PAGES {
        let p = (start + offset) % PAGES;
        next_cursor = (p + 1) % PAGES;
        let Some(page) = table.0[p].get() else { continue };
        // (A page none of whose entries holds a view is passed over.)
        if !table.1[p].swap(false, Acquire) {
            swept += 1;
            if swept >= budget {
                break;
            }
            continue;
        }
        // Entries that may still hold a view.
        let mut left = 0usize;
        for (n, e) in page.iter().enumerate() {
            let used = e.used.load(Relaxed);
            if used == 0 {
                continue;
            }
            left += 1;
            let key = e.key.load(Acquire);
            if key != 0 && (used + idle >= now || e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_err()) {
                continue;
            }
            if key != 0 {
                moved_now();
            }
            // (Busy: a making; looked at again next time.)
            let Ok(mut held) = e.kept.try_lock() else { continue };
            if e.key.load(Acquire) != 0 {
                continue;
            }
            e.used.store(0, Relaxed);
            left -= 1;
            // Its key cleared, then its place: it answers no more, and
            // ends.
            e.view.store(std::ptr::null_mut(), Release);
            if let Some(kept) = held.take() {
                if kept.range.is_some()
                    && let Some(ranged) = ranged.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
                {
                    ranged.remove((p * PAGE + n) as u32);
                }
                retired.push(Ended::Kept(kept));
            }
        }
        if left != 0 {
            table.1[p].store(true, Release);
        }
        swept += 1;
        if swept >= budget {
            break;
        }
    }
    cursor.store(next_cursor, Relaxed);
    swept
}

/// Whether the staged region has less than an eighth of its slots left:
/// the free list's lock is taken only past three quarters handed out.
fn pressed(heap: &Heap) -> bool {
    let untouched = heap.slots.saturating_sub(heap.next.load(Relaxed).min(heap.slots));
    if untouched >= heap.slots / 4 {
        return false;
    }
    untouched as usize + heap.free.lock().unwrap_or_else(|e| e.into_inner()).len() < (heap.slots / 8) as usize
}

/// The idle window of this sweep: [`IDLE_FRAMES`], or
/// [`PRESSED_IDLE_FRAMES`] while the staged region is nearly full.
fn idle_now() -> u64 {
    if heap().is_some_and(pressed) { PRESSED_IDLE_FRAMES } else { IDLE_FRAMES }
}

/// Once a frame, one stripe of [`SWEEP_FRAMES`]: lets go of the kept views
/// no list used for [`IDLE_FRAMES`] frames and of those that answer no
/// more, and every [`SET_LOOK_FRAMES`] frames ends the sets of threads that
/// make views no more. Called before a submission starts, by the thread
/// that submits.
pub(crate) fn sweep() {
    static SWEPT: AtomicU64 = AtomicU64::new(0);
    static STRIPE: AtomicUsize = AtomicUsize::new(0);
    static SETS_LOOKED: AtomicU64 = AtomicU64::new(0);
    static TABLE_CURSOR: AtomicUsize = AtomicUsize::new(0);
    static PLACED_CURSOR: AtomicUsize = AtomicUsize::new(0);
    let frame = crate::frame::current();
    let last = SWEPT.load(Relaxed);
    if frame <= last || SWEPT.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let now = frame + 1;
    let idle = idle_now();
    let mut retired: Vec<Ended> = Vec::new();
    for (table, ranged, cursor) in [
        (&TABLE, &RANGED, &TABLE_CURSOR),
        (&PLACED_TABLE, &RANGED_ENTRIES, &PLACED_CURSOR),
    ] {
        sweep_table_incremental(table, ranged, cursor, now, idle, &mut retired);
    }
    // (A stripe a sweep, not a frame: a frame without one skips none.)
    let stripe = STRIPE.fetch_add(1, Relaxed) % SWEEP_FRAMES as usize;
    for shared in SHARED.iter().skip(stripe).step_by(SWEEP_FRAMES as usize) {
        // (Retired and let go after the locks, batched with table sweeps.)
        let mut gone: Vec<Arc<Kept>> = Vec::new();
        let mut unindexed: Vec<Arc<Kept>> = Vec::new();
        if let Some(shared) = shared.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let idle_keys: Vec<u64> = shared
                .iter()
                .filter(|(_, view)| view.used.load(Relaxed) + idle < now)
                .map(|(key, _)| *key)
                .collect();
            gone.extend(idle_keys.iter().filter_map(|key| shared.remove(key)));
            if gone.iter().any(|view| view.range.is_some())
                && let Some(ranged) = RANGED_PLACED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
            {
                unindexed.extend(gone.iter().filter(|view| view.range.is_some()).filter_map(|view| ranged.remove(view.key)));
            }
        }
        // Out of their map and its index, move into `retired` before dropping `unindexed`
        // so the last `Arc` ref stays alive until the batched `retire_all` below.
        retired.extend(gone.into_iter().map(Ended::Kept));
        drop(unindexed);
    }
    if !retired.is_empty() {
        retire_all(retired);
    }
    let looked = SETS_LOOKED.load(Relaxed);
    if frame < looked + SET_LOOK_FRAMES {
        return;
    }
    SETS_LOOKED.store(frame, Relaxed);
    // Threads that make views of per-frame memory no more: their sets end.
    // Release the registry before locking a mine or dropping its last strong
    // reference: a worker can exit while the sweep holds that reference.
    let mines = {
        let mut registry = MINES.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::with_capacity(registry.len());
        registry.retain(|entry| {
            if let Some(mine) = entry.upgrade() {
                live.push(mine);
                true
            } else {
                false
            }
        });
        live
    };
    for mine in mines {
        let Ok(mut mine) = mine.try_lock() else { continue };
        if frame >= mine.framed_in + SET_IDLE_FRAMES {
            mine.next_set(frame);
        }
    }
}

