//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   thread or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;

const BUFFER: u32 = 1;
/// The most upload bytes that wait for a submission; past it an event's
/// bytes are read and detiled at the drain instead. 256 MiB gives streamed
/// detail enough slack to arrive before the frame that reads it; the arenas
/// are cut 16 MiB each so they tile the fed upload heaps evenly.
const BOUND: u64 = 256 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own. Sized to 16 MiB (matching
/// `staging::ARENA` and dividing `heaps::HEAP = 128 MiB` evenly) to avoid
/// 32 MiB external fragmentation and 128 MiB upload-heap churn.
const ARENA: u64 = 16 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
}

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        start < to && start + self.len.max(1) > from
    }

    /// How far past its start the levels it shows reach: no range from
    /// there on meets them ([`Shape::meets`]).
    fn span(&self) -> u64 {
        self.len.max(1)
    }
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    let mips = u32::from(d.MipLevels).max(1);
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let subresources = mips * slices;
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.next_multiple_of(PLACEMENT);
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        for (i, (mut footprint, rows)) in footprints.into_iter().zip(rows).enumerate() {
            footprint.Offset += total;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total += bytes;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` 0x1443C4850 reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    // (A thick layout's slabs are not slices of the title's: all of it,
    // `Layout::bytes_from`.)
    if layout.slices == 1 || layout.thick {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    // (Joined in place: no second list.)
    all.dedup_by(|next, prev| {
        if prev.0 + prev.1 < next.0 {
            return false;
        }
        prev.1 = prev.1.max(next.0 + next.1 - prev.0);
        true
    });
    all
}

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description.
static SHAPES: Mutex<BTreeMap<([u32; 14], u32, bool), Option<Arc<Shape>>>> = Mutex::new(BTreeMap::new());

fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    if let Some(s) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).get(&(*key, first, handle)) {
        return s.clone();
    }
    let made = make_shape(key, first, handle).map(Arc::new);
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).insert((*key, first, handle), made.clone());
    made
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let base = held;
    let size = layout.bytes_from(held);
    let size = size as usize;
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        layout,
    })
}

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): the texture thread,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. Nothing of the title's call needs it: the call
/// writes a record, and the levels' footprints follow from the
/// description. Placing a texture in a heap in the title's call took 3.5
/// ms of a 20 ms stretch of the title's serial thread where many views
/// were written (a kernel trace).
pub(crate) struct Hosted {
    /// The host's description of it.
    desc: D3D12_RESOURCE_DESC,
    /// The title's description it is made from ([`Shape`]'s).
    title: [u32; 14],
    /// The texture and its bytes on the card, once made; `None` inside:
    /// the host had no memory for it.
    made: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Serializes creation between speculative [`Hosted::try_precreate`] and
    /// authoritative [`Hosted::texture`] so at most one D3D12MA allocation
    /// runs per `Hosted` and a successful pre-create can never be raced or
    /// discarded by a concurrent `get_or_init -> None`.
    make_lock: Mutex<()>,
    /// It has had a drain: it is in the shader-read state.
    ready: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy ([`hold`]).
    sent: AtomicU64,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address): a slot held for it is decided again ([`due`]). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    left: AtomicBool,
    /// The registry's entries that hold it.
    entries: std::sync::atomic::AtomicU32,
    /// A texture made early, ahead of the drain (`crate::mips`), until
    /// `made` takes it: locked while it is made, so a drain that asks for
    /// the texture meanwhile waits for that making, not makes another
    /// ([`Hosted::make_early`], [`Hosted::texture`]).
    early: Early<(ID3D12Resource, u64)>,
    /// Where making it early stands, for [`UNDRAINED`].
    early_state: EarlyTrack,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: the shader-read state ([`SHADER_READ`]); with a copy source too
    /// for a loaded handle's texture ([`Hosted::for_loaded`]).
    rest: D3D12_RESOURCE_STATES,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// A thing made early, ahead of the one that needs it
/// ([`Hosted::make_early`]): that one takes it ([`Early::close`]), waiting
/// for one being made, and from then on none is made early. A making
/// early that fails is not kept.
pub(crate) struct Early<T>(Mutex<EarlyState<T>>);

enum EarlyState<T> {
    /// None yet; one may be made.
    Open,
    /// Made, for the one that needs it to take.
    Made(T),
    /// Taken, or none taken: none is made early.
    Closed,
}

impl<T> Early<T> {
    pub(crate) fn new() -> Self {
        Early(Mutex::new(EarlyState::Open))
    }

    /// Makes it with `make`, unless it was made or closed. A `None` from
    /// `make` is not kept: it may be made again.
    pub(crate) fn make(&self, make: impl FnOnce() -> Option<T>) -> MadeEarly {
        // (Held while it is made: a `close` meanwhile waits for it.)
        let mut state = lock(&self.0);
        if !matches!(*state, EarlyState::Open) {
            return MadeEarly::Already;
        }
        match make() {
            Some(made) => {
                *state = EarlyState::Made(made);
                MadeEarly::Made
            }
            None => MadeEarly::NotMade,
        }
    }

    /// The one made early, if any (waiting for one being made); none is
    /// made early from now on.
    pub(crate) fn close(&self) -> Option<T> {
        match std::mem::replace(&mut *lock(&self.0), EarlyState::Closed) {
            EarlyState::Made(made) => Some(made),
            _ => None,
        }
    }

    /// The one made early, if any (waiting for one being made), as
    /// [`Early::close`]; where there is none, one may still be made early.
    pub(crate) fn take_made(&self) -> Option<T> {
        let mut state = lock(&self.0);
        match std::mem::replace(&mut *state, EarlyState::Closed) {
            EarlyState::Made(made) => Some(made),
            other => {
                *state = other;
                None
            }
        }
    }
}

/// What [`Hosted::make_early`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MadeEarly {
    /// Made it.
    Made,
    /// The host had no memory for it (not kept: the drain asks again).
    NotMade,
    /// It was made, or a drain is making it, already.
    Already,
}

/// Things made early and not drained yet, and their bytes.
#[derive(Default)]
pub(crate) struct Undrained {
    now: AtomicU64,
    bytes: AtomicU64,
}

/// [`Undrained`]'s counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct UndrainedNow {
    /// Things now.
    pub(crate) count: u64,
    /// Their bytes now.
    pub(crate) bytes: u64,
}

impl Undrained {
    pub(crate) const fn new() -> Self {
        Undrained {
            now: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    pub(crate) fn get(&self) -> UndrainedNow {
        UndrainedNow {
            count: self.now.load(Relaxed),
            bytes: self.bytes.load(Relaxed),
        }
    }

    /// Whether one more of `bytes` keeps them within `most` things and
    /// `bytes_most` bytes. With one thread that makes them (the only one
    /// that adds; drains only take away), what it lets in stays within
    /// both.
    pub(crate) fn has_room(&self, bytes: u64, most: u64, bytes_most: u64) -> bool {
        let now = self.get();
        now.count < most && now.bytes.saturating_add(bytes) <= bytes_most
    }

    fn add(&self, bytes: u64) {
        self.now.fetch_add(1, Relaxed);
        self.bytes.fetch_add(bytes, Relaxed);
    }

    fn take(&self, bytes: u64) {
        self.now.fetch_sub(1, Relaxed);
        self.bytes.fetch_sub(bytes, Relaxed);
    }
}

/// Textures made early and not drained yet (`crate::mips` holds making
/// early back past a limit).
static UNDRAINED: Undrained = Undrained::new();

/// [`Undrained::has_room`] of [`UNDRAINED`].
pub(crate) fn early_has_room(bytes: u64, most: u64, bytes_most: u64) -> bool {
    UNDRAINED.has_room(bytes, most, bytes_most)
}

/// Where making one thing early stands, for an [`Undrained`]: not given
/// (0), given to be made early, made early and not drained yet, and dealt
/// with. One made early is counted from its making on
/// ([`EarlyTrack::made`], under its [`Early`]'s lock, before a drain can
/// take it) until its drain ([`EarlyTrack::drained`]), whichever thread
/// gets there first after.
#[derive(Default)]
pub(crate) struct EarlyTrack(std::sync::atomic::AtomicU8, AtomicU64);

const EARLY_GIVEN: u8 = 1;
const EARLY_UNDRAINED: u8 = 2;
const EARLY_DONE: u8 = 3;

impl EarlyTrack {
    /// Given to be made early: `false` if it was before (and not handed
    /// back by [`EarlyTrack::not_given`]).
    pub(crate) fn give(&self) -> bool {
        self.0.compare_exchange(0, EARLY_GIVEN, Relaxed, Relaxed).is_ok()
    }

    /// Not made early after all (no room for it): it may be given again.
    pub(crate) fn not_given(&self) {
        let _ = self.0.compare_exchange(EARLY_GIVEN, 0, Relaxed, Relaxed);
    }

    /// Made early, of `bytes`: counted in `undrained` until its drain.
    /// Called before what was made can be taken.
    pub(crate) fn made(&self, undrained: &Undrained, bytes: u64) {
        // (Its bytes before its state: a drain counts them off once it
        // sees the state.)
        self.1.store(bytes, Relaxed);
        if self.0.compare_exchange(EARLY_GIVEN, EARLY_UNDRAINED, std::sync::atomic::Ordering::Release, Relaxed).is_ok()
        {
            undrained.add(bytes);
        }
    }

    /// What was given was dealt with, made early ([`EarlyTrack::made`]
    /// counted it) or not: not given again.
    pub(crate) fn dealt_with(&self) {
        let _ = self.0.compare_exchange(EARLY_GIVEN, EARLY_DONE, Relaxed, Relaxed);
    }

    /// It had its drain, or went without one (dropped).
    pub(crate) fn drained(&self, undrained: &Undrained) {
        if self.0.compare_exchange(EARLY_UNDRAINED, EARLY_DONE, std::sync::atomic::Ordering::Acquire, Relaxed).is_ok() {
            undrained.take(self.1.load(Relaxed));
        }
    }
}

/// Makes a thing early into `early` with `make`, counting it, of the
/// bytes `bytes` gives, in `undrained` (`track`) under `early`'s lock,
/// before one that needs it can take it: a drain that takes it and is done
/// before the maker returns finds it counted, and counts it off
/// ([`Hosted::make_early`]).
pub(crate) fn make_early_counted<T>(
    early: &Early<T>,
    track: &EarlyTrack,
    undrained: &Undrained,
    make: impl FnOnce() -> Option<T>,
    bytes: impl FnOnce(&T) -> u64,
) -> MadeEarly {
    early.make(|| {
        let made = make()?;
        track.made(undrained, bytes(&made));
        Some(made)
    })
}

/// `mutex`'s lock, whether or not a thread panicked holding it.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Populates `cell` with `Some(v)` under `lock` if `make()` succeeds, without
/// caching a transient `None` failure.
fn try_init_non_caching<T>(cell: &OnceLock<Option<T>>, lock: &Mutex<()>, make: impl FnOnce() -> Option<T>) {
    if cell.get().is_some() {
        return;
    }
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if cell.get().is_none()
        && let Some(val) = make()
    {
        let _ = cell.set(Some(val));
    }
}

impl Hosted {
    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    fn make(shape: &Shape) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Hosted {
            desc,
            title: shape.desc,
            made: OnceLock::new(),
            make_lock: Mutex::new(()),
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            left: AtomicBool::new(false),
            entries: Default::default(),
            early: Early::new(),
            early_state: Default::default(),
            rest: SHADER_READ,
        })
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        Hosted::make(shape).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape)?;
        hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        Some(Arc::new(hosted))
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
        self.early_drained();
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask.
    pub(crate) fn texture(&self) -> Option<&ID3D12Resource> {
        if let Some(made) = self.made.get() {
            return made.as_ref().map(|(texture, _)| texture);
        }
        let _making = lock(&self.make_lock);
        if let Some(made) = self.made.get() {
            return made.as_ref().map(|(texture, _)| texture);
        }
        // One made early is taken; one being made early is waited for.
        // From here on none is made early.
        let made = match self.early.close() {
            Some(made) => Some(made),
            None => self.make_texture(),
        };
        self.made.get_or_init(|| made).as_ref().map(|(texture, _)| texture)
    }

    /// Speculatively pre-creates the host texture off the submit thread
    /// without caching transient allocation failures in `self.made`.
    ///
    /// Serialized via `self.make_lock` with [`Hosted::texture`] so at most one
    /// allocation runs per `Hosted` and a successful pre-create is never
    /// discarded. If allocation fails transiently (e.g. VRAM pressure before a
    /// trim), `self.made` stays uninitialized,
    /// so the authoritative [`Hosted::texture`] call on the submit/drain path
    /// can still retry once memory frees up. One made early is taken in
    /// place of a new one.
    pub(crate) fn try_precreate(&self) {
        try_init_non_caching(&self.made, &self.make_lock, || self.early.take_made().or_else(|| self.make_texture()));
    }

    /// Makes the texture ahead of the drain that needs it (`crate::mips`'s
    /// thread for it), unless it was made or is being made. Unlike
    /// [`Hosted::texture`], a making that fails is not kept: the drain
    /// asks again, as it would have with none made early. Made under
    /// `make_lock`, as [`Hosted::try_precreate`] makes it, so the two
    /// never make one each.
    pub(crate) fn make_early(&self) -> MadeEarly {
        if self.made.get().is_some() {
            return MadeEarly::Already;
        }
        let making = lock(&self.make_lock);
        if self.made.get().is_some() {
            return MadeEarly::Already;
        }
        let make = || self.make_texture();
        let made = make_early_counted(&self.early, &self.early_state, &UNDRAINED, make, |(_, bytes)| *bytes);
        drop(making);
        if made == MadeEarly::Made {
            // Into `made`, unless a drain has taken it there already.
            let _ = self.texture();
        }
        made
    }

    /// What its texture would take of the card, from its description,
    /// before it is made: for the bytes made early ([`Undrained::has_room`]).
    /// `None`: no host, or the host would not say.
    pub(crate) fn bytes_estimate(&self) -> Option<u64> {
        let host = crate::host::host()?;
        crate::texheap::allocation_size(host, &self.desc)
    }

    /// It is given to be made early: `false` if it was before
    /// ([`EarlyTrack::give`]).
    pub(crate) fn give_early(&self) -> bool {
        self.early_state.give()
    }

    /// It was not made early after all (no room for it): it may be given
    /// again.
    pub(crate) fn not_given_early(&self) {
        self.early_state.not_given();
    }

    /// What was given to be made early was dealt with (one made early was
    /// counted at its making, [`Hosted::make_early`]).
    pub(crate) fn early_dealt_with(&self) {
        self.early_state.dealt_with();
    }

    /// One made early had its drain, or went without one.
    fn early_drained(&self) {
        self.early_state.drained(&UNDRAINED);
    }

    /// Makes the texture (`by`: who asks), for [`Hosted::texture`] and
    /// [`Hosted::make_early`]. `None`: the host had no memory for it.
    fn make_texture(&self) -> Option<(ID3D12Resource, u64)> {
        crate::resource::placed_host_texture(&self.title)
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&ID3D12Resource> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// An entry of the registry holds it from now on.
    fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(0, number, Relaxed, Relaxed);
        self.ready.store(true, Relaxed);
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, and every submission
    /// sent before it has finished (the host's one queue runs them in
    /// order).
    fn copied_before_any_reader(&self) -> bool {
        let sent = self.sent.load(Relaxed);
        sent != 0 && crate::host::finished() + 1 >= sent
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        self.early_drained();
        // (One made early that `made` never took is retired as made.)
        let early = self.early.close();
        // (One that left before any needed it was never made.)
        let Some((texture, bytes)) = self.made.take().flatten().or(early) else { return };
        // A running submission may still read it; offload D3D12 Release() to
        // `larp-reaper` so dropping large streamed textures does not stall the
        // submitting or title threads.
        crate::host::retire_release(bytes as usize, texture);
    }
}

/// A texture the title placed, by its start address.
struct Entry {
    key: [u32; 14],
    /// The first level its last event showed.
    first: u32,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// How many entries reach how far past their start ([`Shape::span`]),
    /// kept by [`Registry::insert_entry`] and [`Registry::remove_entry`]:
    /// the furthest bounds where an entry that meets a range starts
    /// ([`Registry::meeting`]).
    spans: BTreeMap<u64, u32>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    by_handle: BTreeMap<u64, Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: BTreeMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: BTreeMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handles_sent`]).
    waiting: BTreeMap<u64, Vec<Entry>>,
    /// Live mip handles whose first texture is not shown yet
    /// ([`handle_created`]), with the title slots made null meanwhile from
    /// a record of the handle (its creation view, [`hold`]): mirrored again
    /// once a drain sends the first texture ([`mip_slots_to_remake`]).
    mip_creations: BTreeMap<u64, BTreeSet<u64>>,
    /// The same by title slot, to forget a slot written again.
    creation_slots: BTreeMap<u64, u64>,
}

impl Registry {
    /// The title slot at `handle` is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry.
    fn show(&mut self, handle: u64, view: &View, found: &Found) {
        self.forget_slot(handle);
        let (Ok((hosted, _)), View::Placed(_, resource, desc)) = (&found.texture, view) else { return };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        // `forget_slot` above took any former one: the handle is new here.
        self.by_handle.insert(handle, Shown { address: at, key: crate::resource::placed_desc_key(resource), view: words });
        slot_count(handle, 1);
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn forget_slot(&mut self, handle: u64) {
        self.forget_creation_slot(handle);
        self.forget_shown(handle);
    }

    fn forget_shown(&mut self, handle: u64) {
        if self.lingering.remove(&handle).is_some() {
            slot_count(handle, -1);
        }
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else { return };
        slot_count(handle, -1);
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    fn forget_creation_slot(&mut self, slot: u64) {
        let Some(handle) = self.creation_slots.remove(&slot) else { return };
        slot_count(slot, -1);
        if let Some(slots) = self.mip_creations.get_mut(&handle) {
            slots.remove(&slot);
        }
    }

    /// The title slot `slot` was made null from a record of the mip handle
    /// `handle`, which shows no texture yet.
    fn wait_for_mip(&mut self, handle: u64, slot: u64) {
        if let Some(slots) = self.mip_creations.get_mut(&handle) {
            slots.insert(slot);
            if self.creation_slots.insert(slot, handle).is_none() {
                slot_count(slot, 1);
            }
        }
    }

    /// The slots waiting for `handle`'s first texture; the handle waits no
    /// more.
    fn take_creation_slots(&mut self, handle: u64) -> BTreeSet<u64> {
        let slots = self.mip_creations.remove(&handle).unwrap_or_default();
        for slot in &slots {
            if self.creation_slots.remove(slot).is_some() {
                slot_count(*slot, -1);
            }
        }
        slots
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            self.span_left(e.shape.span());
            e.hosted.leave();
        }
        self.remove_waiting(address);
    }

    /// `entry` is the entry at `address` from here on; the one it replaces.
    fn insert_entry(&mut self, address: u64, entry: Entry) -> Option<Entry> {
        *self.spans.entry(entry.shape.span()).or_default() += 1;
        let old = self.entries.insert(address, entry);
        if let Some(old) = &old {
            self.span_left(old.shape.span());
        }
        old
    }

    /// An entry reaching `span` left `entries`.
    fn span_left(&mut self, span: u64) {
        if let Some(n) = self.spans.get_mut(&span) {
            *n -= 1;
            if *n == 0 {
                self.spans.remove(&span);
            }
        }
    }

    /// The entries waiting behind `address`'s leave the registry.
    fn remove_waiting(&mut self, address: u64) {
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`: of
    /// those starting before it every one near enough to reach it, not
    /// the nearest alone (one that ends before the range may start inside
    /// another that reaches it).
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let reach = self.spans.last_key_value().map_or(0, |(span, _)| *span);
        let before = self.entries.range(start.saturating_sub(reach)..start).filter(|(a, e)| e.shape.meets(**a, start, end)).map(|(a, _)| *a);
        before.chain(self.entries.range(start..end).map(|(a, _)| *a)).collect()
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

/// Per bucket of title slots (a hash of the handle), how many of
/// [`Registry`]'s `by_handle`, `lingering` and `creation_slots` entries are
/// of its slots: kept at every insert and remove there, under
/// [`REGISTRY`]'s lock. A zero bucket says none of its slots is in any of
/// the three, so [`not_shown`] and [`unshown`], called for most descriptor
/// writes on every recording thread, would change nothing and skip the
/// lock. Many buckets, so that a few thousand slots shown leave most empty.
static SLOT_COUNTS: [AtomicU32; 1 << 16] = [const { AtomicU32::new(0) }; 1 << 16];

fn slot_bucket(handle: u64) -> &'static AtomicU32 {
    &SLOT_COUNTS[(handle.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as usize]
}

/// A slot's entry came into (`1`) or left (`-1`) one of the three maps.
fn slot_count(handle: u64, by: i32) {
    slot_bucket(handle).fetch_add(by as u32, Relaxed);
}

/// Whether the slot at `handle` may be in one of the three maps. A slot
/// noted by another thread meanwhile is as if noted after this call, as
/// it could be with the lock.
fn slot_noted(handle: u64) -> bool {
    slot_bucket(handle).load(Relaxed) != 0
}

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Registry::default))
}

/// An upload waiting for a drain, with its texture's address (its
/// `late`'s, kept beside it for a release's scan of the queue).
struct Pending {
    late: Arc<Late>,
    address: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
struct Late {
    hosted: Arc<Hosted>,
    shape: Arc<Shape>,
    address: u64,
    state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the buffer and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`BOUND`].
    Read(Option<(ID3D12Resource, u64)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late { hosted, shape, address, state: Mutex::new(Bytes::Waiting), settled: std::sync::Condvar::new() })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn drop_for_release(state: &Mutex<Bytes>, settled: &std::sync::Condvar) -> Option<u64> {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let freed = match std::mem::replace(&mut *guard, Bytes::Dropped) {
        Bytes::Dropped => return None,
        Bytes::Read(_, bytes) => bytes,
        Bytes::Waiting | Bytes::Reading => 0,
    };
    drop(guard);
    settled.notify_all();
    Some(freed)
}

fn settle_reading(
    state: &Mutex<Bytes>,
    settled: &std::sync::Condvar,
    to: Bytes,
    reserved: u64,
    by_drain: bool,
    release_bytes: impl FnOnce(u64),
) -> bool {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let kept = matches!(*guard, Bytes::Reading);
    if kept {
        *guard = to;
    }
    drop(guard);
    settled.notify_all();
    if !kept && !by_drain {
        release_bytes(reserved);
    }
    kept
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
fn read_late(late: &Late, by_drain: bool) {
    {
        let mut state = late.state();
        while by_drain && matches!(*state, Bytes::Reading) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if !matches!(*state, Bytes::Waiting) {
            return;
        }
        *state = Bytes::Reading;
    }
    // No lock is held over the read: a release marks the upload and goes on.
    let settle = |to: Bytes| settle_reading(&late.state, &late.settled, to, 0, true, |_| {});
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late.hosted.texture().is_none() {
        if settle(Bytes::Read(None, 0)) {
            let gone = with_registry(|r| {
                let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        }
        return;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            |q| by_drain || q.bytes == 0 || q.bytes + f.total <= BOUND,
            |q, cut| {
                if !by_drain {
                    q.bytes += f.total;
                }
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        settle(if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting });
        return;
    };
    let detiled = with_runs(late.address, late.shape.size, &[(0, late.shape.size as u64)], |tiled| {
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    let counted = if by_drain { 0 } else { f.total };
    settle_reading(
        &late.state,
        &late.settled,
        Bytes::Read(detiled.then_some((buffer, offset)), counted),
        f.total,
        by_drain,
        |n| with_queue(|q| q.bytes = q.bytes.saturating_sub(n)),
    );
}

/// Hands `late` to the background texture worker pool, started at the first
/// event. Without workers the drain reads it inline.
fn send_late(late: &Arc<Late>) {
    static POOL: OnceLock<Option<Arc<(Mutex<std::collections::VecDeque<Arc<Late>>>, std::sync::Condvar)>>> =
        OnceLock::new();
    let pool = POOL.get_or_init(|| {
        // Three workers: the machine's 16 logical CPUs (8 cores).
        let count = 3;
        let shared = Arc::new((
            Mutex::new(std::collections::VecDeque::<Arc<Late>>::new()),
            std::sync::Condvar::new(),
        ));
        let mut spawned = 0usize;
        for i in 0..count {
            let shared = Arc::clone(&shared);
            let work = move || {
                let (lock, ready) = &*shared;
                loop {
                    let next = {
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if q.is_empty() {
                            drop(q);
                            shrink_read_scratch();
                            q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        }
                        while q.is_empty() {
                            q = ready.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front()
                    };
                    if let Some(late) = next {
                        let _span = crate::prof::span(crate::prof::Site::Textures);
                        read_late(&late, false);
                    }
                }
            };
            match std::thread::Builder::new().name(format!("larp-textures-{i}")).spawn(work) {
                Ok(_) => spawned += 1,
                Err(_) => break,
            }
        }
        (spawned > 0).then_some(shared)
    });
    if let Some(shared) = pool {
        let (send, ready) = &**shared;
        send.lock().unwrap_or_else(|e| e.into_inner()).push_back(late.clone());
        ready.notify_one();
    }
}

struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
}
// SAFETY: the mapping is process memory written only by the holder of the cut (as `Queue`'s,
// which holds one). An arena is only moved between threads (made on one, installed by another),
// never shared: it is not `Sync`.
unsafe impl Send for Arena {}

#[derive(Default)]
struct Queue {
    uploads: Vec<Pending>,
    /// Append-only address index into `uploads`, cleared on drain, so release
    /// cancellation visits only `(start..end)` in O(log N + K).
    by_upload: std::collections::BTreeSet<(u64, usize)>,
    /// Title slots the events wrote, to make at the drain.
    mirrors: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    bytes: u64,
    arena: Option<Arena>,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]).
    objects: Vec<ObjectUpload>,
}

impl Queue {
    fn enqueue(&mut self, upload: Pending) {
        self.by_upload.insert((upload.address, self.uploads.len()));
        self.uploads.push(upload);
    }
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
enum Want {
    Own(u64),
    Arena,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(ID3D12Resource, *mut u8),
    Arena(Arena),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(len)?;
            Made::Own(buffer, data)
        }
        Want::Arena => {
            let (buffer, data) = host.upload_buffer(ARENA)?;
            Made::Arena(Arena { buffer, data, used: 0 })
        }
    })
}

impl Queue {
    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            match made {
                Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                // The one `crate::ahead`'s thread made meanwhile.
                _ => match take_next() {
                    Some(a) => {
                        self.arena.replace(a).map(Made::Arena)
                    }
                    None => return Err(Want::Arena),
                },
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        if a.used * 4 > ARENA * 3 {
            make_next();
        }
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

/// `len` bytes of upload memory cut under `QUEUE`, and `then` run on the
/// queue with the cut in the same lock section. `may` decides under the
/// lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made with the lock let go
/// ([`make_upload`]), so that the drains are not held up by a creation;
/// then the lock is taken again, `may` decided again, and the cut made
/// with the new memory, which replaces the arena only if it still lacks
/// room (another cut may have made one meanwhile; the spare is let go after
/// the lock).
fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    let cut = cut_then(len, may, then);
    if cut.is_some() {
        crate::perf::flow(crate::perf::Flow::Textures, len);
    }
    cut
}

/// [`upload_then`] without the frame log's count.
fn cut_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    let want = {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            return None;
        }
        match q.cut(len, None) {
            Ok((cut, spare)) => {
                let r = then(q, cut);
                sync_queue_flags(q);
                drop(g);
                drop(spare);
                return Some(r);
            }
            Err(want) => want,
        }
    };
    // One thread at a time makes an arena. The others block on
    // `CREATE`, and when they have it they cut again (the arena made is installed before the
    // thread that made it lets `CREATE` go): they make one only if there is still no room.
    let mut want = want;
    let mut create = None;
    if matches!(want, Want::Arena) {
        let guard = CREATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            return None;
        }
        match q.cut(len, None) {
            // As above: the spare goes after both locks.
            Ok((cut, spare)) => {
                let r = then(q, cut);
                drop(g);
                drop(guard);
                drop(spare);
                return Some(r);
            }
            Err(w) => want = w,
        }
        drop(g);
        create = Some(guard);
    }
    let made = make_upload(want)?;
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        // Not wanted any more, but made: it goes in as the arena if the current one has no room (the
        // next cut finds it); otherwise it is let go.
        let spare = match made {
            Made::Arena(a) if q.arena.as_ref().is_none_or(|c| c.used + PLACEMENT > ARENA) => q.arena.replace(a).map(Made::Arena),
            other => Some(other),
        };
        drop(g);
        drop(create);
        drop(spare);
        return None;
    }
    // (`cut` refuses only a `Made` of the other kind, and `want` came from this same `len`: the
    // memory made is never dropped here under the lock.)
    let (cut, spare) = q.cut(len, Some(made)).ok()?;
    // The arena is in the queue: those that waited for it may cut from it.
    drop(create);
    let r = then(q, cut);
    sync_queue_flags(q);
    drop(g);
    drop(spare);
    Some(r)
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
static QUEUE_HAS_WORK: AtomicBool = AtomicBool::new(false);
static OBJECTS_HAS_WORK: AtomicBool = AtomicBool::new(false);

/// Mirrors queue non-emptiness into `QUEUE_HAS_WORK` / `OBJECTS_HAS_WORK` while
/// `QUEUE` is held so lock-free empty fast paths (`take`, `take_objects`) can
/// never miss work added through any `with_queue` / `upload_then` caller.
#[inline]
fn sync_queue_flags(q: &Queue) {
    QUEUE_HAS_WORK.store(!q.uploads.is_empty() || !q.mirrors.is_empty() || !q.unbind.is_empty(), Release);
    OBJECTS_HAS_WORK.store(!q.objects.is_empty(), Release);
}

/// The arena made ahead, for the cut that finds the current one full.
static NEXT: Mutex<Option<Arena>> = Mutex::new(None);

fn take_next() -> Option<Arena> {
    NEXT.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// When the current arena is three quarters used, `crate::ahead`'s thread is
/// asked for the next ([`make_ahead`]), none if one is waiting already. Called under `QUEUE`:
/// asking takes no lock.
fn make_next() {
    if ARENA_WAITING.load(Relaxed) {
        // One waits for an upload heap: the heap's job is asked instead, which finds room given
        // back meanwhile (and asks for the arena), or makes a heap.
        crate::ahead::want(crate::ahead::Job::UploadHeap);
    } else if NEXT.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        crate::ahead::want(crate::ahead::Job::Arena);
    }
}

/// Set while an arena made ahead waits for an upload heap with room ([`make_ahead`]).
static ARENA_WAITING: AtomicBool = AtomicBool::new(false);

/// An upload heap has an arena's room (one was made, or a piece given back): a waiting arena is
/// asked for again (`crate::heaps`).
pub(crate) fn upload_room() {
    if ARENA_WAITING.swap(false, Relaxed) {
        crate::ahead::want(crate::ahead::Job::Arena);
    }
}

/// No upload heap will be made ahead (at the cap, or the kind refused): a waiting arena is let go;
/// the storage threads make theirs as before, and the next three-quarters cut asks again.
pub(crate) fn upload_room_dropped() {
    ARENA_WAITING.store(false, Relaxed);
}

/// `crate::ahead`'s job: the next upload arena, placed in an upload heap there is, put in
/// [`NEXT`]. With no room, it asks for a heap (made ahead, with its own back-off) and waits for it;
/// it never makes one itself, nor commits. A placement or mapping the host refuses backs off.
pub(crate) fn make_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    use crate::heaps::Existing;
    if NEXT.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return Step::Done;
    }
    let Some(host) = crate::host::host() else { return Step::Failed };
    match host.upload_buffer_existing(ARENA) {
        Existing::Placed((buffer, data)) => {
            let surplus = NEXT.lock().unwrap_or_else(|e| e.into_inner()).replace(Arena { buffer, data, used: 0 });
            drop(surplus);
            Step::Done
        }
        Existing::NoRoom => {
            ARENA_WAITING.store(true, Relaxed);
            crate::ahead::want(crate::ahead::Job::UploadHeap);
            Step::Done
        }
        Existing::Failed => Step::Failed,
    }
}

/// Held by the thread that makes an upload arena until it is in the queue.
static CREATE: Mutex<()> = Mutex::new(());

fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    let r = f(q);
    sync_queue_flags(q);
    r
}

/// One event at a time: its registry decision, host texture and upload.
static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Maximum retained capacity of each thread's [`READ`] staging scratch when
/// idle so multiple background detile workers cannot permanently pin
/// multi-megabyte buffers after an outlier large texture, without reallocating
/// mid-burst.
const MAX_RETAINED_READ: usize = 4 << 20;

/// Shrinks this thread's [`READ`] staging scratch back to [`MAX_RETAINED_READ`]
/// once a worker queue or drain burst goes idle.
fn shrink_read_scratch() {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.capacity() > MAX_RETAINED_READ {
            read.clear();
            read.shrink_to(MAX_RETAINED_READ);
        }
    });
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros); the bytes between them are whatever this thread's buffer held,
/// and nothing may look at them.
fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], f: impl FnOnce(&[u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            if !crate::host::read_title(from as *const u8, piece) {
                // How often a texture's bytes are read with pages not there
                // (shown as zeros, black, until the title's next event at
                // the address): said at powers of two.
                static UNREAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = UNREAD.fetch_add(1, Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        reads = n,
                        address = format_args!("{from:#x}"),
                        len,
                        "textures: a read found title pages not there; they are shown as zeros"
                    );
                }
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        f(bytes)
    })
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let Some(shape) = shape(&key, first, false) else {
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    let refill = with_registry(|r| {
        match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => Some(e.hosted.clone()),
            _ => None,
        }
    });
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape) {
            Some(h) => Arc::new(h),
            None => {
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.) The entry and the
    // upload are made before the registry's lock; neither is seen before
    // it is in the registry or the queue.
    let entry = (!refilled).then(|| Entry {
        key,
        first,
        shape: shape.clone(),
        hosted: hosted.clone(),
    });
    let late = Late::new(hosted, shape, address);
    let replaced = with_registry(|r| {
        let mut replaced = None;
        if let Some(entry) = entry {
            late.hosted.enter();
            replaced = r.insert_entry(address, entry);
            if let Some(old) = &replaced {
                old.hosted.leave();
            }
            told(address);
        }
        // Under the registry's lock: the queue's order is the registry's.
        with_queue(|q| q.enqueue(Pending { late: late.clone(), address }));
        send_late(&late);
        replaced
    });
    // (The entry it replaced lets its texture go with the lock let go.)
    drop(replaced);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_registry(|r| {
        r.forget_creation_slot(handle);
        r.written.insert(handle, key);
    });
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
fn told(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
}


/// The host texture and view description for a record of the registry's
/// (`View::Placed`): the entry's at the view's address if it has the
/// view's description, with the view's levels moved to the host texture's
/// and clamped to the levels it holds. Else why not: no entry, one of
/// another description, no memory (address 0), a mip handle with no
/// texture yet.
pub(crate) fn lookup(view: &View) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
    with_registry(|r| find(r, view)).take()
}

/// What the registry has for a record ([`find`]): the texture and the view
/// words, or why none.
pub(crate) struct Found {
    texture: Result<(Arc<Hosted>, [u32; 10]), Miss>,
}

impl Found {
    fn none(miss: Miss) -> Found {
        Found { texture: Err(miss), }
    }

    /// The texture and the view words.
    pub(crate) fn take(self) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        self.texture
    }
}

/// [`lookup`], in the registry as it stands under its lock.
fn find(r: &Registry, view: &View) -> Found {
    let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other) };
    let address = address(desc);
    let key = crate::resource::placed_desc_key(resource);
    find_with(desc, address, &key, r.entries.get(&address))
}

/// [`find`] for a placed view of description `desc` at `address` whose
/// resource's key is `key`, given the registry's entry at `address`.
fn find_with(desc: &[u32; 16], address: u64, key: &[u32; 14], entry: Option<&Entry>) -> Found {
    if address == 0 {
        return Found::none(Miss::NoMemory);
    }
    let e = match entry {
        Some(e) if e.key == *key => e,
        Some(_) => return Found::none(Miss::Other),
        None if crate::mips::is_handle(address) => return Found::none(Miss::Creation),
        None => return Found::none(Miss::NoEntry),
    };
    let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
        return Found { texture: Err(Miss::Other), };
    };
    if e.shape.held > 0 && !from_level(&mut words, e.shape.base, e.shape.held, e.shape.levels) {
        return Found { texture: Err(Miss::Other), };
    }
    Found { texture: Ok((e.hosted.clone(), words)), }
}

/// Moves a texture view's levels (description words) to a host texture
/// whose level 0 is the title's level `base`, which has `levels` levels and
/// was filled from title level `held` on: the most detailed level and the
/// level count, clamped to the levels filled, and the minimum level clamp.
/// False for a view that is not of a texture.
fn from_level(w: &mut [u32; 10], base: u32, held: u32, levels: u32) -> bool {
    // Where the minimum level clamp is, by view dimension (1D, 1D array,
    // 2D, 2D array, 3D, cube, cube array); the most detailed level and the
    // level count are words 4 and 5 in all of them.
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return false,
    };
    let levels = levels.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first.saturating_add(count).saturating_sub(base).saturating_sub(host_first).clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    w[clamp_at] = (clamp - base as f32).max(0.0).to_bits();
    true
}

/// The title slot at `handle`, noted by [`hold`] as showing the texture it
/// judged, was not made of it (the host had no memory for it, or the view
/// does not fit it): it reads null and shows no texture of the registry.
pub(crate) fn unshown(handle: u64) {
    if slot_noted(handle) {
        with_registry(|r| r.forget_shown(handle));
    }
}

/// The title slot at `handle` shows no texture of the registry any more.
pub(crate) fn not_shown(handle: u64) {
    if slot_noted(handle) {
        with_registry(|r| r.forget_slot(handle));
    }
    not_held(handle);
}

/// The record at `handle` names a view that is not the registry's, or none:
/// a hold of the slot for a registry texture is over.
pub(crate) fn not_held(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && held().remove(&handle).is_some()
    {
        HOLDING.fetch_sub(1, Relaxed);
    }
}

/// The view a title slot's host slot was made from, when it shows a
/// texture of the registry: the view's address, its resource description
/// key and its view description words.
struct Shown {
    address: u64,
    key: [u32; 14],
    view: [u32; 10],
}

/// What a slot showed when its host slot is to be made from a record of the
/// registry ([`hold`]): the texture it is to show (a refill, or a copy of a
/// record of the same entry); nothing of the registry (never made, made
/// null, a creation view's null, a view that is not the registry's); a
/// texture of the registry, but the record is not the slot's own (copied
/// into it) and does not name the mip handle the slot shows; another texture (another dimension, format, slices or
/// description); the same texture at the same address (at other levels: an
/// in-place swap or drop; at the same levels: dropped and loaded again, or
/// released and placed again, since the slot was made), at another address
/// (a fresh range).
const SHOWED_SAME: usize = 0;
const SHOWED_NOTHING: usize = 1;
const SHOWED_COPIED: usize = 2;
const SHOWED_OTHER: usize = 3;
const SHOWED_IN_PLACE: usize = 4;
const SHOWED_MOVED: usize = 5;


/// A title slot whose host slot keeps showing the texture it showed
/// ([`hold`]).
struct Held {
    /// The record it is held from (the key `crate::descriptor::host`'s
    /// `made` has for it) and the texture that record shows.
    key: u64,
    hosted: Arc<Hosted>,
    /// The drain is making it now ([`due`]).
    due: bool,
}

static HELD: Mutex<BTreeMap<u64, Held>> = Mutex::new(BTreeMap::new());
/// How many [`HELD`] has: with none, a making does not take its lock.
static HOLDING: AtomicU64 = AtomicU64::new(0);

fn held() -> std::sync::MutexGuard<'static, BTreeMap<u64, Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// What [`hold`] decided for a making of a registry record.
pub(crate) enum Hold {
    /// The slot keeps showing what it shows.
    Keep,
    /// The slot is made from the record now, of what the registry had for
    /// it when that was decided ([`Found`]).
    Make(Found),
}

/// Whether a write that shows `new` in a slot now comes before every list
/// that can read the slot is ordered after its copy.
fn exposure(new: &Hosted) -> bool {
    !new.copied_before_any_reader()
}

/// Whether a slot's view `old` (its resource description key and view
/// words) is `new` but for its address: the same description and view
/// (dimension, format, slices, first level). A fresh range's swap-in names
/// the texture so: a fresh -> fresh load's swap-in view the previous level
/// count over the new range, a fresh -> in-place load's at the new base, a
/// drop to fresh's the submit view's levels over the new range; the old
/// memory stays mapped until the release view two frames on.
/// At the same address it is the view the slot shows, written again
/// for a host texture made since: a drop and a load back to the levels
/// shown, both before the slot was made from the drop's record (the title
/// swaps one texture twice in a frame), or before the drop's
/// hold ended.
fn same_but_place(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    // The dimensions [`same_texture`] takes: 2D, 2D array, 3D, cube, cube
    // array.
    old_key == new_key
        && old[0] == new[0]
        && old[1] == new[1]
        && matches!(new[1], 4 | 5 | 8 | 9 | 10)
        && (!matches!(new[1], 5 | 10) || (old[6], old[7]) == (new[6], new[7]))
        && crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's (`for_draw`), a copy's).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), the copied entries of
/// the title's tables among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handles_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handles_sent`]) makes it again ([`mip_slots_to_remake`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View) -> Hold {
    let View::Placed(false, resource, desc) = view else { return Hold::Make(Found::none(Miss::Other)) };
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().get(&handle)
        && h.key == key
        && !h.due
    {
        return Hold::Keep;
    }
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    let (texture, found) = with_registry(|r| {
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let entry = r.entries.get(&address);
        let texture = find_with(desc, address, &new_key, entry);
        // What the slot shows: a texture of the registry, or one whose
        // memory the title released since (`released`), which the slot
        // shows until it is made again or its lists have finished.
        let (showing, released) = match r.by_handle.get(&handle) {
            Some(s) => (r.by_address.get(&s.address).and_then(|v| v.iter().find(|(h, _)| *h == handle)).map(|(_, old)| (s, old)), false),
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true),
        };
        let Some(new) = entry.filter(|e| e.key == new_key).map(|e| e.hosted.clone()) else {
            let released = released && showing.is_some();
            // (Kept on the released texture; else made null.)
            if released {
                r.forget_creation_slot(handle);
            } else {
                r.show(handle, view, &texture);
            }
            // A mip handle's record before its first texture is shown: the
            // slot is mirrored again once it is.
            if matches!(texture.texture, Err(Miss::Creation)) {
                r.wait_for_mip(address, handle);
            }
            return (texture, Err(released));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, &new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        // The same texture at two residencies, a volume's ([`same_texture`]).
        // Held on what it shows (below), or made of `texture` and noted so.
        let early = class != SHOWED_SAME && exposure(&new);
        let keep = early
            && should_keep_swap(
                class,
                showing.map(|(s, _)| (&s.key, &s.view)),
                &new_key,
                desc,
            );
        if !keep {
            r.show(handle, view, &texture);
        }
        (texture, Ok((new, keep)))
    });
    let mut held = if HOLDING.load(Relaxed) > 0 { Some(held()) } else { None };
    let (new, keep) = match found {
        Ok(found) => found,
        Err(released) => {
            // No texture to show: the making reads null (and counts why),
            // unless the slot shows a released texture: then it keeps it,
            // as the console's slot names memory with nothing loaded yet,
            // until its lists have finished ([`linger`]) or a record with
            // a texture comes.
            if held.as_mut().and_then(|h| h.remove(&handle)).is_some() {
                HOLDING.fetch_sub(1, Relaxed);
            }
            if released {
                return Hold::Keep;
            }
            return Hold::Make(texture);
        }
    };
    if keep {
        let held = held.get_or_insert_with(self::held);
        match held.get_mut(&handle) {
            Some(h) => {
                (h.key, h.hosted, h.due) = (key, new, false);
            }
            None => {
                held.insert(
                    handle,
                    Held { key, hosted: new, due: false },
                );
                HOLDING.fetch_add(1, Relaxed);
            }
        }
        return Hold::Keep;
    }
    if held.as_mut().and_then(|h| h.remove(&handle)).is_some() {
        HOLDING.fetch_sub(1, Relaxed);
    }
    Hold::Make(texture)
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// Whether `hold` keeps showing the slot's previous contents when `new`'s
/// upload is not yet ordered before every reader: a slot written with an
/// uncopied registry texture keeps its old one while the copy finishes only
/// when it is the same texture (`same_texture` or `same_but_place`), so copied
/// descriptors never flash unfilled memory or show an unrelated texture.
fn should_keep_swap(
    class: usize,
    old: Option<(&[u32; 14], &[u32; 10])>,
    new_key: &[u32; 14],
    desc: &[u32; 16],
) -> bool {
    match class {
        SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING => true,
        SHOWED_COPIED => {
            let Some((old_key, old_view)) = old else {
                return false;
            };
            same_texture(old_key, old_view, new_key, desc) || same_but_place(old_key, old_view, new_key, desc)
        }
        _ => false,
    }
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
pub(crate) fn due() -> Vec<u64> {
    let mut due = Vec::new();
    if HOLDING.load(Relaxed) > 0 {
        let mut held = held();
        due.extend(held.iter_mut().filter(|(_, h)| h.hosted.left.load(Relaxed) || h.hosted.copied_before_any_reader()).map(
            |(&handle, h)| {
                h.due = true;
                handle
            },
        ));
    }
    due
}

/// A slot that shows a texture whose memory the title released.
struct Lingering {
    /// The frame the drain heard of it.
    since: u64,
    /// The last submission started once [`LINGER_FRAMES`] frames had gone
    /// by since; 0 until then.
    stamp: u64,
    handle: u64,
    hosted: Arc<Hosted>,
}

static LINGER: Mutex<Linger> = Mutex::new(Linger { all: Vec::new(), first_frame: u64::MAX, first_stamp: u64::MAX });

/// [`LINGER`]'s entries, with the earliest frame an unstamped one is
/// stamped at and the earliest stamp: a call before both has nothing to
/// stamp or end and skips the walk.
struct Linger {
    all: Vec<Lingering>,
    first_frame: u64,
    first_stamp: u64,
}
static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Frames a slot keeps a released texture before its stamp: the title's
/// own wait between a range's last view and its free
/// (`g_frame_render_counter + 2`), and one more for the frame the drain
/// heard of it in.
pub(crate) const LINGER_FRAMES: u64 = 3;

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain of a submission, `Host::texture_drain`). The console's slot
/// goes on naming that memory until the title writes the slot again, and a
/// list that picks the slot by index reads the old texture till then. So
/// the host slot keeps the texture (the layer's own copy): until it is made
/// from a record ([`hold`] takes the released texture for what the slot
/// shows, and a record of the same texture is held on it until its copy
/// runs before every reader), or else in two steps ([`lingered`]): once
/// [`LINGER_FRAMES`] frames have gone by it is stamped with the last
/// submission started then, and it ends once that submission and every one
/// before it have finished. The submission current at the drain was not
/// enough: lists of the frames after it, which may still pick the slot,
/// could be on the card when the slot was made null, and a draw read a
/// null slot (a black or stale flash on streamed textures).
pub(crate) fn linger(handle: u64, hosted: Arc<Hosted>) {
    let since = crate::frame::current();
    let mut l = LINGER.lock().unwrap_or_else(|e| e.into_inner());
    l.all.push(Lingering { since, stamp: 0, handle, hosted });
    l.first_frame = l.first_frame.min(since + LINGER_FRAMES);
    drop(l);
    LINGERING.fetch_add(1, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let (frame, started) = (crate::frame::current(), crate::host::started());
    let holding = (HOLDING.load(Relaxed) > 0).then(held);
    let mut over = Vec::new();
    {
        let mut l = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        if frame < l.first_frame && finished < l.first_stamp {
            return Vec::new();
        }
        // A freed slot held on it stays until its hold ends ([`freed_held`]).
        let freed_holding = (FREED_COUNT.load(Relaxed) > 0).then(freed);
        let freed_held = |handle: &u64| freed_holding.as_ref().is_some_and(|f| f.contains_key(handle));
        let (mut first_frame, mut first_stamp) = (u64::MAX, u64::MAX);
        let all = &mut l.all;
        let mut i = 0;
        while i < all.len() {
            let one = &mut all[i];
            // Stamped in one call, over in a later one at the soonest: the
            // stamp is a submission started and not yet finished.
            if one.stamp == 0 {
                if one.since + LINGER_FRAMES <= frame {
                    one.stamp = started;
                    first_stamp = first_stamp.min(started);
                } else {
                    first_frame = first_frame.min(one.since + LINGER_FRAMES);
                }
                i += 1;
                continue;
            }
            if one.stamp <= finished
                && !holding.as_ref().is_some_and(|h| h.contains_key(&one.handle))
                && !freed_held(&one.handle)
            {
                let Lingering { handle, hosted, .. } = all.swap_remove(i);
                over.push((handle, hosted));
            } else {
                first_stamp = first_stamp.min(one.stamp);
                i += 1;
            }
        }
        (l.first_frame, l.first_stamp) = (first_frame, first_stamp);
    }
    drop(holding);
    if over.is_empty() {
        return over;
    }
    LINGERING.fetch_sub(over.len() as u64, Relaxed);
    with_registry(|r| {
        over.retain(|(handle, hosted)| {
            if r.lingering.get(handle).is_some_and(|(_, h)| Arc::ptr_eq(h, hosted)) {
                r.lingering.remove(handle);
                slot_count(*handle, -1);
            }
            // One made again since shows what the registry records for it:
            // another texture, or this one again (a slot freed and given to
            // another view of a texture still loaded, [`slot_freed`]).
            !r.by_handle.contains_key(handle)
        });
    });
    over
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot. Lock order: the registry's, then [`HELD`]'s, then [`FREED`]'s.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle)
            && !(HOLDING.load(Relaxed) > 0 && held().contains_key(&handle))
            && !(FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle))
    })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && held().remove(&handle).is_some()
    {
        HOLDING.fetch_sub(1, Relaxed);
    }
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
pub(crate) fn tried(handle: u64) {
    let mut held = held();
    if held.get(&handle).is_some_and(|h| h.due)
        && held.remove(&handle).is_some()
    {
        HOLDING.fetch_sub(1, Relaxed);
    }
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the lock of the
/// staged views' entries, then two locks of its own, and calls nothing
/// else.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    with_registry(|r| {
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).and_then(|s| {
            let slots = r.by_address.get(&s.address)?;
            slots.iter().find(|(h, _)| *h == handle).map(|(_, hosted)| hosted.clone())
        });
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        // Under the registry's lock: a making judges the slot under it too.
        let mut freed = freed();
        if !freed.contains_key(&handle)
            && let Some(hosted) = showed
        {
            freed.insert(handle, hosted);
            FREED_COUNT.fetch_add(1, Relaxed);
        }
    });
    if HOLDING.load(Relaxed) > 0
        && held().remove(&handle).is_some()
    {
        HOLDING.fetch_sub(1, Relaxed);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if FREED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let Some(f) = freed().remove(&handle) else { return };
    FREED_COUNT.fetch_sub(1, Relaxed);
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]). The map's value keeps the
/// texture the slot shows alive while it does.

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
static FREED: Mutex<BTreeMap<u64, Arc<Hosted>>> = Mutex::new(BTreeMap::new());
/// How many [`FREED`] has: with none, a making does not take its lock.
static FREED_COUNT: AtomicU64 = AtomicU64::new(0);

fn freed() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Hosted>>> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed: the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        return false;
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    with_registry(|r| {
        r.take_creation_slots(handle);
        r.remove_waiting(handle);
    });
    let _ = release(handle, 1);
}

/// The mip handle `handle` was handed out (`crate::mips::hand_out`): its
/// first texture is being filled. Until a drain sends that texture's
/// copies it shows none ([`handle_shows`]), and the slots made null from a
/// record of it meanwhile are noted ([`hold`]).
pub(crate) fn handle_created(handle: u64) {
    with_registry(|r| r.mip_creations.insert(handle, BTreeSet::new()));
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handles_sent`]) and then the slots that show the
/// handle again ([`mip_slots_to_remake`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over. A mip handle's
/// first texture not sent waits too (there is no entry to show meanwhile:
/// the slots made of the handle are null and noted, [`hold`], and
/// mirrored again after its copies, [`mip_slots_to_remake`]), where a slot
/// made of it at once would be read unfilled by the lists of a drain that
/// took the ops before the exchange. A loaded handle's first texture
/// replaces at once. Either way a staged view of the handle is made again
/// at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0
            && (r.entries.contains_key(&handle) || r.mip_creations.contains_key(&handle));
        hosted.enter();
        let entry = Entry {
            key,
            first,
            shape,
            hosted,
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            return false;
        }
        if let Some(old) = r.insert_entry(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// A drain sent the copies of each `(handle, hosted)` of `sent` ahead of
/// its submission's lists (`Host::mips_send`, after [`Hosted::set_sent`]
/// and before it makes the slots showing the handles again), taken in the
/// drain's order under one lock: one that waits behind its handle's entry
/// ([`handle_shows`]) is the entry from now on, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
pub(crate) fn handles_sent(sent: &[(u64, Arc<Hosted>)]) {
    if sent.is_empty() {
        return;
    }
    let mut made = with_registry(|r| {
        let mut made = Vec::new();
        for (handle, hosted) in sent {
            if handle_sent_in(r, *handle, hosted) {
                made.push(*handle);
            }
        }
        made
    });
    made.sort_unstable();
    made.dedup();
    for handle in made {
        told(handle);
    }
}

/// [`handles_sent`] for one handle, under the registry's lock: whether
/// `hosted` became the handle's entry.
fn handle_sent_in(r: &mut Registry, handle: u64, hosted: &Arc<Hosted>) -> bool {
    let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
    let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
    let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
    if waiting.is_empty() {
        r.waiting.remove(&handle);
    }
    let Some(entry) = ahead.pop() else { return false };
    for e in ahead {
        e.hosted.leave();
    }
    // (A release takes those waiting with the entry. With no entry, this
    // is the handle's first texture.)
    if let Some(old) = r.insert_entry(handle, entry) {
        old.hosted.leave();
    }
    true
}

/// The title slots whose host slot shows a texture of the entries at
/// `addresses` (mip handles', `crate::mips`), in the order of the
/// addresses, each slot once; and the slots made null from a record of one
/// of those handles before its first texture was shown, which a drain that
/// sent it mirrors again from their record as it is now. Under one lock.
pub(crate) fn mip_slots_to_remake(addresses: &[u64]) -> (Vec<u64>, BTreeSet<u64>) {
    with_registry(|r| {
        let mut slots = Vec::new();
        let mut created = BTreeSet::new();
        let mut seen = crate::host::FastSet::default();
        for address in addresses {
            if let Some(v) = r.by_address.get(address) {
                slots.extend(v.iter().map(|(h, _)| *h).filter(|h| seen.insert(*h)));
            }
            if r.entries.contains_key(address) {
                created.append(&mut r.take_creation_slots(*address));
            }
        }
        (slots, created)
    })
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
fn release(start: u64, len: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    let end = start.saturating_add(len);
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    with_registry(|r| {
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry(*a);
            told(*a);
        }
        let addresses: Vec<u64> = r.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in r.by_address.remove(&a).unwrap_or_default() {
                if let Some(shown) = r.by_handle.remove(&handle) {
                    slot_count(handle, -1);
                    if r.lingering.insert(handle, (shown, hosted.clone())).is_none() {
                        slot_count(handle, 1);
                    }
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for &(_, idx) in q.by_upload.range((start, 0)..(end, 0)) {
                let p = &q.uploads[idx];
                let Some(bytes) = drop_for_release(&p.late.state, &p.late.settled) else { continue };
                freed += bytes;
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
        gone.len() as u64
    })
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    // (Read at the drain, after the write.)
                    q.enqueue(Pending {
                        late: Late::new(e.hosted.clone(), e.shape.clone(), a),
                        address: a,
                    });
                }
            });
        });
    }
}

/// An upload into a title texture object's host copy, which the lists'
/// state tracking moves ([`take_objects`]).
pub(crate) struct ObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ObjectUpload {}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
struct Filled {
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    told: bool,
    /// The first title level the last event showed (0: all).
    from: u32,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
struct Fed {
    host: std::sync::Weak<crate::resource::HostTexture>,
    /// (Shared: a feed takes it under the objects' lock without copying
    /// its levels.)
    layout: Arc<larp_formats::texture::Layout>,
    /// By the first level uploaded (0: all).
    footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
struct Open {
    maps: Vec<u64>,
    written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open.
const KEPT_OPEN: u64 = 2;

#[derive(Default)]
struct Objects {
    filled: BTreeMap<u64, Filled>,
    /// By resource.
    fed: crate::host::FastMap<usize, Fed>,
    /// By resource: Maps not yet closed by an Unmap.
    open: crate::host::FastMap<usize, Open>,
}

static OBJECTS: Mutex<Option<Objects>> = Mutex::new(None);

fn with_objects<R>(f: impl FnOnce(&mut Objects) -> R) -> R {
    let mut g = OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Objects::default))
}

/// The lock mode `rage_tex_lock` +60 calls read (`tex_lock` never passes it
/// to Map).
const READ_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0:
    /// none): the detour in `apps/larp` `hooks.rs` leaves it for the
    /// Unmap the function makes.
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters `tex_unlock` 0x144E8ABE0 with a lock of
/// `mode` (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard,
/// 5 no-overwrite), or (`None`) has left it. The Unmap it makes takes the
/// mode ([`object_unmapped`]).
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

/// A title texture was created (`kind`).
pub(crate) fn object_created(resource: crate::object::This, kind: crate::resource::Creation) {
    // A new object of the title's at this memory: what an earlier object's
    // events said of the bytes there says nothing of this one's (streamed
    // textures created where another object had been filled by an event
    // were taken as filled at their making).
    if kind != crate::resource::Creation::PlacedView {
        if let Some((memory, _)) = crate::resource::texture_memory(resource) {
            with_objects(|o| {
                o.filled.remove(&(memory as u64));
            });
        }
    }
}

/// The title released texture `resource`: what was kept for it goes.
pub(crate) fn object_released(resource: crate::object::This) {
    with_objects(|o| {
        let key = resource as usize;
        o.fed.remove(&key);
        o.open.remove(&key);
    });
}

/// A Map of texture `resource` gave the title its memory.
pub(crate) fn object_mapped(resource: crate::object::This) {
    let frame = crate::frame::current();
    with_objects(|o| {
        o.open.entry(resource as usize).or_default().maps.push(frame);
    });
}

/// The title unmapped texture `resource`. The last Unmap of the Maps open
/// on it, if one of their locks may have written (any mode but read; an
/// Unmap with no mode, one not made by `tex_unlock`, counts as a write for a
/// texture the title fills), is the event: the texture's memory goes up
/// whole into every host copy of a texture the title fills there (its own,
/// and for the title's object at an address those of the textures views
/// placed at its memory show), ahead of the next submission's lists. Neither
/// Map nor Unmap names what was written (the Scaleform path maps every level
/// as subresource 0), so the whole texture goes, never less than was
/// written. One the host writes or wrote goes into its own host copy if a
/// lock among them stated a mode that may write ([`lock_written`]); with no
/// mode stated it is not uploaded.
pub(crate) fn object_unmapped(resource: crate::object::This) {
    let mode = UNLOCKING.get();
    let flagged = !crate::resource::title_fills(resource);
    let wrote = crate::texture::host_wrote(resource as usize);
    let host_side = flagged || wrote;
    let written = mode != READ_LOCK;
    let stated = mode != 0 && mode != READ_LOCK;
    let frame = crate::frame::current();
    let last = with_objects(|o| {
        let key = resource as usize;
        match o.open.get_mut(&key) {
            // An Unmap with no Map seen: the last.
            None => Some((written, stated)),
            Some(e) => {
                e.maps.pop();
                e.written |= written;
                e.stated |= stated;
                let w = (e.written, e.stated);
                if e.maps.is_empty() {
                    o.open.remove(&key);
                    Some(w)
                } else if w.0 && !e.recent(frame) {
                    e.written = false;
                    e.stated = false;
                    Some(w)
                } else {
                    None
                }
            }
        }
    });
    let Some((written, stated)) = last else {
        return;
    };
    if !written {
        return;
    }
    if host_side {
        if stated {
            lock_written(resource);
        }
        return;
    }
    if !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let address = memory as u64;
    let found = if crate::resource::addressed(resource) {
        crate::resource::textures_at(address)
    } else {
        vec![crate::resource::AtAddress {
            resource,
            placed: false,
            desc,
            host: crate::resource::host_copy_made(resource),
        }]
    };
    feed(address, found, true, false, 0);
}

/// The last Unmap of texture `resource` after a lock whose mode may write,
/// of a texture whose contents are the host's by its flags (target or
/// unordered access) or because a host copy or resolve wrote it. The lock
/// is the title's statement
/// that the texture's memory holds its contents now, whoever wrote it
/// before: the memory goes up whole into the texture's own host copy, ahead
/// of the next submission's lists (`Host::object_send` moves the copy from
/// the state the queue leaves it in to the copy state and back), and from
/// now on a host copy made after such an event is filled from the memory
/// at its making (`crate::resource::follow_locks`). The texture stays the
/// host's otherwise: the host wrote it stays said (a copy into it recorded
/// before this Unmap and submitted after it lands after this upload, as on
/// the console).
///
/// What the layer cannot know: which bytes the lock wrote. Where a GPU
/// writer (a draw, dispatch or host copy) wrote bytes the CPU did not write
/// again, title memory does not hold them and the upload replaces them with
/// what the memory held. Depth and multisampled textures are left out
/// ([`crate::resource::lock_excluded`]).
fn lock_written(resource: crate::object::This) {
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    if let Some(_) = crate::resource::lock_excluded(resource) {
        return;
    }
    crate::resource::follow_locks(resource);
    let address = memory as u64;
    // Recorded before the host copy is looked for: one made from here on is
    // filled from this memory at its making (`object_made`).
    with_objects(|o| {
        o.filled.entry(address).or_default().told = true;
    });
    let host = crate::resource::host_copy_made(resource);
    let Some(host) = host else {
        return;
    };
    let t = crate::resource::AtAddress { resource, placed: false, desc, host: Some(host) };
    feed(address, [t], true, true, 0);
}

/// Texture `resource` (a resource object of ours) is zeroed where the
/// console's CPU and card share its memory: the title's clear of water set
/// A through the targets' CPU pointers, which here point at readback
/// buffers (`crate::copyback::buffers`) and so never reach the card. Its
/// memory is zeroed and goes up whole into its host copy ahead of the next
/// submission's lists, as at a lock that writes it ([`lock_written`]); a
/// host copy made later is filled from it. Without this the card's texture
/// keeps whatever its memory held (a placed texture shares a heap that
/// other textures used before it), and the water simulation that reads it
/// back starts from that. From GIMZZY larp V4 (GPL-3.0-or-later).
pub fn zeroed(resource: usize) {
    let this = resource as crate::object::This;
    let Some((memory, desc)) = crate::resource::texture_memory(this) else { return };
    let Some(layout) = crate::resource::texture_layout(&desc) else { return };
    // SAFETY: the texture's console memory, its layout's size (no larger
    // than the console's: the layout leaves out the metadata planes); the
    // title writes these bytes through the CPU pointer on the console.
    unsafe { std::ptr::write_bytes(memory.cast_mut(), 0, layout.size as usize) };
    lock_written(this);
}

/// The host copy `host` of texture `resource`, whose contents come from the
/// title's events, was just made (`crate::resource` `hosted`, under its
/// lock): it is filled whole from the texture's memory, which holds what
/// its last event left there, ahead of the next submission's lists, and is
/// fed from then on. One the host wrote is left to the host.
pub(crate) fn object_made(resource: crate::object::This, host: &Arc<crate::resource::HostTexture>) {
    if crate::texture::host_wrote(resource as usize) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    // Until an event of the title's has filled this memory, its making says
    // nothing of when the bytes are complete (streamed textures made for
    // placed views were filled at making and changed frames later with no
    // event): the copy holds zeros until the first event.
    let Some(from) = with_objects(|o| o.filled.get(&(memory as u64)).filter(|p| p.told).map(|p| p.from)) else {
        return;
    };
    let kind = crate::resource::creation(resource);
    let t = crate::resource::AtAddress {
        resource,
        placed: kind == crate::resource::Creation::PlacedView,
        desc,
        host: Some(host.clone()),
    };
    feed(memory as u64, [t], false, false, from);
}

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). `told`: whether the event is the title's (not a host
/// copy's making). Not uploaded: a texture with
/// no host copy (its making fills it), one the host wrote (unless
/// `host_wrote`: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole).
///
/// A texture of `found` with no host copy and slots waiting for one
/// (`crate::descriptor` `WAITING`) gets its copy here, once the statement is
/// recorded and with no lock of the objects' held: its making fills it from
/// the statement ([`object_made`]) and notes it made, so the next submission
/// makes those slots and then sends the fill, both ahead of its lists.
fn feed(
    address: u64,
    found: impl IntoIterator<Item = crate::resource::AtAddress>,
    told: bool,
    host_wrote: bool,
    from: u32,
) {
    let mut unmade = Vec::new();
    feed_made(address, found, told, host_wrote, from, &mut unmade);
    for resource in unmade {
        crate::resource::host_copy_stated(resource);
    }
}

/// [`feed`] of the textures that have a host copy; `unmade` takes those that
/// have none.
fn feed_made(
    address: u64,
    found: impl IntoIterator<Item = crate::resource::AtAddress>,
    told: bool,
    host_wrote: bool,
    from: u32,
    unmade: &mut Vec<crate::object::This>,
) {
    let mut jobs = Vec::new();
    // Every job's runs, in one list (the first job's own: most feeds have one).
    let mut all_runs = Vec::new();
    for t in found {
        let Some(host) = t.host else {
            unmade.push(t.resource);
            continue;
        };
        if !host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            continue;
        }
        let key = t.resource as usize;
        // Its layout, and where it is known the footprints kept for the two
        // first levels it is fed from (`from`, or 0: below), in one look.
        let known = with_objects(|o| {
            o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))).map(|f| {
                let kept = |first: u32| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone());
                (f.layout.clone(), [kept(from), kept(0)])
            })
        });
        let (known, kept) = known.map_or((None, None), |(layout, kept)| (Some(layout), Some(kept)));
        let layout = known.or_else(|| {
            let layout = Arc::new(crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone());
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            continue;
        };
        if from >= layout.desc.mips {
            continue;
        }
        // The levels from `from` of each slice, where its slices are the
        // title's; else all of it.
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = match kept {
            Some([at_from, at_0]) => {
                if first == from { at_from } else { at_0 }
            }
            None => with_objects(|o| {
                o.fed.get(&key).and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
            }),
        };
        let footprints = cached.or_else(|| {
            // SAFETY: a live resource.
            let f = Arc::new(footprints(&unsafe { host.texture.GetDesc() }, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            continue;
        };
        if all_runs.is_empty() {
            all_runs = runs;
        } else {
            all_runs.extend(runs);
        }
        jobs.push((host, layout, footprints));
    }
    if jobs.is_empty() {
        stated(address, told, from);
        return;
    }
    let size = jobs.iter().map(|(_, layout, _)| layout.size as usize).max().unwrap_or(0);
    let runs = union(all_runs);
    let mut uploaded = false;
    with_runs(address, size, &runs, |tiled| {
        for (host, layout, f) in jobs {
            // A host copy fed already that misses an event keeps the last
            // one's contents.
            let Some((buffer, offset, data)) = upload_then(f.total, |_| true, |_, cut| cut) else {
                continue;
            };
            if !crate::texture::detile_into(&layout, &tiled[..layout.size as usize], data, &f.parts) {
                continue;
            }
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.Offset += offset;
                    (sub, footprint)
                })
                .collect();
            // Queued before the host copy is said fed: a list that finds it
            // fed is submitted after this upload's drain.
            with_queue(|q| q.objects.push(ObjectUpload { host, buffer, copies }));
            uploaded = true;
        }
    });
    if !uploaded {
        stated(address, told, from);
        return;
    }
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.told |= told;
        p.from = from;
    });
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
fn stated(address: u64, told: bool, from: u32) {
    if !told {
        return;
    }
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.told = true;
        p.from = from;
    });
}

/// The video player wrote back a set of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, each a pointer in window A. Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, planes: &[usize]) {
    for &at in planes {
        let address = windows.bound(at) as u64;
        let found = crate::resource::textures_at(address);
        if !found.is_empty() {
            feed(address, found, true, false, 0);
        }
    }
}

/// The uploads into title texture objects' host copies that wait (`Host::
/// object_send`, ahead of the submission's lists: their copy takes each
/// texture from the layouts the lists submitted so far left it in and
/// back).
pub(crate) fn take_objects() -> Vec<ObjectUpload> {
    if !OBJECTS_HAS_WORK.load(Acquire) {
        return Vec::new();
    }
    let mut uploads = with_queue(|q| std::mem::take(&mut q.objects));
    if uploads.len() > 1 {
        // Adjacent full-subresource copies to the same host texture have no
        // intervening GPU consumer; keep only the latest copy per subresource.
        for run in uploads.chunk_by_mut(|a, b| Arc::ptr_eq(&a.host, &b.host)) {
            if run.len() <= 1 {
                continue;
            }
            let mut seen = crate::host::FastSet::default();
            for upload in run.iter_mut().rev() {
                let mut i = upload.copies.len();
                while i > 0 {
                    i -= 1;
                    if !seen.insert(upload.copies[i].0) {
                        upload.copies.remove(i);
                    }
                }
            }
        }
        uploads.retain(|upload| !upload.copies.is_empty());
    }
    uploads
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    from: Option<(ID3D12Resource, u64, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// Whether `next`, recorded right after it, writes every byte it writes:
    /// the same host texture, both with bytes laid out by the same shape.
    pub(crate) fn superseded_by(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.hosted, &next.hosted)
            && matches!((&self.from, &next.from), (Some((_, _, a)), Some((_, _, b))) if Arc::ptr_eq(a, b))
    }

    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<ID3D12Resource> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(
        &self,
    ) -> Option<(&ID3D12Resource, impl Iterator<Item = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + '_)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f.parts.iter().zip(&f.subresources).map(move |(p, &sub)| {
            let mut footprint = p.footprint;
            footprint.Offset += offset;
            (sub, footprint)
        });
        Some((buffer, copies))
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Vec<u64>,
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
/// Work-steals waiting items from the tail while background `larp-textures-*`
/// workers drain FIFO from the head, then awaits any remaining in-flight items
/// before returning. Items pass 1 handled (marked in their `bool`) are
/// settled and skipped in pass 2; `take()` still emits all copies in exact
/// FIFO event order.
fn drain_unread_with<T>(unread: &mut [(T, bool)], mut is_waiting: impl FnMut(&T) -> bool, mut visit: impl FnMut(&T)) {
    for (item, handled) in unread.iter_mut().rev() {
        if is_waiting(item) {
            visit(item);
            *handled = true;
        }
    }
    for (item, _) in unread.iter().filter(|(_, handled)| !handled) {
        visit(item);
    }
}

pub(crate) fn take() -> Option<Drained> {
    if !QUEUE_HAS_WORK.load(Acquire) {
        return None;
    }
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture thread has not reached, and waits for the one it is in.
    let (pending, mirrors, unbind) = loop {
        let mut unread: Vec<(Arc<Late>, bool)> = with_queue(|q| {
            let unread = |p: &&Pending| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading);
            q.uploads.iter().filter(unread).map(|p| (p.late.clone(), false)).collect()
        });
        drain_unread_with(
            &mut unread,
            |late| matches!(*late.state(), Bytes::Waiting),
            |late| read_late(late, true),
        );
        if !unread.is_empty() {
            shrink_read_scratch();
        }
        let taken = with_queue(|q| {
            if q.uploads.iter().any(|p| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading)) {
                return None;
            }
            if q.uploads.is_empty() && q.mirrors.is_empty() && q.unbind.is_empty() {
                return Some(None);
            }
            q.bytes = 0;
            q.by_upload.clear();
            Some(Some((std::mem::take(&mut q.uploads), std::mem::take(&mut q.mirrors), std::mem::take(&mut q.unbind))))
        });
        match taken {
            Some(taken) => break taken?,
            None => continue,
        }
    };
    let mut uploads = Vec::with_capacity(pending.len());
    for p in pending {
        let late = p.late;
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _) => Some((buffer, offset, late.shape.clone())),
            _ => None,
        };
        uploads.push(Upload { hosted: late.hosted.clone(), from });
    }
    Some(Drained { unbind, uploads, mirrors })
}

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}


