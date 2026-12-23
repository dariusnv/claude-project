//! Buffers whose card memory follows their use: the blocks of ray tracing's structure memory and
//! its positions' pool (`crate::rt`) and the buffers of streamed geometry's pieces
//! (`crate::pieces`), named by addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]) while the chunk
//! holds it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Where the creation of a reserved buffer fails, [`Sparse::new`] makes nothing and the caller
//! makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk with no user for its buffer's
//! idle time ([`Sparse::new`]) is unmapped: a structure freed and another built in its place a
//! frame later costs no queue operation.
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the submission lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! The pieces' buffers are written from the copy queue (a piece's bytes going up,
//! `Host::small_and_heap_send`), which nothing above orders against the graphics queue. So all
//! of such a buffer's mappings (`copied`, [`Sparse::new`]) go to the copy queue itself
//! (`Host::copy_tiles_send`): a chunk's ahead of the first copy into it, in the queue's order,
//! and every list goes behind the copies sent before it (`Host::behind_copies`). An unmapping
//! there waits for nothing: the chunk's last user kept its span until the submissions of its
//! time had finished, and what may still reach the chunk, a read rounded up past a piece's end
//! or a copy queued for a piece released since, finds no memory: on the card's tiled resources
//! tier (2 or above) "writes to NULL mappings are discarded" and reads of them give zeros.
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it), never before one, and under none of
//! `crate::pieces`'. Heap pieces are taken and given back outside
//! the registry lock. The submission lock is held around
//! [`send`] and never taken under [`SPARSE`]; nothing is retired under it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// D3D12's tile.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: ID3D12Resource,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// A chunk with memory: its users, its piece, whether its mapping was sent, and, mapped with no
/// user, when it is to be unmapped (in [`crate::host::now_us`]'s microseconds).
struct Chunk {
    users: u32,
    tiles: crate::heaps::Tiles,
    mapped: bool,
    idle_until: Option<u64>,
}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes. `idle_us`: how
/// long a mapped chunk of it stands with no user. `copied`: its mappings go to the copy queue.
struct Entry {
    resource: ID3D12Resource,
    chunk: u64,
    idle_us: u64,
    copied: bool,
    chunks: BTreeMap<u32, Chunk>,
    dead: bool,
}

/// The buffers alive and the work for the next [`send`]: chunks taken (to be mapped), chunks
/// with no user (by when they are to be unmapped), and buffers ended with chunks mapped.
struct Registry {
    buffers: BTreeMap<u64, Entry>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: BTreeSet<(u64, u64, u32)>,
    dead: Vec<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Registry {}

static SPARSE: Mutex<Registry> =
    Mutex::new(Registry { buffers: BTreeMap::new(), next: 0, to_map: BTreeSet::new(), idle: BTreeSet::new(), dead: Vec::new() });

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// When [`send`] has work, in [`crate::host::now_us`]'s microseconds: 0 while a chunk is taken
/// or a buffer ended (work now), else no later than the first idle chunk is to be unmapped,
/// `u64::MAX` with none. Stored under [`SPARSE`]'s lock, read without it.
static NEXT_SEND_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// Round a non-empty byte width up to whole chunks without overflowing.
fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    let size = size.max(1);
    let remainder = size % chunk;
    if remainder == 0 {
        Some(size)
    } else {
        size.checked_add(chunk - remainder)
    }
}

/// The inclusive chunk range touched by a byte span, clamped to the buffer.
fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    // A zero-length use still holds the byte at `at`. Saturation makes an
    // oversized range cover the remaining buffer instead of wrapping back
    // to an earlier chunk.
    let end = at.saturating_add(len.max(1)).min(width);
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped; a mapped chunk is unmapped once it has had no user for
    /// `idle_us` microseconds. `copied`: it is written from the copy queue, which then maps its
    /// chunks (module comment). `None` where it cannot be made: the caller makes the
    /// buffer whole.
    pub(crate) fn new(size: u64, chunk: u64, idle_us: u64, state: D3D12_RESOURCE_STATES, copied: bool) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        if chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = round_up_to_chunk(size, chunk)?;
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }
        let desc = crate::host::buffer_desc(width, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        let r = unsafe { host.device.CreateReservedResource(&desc, state, None, &mut made) };
        let resource = r.ok().and(made)?;
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry { resource: resource.clone(), chunk, idle_us, copied, chunks: BTreeMap::new(), dead: false },
            );
            id
        };
        Some(Arc::new(Sparse { id, resource, width, chunk }))
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now. `None` (said once)
    /// where a piece cannot be had: nothing is taken. `None` too for bytes past its end (not
    /// reached: its users' ranges lie in it). The pieces for the chunks found with no memory
    /// are taken with the registry's lock let go (a piece may be a new heap, a driver call);
    /// one another span gave its chunk meanwhile goes back.
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        let (first, last) = span_chunks(self.width, self.chunk, at, len)?;
        let host = crate::host::host()?;
        // Every piece has the same size. Recount under the lock after each
        // allocation batch, so a raced piece can cover another missing chunk.
        // Publish the entire span together, with no partial holds to unwind.
        let mut taken = Vec::new();
        let mut failed = false;
        let mut r = loop {
            let r = registry();
            let entry = r.buffers.get(&self.id)?;
            let missing = (first..=last).filter(|c| !entry.chunks.contains_key(c)).count();
            if missing <= taken.len() {
                break r;
            }
            drop(r);
            if failed {
                no_piece(self.chunk);
                return None;
            }
            taken.reserve(missing - taken.len());
            for _ in taken.len()..missing {
                let Some(tiles) = crate::heaps::tiles(&host.device, crate::heaps::Kind::Card, self.chunk) else {
                    failed = true;
                    break;
                };
                taken.push(tiles);
            }
        };
        let Registry { buffers, to_map, idle, .. } = &mut *r;
        let entry = buffers.get_mut(&self.id)?;
        for c in first..=last {
            if let Some(k) = entry.chunks.get_mut(&c) {
                k.users += 1;
                if let Some(until) = k.idle_until.take() {
                    idle.remove(&(until, self.id, c));
                }
            } else {
                let tiles = taken.pop().unwrap();
                entry.chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_until: None });
                to_map.insert((self.id, c));
            }
        }
        if !r.to_map.is_empty() {
            NEXT_SEND_US.store(0, Ordering::Release);
        }
        drop(r);
        drop(taken);
        Some(Span { sparse: self.clone(), first, last })
    }
}

/// No piece of a heap could be had for a chunk of `bytes` (said once).
fn no_piece(bytes: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(bytes, "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once)");
    });
}

impl Drop for Sparse {
    /// Its chunks that are not mapped give their pieces back now; those mapped are mapped to
    /// NULL at the next [`send`], and the buffer goes then. (No span of it is left: each holds
    /// it.)
    fn drop(&mut self) {
        let ended = {
            let mut r = registry();
            let Some(entry) = r.buffers.get_mut(&self.id) else { return };
            // The last Span already gave back every unmapped piece.
            if entry.chunks.is_empty() {
                r.buffers.remove(&self.id).map(|e| e.resource)
            } else {
                entry.dead = true;
                r.dead.push(self.id);
                NEXT_SEND_US.store(0, Ordering::Release);
                None
            }
        };
        // (a submission running now may have used it)
        if let Some(resource) = ended {
            crate::host::retire(resource);
        }
    }
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let mut freed = Vec::new();
        release(&mut registry(), self.sparse.id, self.first, self.last, &mut freed);
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less (under [`SPARSE`]'s lock). One
/// left with none gives its piece back if it is not mapped (nothing on a queue maps it), else
/// stands idle from now.
fn release(r: &mut Registry, id: u64, first: u32, last: u32, freed: &mut Vec<crate::heaps::Tiles>) {
    let Registry { buffers, to_map, idle, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return };
    let mut now = None;
    for c in first..=last {
        let std::collections::btree_map::Entry::Occupied(mut o) = entry.chunks.entry(c) else { continue };
        let k = o.get_mut();
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            let until = *now.get_or_insert_with(crate::host::now_us) + entry.idle_us;
            k.idle_until = Some(until);
            idle.insert((until, id, c));
            NEXT_SEND_US.fetch_min(until, Ordering::Release);
        } else {
            freed.push(o.remove().tiles);
            to_map.remove(&(id, c));
        }
    }
}

/// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from
/// the second of `heap`, or to NULL.
struct Op {
    resource: ID3D12Resource,
    tile: u32,
    tiles: u32,
    heap: Option<(ID3D12Heap, u32)>,
}

/// The buffers' queue operations, ahead of the lists of the submission being prepared
/// (`Host::submit`, under the submission lock): every taken chunk mapped; every chunk idle for
/// its buffer's time, and every mapped chunk of a buffer that ended, mapped to NULL, its piece going
/// back once this submission has finished (and an ended buffer with it).
pub(crate) fn send(host: &crate::host::Host) {
    let due = NEXT_SEND_US.load(Ordering::Acquire);
    if due == u64::MAX {
        return;
    }
    let now = crate::host::now_us();
    if now < due {
        return;
    }
    // For the graphics queue, and for the copy queue.
    let (mut maps, mut unmaps) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
    let mut back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut ended: Vec<ID3D12Resource> = Vec::new();
    {
        let mut r = registry();
        let Registry { buffers, to_map, idle, dead, .. } = &mut *r;
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c) else { continue };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            let tiles = (e.chunk / TILE) as u32;
            maps[usize::from(e.copied)].push(Op {
                resource: e.resource.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((k.tiles.heap().clone(), (k.tiles.at() / TILE) as u32)),
            });
        }
        // Scene transitions can make thousands of idle notices due together.
        // Bound only optional idle eviction per submission; immediate maps and
        // dead-buffer disposals stay unbounded, and `NEXT_SEND_US` below keeps
        // any remaining due idle chunks scheduled for the next submission.
        let mut notices = 0usize;
        while let Some(&(until, id, c)) = idle.first() {
            if notices >= 512 || unmaps[0].len() + unmaps[1].len() >= 64 {
                break;
            }
            notices += 1;
            if until > now {
                break;
            }
            idle.pop_first();
            let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
            let k = match e.chunks.entry(c) {
                std::collections::btree_map::Entry::Occupied(o)
                    if o.get().mapped && o.get().users == 0 && o.get().idle_until == Some(until) =>
                {
                    o.remove()
                }
                _ => continue,
            };
            let tiles = (e.chunk / TILE) as u32;
            unmaps[usize::from(e.copied)].push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
            back.push(k.tiles);
        }
        for id in std::mem::take(dead) {
            let Some(e) = buffers.remove(&id) else { continue };
            let tiles = (e.chunk / TILE) as u32;
            for (c, k) in e.chunks {
                unmaps[usize::from(e.copied)].push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
                back.push(k.tiles);
            }
            ended.push(e.resource);
        }
        let next = if !to_map.is_empty() || !dead.is_empty() {
            0
        } else {
            idle.first().map_or(u64::MAX, |&(until, _, _)| until)
        };
        NEXT_SEND_US.store(next, Ordering::Release);
    }
    let ([unmaps, copied_unmaps], [maps, copied_maps]) = (unmaps, maps);
    if !unmaps.is_empty() {
        host.tiles_send(true, |queue| update(queue, unmaps));
    }
    if !maps.is_empty() {
        host.tiles_send(false, |queue| update(queue, maps));
    }
    for ops in [copied_unmaps, copied_maps] {
        if !ops.is_empty() {
            host.copy_tiles_send(|queue| update(queue, ops));
        }
    }
    // The buffers before their pieces: no buffer left maps a piece given back.
    if !back.is_empty() || !ended.is_empty() {
        crate::host::retire((ended, back));
    }
}

/// `ops` on `queue`, in their turn among its calls ([`crate::calls::tiles`]).
fn update(queue: &ID3D12CommandQueue, ops: Vec<Op>) {
    // SAFETY: the ops hold their buffers and heaps, and hold nothing else but numbers.
    unsafe { crate::calls::tiles(queue, move |queue| update_now(queue, ops)) }
}

/// `ops` on `queue`, now: one `UpdateTileMappings` a buffer and heap (to NULL: a buffer). Ops whose
/// tiles follow on in the buffer and, mapped, in the heap are one range.
fn update_now(queue: &ID3D12CommandQueue, mut ops: Vec<Op>) {
    let key = |o: &Op| (o.resource.as_raw() as usize, o.heap.as_ref().map_or(0, |h| h.0.as_raw() as usize));
    // By tile within a group: no tile is in two ops, so their order is free.
    ops.sort_by_key(|o| (key(o), o.tile));
    let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::new();
    let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::new();
    let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::new();
    let mut offsets: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    for group in ops.chunk_by(|a, b| key(a) == key(b)) {
        coords.clear();
        sizes.clear();
        flags.clear();
        offsets.clear();
        counts.clear();
        for o in group {
            let offset = o.heap.as_ref().map_or(0, |h| h.1);
            if let (Some(c), Some(&at), Some(n)) = (coords.last(), offsets.last(), counts.last_mut())
                && c.X + *n == o.tile
                && (o.heap.is_none() || at + *n == offset)
            {
                *n += o.tiles;
                if let Some(size) = sizes.last_mut() {
                    size.NumTiles += o.tiles;
                }
                continue;
            }
            coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: o.tile, Y: 0, Z: 0, Subresource: 0 });
            sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: o.tiles, UseBox: false.into(), ..Default::default() });
            flags.push(if o.heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL });
            offsets.push(offset);
            counts.push(o.tiles);
        }
        let n = coords.len() as u32;
        // SAFETY: our queue, a live reserved buffer and heap; arrays of `n` each; the regions lie
        // in the buffer and the heap ranges in the heap (pieces of it).
        unsafe {
            queue.UpdateTileMappings(
                &group[0].resource,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                group[0].heap.as_ref().map(|h| &h.0),
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

