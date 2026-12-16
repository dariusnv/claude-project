//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// The APU heap.

/// A heap block's host memory, freed when the last holder lets go: an
/// `ApuFree` while the decoder or a command still reads or writes the block
/// leaves it allocated until they are done.
struct Backing {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: `Backing` owns its allocation until it drops; the title and the
// audio threads share the bytes like the console's memory.
unsafe impl Send for Backing {}
// SAFETY: as above.
unsafe impl Sync for Backing {}

impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: allocated by `heap_alloc` with this layout.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct Block {
    size: usize,
    apu: u32,
    backing: Arc<Backing>,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Why the APU heap could not give a block.
enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held.
    fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => tracing::warn!(
                size,
                align,
                "no free APU device-address range fits the request"
            ),
            Self::HostAllocator { len_bytes } => tracing::warn!(
                len_bytes,
                "host allocator refused APU heap allocation"
            ),
        }
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize) -> Result<(*mut u8, u32), HeapRefusal> {
    let mut heap = lock(&HEAP);
    let fit = Layout::from_size_align(size.max(1), align.max(16))
        .ok()
        .and_then(|layout| {
            let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
            Some((layout, apu))
        });
    let Some((layout, apu)) = fit else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    heap.blocks
        .insert(ptr as usize, Block { size, apu, backing: Arc::new(Backing { ptr, layout }) });
    heap.by_apu.insert(apu, ptr as usize);
    HEAP_GEN.fetch_add(1, Ordering::Release);
    Ok((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = lock(&HEAP);
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    HEAP_GEN.fetch_add(1, Ordering::Release);
    heap.give_back(block.apu, block.apu + block.backing.layout.size() as u32);
    drop(heap);
    // The memory goes once no `HeapBytes` holds it.
    drop(block);
}


/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, _non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

fn heap_range_fits(size: usize, offset: usize, len: usize) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

/// Counts the changes of the heap's blocks, each made under its lock: a
/// block [`heap_bytes`] found is the one it would find again while this has
/// not moved.
static HEAP_GEN: AtomicU64 = AtomicU64::new(0);

/// A heap block [`heap_bytes`] found: the heap's change count then, its
/// device address, size and memory.
#[derive(Clone)]
struct FoundBlock {
    changes: u64,
    apu: u32,
    size: usize,
    backing: Arc<Backing>,
}

thread_local! {
    /// The blocks this thread's [`heap_bytes`] found last (the decoder
    /// thread asks for each voice's output ring and input buffers in turn),
    /// replaced in turn. Ones from before the heap last changed are dropped
    /// at the next lookup, so they keep no freed block for long.
    static FOUND_BLOCKS: std::cell::RefCell<([Option<FoundBlock>; 4], usize)> =
        const { std::cell::RefCell::new(([None, None, None, None], 0)) };
}

/// Title memory in a heap block, which stays allocated while this lives.
struct HeapBytes {
    _backing: Arc<Backing>,
    ptr: *mut u8,
    len: usize,
}

impl std::ops::Deref for HeapBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: inside the block `_backing` keeps allocated, which the
        // title and the audio hardware share like on the console.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::DerefMut for HeapBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// `len` bytes of title memory at a device address, if one heap block holds
/// them all.
fn heap_bytes(apu: u32, len: usize) -> Option<HeapBytes> {
    // Device ranges of blocks do not overlap, so a block that holds `apu`
    // is the one the lookup below finds, as long as no block came or went.
    let block = FOUND_BLOCKS.with_borrow_mut(|(found, next)| {
        let changes = HEAP_GEN.load(Ordering::Acquire);
        let hit = found.iter().flatten().find(|b| b.changes == changes && apu >= b.apu && ((apu - b.apu) as usize) < b.size);
        if let Some(b) = hit {
            return Some(b.clone());
        }
        for b in found.iter_mut() {
            if b.as_ref().is_some_and(|b| b.changes != changes) {
                *b = None;
            }
        }
        let heap = lock(&HEAP);
        let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
        let held = &heap.blocks[&host];
        let block = FoundBlock {
            changes: HEAP_GEN.load(Ordering::Relaxed),
            apu: start,
            size: held.size,
            backing: Arc::clone(&held.backing),
        };
        drop(heap);
        found[*next] = Some(block.clone());
        *next = (*next + 1) % found.len();
        Some(block)
    })?;
    let offset = (apu - block.apu) as usize;
    heap_range_fits(block.size, offset, len).then(|| HeapBytes {
        // SAFETY: `offset` is inside the block.
        ptr: unsafe { block.backing.ptr.add(offset) },
        _backing: block.backing,
        len,
    })
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    let (ptr, address) = match heap_alloc(size as usize, align as usize) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let (ptr, apu) = match heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256) {
            Ok(block) => block,
            Err(refusal) => {
                arrays.iter().for_each(|&p| heap_free(p.cast()));
                drop(allocated);
                refusal.report();
                return E_OUTOFMEMORY;
            }
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.slots = (0..counts[4]).map(|_| Slot::default()).collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            lock(&CARRIES).kept.clear();
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go
// on from each other: the title copies it from one to the next. A context
// with one keeps what its decoder carries when its input runs out, instead
// of flushing it into the output; a context enabled with one written so
// goes on from it, so the seam is not decoded from a cold state.
//
// The title sizes the buffer for the hardware's own state, which need not
// hold our decoder's carry (half a frame per channel, 2 KiB stereo):
// writing it all could run past the buffer into the title's memory, or not
// fit the buffer's heap block and be lost. So the carry itself stays with
// us, and the buffer holds only a small marker naming it
// (`CARRY_MARK_BYTES`): whether the title passes the buffer's address on or
// copies its bytes, the marker reaches the next context.
//
// shortcut: a voice that ends on a context with an overlap buffer loses
// its last half frame (5 ms at 48 kHz), which the next context would have
// added to.

use larp_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

/// The marker in an overlap buffer: a tag, the channel count, three bytes
/// unused, then the key of the carry we keep for it.
const CARRY_TAG: [u8; 4] = *b"VXO2";
const CARRY_MARK_BYTES: usize = 16;
/// Carries kept at most; past this the oldest go (a voice that never went
/// on from its buffer).
const CARRIES_KEPT: usize = 1024;

/// The carries named by overlap-buffer markers, by key; keys only grow, so
/// the first is the oldest.
struct Carries {
    next: u64,
    kept: BTreeMap<u64, xma::Carry>,
}

static CARRIES: Mutex<Carries> = Mutex::new(Carries { next: 1, kept: BTreeMap::new() });

/// The key a marker names, if `bytes` hold one for `channels`.
fn carry_mark(bytes: &[u8], channels: usize) -> Option<u64> {
    (bytes[..4] == CARRY_TAG && usize::from(bytes[4]) == channels)
        .then(|| u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
}

/// Keeps what `decoder` carries for the context's overlap buffer: whether
/// it was kept (there is a buffer, in the heap, with room for the marker).
fn save_carry(context: ContextWords, decoder: &xma::Decoder) -> bool {
    let address = context.get(8);
    let channels = decoder.channels();
    if address == 0 {
        return false;
    }
    let Some(mut out) = heap_bytes(address, CARRY_MARK_BYTES) else {
        return false;
    };
    let mut carries = lock(&CARRIES);
    // A marker already there names a carry nobody went on from: replaced.
    if let Some(old) = carry_mark(&out, channels) {
        carries.kept.remove(&old);
    }
    let key = carries.next;
    carries.next += 1;
    carries.kept.insert(key, decoder.carry());
    while carries.kept.len() > CARRIES_KEPT {
        carries.kept.pop_first();
    }
    out[..4].copy_from_slice(&CARRY_TAG);
    out[4] = channels as u8;
    out[5..8].fill(0);
    out[8..16].copy_from_slice(&key.to_le_bytes());
    true
}

/// A decoder that goes on from the carry the context's overlap buffer
/// names, if a context of the same channels kept one there; the marker is
/// cleared and the carry dropped, so a buffer is gone on from once.
fn resume_carry(context: ContextWords, channels: usize, rate: u32) -> Option<xma::Decoder> {
    let address = context.get(8);
    if address == 0 {
        return None;
    }
    let mut bytes = heap_bytes(address, CARRY_MARK_BYTES)?;
    let key = carry_mark(&bytes, channels)?;
    bytes[..4].fill(0);
    let carry = lock(&CARRIES).kept.remove(&key)?;
    let mut decoder = xma::Decoder::new(channels, rate);
    decoder.resume(&carry).then_some(decoder)
}

struct Voice {
    decoder: Option<xma::Decoder>,
    pcm: VecDeque<i16>,
    /// Persistent scratch buffers reused across decoded frames and flushes.
    scratch: Vec<i16>,
    frame_buf: Vec<u8>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    /// The head of a frame that ran past the end of the input it began in,
    /// read on at the start of the next input.
    head: Option<Head>,
}

/// A voice's three buffers (`pcm`, `scratch`, `frame_buf`), which outlive
/// it: the title enables and disables a context with every sound, and each
/// enable used to allocate all three anew.
type Buffers = (VecDeque<i16>, Vec<i16>, Vec<u8>);

impl Voice {
    fn into_buffers(self) -> Buffers {
        (self.pcm, self.scratch, self.frame_buf)
    }
}

/// The head of a frame that runs past the end of its input buffer: that
/// buffer's packets from the frame's own on, and the frame's first bit in
/// them.
struct Head {
    packets: Vec<u8>,
    at: usize,
    /// The read position (word 2, bits 0-25) when the frame ran past the
    /// end. The next input goes on with the frame when it is read from its
    /// start (below 32: the other input, switched to) or from here still
    /// (the same input, refilled in place); another position is a seek.
    offset: u32,
}

const SLOT_INACTIVE: u8 = 0;
const SLOT_ACTIVE: u8 = 1;
const SLOT_DRAINED: u8 = 2;

// Decoding ahead (after Kelvaroq 0.3.1-test.46,
// `crates/kelvaroq-hle/src/modules/media/audio.rs` and `decode_lead.rs`,
// GPL-3.0-or-later). A context's output ring holds a few blocks of 2.7 ms
// each; with decoding stopped at a full ring, any time the decoder thread
// lost to the scheduler longer than that was a dry read by the mixer, heard
// as a crackle. So each playing voice is decoded this far past its full
// ring, into `Voice::pcm`, and the mixer's own read command moves what is
// ready there into the room it has just freed (`Xma::refill`), without
// waiting for the decoder thread to wake.
/// How far past a full ring a voice is decoded, in milliseconds.
const LEAD_MS: u64 = 100;
/// Frames decoded ahead per voice in one pass of the decoder at most: one
/// a round, every voice's ring first, so no voice waits for another's lead.
const LEAD_ROUNDS_MOST: usize = 32;

/// Frames of decoding ahead for a voice at `rate`: [`LEAD_MS`], or more
/// while the game's frames are long (`frames_for_frame_time`).
fn lead_frames(rate: u32, for_frame_time: usize) -> usize {
    let samples = (LEAD_MS * u64::from(rate)).div_ceil(1000) as usize;
    samples.div_ceil(xma::FRAME_SAMPLES).max(for_frame_time)
}

/// The game's frame time over the last two seconds, looked at four times a
/// second by the decoder thread.
struct FrameClock {
    samples: VecDeque<(Instant, u64)>,
    looked: Option<Instant>,
    frame_us: u64,
}

static FRAME_CLOCK: Mutex<FrameClock> = Mutex::new(FrameClock { samples: VecDeque::new(), looked: None, frame_us: 0 });

/// Frames of decoding ahead that the game's frame time asks for: none up
/// to 33.4 ms a frame; past it two frames' worth of sound, twelve XMA
/// frames at most. The mixer runs with the game's frames, so long frames
/// are long gaps between its reads and large reads after them.
fn frames_for_frame_time() -> usize {
    const LOOK: std::time::Duration = std::time::Duration::from_millis(250);
    const WINDOW: std::time::Duration = std::time::Duration::from_secs(2);
    let mut c = lock(&FRAME_CLOCK);
    let now = Instant::now();
    if c.looked.is_none_or(|at| now.duration_since(at) >= LOOK) {
        c.looked = Some(now);
        c.samples.push_back((now, larp_gpu::frame::current()));
        while c.samples.front().is_some_and(|&(at, _)| now.duration_since(at) > WINDOW) {
            c.samples.pop_front();
        }
        c.frame_us = match (c.samples.front(), c.samples.back()) {
            (Some(&(t0, f0)), Some(&(t1, f1))) if f1 > f0 => t1.duration_since(t0).as_micros() as u64 / (f1 - f0),
            _ => 0,
        };
    }
    if c.frame_us <= 33_400 {
        return 0;
    }
    let xma_frame_us = xma::FRAME_SAMPLES as u64 * 1_000_000 / 48_000;
    ((2 * c.frame_us).div_ceil(xma_frame_us) as usize).min(12)
}

/// The mixer's read command must not wait for decoding: it only takes
/// `ring`, held only for live context snapshots and masked word updates.
/// All Rust accesses to shared context words use it; volatile alone does
/// not synchronize a read with the mixer's writes. Decoding uses a local
/// snapshot. A decoder pass takes `voice` for one block before moving to
/// the next context, so an empty voice gets a turn before another is filled.
/// When both locks are needed, take `voice` before `ring`.
/// Scheduling ported from the 67a25de source snapshot; decoder semantics,
/// overlap carry, input refill and ring-boundary fixes remain ours.
#[derive(Default)]
struct Slot {
    voice: Mutex<Option<Voice>>,
    /// The buffers of the voice disabled last, for the next enable. Taken
    /// alone or with `voice` held, never the other way round.
    spare: Mutex<Option<Buffers>>,
    ring: Mutex<()>,
    /// Lock-free state (`SLOT_INACTIVE` / `SLOT_ACTIVE` / `SLOT_DRAINED`) so
    /// `pump` skips idle slots without locking `voice`.
    state: AtomicU8,
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context, with separate decoding and ring locks.
    slots: Vec<Slot>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        slots: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    /// The caller holds this slot's ring lock.
    fn snapshot(self, _ring: &MutexGuard<'_, ()>) -> ContextWords {
        ContextWords(std::array::from_fn(|word| self.get(word)))
    }
}

/// A worker's private view of the shared words, captured under `ring`.
/// Different fields in a word are still the same memory location: the
/// mixer's writable-bit update conflicts with an unguarded format read.
#[derive(Clone, Copy)]
struct ContextWords([u32; 16]);

impl ContextWords {
    fn get(&self, word: usize) -> u32 {
        self.0[word]
    }

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.0[word] = (self.get(word) & !mask) | ((value << shift) & mask);
    }

    fn channels(&self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }

    fn rate(&self) -> u32 {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        RATES[self.field(1, 27, 2) as usize]
    }
}

/// Decode from a private snapshot without holding `ring`. Changes to
/// cursor/error/input state are applied to the snapshot immediately, and
/// only their bit fields are merged into the live words, in order, under
/// one short ring lock after each decoded frame ([`DecoderContext::flush`]).
/// Never write back a whole stale snapshot over the mixer's updates.
struct DecoderContext<'a> {
    live: Context,
    words: ContextWords,
    ring: &'a Mutex<()>,
    /// Field writes (word, shift, bits, value) made in `words` and not yet
    /// in the live words.
    queued: [(usize, u32, u32, u32); 8],
    queued_len: usize,
}

impl<'a> DecoderContext<'a> {
    fn new(live: Context, ring: &'a Mutex<()>) -> Self {
        let words = live.snapshot(&lock(ring));
        Self { live, words, ring, queued: [(0, 0, 0, 0); 8], queued_len: 0 }
    }

    fn get(&self, word: usize) -> u32 {
        self.words.get(word)
    }

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        self.words.field(word, shift, bits)
    }

    fn channels(&self) -> usize {
        self.words.channels()
    }

    fn rate(&self) -> u32 {
        self.words.rate()
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        self.words.set_field(word, shift, bits, value);
        if self.queued_len == self.queued.len() {
            self.flush();
        }
        self.queued[self.queued_len] = (word, shift, bits, value);
        self.queued_len += 1;
    }

    /// Makes the queued field writes in the live words, in order.
    fn flush(&mut self) {
        if self.queued_len == 0 {
            return;
        }
        let _ring = lock(self.ring);
        // Word 0 is shared too: the mixer reads its ring-size field while
        // decoding changes its input-valid bits or loop count.
        for &(word, shift, bits, value) in &self.queued[..self.queued_len] {
            self.live.set_field(word, shift, bits, value);
        }
        self.queued_len = 0;
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.slots.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        let mut voice = lock(&slot.voice);
        let words = {
            let ring = lock(&slot.ring);
            context.set_field(2, 26, 6, 0);
            context.snapshot(&ring)
        };
        // Going on from the context before it, if that one kept its carry.
        let channels = words.channels();
        let decoder = resume_carry(words, channels, words.rate());
        // The buffers of the voice this one replaces or of the one disabled
        // last, emptied; new ones only for a context's first voice.
        let (mut pcm, mut scratch, mut frame_buf) =
            voice.take().map(Voice::into_buffers).or_else(|| lock(&slot.spare).take()).unwrap_or_else(|| {
                (
                    VecDeque::with_capacity(xma::FRAME_SAMPLES * channels),
                    Vec::with_capacity(xma::FRAME_SAMPLES * channels),
                    Vec::with_capacity(xma::PACKET_BYTES),
                )
            });
        pcm.clear();
        scratch.clear();
        frame_buf.clear();
        *voice = Some(Voice {
            decoder,
            pcm,
            scratch,
            frame_buf,
            skip: words.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            head: None,
        });
        slot.state.store(SLOT_ACTIVE, Ordering::Release);
        drop(voice);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        if self.context(index).is_none() {
            return;
        }
        let slot = &self.slots[index as usize];
        let voice = {
            let mut voice = lock(&slot.voice);
            let _ring = lock(&slot.ring);
            slot.state.store(SLOT_INACTIVE, Ordering::Release);
            voice.take()
        };
        if let Some(voice) = voice {
            *lock(&slot.spare) = Some(voice.into_buffers());
        }
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // Only short context snapshots/updates share this lock. The
        // decoder never holds it over decoding or copying output samples.
        let ring = lock(&self.slots[index as usize].ring);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        drop(ring);
        if blocks > 0 {
            self.refill(index, context);
        }
        wake_decoder();
    }

    /// Moves what a voice has decoded ahead into the room the mixer has
    /// just freed in its ring, on the mixer's own thread. Only if the
    /// decoder does not hold the voice at this moment: the mixer never
    /// waits for decoding, and the decoder, woken next, fills what is left.
    fn refill(&self, index: u32, context: Context) {
        let slot = &self.slots[index as usize];
        let Ok(mut voice) = slot.voice.try_lock() else {
            return;
        };
        let Some(voice) = &mut *voice else {
            return;
        };
        while voice.pcm.len() >= SAMPLES_PER_BLOCK || (voice.ended && !voice.pcm.is_empty()) {
            let words = context.snapshot(&lock(&slot.ring));
            if !write_block(context, &words, voice, &slot.ring) {
                break;
            }
        }
        if voice.ended && voice.pcm.is_empty() {
            slot.state.store(SLOT_DRAINED, Ordering::Release);
        }
    }

    /// Fill enabled contexts one block per round, releasing the voice's
    /// lock between blocks. Reuse the worker's list between passes. Returns
    /// whether any context was enabled (active or drained).
    fn pump(&self, busy: &mut Vec<u32>) -> bool {
        if self.array == 0 {
            return false;
        }
        busy.clear();
        busy.extend((0..self.slots.len() as u32).filter(|&i| {
            self.slots[i as usize].state.load(Ordering::Acquire) != SLOT_INACTIVE
        }));
        let any_enabled = !busy.is_empty();
        while !busy.is_empty() {
            busy.retain(|&index| {
                let Some(context) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let state = slot.state.load(Ordering::Acquire);
                if state == SLOT_INACTIVE {
                    return false;
                }
                if state == SLOT_DRAINED {
                    let ring = lock(&slot.ring);
                    if context.field(0, 20, 2) == 0 {
                        return false;
                    }
                    drop(ring);
                }
                let mut voice = lock(&slot.voice);
                let Some(voice) = &mut *voice else {
                    return false;
                };
                let more = step(context, voice, &slot.ring);
                let next_state = if voice.ended && voice.pcm.is_empty() {
                    SLOT_DRAINED
                } else {
                    SLOT_ACTIVE
                };
                slot.state.store(next_state, Ordering::Release);
                more
            });
        }
        // Every ring is as full as it gets: now the lead, a frame a voice
        // a round, a ring that got room in between filled first.
        let for_frame_time = frames_for_frame_time();
        busy.extend(
            (0..self.slots.len() as u32).filter(|&i| self.slots[i as usize].state.load(Ordering::Acquire) == SLOT_ACTIVE),
        );
        for _ in 0..LEAD_ROUNDS_MOST {
            if busy.is_empty() {
                break;
            }
            busy.retain(|&index| {
                let Some(context) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let mut voice = lock(&slot.voice);
                let Some(voice) = &mut *voice else {
                    return false;
                };
                let more = step(context, voice, &slot.ring) || decode_ahead(context, voice, &slot.ring, for_frame_time);
                // Not drained while it holds samples: a disabled slot stays
                // as `disable` left it (it holds no voice).
                if voice.ended && voice.pcm.is_empty() {
                    slot.state.store(SLOT_DRAINED, Ordering::Release);
                }
                more
            });
        }
        busy.clear();
        any_enabled
    }
}

/// Decodes one frame past a full ring, if the voice has less than its lead
/// decoded; true if it decoded and wants more.
fn decode_ahead(context: Context, voice: &mut Voice, ring: &Mutex<()>, for_frame_time: usize) -> bool {
    let mut decoding = DecoderContext::new(context, ring);
    // A ring with room is `step`'s (it had nothing to put there), one
    // without a size is not set up.
    if decoding.field(0, 22, 5) == 0 || decoding.field(1, 31, 1) != 0 {
        return false;
    }
    let want = lead_frames(decoding.rate(), for_frame_time) * xma::FRAME_SAMPLES * decoding.channels();
    voice.pcm.len() < want && decode(&mut decoding, voice) && voice.pcm.len() < want
}

/// Decode and publish at most one output block. The mixer can advance its
/// read position throughout decoding; shared words are read from a snapshot.
fn step(context: Context, voice: &mut Voice, ring: &Mutex<()>) -> bool {
    let mut decoding = DecoderContext::new(context, ring);
    let size = decoding.field(0, 22, 5);
    if size == 0 || decoding.field(1, 31, 1) == 0 {
        return false;
    }
    // Preserve complete-block publication and the bounded empty-step guard
    // for skipped frames, input boundaries and malformed looping streams.
    for _ in 0..8 {
        if voice.pcm.len() >= SAMPLES_PER_BLOCK || !decode(&mut decoding, voice) {
            break;
        }
    }
    write_block(context, &decoding.words, voice, ring)
}

/// Publishes one output block from `voice.pcm` if the ring, as `words`
/// show it, has room and the voice a block (or its last samples). The
/// caller holds the voice, which is what moves the write position.
fn write_block(context: Context, words: &ContextWords, voice: &mut Voice, ring: &Mutex<()>) -> bool {
    let size = words.field(0, 22, 5);
    if size == 0 || words.field(1, 31, 1) == 0 {
        return false;
    }
    if voice.pcm.is_empty() || (voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended) {
        return false;
    }
    // Keep our out-of-range ring-offset fix. Only the voice's holder moves
    // this write position; samples are ready before the ring lock is taken.
    let write = words.field(0, 27, 5) % size;
    let Some(address) = words.get(7).checked_add(write * BLOCK_BYTES as u32) else {
        return false;
    };
    let Some(mut out) = heap_bytes(address, BLOCK_BYTES) else {
        return false;
    };
    let take = voice.pcm.len().min(SAMPLES_PER_BLOCK);
    let (s0, s1) = voice.pcm.as_slices();
    let n0 = take.min(s0.len());
    let n1 = take - n0;
    let dst = out.as_chunks_mut::<2>().0;
    for (dst_pair, &sample) in dst[..n0].iter_mut().zip(&s0[..n0]) {
        *dst_pair = sample.to_le_bytes();
    }
    for (dst_pair, &sample) in dst[n0..n0 + n1].iter_mut().zip(&s1[..n1]) {
        *dst_pair = sample.to_le_bytes();
    }
    if take < SAMPLES_PER_BLOCK {
        dst[take..].fill([0, 0]);
    }
    voice.pcm.drain(..take);
    publish(context, size, (write + 1) % size, ring);
    true
}

/// Recheck the live read position. A mixer read during decoding may have
/// freed room, so using the snapshot here could lose that update.
fn publish(context: Context, size: u32, write: u32, ring: &Mutex<()>) {
    let _ring = lock(ring);
    context.set_field(0, 27, 5, write);
    // Keep our read-offset wrap fix too: an out-of-range read block must
    // not leave a looping stream filling forever.
    if write == context.field(9, 0, 5) % size {
        context.set_field(1, 31, 1, 0);
    }
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode. Its changes of the context are in
/// the live words when it returns.
fn decode(context: &mut DecoderContext<'_>, voice: &mut Voice) -> bool {
    let more = decode_frame(context, voice);
    context.flush();
    more
}

/// [`decode`], with the changes of the context still queued.
fn decode_frame(context: &mut DecoderContext<'_>, voice: &mut Voice) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // The title can refill either input while the context stays enabled.
        // Flush the previous tail once and leave the ring idle until a valid
        // buffer is published. The decoder resets its overlap when flushed.
        if valid == 0 {
            return false;
        }
        voice.ended = false;
        if context.field(2, 26, 5) == INPUT_INVALID {
            context.set_field(2, 26, 6, 0);
        }
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: what the decoder carries goes to the overlap
            // buffer for the context after this one (the decoder keeps it
            // too, should the title refill this one); without a buffer, the
            // overlap tail, then nothing.
            let carried = voice.decoder.as_ref().is_some_and(|decoder| save_carry(context.words, decoder));
            if !carried {
                if let Some(decoder) = &mut voice.decoder {
                    voice.scratch.clear();
                    decoder.flush(&mut voice.scratch);
                    voice.pcm.extend(&voice.scratch);
                }
                // The decoder starts over, so a frame across the gap goes
                // with its state.
                voice.head = None;
            }
            voice.ended = true;
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    // The frame the last input ended in the middle of goes on at this one's
    // start, if this one is read from there. (Taken first: a head is never
    // kept for an input after this one.)
    let head = voice.head.take();
    let Some(data) = heap_bytes(address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    if let Some(head) = head {
        let offset = context.field(2, 0, 26);
        if (offset < 32 || offset == head.offset) && decode_across(context, voice, current, &data, head) {
            return true;
        }
    }
    let mut at = context.field(2, 0, 26) as usize;
    if at < 32 {
        at = 32 + xma::packet(&data, 0).map_or(0, |p| p.first_frame_bit as usize);
    }
    let Some(frame) = xma::read_frame_into(&data, at, &mut voice.frame_buf) else {
        // This input is used up. A frame that runs past its end goes on in
        // the next input, unless the voice loops (its loop end and start
        // are this input's bits).
        if context.field(0, 12, 8) == 0 && xma::crosses_end(&data, at, &mut voice.frame_buf) {
            let first = at / (xma::PACKET_BYTES * 8);
            voice.head = Some(Head {
                packets: data[first * xma::PACKET_BYTES..].to_vec(),
                at: at % (xma::PACKET_BYTES * 8),
                offset: context.field(2, 0, 26),
            });
        }
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let decoder = voice.decoder.get_or_insert_with(|| xma::Decoder::new(channels, context.rate()));
    voice.scratch.clear();
    let _ = decoder.decode(&voice.frame_buf, frame.bits, &mut voice.scratch);
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        voice.scratch.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(voice.scratch.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&voice.scratch[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

/// Decodes the frame whose head the last input ended with on into `data`,
/// the start of input `current`, and sets the read position after it;
/// false when the input does not go on with it: the input is then read as
/// before, the frame dropped.
fn decode_across(context: &mut DecoderContext<'_>, voice: &mut Voice, current: u32, data: &[u8], head: Head) -> bool {
    let seam = head.packets.len() / xma::PACKET_BYTES;
    let mut joined = head.packets;
    joined.extend_from_slice(data);
    let Ok(frame) = xma::read_frame_across(&joined, head.at, seam, &mut voice.frame_buf) else {
        return false;
    };
    let channels = context.channels();
    let decoder = voice.decoder.get_or_insert_with(|| xma::Decoder::new(channels, context.rate()));
    voice.scratch.clear();
    let _ = decoder.decode(&voice.frame_buf, frame.bits, &mut voice.scratch);
    let skip = (voice.skip * channels).min(voice.scratch.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&voice.scratch[skip..]);
    // Where the next frame is, in this input.
    let next = frame.next.map_or(0, |n| n - seam * xma::PACKET_BYTES * 8);
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from. The thread runs time
/// critical in the host's "Pro Audio" task (`super::realtime::decoder`):
/// the GPU's helper and submission threads run above normal, and on a CPU
/// of 8 cores their ten-odd threads starved the decoder at normal: a
/// voice's output ring ran dry under a submission's load and the audio
/// lagged and stuttered (#1970). Above normal it took its turn among them;
/// in the task it does not wait for one. If the thread does not start, the
/// log says so and there is nothing to wake.
fn wake_decoder() {
    static DECODER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    static PARKED: AtomicBool = AtomicBool::new(false);
    static DIRTY: AtomicBool = AtomicBool::new(false);
    let Some(thread) = DECODER.get_or_init(|| {
        decoder_thread(std::thread::Builder::new()
            .name("larp XMA decoder".into())
            .spawn(move || {
                let mut task = super::realtime::decoder("the XMA decoder");
                flush_denormals();
                let mut busy = Vec::new();
                loop {
                    task.retry();
                    DIRTY.store(false, Ordering::SeqCst);
                    let any_enabled = xma().pump(&mut busy);
                    if DIRTY.load(Ordering::Acquire) {
                        continue;
                    }
                    PARKED.store(true, Ordering::SeqCst);
                    if !DIRTY.load(Ordering::SeqCst) {
                        if any_enabled {
                            // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                            std::thread::park_timeout(std::time::Duration::from_millis(2));
                        } else {
                            std::thread::park();
                        }
                    }
                    PARKED.store(false, Ordering::Release);
                }
            }))
    }) else {
        return;
    };
    DIRTY.store(true, Ordering::SeqCst);
    if PARKED.load(Ordering::SeqCst) && PARKED.swap(false, Ordering::AcqRel) {
        thread.unpark();
    }
}

/// The decoder thread `spawned`, if it started. One that did not start is
/// logged, and nothing takes its place: it used to be the calling thread,
/// which never decodes, so every XMA voice stayed silent without a word.
fn decoder_thread<T>(
    spawned: std::io::Result<std::thread::JoinHandle<T>>,
) -> Option<std::thread::Thread> {
    match spawned {
        Ok(handle) => Some(handle.thread().clone()),
        Err(error) => {
            tracing::error!(%error, "XMA decoder thread did not start: XMA voices stay silent");
            None
        }
    }
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
const FTZ_DAZ: u32 = 0x8000 | 0x0040;

/// Gives the calling thread flush-to-zero and denormals-are-zero if it does
/// not have both. A Windows thread starts with both off, and audio (reverb
/// tails, filters, voices fading out) decays into denormal floats, which
/// the processor takes 10 to 100 times longer over: the longer a session
/// runs, the more such tails there are and the more time the mixer takes.
/// Called where the title's audio thread comes into the APU, the DSP and
/// the XMA contexts, and by the XMA decoder; with both bits set, it is one
/// read of the control word.
pub(super) fn flush_denormals() {
    let mut csr = 0u32;
    // SAFETY: stores this thread's SSE control word to `csr`.
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack, preserves_flags)) };
    if csr & FTZ_DAZ != FTZ_DAZ {
        csr |= FTZ_DAZ;
        // SAFETY: loads it back with only the two denormal bits changed.
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack, preserves_flags)) };
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    flush_denormals();
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.slots.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => {
            super::realtime::mixer_consume();
            xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0))
        }
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

/// Past the methods we know: a newer title's.
extern "system" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "audio coprocessor method not implemented"
    );
    E_NOTIMPL
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
    /// So that a method a newer title adds logs instead of jumping into
    /// whatever follows the table.
    spare: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    let mut state = state(this);
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if xma_command(command, word) => {}
        // shortcut: context updates and the other SHAPE units' commands are
        // acknowledged but not carried out; add them when a title sends
        // them.
        _ => {}
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    // The word is set if it is aligned and all of it lies in one heap block.
    if notification.is_multiple_of(4)
        && let Some(word) = heap_bytes(notification, 4)
    {
        // SAFETY: an aligned u32 in a heap block that `word` keeps
        // allocated, which the title reads as volatile.
        unsafe { &*word.ptr.cast::<AtomicU32>() }.store(1, Ordering::Release);
    }
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

