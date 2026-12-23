//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// Locks over the slots' records ([`HostHeap::made_locks`]): one per slot
/// up to this many, a power of two, 256 at least. A slot's lock is a hash
/// of its index, fixed for the heap's lifetime, so every reader, writer,
/// eviction check and try-lock picks the same one. (At 64 by the index's
/// low bits, makings of unrelated slots on two recording threads met at one
/// lock often enough to be seen waiting: 187 waits in 14 s of play; by low
/// bits, runs of slots a multiple of the count apart, as threads' rows of
/// views lie, met at every slot.)
const STRIPES_MOST: usize = 16384;

/// The lock of slot `index` among `len` (a power of two): the index's
/// Fibonacci hash, which spreads runs and regular strides alike.
fn stripe(len: usize, index: u32) -> usize {
    (index.wrapping_mul(0x9E37_79B1) >> (32 - len.trailing_zeros())) as usize
}

#[repr(align(64))]
struct MadeStripe(Mutex<()>);

/// Compact tag for the null descriptor kind currently resident in a title slot
/// (`0` = non-null or texture-specific null, `1` = null CBV, `2` = null buffer
/// SRV, `3` = null typed buffer UAV of unsigned channels, `4` = default null
/// 2D SRV, `5` = null raw buffer UAV, `6` = null typed buffer UAV of float
/// channels).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV: u8 = 2;
const NULL_KIND_BUF_UAV: u8 = 3;
const NULL_KIND_DEFAULT_SRV: u8 = 4;
const NULL_KIND_BUF_UAV_RAW: u8 = 5;
const NULL_KIND_BUF_UAV_FLOAT: u8 = 6;

fn null_kind_for(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_SRV,
        View::Placed(true, resource, _) if resource[0] == 1 => null_kind_buf_uav(view),
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => null_kind_buf_uav(view),
        _ => NULL_KIND_OTHER,
    }
}

/// The null kind of a null unordered buffer view: a raw one, a typed one of
/// float channels and a typed one of unsigned channels are different nulls
/// (`null_uav_buffer_desc`).
fn null_kind_buf_uav(view: &View) -> u8 {
    if null_uav_buffer_raw(view) {
        NULL_KIND_BUF_UAV_RAW
    } else if null_uav_format(unordered_format(view)) == DXGI_FORMAT_R32_FLOAT {
        NULL_KIND_BUF_UAV_FLOAT
    } else {
        NULL_KIND_BUF_UAV
    }
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    /// `draw`'s buffer-view passes over this heap, one a frame, and the
    /// lists that leave the frame's to another list.
    pub(crate) pass: std::sync::Arc<crate::heappass::HeapPass>,
    cpu: usize,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Protected per slot by the heap's fixed stripe mapping
    /// so all 8 recording threads do not serialize on one global mutex.
    made_locks: Box<[MadeStripe]>,
    made: Box<[std::sync::atomic::AtomicU64]>,
    /// Per-slot null descriptor kind (protected by the same stripe)
    /// so repeated `By::Write` buffer views skip redundant `null_for` driver calls.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<ID3D12Resource>>>,
    /// Raw COM pointer shadow of `kept` (0 = none), updated under the slot's
    /// mutex so repeat `keep_shown`, `keeps`, `unmake_shown` and empty dynamic
    /// slot releases skip the slot mutex.
    kept_raw: Vec<std::sync::atomic::AtomicUsize>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset): a bit a slot, 64 to a word, so the search
    /// passes 64 taken slots at a step ([`free_run`]).
    next: Mutex<(u32, Vec<u64>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a taker needs, the search is not made.
    free: std::sync::atomic::AtomicU32,
    /// The shortest run that found no free slots since slots were last
    /// given back (changed under `next`'s lock; `u32::MAX`: none). Until
    /// something is given back the free runs only shrink, so a run of that
    /// length or longer is refused without the search, which walks the
    /// whole ring under the lock every taker needs ([`free_run`]).
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Shadow copy of `strides` in normal RAM so no-op writes skip touching
    /// write-combined GPU memory (avoiding PCIe WC buffer flushes on subsequent locks).
    strides_held: Box<[std::sync::atomic::AtomicU32]>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// buffer and mapping ([`Shifts`]). Every slot of the heap lies below
    /// that count.
    shifts: Option<(u64, std::sync::Arc<Shifts>)>,
    /// Title slots holding buffer views, a bit a slot. Such a view gets its
    /// host slot (and its memory a host copy) only when something reads it:
    /// a draw through a table, or [`HostHeap::buffer_slots`] for shaders
    /// that pick buffers from the whole heap. A slot's bit is changed by the
    /// slot's maker alone ([`HostHeap::note_buffer`]), in one step that
    /// leaves the word's other bits to their makers; no lock is taken.
    is_buffer: Box<[std::sync::atomic::AtomicU64]>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them, a bit a slot. A writer
    /// sets its bit in one step and the pass takes a word in one step, so a
    /// write is in the pass that takes it or stays for the next; the title's
    /// threads share no lock at their writes.
    changed: Box<[std::sync::atomic::AtomicU64]>,
    /// View heaps: the views of constants made once for every list
    /// ([`HostHeap::constants_once`]).
    constants: Mutex<ConstantsOnce>,
    /// View heaps: the views lists name, where a copy can read them ([`Shown`]).
    shown: Option<std::sync::Arc<Shown>>,
}

/// The title's views in the single and the staged slots of a view heap, made in a heap the
/// CPU reads and copied from there to their slots: a program's own descriptor table
/// (`larp_shader::emit::StaticView`) is copied together from them, and D3D12 reads no
/// descriptor back from a heap shaders see. (After LMB.)
///
/// A slot's view has one maker at a time and stands while a list may name the slot, as in the
/// visible heap.
pub(super) struct Shown {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// Where the visible heap has the first of these slots, that slot, and the step of both.
    visible: usize,
    base: u32,
    step: usize,
    /// What each slot shows: 0 for none of the title's views, else [`SHOWS`] with the bits of
    /// its kind.
    kinds: Box<[std::sync::atomic::AtomicU8]>,
}

const SHOWS: u8 = 1;
const SHOWS_UAV: u8 = 2;
const SHOWS_BUFFER: u8 = 4;

impl Shown {
    fn new(visible: usize, base: u32, step: u32, slots: u32) -> windows::core::Result<Option<Self>> {
        let Some(host) = host() else { return Ok(None) };
        // SAFETY: plain heap creation, and the start of the heap made.
        let (heap, cpu) = unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: slots,
                ..Default::default()
            })?;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            (heap, cpu)
        };
        let kinds = (0..slots).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Ok(Some(Self { _heap: heap, cpu, visible, base, step: step as usize, kinds }))
    }

    fn at(&self, index: u32) -> Option<usize> {
        index.checked_sub(self.base).map(|n| n as usize).filter(|&n| n < self.kinds.len())
    }

    /// Makes heap slot `index` show `view` by `make`, which makes a descriptor where it is
    /// told; what `make` gives. With none the slot stays as it is.
    pub(super) fn make<R>(
        &self,
        index: u32,
        view: &View,
        make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<R>,
    ) -> Option<R> {
        let n = self.at(index)?;
        let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + n * self.step };
        let made = make(from)?;
        // SAFETY: a slot of the visible heap, and the descriptor just made in a heap shaders
        // do not see.
        unsafe {
            host()?.device.CopyDescriptorsSimple(
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.visible + n * self.step },
                from,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let kind = match view {
            View::Shader(..) | View::Placed(false, ..) => SHOWS,
            View::Unordered(..) | View::Placed(true, ..) => SHOWS | SHOWS_UAV,
            _ => 0,
        };
        let buffer = if view.is_buffer() { SHOWS_BUFFER } else { 0 };
        self.kinds[n].store(if kind == 0 { 0 } else { kind | buffer }, std::sync::atomic::Ordering::Release);
        Some(made)
    }

    fn forget(&self, index: u32) {
        if let Some(n) = self.at(index) {
            self.kinds[n].store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Views of constants in a host buffer that outlives the lists made once
/// for all of them ([`HostHeap::constants_once`]): by the buffer, byte
/// offset and room, a pair of dynamic slots (a raw view of the bytes, the
/// slot keeping the buffer, and a constant buffer view of them behind), the
/// lists' states that hold it, and the frame it was last asked for in; and
/// the frame of the last sweep.
#[derive(Default)]
struct ConstantsOnce {
    by: crate::host::FastMap<(usize, u64, u64), ConstantsMade>,
    swept: u64,
}

struct ConstantsMade {
    slot: u32,
    users: u32,
    last: u64,
}

/// The most views [`ConstantsOnce`] keeps (two dynamic slots each, of
/// [`SINGLES`]: the lists take theirs from the same).
const CONSTANTS_MOST: usize = 4096;
/// Frames a view no list holds is kept for a later ask: one older goes at a
/// sweep, which runs at most once in that many frames, or once a frame
/// while the views are at their most.
const CONSTANTS_AGE: u64 = 16;

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table.
    Draw,
    /// The pass over the buffer views shaders pick by index
    /// (`crate::draw`'s `heap_buffers`), looking at the slot: as a draw
    /// makes it, but the slot is not named to the next pass
    /// ([`HostHeap::note_buffer`]).
    Pass,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// A buffer view's layout, from one read of its description; `None` if
/// `view` is not a buffer view:
///
/// - bytes per element, as the console's descriptor holds them for indexed
///   reads (structured: the stride; raw: 1, the index is the byte; typed:
///   the format's);
/// - what else the table of strides says of a typed buffer view of an
///   integer format (`larp_shader::emit::VIEW_INTEGER`, `VIEW_SIGNED`),
///   OR'ed into the stride; 0 for any other view. (VIctory 4243a96a, by
///   cool_fox 9a6c829d6.)
fn buffer_layout(view: &View) -> Option<(u32, u32)> {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (stride, raw, format) = view_elements(view)?;
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = match (stride, raw, format) {
        // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2,
        // R8G8B8A8, R16G16, R32, R8G8, R16, R8: UINT, then SINT.
        (0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62) => VIEW_INTEGER,
        (0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    Some((bytes, kind))
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// The dynamic slots of a view heap: single slots a list takes for a constant view or a view that is not
/// staged, the views of the scratch chunks that hold lists, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
const SINGLES: u32 = larp_shader::emit::SINGLE_SLOTS;

/// The dynamic slots of a view heap that are never handed out: the heap
/// view's, the constants' windows, the null constant buffer view behind
/// them (`larp_shader::emit::null_constants_slot`) and the typed null
/// buffer views (`larp_shader::emit::NULL_BUFFERS`).
const FIXED: u32 =
    larp_shader::emit::NULL_BUFFERS_PAST_HEAP_VIEW + larp_shader::emit::NULL_BUFFERS.len() as u32;
const _: () = assert!(FIXED <= SINGLES);

/// The windows of the heap view's constant buffer views
/// (`larp_shader::emit::CONSTANT_WINDOW`) that show all their 64 KiB in a
/// heap view of `len` bytes: window `k` shows bytes `[k, k + 2)` times the
/// window, and at most `CONSTANT_WINDOWS` have slots.
fn whole_windows(len: u64) -> u32 {
    let step = u64::from(larp_shader::emit::CONSTANT_WINDOW);
    (len / step).saturating_sub(1).min(u64::from(larp_shader::emit::CONSTANT_WINDOWS)) as u32
}

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = 1 << 18;

// Every host view heap holds 1,000,000 views, NVIDIA's limit for shader-visible view heaps:
// the title's slots, the null slot that ends them, which an index a shader computes into the
// heap past the title's reads (`larp_shader::emit::VIEW_TITLE_LIMIT`), the single slots, the
// staged views, and the null slot every view index at or past it reads (`VIEW_HEAP_LIMIT`).
const _: () = assert!(
    larp_shader::emit::VIEW_TITLE_LIMIT + 1 + SINGLES + STAGED == larp_shader::emit::VIEW_HEAP_LIMIT
);

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`larp_shader::emit::VIEW_HEAP_LIMIT`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it, which stopped the card in the draw of PS_DecorationBlend,
            // whose title heap has 128 samplers. The slots past the title's
            // hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => {
                    // SAFETY: a live heap; slots inside it.
                    unsafe {
                        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                        let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
                        let plain = D3D12_SAMPLER_DESC {
                            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            MaxLOD: f32::MAX,
                            MaxAnisotropy: 1,
                            ..Default::default()
                        };
                        for i in count..size {
                            host.device.CreateSampler(
                                &plain,
                                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step },
                            );
                        }
                    }
                    (heap, count, size)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = larp_shader::emit::VIEW_HEAP_LIMIT + 1;
            // The title's slots end where the translator clamps a computed index.
            let end = larp_shader::emit::VIEW_TITLE_LIMIT;
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let table = || {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let strides = table();
        let shifts = table()
            .map(|(buffer, gpu, data)| (gpu, std::sync::Arc::new(Shifts::new(buffer, data as *mut u32))));
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots, the staged views, null to the end.
        let (dynamic, dynamic_base) = if sampler {
            (0, count)
        } else {
            (SINGLES, larp_shader::emit::VIEW_TITLE_LIMIT + 1)
        };
        let slots_end = if sampler { count } else { dynamic_base + SINGLES + STAGED };
        let shown = if sampler {
            None
        } else {
            match Shown::new(cpu + dynamic_base as usize * step as usize, dynamic_base, step, SINGLES + STAGED) {
                Ok(shown) => shown.map(std::sync::Arc::new),
                Err(e) => {
                    tracing::warn!(error = %e, count, "host view heap: the heap its views are copied from is not made");
                    return None;
                }
            }
        };
        let h = HostHeap {
            heap,
            pass: Default::default(),
            cpu,
            gpu,
            step,
            count,
            dynamic,
            dynamic_base,
            sampler,
            heap_view: Default::default(),
            made_locks: (0..(count as usize).next_power_of_two().clamp(256, STRIPES_MOST))
                .map(|_| MadeStripe(Mutex::new(())))
                .collect(),
            made: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            null_kind: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU8::new(if sampler { NULL_KIND_OTHER } else { NULL_KIND_DEFAULT_SRV }))
                .collect(),
            kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
            kept_raw: (0..slots_end).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            // (A view heap's first dynamic slots are the heap view's, its
            // constant windows' and the null constants' for good: [`FIXED`],
            // `HostHeap::heap_view`.)
            next: Mutex::new((0, {
                // The first FIXED dynamic slots are taken for good.
                let mut taken = vec![0u64; (dynamic as usize).div_ceil(64)];
                for at in 0..(FIXED as usize).min(dynamic as usize) {
                    taken[at / 64] |= 1 << (at % 64);
                }
                taken
            })),
            free: std::sync::atomic::AtomicU32::new(dynamic.saturating_sub(FIXED)),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides_held: if strides.is_some() {
                let len = (count as usize).min(larp_shader::emit::SLOT_STRIDES_COUNT as usize);
                (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect()
            } else {
                Box::new([])
            },
            strides,
            shifts,
            is_buffer: (0..(count as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            changed: (0..(count as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            constants: Default::default(),
            shown,
        };
        // A sampler heap's slots past the title's keep the plain sampler made
        // above: only the title's are made null.
        if let Err(e) = h.fill_null(kind, if sampler { count } else { size }) {
            tracing::warn!(error = %e, "host descriptor heap: its slots not made null");
        }
        if !sampler {
            // The constants' windows and the null constants: null constant
            // buffer views until the heap view makes the windows it has
            // (`HostHeap::heap_view`), so that whatever a shader reads
            // through one of these slots is a constant buffer view.
            let first = larp_shader::emit::constant_window_slot();
            (first..=larp_shader::emit::null_constants_slot()).for_each(|slot| h.null_constants_at(slot));
            h.null_buffers();
            let shifts = h.shifts.as_ref().map(|s| s.1.clone());
            super::stage::use_region(&h.heap, h.cpu, h.step, dynamic_base + SINGLES, STAGED, shifts, h.shown.clone());
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block (of 65,536 slots, or `total` if that is
    /// fewer), the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        let block_slots = total.min(1 << 16);
        if block_slots == 0 {
            return Ok(());
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: block_slots,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < block_slots {
                let n = filled.min(block_slots - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = block_slots.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// Makes the null buffer views (`larp_shader::emit::NULL_BUFFERS`) in
    /// their slots past the null constant buffer view: what a buffer access
    /// through a title slot that holds no buffer view reads instead
    /// (`larp_shader::emit::null_buffer_slot`). The slots are never handed
    /// out.
    fn null_buffers(&self) {
        let first = self.dynamic_base + larp_shader::emit::NULL_BUFFERS_PAST_HEAP_VIEW;
        for (k, view) in larp_shader::emit::NULL_BUFFERS.into_iter().enumerate() {
            null_buffer_of(view, self.cpu(first + k as u32));
        }
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        let found = if enough { free_run(taken, self.dynamic as usize, *next as usize, n) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            return None;
        };
        take_run(taken, first, n);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.dynamic_base + first as u32)
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made or when the heap is
    /// not fed.
    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        let at = self.heap_offset(address, size)?;
        at.is_multiple_of(16).then(|| (at / 16) as u32)
    }

    /// [`Self::heap_view`] of a buffer view's bytes on any 4 bytes: the bits
    /// of a list's dword under `larp_shader::emit::BYTES_IN_HEAP`, its
    /// units of 16 bytes and in `BYTES_PLACE` its steps of 4 bytes into the
    /// first.
    pub(crate) fn heap_bytes(&self, address: u64, size: u32) -> Option<u32> {
        let at = self.heap_offset(address, size)?;
        let place = larp_shader::emit::BYTES_PLACE.trailing_zeros();
        at.is_multiple_of(4).then(|| (at / 16) as u32 | ((at % 16 / 4) as u32) << place)
    }

    /// The byte at which the `size` bytes at title address `address` begin
    /// in the heap view, if they lie in it ([`Self::heap_view`]).
    fn heap_offset(&self, address: u64, size: u32) -> Option<u64> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within =
            |start: u64, end: u64| (address >= start && address + u64::from(size) <= end).then(|| address - start);
        // (The end is stored last: with it, the start is there.)
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        // (Tried and not made.)
        if start == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        // The same bytes as constant buffer views, 64 KiB each from every
        // 32 KiB (`larp_shader::emit::CONSTANT_WINDOW`), before any list
        // names an offset: the windows that show all their 64 KiB
        // ([`Self::window_whole`]). The heap view's slot keeps the buffer.
        let window = larp_shader::emit::CONSTANT_WINDOW;
        for k in 0..whole_windows(len) {
            let at = u64::from(k) * u64::from(window);
            self.constants_at(larp_shader::emit::constant_window_slot() + k, &buffer, at, 2 * window);
        }
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// Whether the window of the heap view's constant buffer views that an
    /// offset of `units` (16 bytes each, as [`Self::heap_view`] gives it)
    /// lies in shows all its 64 KiB, so that every row a shader reads there
    /// through it (in the constants' first
    /// `larp_shader::emit::CONSTANT_WINDOW` bytes) is the raw view's row.
    /// False before the heap view is made.
    pub(crate) fn window_whole(&self, units: u32) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        let (range, _) = &self.heap_view;
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end == 0 || start == u64::MAX {
            return false;
        }
        let window = u64::from(units) * 16 / u64::from(larp_shader::emit::CONSTANT_WINDOW);
        window < u64::from(whole_windows(end - start))
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.0)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.1.buffer)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.1), index, shift);
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        let _stripe = self.made_locks[stripe(self.made_locks.len(), index)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let shows = self
            .kept_raw
            .get(index as usize)
            .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == texture.as_raw() as usize);
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            return false;
        }
        self.unmake(index);
        true
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        self.kept_raw
            .get(index as usize)
            .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) != 0)
    }

    /// Whether host slot `index` currently has a non-null made view recorded.
    pub(crate) fn is_made(&self, index: u32) -> bool {
        self.made
            .get(index as usize)
            .is_some_and(|k| k.load(std::sync::atomic::Ordering::Relaxed) != 0)
    }

    /// Whether title slot `index` is currently registered as a buffer slot.
    pub(crate) fn is_buffer_slot(&self, index: u32) -> bool {
        if self.sampler {
            return false;
        }
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        self.is_buffer
            .get(word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & bit != 0)
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, index: u32, f: impl FnOnce() -> R) -> R {
        let lock = &self.made_locks[stripe(self.made_locks.len(), index)].0;
        let _made = match lock.try_lock() {
            Ok(made) => made,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                lock.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        f()
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake(&self, index: u32) {
        let Some(slot) = self.made.get(index as usize) else {
            return;
        };
        let key = slot.swap(0, std::sync::atomic::Ordering::Relaxed);
        if key == 0 {
            return;
        }
        let stand_in = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => {
                self.null_kind[index as usize]
                    .store(null_kind_for(&view), std::sync::atomic::Ordering::Relaxed);
                neutral_for(&view, self.cpu(index))
            }
            None => {
                null_view(self.cpu(index));
                self.null_kind[index as usize]
                    .store(NULL_KIND_DEFAULT_SRV, std::sync::atomic::Ordering::Relaxed);
                None
            }
        };
        match stand_in {
            Some(texture) => self.keep_shown(index, texture),
            None => self.keep(index, None),
        }
    }

    /// The title slots that hold buffer views, in order.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let mut slots = Vec::new();
        for (word, bits) in self.is_buffer.iter().enumerate() {
            slots_of(word, bits.load(std::sync::atomic::Ordering::Relaxed), &mut slots);
        }
        slots
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call, in order.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut slots = Vec::new();
        for (word, bits) in self.changed.iter().enumerate() {
            // (Read first: most words name nothing, and a word only read
            // stays in every processor's cache.)
            if bits.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                slots_of(word, bits.swap(0, std::sync::atomic::Ordering::AcqRel), &mut slots);
            }
        }
        slots
    }

    /// Names title slot `index` to the next [`HostHeap::buffer_changes`].
    fn name_changed(&self, index: u32) {
        if let Some(bits) = self.changed.get((index as usize) >> 6) {
            bits.fetch_or(1u64 << (index & 63), std::sync::atomic::Ordering::Release);
        }
    }

    /// The title gave title slot `index` back to its view pool
    /// (`super::view_slot_freed`). When
    /// `queue_change` is true (i.e. `slotfree` is not active) and the slot
    /// holds a buffer view, the next [`HostHeap::buffer_changes`] gives it so
    /// the pass over heap buffers clears it; when `queue_change` is false,
    /// `slotfree` defers clearing until `view_slot_returning`.
    pub(crate) fn buffer_slot_freed(&self, index: u32, queue_change: bool) {
        if queue_change && self.is_buffer_slot(index) {
            self.name_changed(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all. Returns `true` if a new dword was written
    /// to the write-combined `t255` (`strides`) table.
    ///
    /// `tell`: the slot is named to the next pass over the heap's buffers
    /// ([`HostHeap::buffer_changes`]). Not when the pass itself makes the
    /// slot ([`By::Pass`]): it is looking at the slot then, and named again
    /// by its own look every slot the title wrote was looked at in two
    /// passes, the second finding what the first left.
    fn note_buffer(&self, index: u32, view: Option<&View>, tell: bool) -> bool {
        self.note_planned(index, self.stride_plan(index, view), tell)
    }

    /// What [`note_buffer`](Self::note_buffer) records for `view` at title
    /// slot `index`: the view's stride, the slot's dword of the `t255`
    /// (`strides`) table, and whether that dword is a new one to write.
    /// Asked under the slot's making lock, which the recording that follows
    /// is under too, so it is what that recording finds.
    fn stride_plan(&self, index: u32, view: Option<&View>) -> (Option<u32>, u32, bool) {
        if self.sampler {
            return (None, 0, false);
        }
        let layout = view.and_then(buffer_layout);
        // The stride, and in the bits above `VIEW_STRIDE_BITS` whether the
        // view is a typed one of an integer format (its d16 accesses move
        // bits); readers of the stride mask them off.
        let stride_val = stride_table_word(view, layout);
        let stride = layout.map(|(bytes, _)| bytes);
        let write_wc = self.strides.is_some()
            && index < larp_shader::emit::SLOT_STRIDES_COUNT
            && self
                .strides_held
                .get(index as usize)
                .is_none_or(|held| held.load(std::sync::atomic::Ordering::Relaxed) != stride_val);
        (stride, stride_val, write_wc)
    }

    /// [`note_buffer`](Self::note_buffer) with its [`stride_plan`](Self::stride_plan).
    fn note_planned(&self, index: u32, (stride, stride_val, write_wc): (Option<u32>, u32, bool), tell: bool) -> bool {
        if self.sampler {
            return false;
        }
        let mut wrote_wc = false;
        if write_wc && let Some((_, _, data)) = &self.strides {
            // (The slot's making lock is held: no other writer of its word.)
            if let Some(held) = self.strides_held.get(index as usize) {
                held.store(stride_val, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride_val) };
            wrote_wc = true;
        }
        let bit = 1u64 << (index & 63);
        // (Every title slot has its bit: the bits are as many as `made`.)
        let Some(bits) = self.is_buffer.get((index as usize) >> 6) else {
            return wrote_wc;
        };
        // The slot's bit is its maker's alone (the slot's making lock is
        // held), so what is read here stands until it is changed below; the
        // change is one step, which leaves the word's other bits as their
        // makers set them meanwhile.
        let was = bits.load(std::sync::atomic::Ordering::Relaxed) & bit != 0;
        match (stride.is_some(), was) {
            // No buffer view before or now: nothing to record, and no
            // write to a word the other slots' makers read.
            (false, false) => return wrote_wc,
            (true, false) => {
                bits.fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
            }
            (false, true) => {
                bits.fetch_and(!bit, std::sync::atomic::Ordering::Relaxed);
            }
            (true, true) => {}
        }
        if tell {
            self.name_changed(index);
        }
        wrote_wc
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let old = give_back(&self.next, &self.kept, &self.kept_raw, self.dynamic_base, self.dynamic, at, n, |given| {
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        });
        for old in old {
            crate::host::retire(old);
        }
    }

    /// Makes slot `index` read nothing: a null view matching the kind `was`
    /// previously held (or a null buffer view when `was_buffer` is set), or a
    /// plain sampler, keeping `null_kind` in sync with the written descriptor.
    fn make_null_was(&self, index: u32, was: u64, was_buffer: bool) {
        let kind = if self.sampler {
            self.null_sampler(index);
            NULL_KIND_OTHER
        } else if was != 0 && was != REMADE_AWAY {
            match view_at(was as u32, (was >> 32) as u32) {
                Some(old) => {
                    null_for(&old, self.cpu(index));
                    null_kind_for(&old)
                }
                None if was_buffer => {
                    null_buffer_view(self.cpu(index));
                    NULL_KIND_BUF_SRV
                }
                None => {
                    null_view(self.cpu(index));
                    NULL_KIND_DEFAULT_SRV
                }
            }
        } else if was_buffer {
            null_buffer_view(self.cpu(index));
            NULL_KIND_BUF_SRV
        } else {
            null_view(self.cpu(index));
            NULL_KIND_DEFAULT_SRV
        };
        if let Some(k) = self.null_kind.get(index as usize) {
            k.store(kind, std::sync::atomic::Ordering::Relaxed);
        }
        self.set_shift(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Makes slot `index` (a single slot of a list) from `view`, a null view if the host cannot: the host resource it
    /// shows, for the list to hold.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        // A sampler's record in a view heap is never made (`sampler_in_views`):
        // the null-view path below covers it.
        let kept = if !self.sampler && sampler_in_views(view) {
            None
        } else {
            self.show(index, view, |at| make(view, at))
        };
        if kept.is_none() {
            // (The host holds a stand-in for as long as it lives: the list
            // need not.)
            self.show(index, view, |at| Some(neutral_for(view, at)));
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        let kept = kept.map(|k| k.0);
        kept.flatten()
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        self.show(index, view, |at| Some(null_for(view, at)));
        self.set_shift(index, 0);
    }

    /// Makes slot `index` show `view` by `make`, where a list's own table can be copied from
    /// it ([`Shown`]).
    fn show<R>(
        &self,
        index: u32,
        view: &View,
        make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<R>,
    ) -> Option<R> {
        match &self.shown {
            Some(shown) => shown.make(index, view, make),
            None => make(self.cpu(index)),
        }
    }

    /// Where the title's view at slot `index` can be copied from, if one of the kind `view`
    /// takes is there (unordered or not, of a buffer or a texture).
    pub(crate) fn shown(&self, index: u32, view: &larp_shader::emit::StaticView) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let shown = self.shown.as_ref()?;
        let n = shown.at(index)?;
        let uav = if view.uav { SHOWS_UAV } else { 0 };
        let buffer = if view.shape >= SHAPE_TYPED_BUFFER { SHOWS_BUFFER } else { 0 };
        (shown.kinds[n].load(std::sync::atomic::Ordering::Acquire) == SHOWS | uav | buffer)
            .then(|| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shown.cpu + n * shown.step })
    }

    /// Makes slot `index` (a dynamic one) the null view of what `view` declares.
    pub(crate) fn null_static_at(&self, index: u32, view: &larp_shader::emit::StaticView) {
        let Some(host) = host() else { return };
        let at = self.cpu(index);
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            if view.uav {
                let desc = null_static_uav_desc(view);
                host.device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
            } else {
                let desc = null_static_srv_desc(view);
                host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at);
            }
        }
    }

    /// The shift of the view at slot `index` ([`HostHeap::set_shift`]).
    pub(crate) fn shift_at(&self, index: u32) -> u32 {
        let held = self.shifts.as_ref().and_then(|s| s.1.held.get(index as usize));
        held.map_or(0, |h| h.load(std::sync::atomic::Ordering::Relaxed).into())
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        use std::sync::atomic::Ordering::Release;
        use windows::core::Interface;
        let idx = index as usize;
        if let Some(slot) = self.kept.get(idx) {
            let raw = resource.as_ref().map_or(0, |r| r.as_raw() as usize);
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            let old = std::mem::replace(&mut *kept, resource);
            self.kept_raw[idx].store(raw, Release);
            drop(kept);
            // A running submission may still read the old resource through
            // this slot.
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        use windows::core::Interface;
        let idx = index as usize;
        let raw = resource.as_raw() as usize;
        if let Some(cell) = self.kept_raw.get(idx)
            && cell.load(Acquire) == raw
        {
            return;
        }
        if let Some(slot) = self.kept.get(idx) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            if kept.as_ref().is_some_and(|k| k.as_raw() == resource.as_raw()) {
                self.kept_raw[idx].store(raw, Release);
                return;
            }
            let old = kept.replace(resource.clone());
            self.kept_raw[idx].store(raw, Release);
            drop(kept);
            // As in `keep`.
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_view_at(index, buffer, offset, len);
        self.keep_shown(index, buffer);
    }

    /// The first of two dynamic slots that show `size` bytes of `buffer`
    /// from byte `offset` (on 256 bytes, with that room in it) as a list's
    /// single pair for a table's constant view does (a raw view, the slot
    /// keeping the buffer, and a constant buffer view behind), made once for
    /// every list that asks while one holds it or for [`CONSTANTS_AGE`]
    /// frames after: `buffer` must outlive the lists (a host copy's). The
    /// asking list's state holds it until it is cleared, after its
    /// submission has run ([`HostHeap::constants_done`]). None with
    /// [`CONSTANTS_MOST`] views held or no free slots.
    pub(crate) fn constants_once(&self, buffer: &ID3D12Resource, offset: u64, size: u32) -> Option<u32> {
        let room = u64::from(size).next_multiple_of(256);
        let key = (windows::core::Interface::as_raw(buffer) as usize, offset, room);
        let frame = crate::frame::current();
        let mut once = self.constants.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(made) = once.by.get_mut(&key) {
            made.users += 1;
            made.last = frame;
            return Some(made.slot);
        }
        let full = once.by.len() >= CONSTANTS_MOST;
        if (full && frame > once.swept) || frame >= once.swept + CONSTANTS_AGE {
            once.swept = frame;
            let mut gone = Vec::new();
            once.by.retain(|_, made| {
                let keep = made.users != 0 || made.last + CONSTANTS_AGE > frame;
                if !keep {
                    gone.push(made.slot);
                }
                keep
            });
            gone.iter().for_each(|&slot| self.release(slot, 2));
            if once.by.len() >= CONSTANTS_MOST {
                return None;
            }
        } else if full {
            return None;
        }
        let slot = self.dynamic(2)?;
        self.raw_at(slot, buffer, offset, room);
        self.constants_at(slot + 1, buffer, offset, size);
        once.by.insert(key, ConstantsMade { slot, users: 1, last: frame });
        Some(slot)
    }

    /// A list's state that held the view [`HostHeap::constants_once`]
    /// made of these bytes lets it go: its list has run, or will not.
    pub(crate) fn constants_done(&self, buffer: usize, offset: u64, size: u32) {
        let key = (buffer, offset, u64::from(size).next_multiple_of(256));
        let mut once = self.constants.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(made) = once.by.get_mut(&key) {
            made.users -= 1;
        }
    }

    /// [`Self::raw_at`] without the slot keeping `buffer`: for a caller that
    /// holds it itself for as long as the slot shows it (a list's state).
    pub(crate) fn raw_view_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        crate::byteviews::srv(&host.device, buffer, &desc, 4, self.cpu(index));
        self.set_shift(index, 0);
        if let Some(shown) = &self.shown {
            shown.forget(index);
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of `len`
    /// bytes of `buffer` from byte `offset`, on 256 bytes (`len` taken up
    /// to it, 64 KiB at most: [`constant_bytes`]). Whoever makes it keeps
    /// the buffer: it is the one the raw view in the slot before shows
    /// ([`Self::raw_at`]), or the heap view's.
    pub(crate) fn constants_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            // SAFETY: a live buffer.
            BufferLocation: unsafe { buffer.GetGPUVirtualAddress() } + offset,
            SizeInBytes: constant_bytes(len),
        };
        // SAFETY: a slot of our heap; the range lies in the buffer.
        unsafe { host.device.CreateConstantBufferView(Some(&desc), self.cpu(index)) };
    }

    /// Makes slot `index` a null constant buffer view (it reads zeros).
    pub(crate) fn null_constants_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
        // SAFETY: a slot of our heap; a zero location makes a null view.
        unsafe { host.device.CreateConstantBufferView(Some(&desc), self.cpu(index)) };
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.set_shift(index, 0);
        if let Some(shown) = &self.shown {
            shown.forget(index);
        }
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            );
        };
        self.set_shift(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        let _ = self.make_from(index, handle, by, true, &mut None);
    }

    /// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Whether slot `index` was last made from the record the title has at
    /// `handle`, an entry of the views table, read without the lock over
    /// `made`. In a sampler heap that is a slot [`HostHeap::mirror`] would
    /// leave as it is: a sampler's entry names no resource and is never
    /// freed, so its generation does not change.
    pub(crate) fn sampler_made(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        let [tag, i, generation] = super::read_record::<3>(handle);
        tag == VIEW_TAG
            && generation >> super::KIND_SHIFT == 0
            && self.made[index as usize].load(std::sync::atomic::Ordering::Relaxed)
                == u64::from(generation) << 32 | u64::from(i)
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`]), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, false, &mut None)
    }

    /// [`HostHeap::mirror_by`] for the pass over the buffer views shaders
    /// pick by index ([`By::Pass`]), with the table entry the record names
    /// from the same read of it, if it names one: a view of a resource
    /// object, which that resource's release ends (`super::forget`); a view
    /// its record holds whole is of no resource object. The entry is known
    /// only when a view is returned.
    pub(crate) fn mirror_pass(&self, index: u32, handle: u64) -> (Option<View>, Option<u32>) {
        let mut entry = None;
        let view = self.make_from(index, handle, By::Pass, false, &mut entry);
        (view, entry)
    }

    /// [`HostHeap::mirror_by`]; `again`: the record is taken for changed
    /// whether it is or not ([`HostHeap::remake`]). `entry` is set to the
    /// table entry the record names ([`HostHeap::mirror_pass`]) once it is
    /// read.
    ///
    /// The record is read under the lock over `made` and judged under it
    /// to the end: a making that read it before the lock could make the
    /// slot from a record older than the one a making on another thread
    /// made it from meanwhile, and the layer's writes of a record the
    /// slot's own (`super::event_record`) are made under it.
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    fn make_from(&self, index: u32, handle: u64, by: By, again: bool, entry: &mut Option<u32>) -> Option<View> {
        let for_draw = matches!(by, By::Draw | By::Pass);
        let tell = by != By::Pass;
        if index >= self.count {
            return None;
        }
        let stripe = &self.made_locks[stripe(self.made_locks.len(), index)].0;
        let _made_guard = stripe.lock().unwrap_or_else(|e| e.into_inner());
        let prev_made = self.made[index as usize].load(std::sync::atomic::Ordering::Relaxed);
        let [tag, i, generation] = super::read_record::<3>(handle);
        *entry = (tag == VIEW_TAG && generation >> super::KIND_SHIFT == 0).then_some(i);
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || prev_made != current) && crate::texevents::freed_held(handle, view.as_ref()) {
            return view;
        }
        // Keep freed buffer and non-registry slots showing their valid host
        // descriptor, kept resource, and stride entry while waiting in
        // `slotfree` for in-flight GPU submissions to finish.
        if view.is_none() && crate::slotfree::waits(handle) {
            return None;
        }
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if prev_made != 0 {
                let was_buffer = self.is_buffer_slot(index);
                self.made[index as usize].store(0, std::sync::atomic::Ordering::Relaxed);
                // Clear t255[index] and flush write-combined stores before
                // replacing the descriptor so a shader checking the stride
                // table cannot observe a null write ahead of t255 == 0.
                publish_slot_transition(
                    false,
                    || self.note_buffer(index, None, tell),
                    wc_store_fence,
                    || self.make_null_was(index, prev_made, was_buffer),
                );
                crate::texevents::not_shown(handle);
            } else {
                if (for_draw || by == By::Drain) && self.note_buffer(index, None, tell) {
                    // Left for later and stale since (or returning from
                    // `slotfree`): flush the cleared t255 entry out of WC
                    // buffers before the slot is reused.
                    wc_store_fence();
                }
                if !for_draw {
                    // (A slot made null meanwhile whose record names no view now:
                    // a hold of it is over; the title's write ends it, not a bind.)
                    crate::texevents::not_held(handle);
                }
            }
            return None;
        };
        if !again && prev_made == key {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw {
                crate::texevents::record_as_made(handle);
            }
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = crate::texevents::takes(&view);
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            if event {
                match crate::texevents::hold(handle, key, &view) {
                    crate::texevents::Hold::Keep => {
                        // Made again and kept: the slot shows what it was
                        // made of from this record, which names another
                        // texture now; the making that ends the hold makes
                        // it ([`REMADE_AWAY`]).
                        if again && prev_made == key {
                            self.made[index as usize].store(REMADE_AWAY, std::sync::atomic::Ordering::Relaxed);
                        }
                        return Some(view);
                    }
                    crate::texevents::Hold::Make(found) => judged = Some(found),
                }
            } else {
                // A record that is not the registry's (a buffer view, a
                // structure view, another texture's): the slot shows no
                // texture of the registry from here on, and a hold of it
                // is over. (A buffer view in a slot made from nothing, as
                // buffer views written are, showed no texture: the registry
                // is not asked.)
                if view.is_buffer() && prev_made == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture gets its copy (`super::make_waiting`), or
            // here when a draw reads the slot through a table. One the
            // title fills and has stated written does not wait: the copy
            // is made here, and its making queues its fill from the
            // statement ahead of the next submission's lists
            // (`crate::texevents` `object_made`); until then the copy holds
            // the zeros a null slot reads. Not inside a submission's drain,
            // whose lists that fill would be sent behind: there the slot
            // waits and the next submission makes copy and slot
            // (`super::stated_late`).
            let waiting = if for_draw { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    super::stated_late(texture);
                }
                by == By::Drain
            });
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
                // A statement recorded between the question above and the
                // slot's waiting found no slot to make the copy for
                // (`crate::texevents` `feed`): asked again now that the
                // slot waits, and the next submission makes the copy.
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    super::stated_late(texture);
                }
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // A buffer view made at its first draw: its copy made ahead.
            if later && view.is_buffer() && let Some((address, len)) = ahead_range(&view) {
                crate::bufahead::written(address, len);
            }
            // Order write-combined `t255` (`strides`) updates against descriptor
            // heap and `t253` (`shifts`) updates with a hardware WC store fence
            // (`wc_store_fence`): unpublishing clears `t255` and flushes WC
            // buffers before overwriting with a non-buffer descriptor; publishing
            // writes the descriptor and shift, flushes WC buffers, then writes
            // the non-zero stride or `SLOT_STRIDE_CBV` sentinel.
            // (With no new stride to write, the fence orders nothing: the
            // unlock of the making lock drains the buffers.)
            let plan = self.stride_plan(index, Some(&view));
            let publishes_stride = plan.0.is_some() || matches!(view, View::Constant(..));
            publish_slot_transition(
                publishes_stride,
                || self.note_planned(index, plan, tell),
                || {
                    if plan.2 {
                        wc_store_fence();
                    }
                },
                || {
                    self.made[index as usize].store(if later { 0 } else { key }, std::sync::atomic::Ordering::Relaxed);
                    // With the bytes a raw buffer view begins early by.
                    let kept = if later {
                        None
                    } else if let Some(title) = super::structure_address(&view) {
                        // A structure view: the host top level at its address
                        // (`crate::rt`, programs that pick it from the heap), its
                        // shift the mark those programs trace only a slot with.
                        crate::rt::show(handle, title, self.cpu(index))
                            .map(|k| (Some(k), larp_shader::emit::SHIFT_STRUCTURE))
                    } else if let Some(found) = judged {
                        // A placed texture of the registry (every such record was
                        // judged above): the texture `crate::texevents::hold` found
                        // for it, under which it noted the slot in the same step,
                        // so a mip handle's exchange or a release after the
                        // judgement finds the slot and acts on it once this making
                        // lets the lock go.
                        let event = make_event_found(self.cpu(index), found.take());
                        // No entry for it yet: the slot reads null and is not
                        // counted made, so the record's event, which writes
                        // the same words, makes it. (Or the texture could not
                        // be shown.) It shows nothing of the registry.
                        if event.is_none() {
                            self.made[index as usize].store(0, std::sync::atomic::Ordering::Relaxed);
                            crate::texevents::unshown(handle);
                        }
                        event.map(|(kept, _)| (kept, 0))
                    } else if !self.sampler && sampler_in_views(&view) {
                        None
                    } else {
                        make(&view, self.cpu(index))
                    };
                    let mut skip_keep_none = false;
                    let mut stand_in = None;
                    if kept.is_none() && !self.sampler {
                        let wanted = null_kind_for(&view);
                        if prev_made == 0
                            && wanted != NULL_KIND_OTHER
                            && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Relaxed) == wanted
                        {
                            skip_keep_none = true;
                        } else {
                            stand_in = neutral_for(&view, self.cpu(index));
                            self.null_kind[index as usize].store(wanted, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else if kept.is_some() {
                        self.null_kind[index as usize].store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
                    let kept = kept.map(|k| k.0);
                    if !skip_keep_none {
                        match (kept.flatten(), stand_in) {
                            (None, Some(texture)) => self.keep_shown(index, texture),
                            (kept, _) => self.keep(index, kept),
                        }
                    }
                },
            );
        }
        Some(view)
    }

}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
/// The title memory a buffer view's copy is made for
/// (`crate::bufahead`): a constant view's bytes, a resource view's
/// buffer's with no host resource of its own, a placed buffer view's.
fn ahead_range(view: &View) -> Option<(u64, u64)> {
    match view {
        &View::Constant(address, size) => Some((address, u64::from(size))),
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let r = *r as crate::object::This;
            if crate::resource::host_resource(r).is_some() {
                return None;
            }
            crate::resource::buffer_bytes(r).map(|(data, len)| (data as u64, len))
        }
        View::Placed(_, resource, _) if resource[0] == 1 => buffer_extent(view),
        _ => None,
    }
}

pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    extent_of(view, || buffer_range(view))
}

/// [`buffer_extent`] of `view`, whose [`buffer_range`] `range` gives.
fn extent_of(view: &View, range: impl FnOnce() -> Option<(u64, u64)>) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = range().map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len));
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(crate::shadow::Found, u64, u64)> {
    buffer_copy_by(view).map(|(copy, _)| copy)
}

/// [`buffer_copy`], with the title range (address, bytes) the copy was
/// found by: the whole buffer, or the range the view reads.
pub(crate) fn buffer_copy_by(view: &View) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    buffer_copy_watched(view)?.0
}

/// The host copy as [`buffer_copy_by`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    let extent = extent_of(view, || Some((address, len)));
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::found(base, width)
    {
        return Some((Some(((shadow, address, len), (base, width))), watch));
    }
    let found = crate::shadow::found(address, len).map(|shadow| ((shadow, address, len), (address, len)));
    Some((found, watch))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, their buffer and its mapping, and what each of them
/// holds, in memory of ours. The buffer, and so the mapping, lives as long
/// as the last holder of the table (the heap, the staged views' region).
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts {
    buffer: ID3D12Resource,
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    held: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: the mapping stands while the table holds its buffer; a slot's
// dword has one writer at a time ([`write_shift`]); D3D12 objects are
// free-threaded.
unsafe impl Send for Shifts {}
// SAFETY: as above.
unsafe impl Sync for Shifts {}

impl Shifts {
    /// Over the table of `buffer`, mapped at `card`: `SLOT_STRIDES_COUNT`
    /// dwords of zero.
    fn new(buffer: ID3D12Resource, card: *mut u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self { buffer, card, held }
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(super) fn write_shift(shifts: Option<&Shifts>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    if same {
        return;
    }
    held.store(shift as u8, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    uav: bool,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
        && (raw || stride > 0 || {
            let required = if uav {
                D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
            } else {
                D3D12_FORMAT_SUPPORT1_BUFFER
            };
            buffer_format_support(format).0 & required.0 == required.0
        })
}

fn buffer_srv_view_ok(format: DXGI_FORMAT, buffer: &D3D12_BUFFER_SRV, width: u64) -> bool {
    buffer_view_ok(
        format,
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
        width,
        false,
    )
}

fn buffer_uav_view_ok(format: DXGI_FORMAT, buffer: &D3D12_BUFFER_UAV, width: u64) -> bool {
    buffer_view_ok(
        format,
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
        buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
        width,
        true,
    )
}

/// Typed buffer views need the device's format support as well as a legal
/// byte range. An element size alone does not imply buffer support.
fn buffer_format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    // All formats whose size `resource::element` knows fit here. Each is
    // queried once for the process's host device, with no lock afterwards.
    static FORMATS: [std::sync::OnceLock<D3D12_FORMAT_SUPPORT1>; 256] =
        [const { std::sync::OnceLock::new() }; 256];
    let Some(slot) = FORMATS.get(format.0 as usize) else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    if let Some(&cached) = slot.get() {
        return cached;
    }
    let Some(host) = host() else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    *slot.get_or_init(|| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: a plain query into our own structure.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if asked.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    })
}

/// Bytes a buffer view without a raw window (a typed view, mostly) reaches
/// past the last element the title gave it, within its host copy
/// ([`elements_inside`] still bounds it there; owned copies are whole
/// 64 KiB). The console does not stop a typed access at the view's last
/// element: `CS_GenerateRayCoords` (022eb4531da1421b) appends 80 x 46
/// ray-tile blocks to a two-class list of 80 x 45 entries a class, and the
/// classified reconstructions (d9978c76c746d809, 982f3cccd5c04294) read them
/// back by group. When every block is one class (open sky), 80 entries land
/// past the view. Dropped on the host (and read back as zeros), their blocks
/// were never rebuilt and kept the fog and clouds of two frames before:
/// squares in the sky while the camera turns.
const VIEW_SLACK: u64 = 4096;

/// `count` elements of `element` bytes, and [`VIEW_SLACK`] bytes more.
fn with_slack(count: u32, element: u64) -> u32 {
    if element == 0 || count == 0 {
        return count;
    }
    count.saturating_add(u32::try_from(VIEW_SLACK / element).unwrap_or(0))
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`larp-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32)> {
    let shadow = crate::shadow::found(address, len)?;
    buffer_srv_of(&shadow, address, desc, at)
}

/// [`buffer_srv`] on `shadow`, the copy found for the buffer.
fn buffer_srv_of(
    shadow: &crate::shadow::Shadow,
    address: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32)> {
    let (on_grid, shift) = buffer_srv_on(shadow, address, desc, at)?;
    Some((Some(on_grid.unwrap_or_else(|| shadow.buffer.clone())), shift))
}

/// The bytes the view `resource`, `desc` reads (a placed shader view of a
/// buffer), their address and length, if the title describes it as raw or
/// structured and its buffer and they lie in the graphics heap fed in the
/// card's memory (`crate::heapfeed`).
///
/// Every title buffer that lies in the fed heap answers with the fed heap's
/// one copy (`crate::shadow`'s lookup: a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run. The other
/// classes a lookup answers first lie in other reservations of the title's
/// (buffer objects and taken buffers in the write-combined and coherent
/// heaps, the alias pool, the pager's window), and the heap's own title
/// buffer, registered over all of it, holds the view's buffer. So the bytes
/// such a view reads are that copy's, at their place in it, whatever the
/// title registers or releases meanwhile: a list names them by their place
/// in the heap view (`larp_shader::emit::BYTES_IN_HEAP`, `crate::draw`)
/// with no view made and no lookup, and no change can meet them.
///
/// Typed views are left to [`make`]: a shader reads them through a typed
/// handle. The views the title makes at every draw are the raw ones of a
/// table's fill; its
/// address binders' are raw, structured or typed as their caller says.
pub(super) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Option<(u64, u32)> {
    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
    let desc_host = srv_desc(words);
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc_host.Anonymous.Buffer };
    // As `buffer_srv_on` tells the untyped views it makes raw (`raw_window`).
    let raw = desc_host.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let structured = desc_host.Format == DXGI_FORMAT_UNKNOWN && b.StructureByteStride > 0;
    if !raw && !structured {
        return None;
    }
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let element = element_size(&desc_host);
    let read = base.checked_add(b.FirstElement.saturating_mul(element)).unwrap_or(u64::MAX);
    let bytes = u64::from(b.NumElements) * element;
    match u32::try_from(bytes) {
        Ok(len)
            if len > 0
                && crate::heapfeed::copy_holding(base, width.max(1)).is_some()
                && crate::heapfeed::holds(read, bytes) =>
        {
            Some((read, len))
        }
        _ => None,
    }
}

/// [`buffer_srv`] on `shadow`, the copy of the title buffer `[address,
/// address + len)`: the buffer of the host's on the element grid it was
/// made on instead of the copy's own (a typed view off the copy's elements,
/// `crate::shadow::Shadow::on_element`), and the bytes its raw view begins
/// early by.
fn buffer_srv_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Option<ID3D12Resource>, u32)> {
    let offset = shadow.offset(address);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && structured.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let element = match () {
        () if title_raw => 4,
        () if desc.Format == DXGI_FORMAT_UNKNOWN => structured.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, structured.FirstElement, structured.NumElements, element);
    if let Some((first, count, _)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let shift = window.map_or(0, |w| w.2);
    // A typed view of a typeless format: in its float format, if it has one
    // for shaders (`typeless_as_float`).
    // SAFETY: a buffer view's union member.
    let typed = window.is_none() && {
        let b = unsafe { desc.Anonymous.Buffer };
        b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
    };
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    // The host buffer the view is made on: the copy, or for a typed view
    // not on an element of it, a buffer of the same bytes on the element's
    // grid where the copy has one (`Shadow::on_element`: title memory in
    // place, the fed heap), with its bytes.
    let mut on_grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            let grid = (element > 0).then(|| shadow.on_element(address, element)).flatten();
            let Some((grid, at, bytes)) = grid else {
                return None;
            };
            start = at;
            on_grid = Some((grid, bytes));
        }
        buffer.FirstElement += start / element;
    }
    let width = on_grid.as_ref().map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (count, stride) = (buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if count == 0 {
        return None;
    }
    if !buffer_srv_view_ok(desc.Format, buffer, width) {
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    let on_grid = on_grid.map(|g| g.0);
    // The bytes of an element, as `buffer_view_ok` took them.
    let bytes = match () {
        () if raw => 4,
        () if stride > 0 => u64::from(stride),
        () => crate::resource::element(desc.Format.0 as u32).map_or(0, |e| e.0),
    };
    crate::byteviews::srv(&host.device, on_grid.as_ref().unwrap_or(&shadow.buffer), &desc, bytes, at);
    Some((on_grid, shift))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32)> {
    // Shaders may write through it: a buffer object of the uploaded class
    // there leaves it now, so the view shows the copy later readers find
    // (`crate::bufobj::shader_writable`).
    crate::bufobj::shader_writable(address as usize, len as usize);
    let shadow = crate::shadow::found(address, len)?;
    buffer_uav_of(&shadow, address, desc, at)
}

/// [`buffer_uav`] on `shadow`, the copy found for the buffer.
fn buffer_uav_of(
    shadow: &crate::shadow::Shadow,
    address: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32)> {
    let flags = shadow.host_shape().1;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        return None;
    }
    let format = desc.Format;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let title_raw = format == DXGI_FORMAT_R32_TYPELESS && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    let untyped = match () {
        () if title_raw => 4,
        () if format == DXGI_FORMAT_UNKNOWN => buffer.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
    let shift = window.map_or(0, |w| w.2);
    if let Some((first, count, _)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let count = buffer.NumElements;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if count == 0 {
        return None;
    }
    if !buffer_uav_view_ok(desc.Format, buffer, width) {
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    Some((Some(shadow.buffer.clone()), shift))
}

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (a dispatch of CS_MinMaxDilate5x5 with seven unordered
/// access views of two 128x512 textures did).
pub(crate) fn in_texture(texture: &ID3D12Resource, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    let dimension = words[1];
    if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        match dimension {
            // Texture1D, Texture2D, Texture3D, a cube.
            2 | 4 | 8 | 9 => within(words[at], words[at + 1], mips),
            // Texture1D and Texture2D arrays.
            3 | 5 => within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth),
            _ => true,
        }
    }
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Whether the host supports typed unordered access views in `format`.
/// Asked once per format: the answers of formats below 256 (every DXGI
/// format) are kept in `KNOWN` (0 not asked yet, 1 no, 2 yes).
fn typed_store(format: u32) -> bool {
    static KNOWN: [std::sync::atomic::AtomicU8; 256] = [const { std::sync::atomic::AtomicU8::new(0) }; 256];
    static OTHERS: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let ask = || {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT(format as i32),
            ..Default::default()
        };
        host().is_some_and(|h| {
            // SAFETY: a plain query into a struct of its size.
            unsafe {
                h.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            }
            .is_ok()
                && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        })
    };
    let Some(known) = KNOWN.get(format as usize) else {
        let mut others = OTHERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, ok)) = others.iter().find(|(f, _)| *f == format) {
            return ok;
        }
        let ok = ask();
        others.push((format, ok));
        return ok;
    };
    match known.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // (Two threads that ask at once get the same answer.)
            let ok = ask();
            known.store(if ok { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            ok
        }
    }
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
fn stores(format: u32, unordered: bool) -> bool {
    if !unordered || typed_store(format) {
        return true;
    }
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// A sampler's record in a heap of views: the title's view heap lies in
/// its frame allocator memory, so a slot can hold a sampler record left
/// from earlier use. D3D12 allows `CreateSampler` only in a sampler heap;
/// elsewhere a driver may write over a CPU descriptor entry in a
/// GPU-invisible heap, and the later copy faults. A sampler is never read
/// through a view-heap slot, so give a null view there instead.
/// Ported from ReVIctory c8e29fa (staticman256, 2026-12-03,
/// victory-gpu/src/descriptor/host.rs).
fn sampler_in_views(view: &View) -> bool {
    matches!(view, View::Sampler(_) | View::ConsoleSampler(_))
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `None` if it cannot.
pub(super) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<(Kept, u32)> {
    make_with(view, at, true, None)
}

/// The copy a placed buffer view's host view was made on, and the title
/// memory (address, bytes) it was found by: the whole buffer the view is of
/// ([`buffer_extent`]).
pub(super) type MadeOn = (crate::shadow::Found, (u64, u64));

/// [`make`], which leaves in `on` the copy it made a placed buffer view on
/// (nothing for any other view): [`buffer_copy_on`] resolves the view from
/// it with no second lookup.
pub(super) fn make_noting(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    on: &mut Option<MadeOn>,
) -> Option<(Kept, u32)> {
    make_with(view, at, true, Some(on))
}

/// [`buffer_copy_by`] of `view`, whose host view [`make_noting`] has just
/// made, leaving `on`. With a copy in `on` that is the answer wherever
/// [`buffer_copy_by`] would look the same memory up again (the view begins
/// inside its buffer, as all but the console's lax ones do): one lookup a
/// view where there were two, and the copy named is the one the slot shows
/// even if the table changed between them (a change after the making's
/// stamp is met as before).
pub(super) fn buffer_copy_on(
    view: &View,
    on: Option<MadeOn>,
) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    let Some((shadow, (base, width))) = on else {
        return buffer_copy_by(view);
    };
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if address >= base && address - base < width.max(1) {
        return Some(((shadow, address, len), (base, width)));
    }
    crate::shadow::found(address, len).map(|shadow| ((shadow, address, len), (address, len)))
}

/// Builds a non-shader-visible unordered access view at `cpu_at` for
/// `ClearUnorderedAccessView*` without registering `cpu_at` in `crate::shows`,
/// returning the resolved host resource when `view` is a valid UAV.
pub(crate) fn make_uav(view: &View, cpu_at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) || crate::texevents::takes(view) {
        return None;
    }
    make_with(view, cpu_at, false, None).and_then(|(kept, _)| kept)
}

fn make_with(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    track_shows: bool,
    on: Option<&mut Option<MadeOn>>,
) -> Option<(Kept, u32)> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some((Some(shadow.buffer.clone()), 0))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false, copy.casts()) {
                    return None;
                }
                if let Some(d) = &desc
                    && !in_texture(texture, &view_words(d), 4, false)
                {
                    return None;
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some((Some(texture.clone()), 0))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
                return None;
            }
            if let Some(d) = &desc
                && !in_texture(texture, &view_words(d), 2, true)
            {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some((Some(texture.clone()), 0))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let mut desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            crate::sampler::world(&mut desc);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return make_event(view, at).map(|(kept, _)| (kept, 0));
            }
            if let Some(view) = placed_texture_with(view) {
                let made = make_with(&view, at, track_shows, None);
                return made;
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                return None;
            }
            // The resource description's width, after the alignment, cut
            // to the buffer it pads ([`buffer_extent`]).
            let (address, len) = buffer_extent(view)?;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                crate::bufobj::shader_writable(address as usize, len as usize);
            }
            let shadow = crate::shadow::found(address, len)?;
            let made = if *unordered {
                buffer_uav_of(&shadow, address, uav_desc(words), at)
            } else {
                buffer_srv_of(&shadow, address, srv_desc(words), at)
            }?;
            if let Some(on) = on {
                *on = Some((shadow, (address, len)));
            }
            Some(made)
        }
    }
}

/// The host view of a placed texture of `crate::texevents`: of its entry's
/// texture, with the view's levels moved to those it holds; with the entry's
/// texture. `None` (a null view): no entry of the view's description at its
/// address, or a view the host refuses.
fn make_event(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    make_event_found(at, crate::texevents::lookup(view))
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making: what
/// `crate::texevents::hold` judged).
fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok(found) => found,
        Err(_miss) => {
            return None;
        }
    };
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture() else {
        return None;
    };
    let create = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
        let mut desc = srv_desc(&words);
        if !fits(texture, Some(&mut desc.Format), false, &[]) || !in_texture(texture, &view_words(&desc), 4, false) {
            return false;
        }
        // SAFETY: a live texture and a slot of a heap of ours.
        unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
        true
    };
    let made = TOGETHER.with_borrow_mut(|together| match together {
        Some(together) => together.view(&host.device, texture, &words, &hosted, at, create),
        None => create(at),
    });
    if !made {
        return None;
    }
    Some((Some(texture.clone()), hosted))
}

/// The most views [`Together`] keeps.
const TOGETHER_MOST: u32 = 256;

/// The views of placed textures made on this thread while it makes slots
/// again together ([`remade_together`]), by texture and view words, in a
/// CPU-only heap of ours (the thread's, kept): the slots that show one mip
/// handle mostly ask for the same view of the same texture, made once and
/// copied to each. Each holds its entry, so its texture's address names no
/// other texture meanwhile.
#[derive(Default)]
struct Together {
    /// The heap's first slot and the step between slots.
    heap: Option<(ID3D12DescriptorHeap, usize, usize)>,
    made: crate::host::FastMap<(usize, [u32; 10]), (usize, std::sync::Arc<crate::texevents::Hosted>)>,
}

thread_local! {
    /// [`Together`], while this thread makes slots again together.
    static TOGETHER: std::cell::RefCell<Option<Together>> = const { std::cell::RefCell::new(None) };
    /// [`Together`] between them: its heap kept, its views let go.
    static TOGETHER_SPARE: std::cell::Cell<Option<Together>> = const { std::cell::Cell::new(None) };
}

impl Together {
    /// The view `words` of `texture` at `at`: copied from the one made
    /// before, or made by `create` in the heap and copied (made at `at`
    /// directly where the heap is full or could not be made). Whether there
    /// is a view; one refused is not kept.
    fn view(
        &mut self,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        words: &[u32; 10],
        hosted: &std::sync::Arc<crate::texevents::Hosted>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
        create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> bool,
    ) -> bool {
        use windows::core::Interface;
        let key = (texture.as_raw() as usize, *words);
        let from = match self.made.get(&key) {
            Some(&(from, _)) => from,
            None => {
                let next = self.made.len() as u32;
                if next >= TOGETHER_MOST {
                    return create(at);
                }
                if self.heap.is_none() {
                    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
                    let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: TOGETHER_MOST, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 };
                    // SAFETY: a CPU-only heap of this thread's alone, which no title slot or staged write names.
                    self.heap = unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc) }.ok().map(|heap| {
                        // SAFETY: a live heap.
                        let (first, step) = unsafe { (heap.GetCPUDescriptorHandleForHeapStart().ptr, device.GetDescriptorHandleIncrementSize(kind)) };
                        (heap, first, step as usize)
                    });
                }
                let Some((_, first, step)) = &self.heap else {
                    return create(at);
                };
                let from = first + next as usize * step;
                if !create(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from }) {
                    return false;
                }
                self.made.insert(key, (from, hosted.clone()));
                from
            }
        };
        // SAFETY: a slot of a heap of ours, and one of the CPU-only heap this thread alone writes.
        unsafe { device.CopyDescriptorsSimple(1, at, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        true
    }
}

/// Runs `make` with the views of placed textures it makes on this thread
/// made once each and copied to the slots that show the same one
/// ([`Together`]; a drain's slots made again, `crate::host`'s `make_slots`).
/// The title can write a slot of its own again once its making lets the
/// slot's lock go, so views are copied only from the heap of this thread's,
/// never from a slot made before.
pub(crate) fn remade_together(make: impl FnOnce()) {
    let together = TOGETHER_SPARE.take().unwrap_or_default();
    TOGETHER.set(Some(together));
    make();
    if let Some(mut together) = TOGETHER.take() {
        together.made.clear();
        TOGETHER_SPARE.set(Some(together));
    }
}

/// Builds the 10-dword `D3D12_UNORDERED_ACCESS_VIEW_DESC` words for a placed
/// 1D, 2D, or 3D texture UAV, inheriting format/dimension from `resource` when
/// omitted in `desc` and rejecting buffers or mismatched dimensions.
pub(crate) fn placed_uav_desc_words(resource: &[u32; 14], desc: &[u32; 16]) -> Option<[u32; 10]> {
    const BUFFER: u32 = 1;
    if resource[0] == BUFFER {
        return None;
    }
    let mut words: [u32; 10] = desc[..10].try_into().ok()?;
    if words[0] == 0 {
        words[0] = resource[8];
    }
    let depth_or_array = (resource[7] & 0xffff).max(1);
    let set_1d_or_2d = |words: &mut [u32; 10], single: u32, array: u32| -> bool {
        if words[1] == 0 {
            if depth_or_array > 1 {
                words[1] = array;
                words[3] = 0;
                words[4] = depth_or_array;
            } else {
                words[1] = single;
            }
            true
        } else {
            words[1] == single || words[1] == array
        }
    };
    match resource[0] {
        2 if set_1d_or_2d(
            &mut words,
            D3D12_UAV_DIMENSION_TEXTURE1D.0 as u32,
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY.0 as u32,
        ) => {}
        3 if set_1d_or_2d(
            &mut words,
            D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32,
        ) => {}
        4 => {
            let mip_depth = (depth_or_array >> words[2].min(31)).max(1);
            if words[1] == 0 {
                words[1] = D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32;
            } else if words[1] != D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32 {
                return None;
            }
            let first_w = words[3];
            if first_w >= mip_depth {
                return None;
            }
            let remaining = mip_depth - first_w;
            if words[4] == 0 || words[4] == u32::MAX {
                words[4] = remaining;
            } else if words[4] > remaining {
                return None;
            }
        }
        _ => return None,
    }
    Some(words)
}

/// A shader or unordered view of a texture the title placed in memory itself,
/// as a view of the resource made for that memory (on first use) or of a
/// matching texture the host writes there; for shader views in another format,
/// one that the pair table casts (`crate::formatviews`).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view)
}

/// [`placed_texture`].
fn placed_texture_with(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(is_uav, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if *is_uav {
        let words = placed_uav_desc_words(resource, desc)?;
        let texture = crate::resource::uav_texture_at(address, resource)?;
        return Some(View::Unordered(texture as usize, 0, Some(words)));
    }
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    if let Some(written) = crate::resource::cast_at(address, resource, format) {
        return Some(View::Shader(written as usize, words));
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views go once no view holds their copy).
pub(crate) struct TextureUse {
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<View>,
    /// The host side of the view (as placed).
    pub(crate) side: TextureSide,
}

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[derive(Default)]
pub(crate) struct TextureSide {
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// Of a shader view of a texture made for a placed view: the texture the
    /// host writes in the same memory, whose texels it shows
    /// (`crate::resource::alias_of`).
    pub(crate) alias: Option<usize>,
}

/// A [`TextureSide`] borrowed: the copy and twin as the texture holds them,
/// for a use that neither stages nor keeps it (no `Arc` traffic).
#[derive(Default, Clone, Copy)]
pub(crate) struct TextureSideRef<'a> {
    pub(crate) cast: bool,
    pub(crate) copy: Option<&'a std::sync::Arc<crate::resource::HostTexture>>,
    pub(crate) twin: Option<&'a std::sync::Arc<crate::resource::Twin>>,
    pub(crate) alias: Option<usize>,
}

impl TextureSideRef<'_> {
    /// [`TextureSide::of`], borrowed: the made pair stays with the texture
    /// until the title releases it, and a use holds the texture that long
    /// (`crate::resource::host_side_ref`).
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSideRef {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side_ref(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::host_side_ref(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSideRef { copy: Some(copy), twin: twin.as_ref(), ..TextureSideRef::default() },
                None => TextureSideRef::default(),
            },
            _ => TextureSideRef::default(),
        }
    }

    /// Owned, to be kept.
    fn owned(self) -> TextureSide {
        TextureSide { cast: self.cast, copy: self.copy.cloned(), twin: self.twin.cloned(), alias: self.alias }
    }
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        TextureSideRef::of(view, placed).owned()
    }

    /// Borrowed, as [`TextureSideRef::of`] gives it.
    pub(crate) fn as_ref(&self) -> TextureSideRef<'_> {
        TextureSideRef { cast: self.cast, copy: self.copy.as_ref(), twin: self.twin.as_ref(), alias: self.alias }
    }
}

/// What a use of `view` finds it to be ([`TextureUse`]), asked as a use asks,
/// if it is a view of a texture: a shader or unordered view of one, or a
/// view the title placed in a texture's memory. None for a view of a buffer
/// and of nothing.
pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let placed = placed_texture(view);
    let shown = placed.as_ref().unwrap_or(view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse { placed, side })
}

/// For a slot whose view the host cannot make (yet: a texture waiting for
/// its upload, a mip handle before its first texture, one whose memory
/// went): a plain 2D texture view of a format whose channels hold linear
/// colour or normals reads the host's 1x1 mid-grey texture
/// ([`Host::neutral`](crate::host::Host)), returned for the slot to keep;
/// every other view is made null ([`null_for`]). Zeros read through the
/// title's YCoCg colour and two-channel normals are bright green, and a
/// car first drawn while its textures stream in stayed green until they
/// came; grey is no colour and a flat normal there. sRGB colour (albedo,
/// emissive: zeros are black, and no light) and every other format (depth,
/// masks, float and integer data) keep zeros.
///
/// The grey has alpha 0, as the zeros had: at 0x80 a texture whose alpha is
/// its cover passed a test at one half and blended half way, a grey card
/// or square where the surface is not there yet (MiniXS #420: smoke
/// billboards, cutouts). A format with no alpha channel reads 1 there, as
/// its own texture will.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<&'static ID3D12Resource> {
    const TEXTURE2D: u32 = 4;
    let words = match view {
        View::Shader(_, Some(desc)) => Some(&desc[..]),
        View::Placed(false, resource, desc) if resource[0] != 1 => Some(&desc[..]),
        _ => None,
    };
    // Whether the format has an alpha channel, for those that read grey.
    let alpha = words.filter(|w| w.len() >= 2 && w[1] == TEXTURE2D).and_then(|w| {
        match DXGI_FORMAT(crate::resource::pc_format(w[0]) as i32) {
            DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_BC1_UNORM
            | DXGI_FORMAT_BC2_UNORM
            | DXGI_FORMAT_BC3_UNORM
            | DXGI_FORMAT_BC7_UNORM => Some(true),
            DXGI_FORMAT_B8G8R8X8_UNORM | DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_BC5_UNORM => Some(false),
            _ => None,
        }
    });
    let host = host();
    let Some((host, texture, alpha)) = host.and_then(|h| Some((h, &h.neutral, alpha?))) else {
        null_for(view, at);
        return None;
    };
    /// Red, green and blue as they are, alpha 1
    /// (`D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(0, 1, 2, FORCE_VALUE_1)`).
    const ALPHA_ONE: u32 = 1 << 3 | 2 << 6 | 5 << 9 | 1 << 12;
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: if alpha { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING } else { ALPHA_ONE },
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    // SAFETY: a slot of our heap; a live texture in the shader-read state.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture)
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(super) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(view, at, |r| crate::resource::buffer_bytes(*r as crate::object::This).is_some());
}

/// [`null_for`] of a staging slot that goes back: the title object its view
/// names may be freed by then, so whether it is a buffer is asked of the
/// host resource the slot still holds.
pub(super) fn null_for_retired(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, resource: &ID3D12Resource) {
    // SAFETY: a plain query of a live resource (the slot holds it).
    let buffer = unsafe { resource.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    write_null(view, at, |_| buffer);
}

fn write_null(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, is_buffer: impl Fn(&usize) -> bool) {
    let Some(host) = host() else { return };
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
            return;
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        null_uav_buffer_desc(view)
    } else {
        null_uav_desc(dimension, unordered_format(view))
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// How a shader takes the channels of a view's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Channels {
    /// Float and normalized formats (`FLOAT`, `UNORM`, `SNORM`, sRGB).
    Float,
    /// `UINT`.
    Unsigned,
    /// `SINT`.
    Signed,
}

/// The channel class of a view in the title's `format`. Depth formats are
/// read as their colour formats and a typeless format as floats (as
/// `twin_uav` and `typeless_as_float` show them); a stencil plane is
/// unsigned. `None` for no format, and for block-compressed, video and
/// other formats no unordered or buffer view has.
pub(crate) fn channels(format: u32) -> Option<Channels> {
    Some(match crate::resource::pc_format(format) {
        // UINT, then SINT (as `view_kind`), with the stencil planes.
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 => Channels::Unsigned,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Channels::Signed,
        // The rest of R32G32B32A32 to A8, R9G9B9E5, B5G6R5 to B8G8R8X8,
        // B4G4R4A4 and the console's 10-bit float colours.
        1..=65 | 67 | 85..=93 | 115..=117 => Channels::Float,
        _ => return None,
    })
}

/// The format the title names for unordered view `view`: its description's,
/// or the resource description's for a placed view that names none. `None`
/// where it names none.
fn unordered_format(view: &View) -> Option<u32> {
    let format = match view {
        View::Unordered(_, _, Some(desc)) => desc[0],
        View::Placed(true, resource, desc) if desc[0] == 0 => resource[8],
        View::Placed(true, _, desc) => desc[0],
        _ => 0,
    };
    (format != 0).then_some(format)
}

/// The format of the null typed unordered view (of a buffer or a texture)
/// standing for a view in the title's `format`: of float channels where
/// that format's are float or normalized, R32_UINT for every other and for
/// none. A shader's handle names its channels' class and the view under it
/// must be of that class, a null one too: GPU-based validation reports an
/// R32_UINT null under a float handle ("UAV resource format channel class
/// differs ... Component Type Expected: FLOAT/UNORM/SNORM, Component Type
/// In Descriptor: UINT"). Translated shaders read and write float and
/// normalized views through float handles; their integer handles (atomics,
/// halves) are unsigned, so a signed view's null stays unsigned. Never the
/// title's own format: the host refuses a null view in most of them
/// (typeless, depth, sRGB, formats it cannot store) and removes the device.
fn null_uav_format(format: Option<u32>) -> DXGI_FORMAT {
    match format.and_then(channels) {
        Some(Channels::Float) => DXGI_FORMAT_R32_FLOAT,
        _ => DXGI_FORMAT_R32_UINT,
    }
}

/// Whether the null unordered buffer view standing for `view` is raw: it is
/// unless `view` is typed (a format, no stride, not raw). Raw and
/// structured views are made raw on the host (`buffer_uav`) and translated
/// shaders read untyped buffers through raw handles. A view with no
/// description is taken as raw, as most buffer reads are.
fn null_uav_buffer_raw(view: &View) -> bool {
    !matches!(view_elements(view), Some((0, false, format)) if format != 0)
}

/// The null unordered buffer view standing for `view`, of the kind its own
/// view would be ([`null_uav_buffer_raw`]): GPU-based validation reports a
/// typed null under a raw handle ("UAV Dimension Expected: RawBuffer,
/// UAV Dimension In Descriptor: TypedBuffer"). A typed one has the channel
/// class of the view's format ([`null_uav_format`]).
fn null_uav_buffer_desc(view: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    if null_uav_buffer_raw(view) {
        null_raw_uav_desc()
    } else {
        null_typed_uav_desc(null_uav_format(unordered_format(view)))
    }
}

/// A null raw unordered buffer view.
fn null_raw_uav_desc() -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                NumElements: 1,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                ..Default::default()
            },
        },
    }
}

/// A null typed unordered buffer view of `format`.
fn null_typed_uav_desc(format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    }
}

/// A null typed buffer shader resource view of `format`.
fn null_typed_buffer_view_desc(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    }
}

/// The null buffer view `view` at `at` ([`HostHeap::null_buffers`]): a raw
/// one as [`null_buffer_view`] and [`null_uav_buffer_desc`] make theirs,
/// a typed one in R32 of its channels. The raw read-only one is made over
/// the buffer of zeros (`crate::shadow::zeros_buffer`), which nothing
/// writes; the unordered ones keep no resource, so a store or an atomic
/// through them is dropped.
fn null_buffer_of(view: larp_shader::emit::NullBuffer, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    use larp_shader::emit::NullChannels;
    let Some(host) = host() else { return };
    let format = match view.channels {
        NullChannels::Raw => None,
        NullChannels::Unsigned => Some(DXGI_FORMAT_R32_UINT),
        NullChannels::Signed => Some(DXGI_FORMAT_R32_SINT),
        NullChannels::Float => Some(DXGI_FORMAT_R32_FLOAT),
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        if view.unordered {
            let desc = format.map_or_else(null_raw_uav_desc, null_typed_uav_desc);
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                at,
            );
        } else {
            let desc = format.map_or_else(null_buffer_view_desc, null_typed_buffer_view_desc);
            let zeros = format.is_none().then(crate::shadow::zeros_buffer).flatten();
            host.device.CreateShaderResourceView(zeros, Some(&desc), at);
        }
    }
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth). Its channels are of the
/// class of the title's view `format` ([`null_uav_format`]), unsigned if it
/// names none.
fn null_uav_desc(dimension: Option<u32>, format: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: null_uav_format(format),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = null_buffer_view_desc();
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// [`null_buffer_view`]'s description.
fn null_buffer_view_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    }
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(desc) = null_like_desc(words) else {
        return null_view(at);
    };
    let Some(host) = host() else { return };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// [`null_like`]'s description; `None` if `words` names no texture
/// dimension. Its channels are normalized whatever the title's format:
/// translated shaders read every texture through a float handle.
fn null_like_desc(words: &[u32; 10]) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return None;
    }
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    Some(desc)
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = null_view_desc();
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// [`null_view`]'s description.
fn null_view_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

/// The DXIL shapes from which on a view is of a buffer: a typed one, then a raw one.
const SHAPE_TYPED_BUFFER: u8 = 10;
const SHAPE_RAW_BUFFER: u8 = 11;

/// The format a null view of `view` has: of its declared component type (DXIL's: 4 signed, 5
/// unsigned, else float).
fn null_static_format(view: &larp_shader::emit::StaticView) -> DXGI_FORMAT {
    match view.comp_ty {
        4 => DXGI_FORMAT_R32_SINT,
        5 => DXGI_FORMAT_R32_UINT,
        _ => DXGI_FORMAT_R32_FLOAT,
    }
}

/// The null shader resource view of what `view` declares.
fn null_static_srv_desc(view: &larp_shader::emit::StaticView) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let format = null_static_format(view);
    let dimension = match view.shape {
        SHAPE_RAW_BUFFER => return null_buffer_view_desc(),
        SHAPE_TYPED_BUFFER => return null_typed_buffer_view_desc(format),
        1 => D3D12_SRV_DIMENSION_TEXTURE1D,
        4 => D3D12_SRV_DIMENSION_TEXTURE3D,
        5 => D3D12_SRV_DIMENSION_TEXTURECUBE,
        6 => D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
        7 => D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        9 => D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        _ => D3D12_SRV_DIMENSION_TEXTURE2D,
    };
    let mut words = [0; 10];
    words[1] = dimension.0 as u32;
    let mut desc = null_like_desc(&words).unwrap_or_else(null_view_desc);
    desc.Format = format;
    desc
}

/// The null unordered access view of what `view` declares.
fn null_static_uav_desc(view: &larp_shader::emit::StaticView) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let format = null_static_format(view);
    let dimension = match view.shape {
        SHAPE_RAW_BUFFER => return null_raw_uav_desc(),
        SHAPE_TYPED_BUFFER => return null_typed_uav_desc(format),
        1 => D3D12_UAV_DIMENSION_TEXTURE1D,
        4 => D3D12_UAV_DIMENSION_TEXTURE3D,
        6 => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
        7 => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        _ => D3D12_UAV_DIMENSION_TEXTURE2D,
    };
    let mut desc = null_uav_desc(Some(dimension.0 as u32), None);
    desc.Format = format;
    desc
}

/// Marks the dynamic slots `at..at + n` (from `base` on in `kept`) free
/// and returns what they kept, for the caller to retire; `given` is told,
/// under `next`'s lock, how many of them were taken.
///
/// A list's slots keep nothing (the list holds what they show): what
/// another user of the slots kept goes here, not when the slot is next
/// written. It is taken while the slots still read taken and `next` is
/// held: once they read free, another taker may get them and keep its own
/// resources there, which a later take here would retire from under it.
/// Only slots that were taken are emptied.
fn give_back<T>(
    next: &Mutex<(u32, Vec<u64>)>,
    kept: &[Mutex<Option<T>>],
    kept_raw: &[std::sync::atomic::AtomicUsize],
    base: u32,
    dynamic: u32,
    at: u32,
    n: u32,
    given: impl FnOnce(u32),
) -> Vec<T> {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let mut old = Vec::new();
    let mut guard = next.lock().unwrap_or_else(|e| e.into_inner());
    let end = at.saturating_add(n).min(dynamic) as usize;
    if at as usize <= end {
        let taken = &mut guard.1;
        let (mut count, mut from) = (0, at as usize);
        while let Some(slot) = first_slot(taken, from, end, true) {
            count += 1;
            let index = (base as usize).saturating_add(slot);
            if let Some(raw) = kept_raw.get(index)
                && raw.load(Acquire) != 0
                && let Some(kept) = kept.get(index)
            {
                let mut slot_guard = kept.lock().unwrap_or_else(|e| e.into_inner());
                raw.store(0, Release);
                if let Some(resource) = slot_guard.take() {
                    old.push(resource);
                }
            }
            taken[slot >> 6] &= !(1u64 << (slot & 63));
            from = slot + 1;
        }
        given(count);
    }
    drop(guard);
    old
}

/// Flushes the CPU's write-combining buffers and enforces global store order
/// across write-combined GPU tables (`strides` / `t255`, `shifts` / `t253`,
/// and shader-visible descriptor heap memory).
///
/// On x86_64, `compiler_fence(Release)` emits no hardware instruction and
/// write-combined stores may flush out of program order; `SFENCE` drains every
/// prior store (including WC buffers) before any store after it becomes
/// globally visible to the GPU (Intel SDM Vol. 3A §11.3 / AMD APM Vol. 2 §7.4).
#[inline]
fn wc_store_fence() {
    // SAFETY: `SFENCE` (SSE) is architecturally guaranteed on x86_64 and has
    // no memory safety preconditions.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// Orders write-combined `t255` (`strides`) updates against descriptor-heap
/// and `t253` (`shifts`) updates for a slot transition:
///
/// - **Unpublish (`publishes_stride == false`)**: clear `t255` to `0`, flush
///   WC buffers (`flush_wc`) if a WC store occurred, then overwrite the
///   descriptor and `t253` shift.
/// - **Publish (`publishes_stride == true`)**: write the descriptor and `t253`
///   shift, flush WC buffers (`flush_wc`), then write the non-zero stride or
///   `SLOT_STRIDE_CBV` gate into `t255`.
///
/// Because `strides` and `shifts` live in write-combined upload memory (and
/// shader-visible descriptor heaps may as well), `flush_wc` must be a hardware
/// WC store fence (`wc_store_fence`), not a compiler-only barrier.
fn publish_slot_transition(
    publishes_stride: bool,
    write_stride: impl FnOnce() -> bool,
    flush_wc: impl FnOnce(),
    write_descriptor_and_shift: impl FnOnce(),
) {
    if !publishes_stride {
        if write_stride() {
            flush_wc();
        }
        write_descriptor_and_shift();
    } else {
        write_descriptor_and_shift();
        flush_wc();
        let _ = write_stride();
    }
}

/// Dword written to `t255` (`SLOT_STRIDES`) for a slot holding `view` (whose
/// [`buffer_layout`] is `layout`): buffer views carry the stride OR'ed with
/// the kind, constant buffer views carry [`larp_shader::emit::SLOT_STRIDE_CBV`],
/// and non-buffer / texture / null slots carry `0`.
fn stride_table_word(view: Option<&View>, layout: Option<(u32, u32)>) -> u32 {
    match (layout, view) {
        (Some((stride, kind)), _) => stride | kind,
        (None, Some(View::Constant(..))) => larp_shader::emit::SLOT_STRIDE_CBV,
        _ => 0,
    }
}

/// The first of `n` free slots in a row among the `len` slots of `taken` (a
/// bit a slot, set: taken), searched from `next` round the ring (a run does
/// not wrap past the end): from `next` to the end, then from the start up
/// to `n - 1` slots past `next`, so a free run that lies across `next` is
/// found too. From `next == 0` the first part is the whole ring and there
/// is nothing before `next` to come back for.
fn free_run(taken: &[u64], len: usize, next: usize, n: usize) -> Option<usize> {
    if n == 0 || n > len {
        return None;
    }
    let next = next.min(len);
    let back = if next == 0 { 0 } else { (next + n - 1).min(len) };
    free_run_in(taken, next, len, n).or_else(|| free_run_in(taken, 0, back, n))
}

/// The first of `n` free slots in a row that lie in `[from, to)`.
fn free_run_in(taken: &[u64], from: usize, to: usize, n: usize) -> Option<usize> {
    let mut at = from;
    while at + n <= to {
        match first_slot(taken, at, at + n, true) {
            None => return Some(at),
            // No run begins at or before a taken slot: on from the next
            // free one after it.
            Some(slot) => at = first_slot(taken, slot + 1, to, false)?,
        }
    }
    None
}

/// The first slot in `[from, to)` that is taken (`set`) or, without `set`,
/// free: a word of 64 slots a step.
fn first_slot(taken: &[u64], from: usize, to: usize, set: bool) -> Option<usize> {
    let mut at = from;
    while at < to {
        let word = taken[at >> 6];
        let rest = (if set { word } else { !word }) >> (at & 63);
        if rest != 0 {
            let found = at + rest.trailing_zeros() as usize;
            return (found < to).then_some(found);
        }
        at = (at | 63) + 1;
    }
    None
}

/// Marks the `n` slots from `first` taken.
fn take_run(taken: &mut [u64], first: usize, n: usize) {
    let (mut at, end) = (first, first + n);
    while at < end {
        let upto = ((at | 63) + 1).min(end);
        let bits = upto - at;
        taken[at >> 6] |= (if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 }) << (at & 63);
        at = upto;
    }
}

/// Adds the slots the set bits of `bits` name, word `word` of a set of a
/// bit a title slot, to `slots`, in order.
fn slots_of(word: usize, mut bits: u64, slots: &mut Vec<u32>) {
    while bits != 0 {
        slots.push((word as u32) << 6 | bits.trailing_zeros());
        bits &= bits - 1;
    }
}
