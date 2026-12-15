//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams, on its render thread. A texture placed in a
//! heap that is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same: it is one the title shows. A texture larger than a heap has a heap
//! of its own.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//!
//! **A heap made ahead.** A texture that found no room made its heap on
//! its own thread (the title's render thread, a storage worker), a driver
//! call of milliseconds under the pool's lock, and the allocator let an
//! emptied heap go a few frees later, so a pool at the edge of a heap made
//! and released one again and again. Now each of the two pools of textures
//! that are no targets keeps one heap with nothing in it: `crate::ahead`'s
//! thread makes it ([`make_ahead`], asked every [`AHEAD_EVERY`] bytes
//! placed) with the pool's lock not held, while the card's budget allows a
//! heap, and the allocator no longer lets its one empty heap go while
//! the card's use is under its budget (`d3d12ma/D3D12MemAlloc.cpp`,
//! `larp:`). So up to [`BLOCK`] bytes a pool are held that no texture has
//! asked for yet (the targets' pool too keeps the one heap that empties,
//! made ahead or not).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        residency_priority: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        small_candidate: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_spare(heaps: *mut c_void, on_small: i32) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_allocation_size(device: *mut c_void, desc: *const D3D12_RESOURCE_DESC) -> u64;
}

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps (the allocator's own default size for its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;
/// The bytes of textures placed between two asks for a heap made ahead
/// ([`make_ahead`]): a quarter of a heap, so the next is asked for while
/// three quarters of the last are still free.
const AHEAD_EVERY: u64 = BLOCK / 4;
/// The bytes placed in the pools' heaps since the last ask.
static PLACED: AtomicU64 = AtomicU64::new(0);

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Allocator> = OnceLock::new();
/// The allocator's makings that failed, and when ([`crate::host::now_ms`])
/// the next may be tried: one that fails is tried again after a delay
/// doubling from 1 s to 60 s, not given up for the run.
static FAILED: Mutex<(u32, u64)> = Mutex::new((0, 0));

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    if let Some(allocator) = ALLOCATOR.get() {
        return Some(allocator);
    }
    let mut failed = FAILED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(allocator) = ALLOCATOR.get() {
        return Some(allocator);
    }
    let now = crate::host::now_ms();
    if now < failed.1 {
        return None;
    }
    match make_allocator(host) {
        Ok(allocator) => Some(ALLOCATOR.get_or_init(|| allocator)),
        Err(e) => {
            let delay = (1000u64 << failed.0.min(6)).min(60_000);
            if failed.0 == 0 {
                tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made until one is (tried again after a delay)");
            } else {
                tracing::debug!(error = %e, failures = failed.0 + 1, "placed textures: still no allocator");
            }
            *failed = (failed.0 + 1, now + delay);
            None
        }
    }
}

/// Whether the allocator is made: a texture not placed while it is not was
/// refused for want of it, and may be placed at a later ask.
pub(crate) fn allocator_ready() -> bool {
    ALLOCATOR.get().is_some()
}

fn make_allocator(host: &crate::host::Host) -> windows::core::Result<Allocator> {
    // SAFETY: plain queries and object creation; the allocator holds the
    // device and the adapter it is given.
    unsafe {
        let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
            .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
        let mut allocator = std::ptr::null_mut();
        let residency_priority = i32::from(true);
        larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), BLOCK, residency_priority, &mut allocator).ok()?;
        Ok(Allocator(allocator))
    }
}

/// What the host's device answers a texture of `desc` takes, asked once
/// per description for the run (the shim keeps the answers); `None` if it
/// would not say.
pub(crate) fn allocation_size(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    // SAFETY: a live device and a whole description.
    let bytes = unsafe { larp_d3d12ma_allocation_size(host.device.as_raw(), desc) };
    (bytes != u64::MAX).then_some(bytes)
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it), with the bytes of its piece (what the device answers the
/// texture takes as placed). `None`, said once, if the allocator or the
/// host refuses it.
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(BLOCK);
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            small_candidate(&*desc).into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    // (2: a heap of its own, larger than the pools'.)
    if how & 3 != 2 && PLACED.fetch_add(bytes, Relaxed) + bytes >= AHEAD_EVERY {
        PLACED.store(0, Relaxed);
        crate::ahead::want(crate::ahead::Job::TextureHeap);
    }
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// `crate::ahead`'s job `TextureHeap`: a heap with nothing in it for each
/// of the two pools of textures that are no targets, where the pool has
/// none (module comment). None is made while the card's budget allows no
/// heap (`crate::cardmem::may_grow`): a texture then takes the free space
/// there is, as before, and the next ask looks again.
pub(crate) fn make_ahead() -> crate::ahead::Step {
    use crate::ahead::Step;
    let Some(allocator) = ALLOCATOR.get() else { return Step::Done };
    for on_small in [0, 1] {
        if !crate::cardmem::may_grow(BLOCK) {
            return Step::Done;
        }
        // SAFETY: the allocator is live for the run.
        if unsafe { larp_d3d12ma_spare(allocator.0, on_small) }.is_err() {
            return Step::Failed;
        }
    }
    Step::Done
}

fn small_candidate(desc: &D3D12_RESOURCE_DESC) -> bool {
    let Some((bytes, block)) = crate::resource::element(desc.Format.0 as u32) else { return true };
    desc.Width.div_ceil(block).checked_mul(u64::from(desc.Height).div_ceil(block))
        .and_then(|count| count.checked_mul(bytes)).is_some_and(|minimum| minimum <= 65536)
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

