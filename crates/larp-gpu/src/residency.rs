//! WDDM video-memory residency priorities (`ID3D12Device1::SetResidencyPriority`).
//!
//! By default every D3D12 heap and committed resource receives
//! `D3D12_RESIDENCY_PRIORITY_NORMAL`. Under memory pressure,
//! WDDM's video memory manager (`VidMm`) treats render targets, depth-stencil
//! buffers, frame-generation surfaces, and GPU work heaps the same as cold
//! streamed textures or system-memory staging buffers, causing eviction stalls
//! when hot frame resources are paged out across PCIe.
//!
//! This module assigns a four-tier priority hierarchy strictly within D3D12's
//! guaranteed non-privileged range (`LOW`..=`HIGH`; `MAXIMUM` is avoided per
//! Microsoft's D3D12 guidance because it is not guaranteed on all systems):
//!
//! - [`Priority::Critical`] (`D3D12_RESIDENCY_PRIORITY_HIGH`, `0xA001_0000`):
//!   committed render targets, depth-stencil textures and depth twins,
//!   card-local buffer heaps (`heaps::Kind::Card`),
//!   and D3D12MA RT/DS texture pools and oversized RT/DS heaps (`texheap`).
//! - [`Priority::Elevated`] (`0x9000_0000`, midpoint between `NORMAL` and `HIGH`):
//!   committed unordered-access textures, shader-writable card buffers,
//!   owned-copy buffer slabs (`ownedslab`), and CPU-visible VRAM (`GPU_UPLOAD` / NVAPI CVV) allocations.
//! - *(Untouched WDDM default `NORMAL`, `0x7800_0000`)*: read-only streamed and
//!   sampled textures, so WDDM trims cold streamed textures before hot targets.
//! - [`Priority::Low`] (`D3D12_RESIDENCY_PRIORITY_LOW`, `0x5000_0000`):
//!   system-memory upload, read-back, and shared staging heaps/buffers.
//!
//! Note: D3D12 requires `SetResidencyPriority` to be called on committed
//! resources or on the owning `ID3D12Heap` (never on placed resources).
//!
//! **Paging in the background.** A committed texture the title's shaders
//! only read is made not resident ([`texture_heap_flags`]) and handed to the
//! system's paging queue (`ID3D12Device3::EnqueueMakeResident`, [`enqueue`]),
//! so its creation on a title thread does not wait for the system to page it
//! in. Every submission of ours waits on the card for the paging still under
//! way ([`gate`]) before its lists run. After GimzzyLarp V5 (`residency.rs`,
//! its `LARP_ASYNC_RESIDENT`, default on).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESIDENCY_PRIORITY, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW,
    ID3D12Device, ID3D12Device1, ID3D12Heap, ID3D12Pageable, ID3D12Resource,
};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET, ID3D12CommandQueue, ID3D12Device3, ID3D12Fence,
};

/// Midpoint between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and
/// `D3D12_RESIDENCY_PRIORITY_HIGH` (`0xA001_0000`).
const PRIORITY_ELEVATED: D3D12_RESIDENCY_PRIORITY = D3D12_RESIDENCY_PRIORITY(0x9000_0000_u32 as i32);

/// Residency tier for a committed resource or `ID3D12Heap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Priority {
    /// Render targets, depth-stencil buffers and card-local buffer heaps
    /// (`D3D12_RESIDENCY_PRIORITY_HIGH`).
    Critical,
    /// Shader-writable UAV textures, card UAV buffers, and CPU-visible VRAM
    /// buffers (strictly above WDDM `NORMAL`, below `Critical`).
    Elevated,
    /// System-memory upload, read-back, and shared staging allocations
    /// (`D3D12_RESIDENCY_PRIORITY_LOW`).
    Low,
}

impl Priority {
    #[inline]
    pub(crate) const fn raw(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Critical => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Elevated => PRIORITY_ELEVATED,
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
        }
    }
}

/// Classifies a committed texture's `D3D12_RESOURCE_FLAGS` bitmask into a
/// residency tier, or `None` to leave read-only/streamed textures at WDDM's
/// default `NORMAL` priority.
///
/// Bit definitions match `D3D12_RESOURCE_FLAGS`:
/// `0x1` = `ALLOW_RENDER_TARGET`, `0x2` = `ALLOW_DEPTH_STENCIL`,
/// `0x4` = `ALLOW_UNORDERED_ACCESS`.
#[inline]
pub(crate) const fn for_texture_flags(flags: u32) -> Option<Priority> {
    const ALLOW_RENDER_TARGET: u32 = 1;
    const ALLOW_DEPTH_STENCIL: u32 = 2;
    const ALLOW_UNORDERED_ACCESS: u32 = 4;
    if flags & (ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL) != 0 {
        Some(Priority::Critical)
    } else if flags & ALLOW_UNORDERED_ACCESS != 0 {
        Some(Priority::Elevated)
    } else {
        None
    }
}

/// Sets the WDDM residency priority of a **committed** `ID3D12Resource`.
///
/// Must not be called on placed resources (call [`set_heap`] on their owning
/// `ID3D12Heap` instead).
pub(crate) fn set_resource(device: &ID3D12Device, resource: &ID3D12Resource, priority: Priority) {
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

/// Sets the WDDM residency priority of an `ID3D12Heap` (covering all resources
/// placed inside it).
pub(crate) fn set_heap(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

fn set_pageable(device: &ID3D12Device, pageable: &ID3D12Pageable, priority: Priority) {
    let device1 = device.cast::<ID3D12Device1>().expect("an ID3D12Device1");
    let objects = [Some(pageable.clone())];
    let priorities = [priority.raw()];
    // SAFETY: `objects` and `priorities` are valid 1-element arrays backed by a live pageable.
    let _ = unsafe { device1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
}


// ---------------------------------------------------------------------------
// Paging in the background.

/// A texture handed to the paging queue: resident once its fence reaches
/// `value`; the queues that already wait for it.
struct Pending {
    resource: ID3D12Resource,
    fence: ID3D12Fence,
    value: u64,
    waited: Vec<usize>,
}

struct Paging {
    /// Fences of ended pagings, with their last values, for the next.
    free: Vec<(ID3D12Fence, u64)>,
    pending: Vec<Pending>,
}

// SAFETY: D3D12 fences and resources are free-threaded.
unsafe impl Send for Paging {}

static PAGING: std::sync::Mutex<Paging> = std::sync::Mutex::new(Paging { free: Vec::new(), pending: Vec::new() });
/// How many are pending: 0 lets [`gate`] skip the lock.
static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The device takes no enqueue (no `ID3D12Device3`, or it refused one in a way
/// that is not the budget's): textures are made resident from then on.
static UNSUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn paging() -> std::sync::MutexGuard<'static, Paging> {
    PAGING.lock().unwrap_or_else(|e| e.into_inner())
}

/// The heap flags a committed texture of `flags` (`D3D12_RESOURCE_FLAGS`) is
/// made with: not resident for one shaders only read while the device pages
/// in the background and the card is under its budget; then it goes to
/// [`enqueue`] before it is used.
pub(crate) fn texture_heap_flags(device: &ID3D12Device, flags: u32) -> D3D12_HEAP_FLAGS {
    use std::sync::atomic::Ordering::Relaxed;
    const WRITTEN: u32 = 1 | 2 | 4;
    let under_budget = crate::cardmem::figures().is_none_or(|f| f.used < f.budget);
    if flags & WRITTEN != 0 || UNSUPPORTED.load(Relaxed) || !under_budget {
        return D3D12_HEAP_FLAG_NONE;
    }
    if device.cast::<ID3D12Device3>().is_err() {
        UNSUPPORTED.store(true, Relaxed);
        return D3D12_HEAP_FLAG_NONE;
    }
    D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
}

/// Hands `resource`, made not resident, to the paging queue. False where the
/// queue refuses it (over the budget): the caller makes it again resident.
pub(crate) fn enqueue(device: &ID3D12Device, resource: &ID3D12Resource) -> bool {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let (Ok(pageable), Ok(device3)) = (resource.cast::<ID3D12Pageable>(), device.cast::<ID3D12Device3>()) else {
        return false;
    };
    // (Made and asked outside the lock: both enter the driver.)
    let free = paging().free.pop();
    let (fence, last) = match free {
        Some(f) => f,
        // SAFETY: plain creation.
        None => match unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(fence) => (fence, 0),
            Err(_) => return false,
        },
    };
    let value = last + 1;
    // SAFETY: a live pageable of the device, and a fence of ours that only
    // this paging signals.
    let asked = unsafe { device3.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET, &[Some(pageable)], &fence, value) };
    let mut p = paging();
    if let Err(e) = asked {
        p.free.push((fence, last));
        // Over the budget: this one is made resident; anything else ends it for the run.
        if e.code() != windows::Win32::Foundation::E_OUTOFMEMORY && !UNSUPPORTED.swap(true, Relaxed) {
            tracing::warn!(error = %e, "residency: the paging queue refused a texture; textures are made resident from now on");
        }
        return false;
    }
    p.pending.push(Pending { resource: resource.clone(), fence, value, waited: Vec::new() });
    PENDING.store(p.pending.len(), Release);
    true
}

/// Before lists of ours run on `queue`: the queue waits on the card for every
/// paging still under way that it does not wait for yet. Where it cannot, the
/// CPU waits for that paging, two seconds at the longest.
pub(crate) fn gate(queue: &ID3D12CommandQueue) {
    if PENDING.load(std::sync::atomic::Ordering::Acquire) != 0 {
        gate_pending(queue);
    }
}

#[inline(never)]
fn gate_pending(queue: &ID3D12CommandQueue) {
    use std::sync::atomic::Ordering::Release;
    let key = queue.as_raw() as usize;
    let mut done = Vec::new();
    let mut by_cpu = Vec::new();
    {
        let mut p = paging();
        let mut i = 0;
        while i < p.pending.len() {
            // SAFETY: a plain query of a live fence (`u64::MAX` once the device is removed).
            let reached = unsafe { p.pending[i].fence.GetCompletedValue() };
            if reached >= p.pending[i].value {
                let e = p.pending.swap_remove(i);
                if reached != u64::MAX {
                    p.free.push((e.fence, e.value));
                }
                done.push(e.resource);
                continue;
            }
            let e = &mut p.pending[i];
            if !e.waited.contains(&key) {
                // SAFETY: a live queue and fence; in its turn with the queue's other calls.
                if unsafe { crate::calls::wait(queue, &e.fence, e.value, "a queue could not be made to wait for paging") }.is_ok() {
                    e.waited.push(key);
                } else {
                    by_cpu.push((e.fence.clone(), e.value));
                }
            }
            i += 1;
        }
        PENDING.store(p.pending.len(), Release);
    }
    // (Released outside the lock.)
    drop(done);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
    for (fence, value) in by_cpu {
        // SAFETY: plain queries of a live fence.
        while unsafe { fence.GetCompletedValue() } < value && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
