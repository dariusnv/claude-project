//! A kept graphics pipeline's first bind, made on the worker that made it.
//!
//! NVIDIA's driver leaves a step of a pipeline's making to the first
//! `SetPipelineState` that names it, on whichever thread and list that is.
//! In play that is a title recorder in the middle of a frame. Timed on the
//! owner's card in a program of its own (pipelines created from their
//! cached blobs, in a process the driver had not seen them in): a graphics
//! pipeline's first bind took 42 to 64 microseconds, and 0.5 to 3 once
//! another thread had bound it on a list of its own; a later bind is under 2.
//!
//! So each worker has one command list of its own, made at its first bind
//! and never executed, and binds a graphics pipeline it keeps there before
//! any draw can have it ([`bind`]): nothing else binds it meanwhile, and the
//! pipeline a draw gets is the same one.
//!
//! An open list refers to the pipeline last bound on it, and the driver
//! reads that one at the list's next bind: in the same program, a pipeline
//! released while still bound on an open list faulted in the driver at the
//! next `SetPipelineState`. So the list is closed and it and its allocator
//! are reset after each bind, with the pipeline held until then ([`Bound`]);
//! that took 10 to 15 microseconds there (some 400 a thread's first time),
//! and is done after the pipeline is handed over, so no draw waits for it.
//!
//! A compute pipeline is left to its first dispatch: there the driver did a
//! later step of its own on each, and the bind after that step took 19 to
//! 35 microseconds again whether or not one had been made before.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;

use super::host::HostPipeline;

/// A worker's own list, open, with nothing bound that it still refers to.
struct Scratch {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}

/// What the calling thread binds on.
enum Own {
    /// Nothing: not a worker, or one whose list could not be made or reset
    /// (its pipelines' first binds stay with their draws).
    No,
    /// A worker with no list yet: made at its first bind, when the host's
    /// device is there.
    Yet,
    Has(Scratch),
}

thread_local! {
    static OWN: RefCell<Own> = const { RefCell::new(Own::No) };
}

/// The calling thread is a pipeline worker: pipelines it keeps are bound
/// once on a list of its own ([`bind`]).
pub(super) fn own_thread() {
    OWN.set(Own::Yet);
}

fn scratch() -> Option<Scratch> {
    let host = crate::host::host()?;
    // SAFETY: plain object creation; the list is used by this thread only.
    unsafe {
        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list = host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
        Some(Scratch { allocator, list })
    }
}

/// A pipeline bound on the calling worker's list. Dropped (on that thread),
/// it resets the list, and only then lets go of the pipeline.
pub(super) struct Bound {
    _pipeline: Arc<HostPipeline>,
    /// Not to be sent: the list is the thread's that bound.
    _here: PhantomData<*const ()>,
}

/// Binds graphics pipeline `p` on the calling worker's own list, which is
/// never executed: the driver's work at a pipeline's first bind is done
/// here. On a thread that is not a worker ([`own_thread`]), and for a
/// compute pipeline, nothing.
pub(super) fn bind(p: &Arc<HostPipeline>) -> Option<Bound> {
    if p.compute {
        return None;
    }
    OWN.with_borrow_mut(|own| {
        if matches!(own, Own::Yet) {
            *own = scratch().map_or(Own::No, Own::Has);
        }
        let Own::Has(s) = own else { return None };
        // SAFETY: this thread's open list and a live pipeline, which
        // `Bound` holds until the list is reset.
        unsafe { s.list.SetPipelineState(&p.pso) };
        // (Later binds need not take a lock: `HostPipeline::first_bind`.)
        p.first_bind.store(true, std::sync::atomic::Ordering::Release);
        Some(Bound { _pipeline: p.clone(), _here: PhantomData })
    })
}

impl Drop for Bound {
    fn drop(&mut self) {
        OWN.with_borrow_mut(|own| {
            let Own::Has(s) = own else { return };
            // SAFETY: the list was never executed, so its allocator is free
            // to reset once the list is closed; the list is opened again on
            // it.
            let reset = unsafe { s.list.Close().and_then(|()| s.allocator.Reset()).and_then(|()| s.list.Reset(&s.allocator, None)) };
            if reset.is_err() {
                // The list goes while the pipeline is still held.
                *own = Own::No;
            }
        });
    }
}
