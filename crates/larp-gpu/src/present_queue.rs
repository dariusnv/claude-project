// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The swap chain's own queue.
//!
//! A present works on the queue its swap chain was made on. On the graphics
//! queue a picture of frame generation's, sent at its time between two of
//! the title's frames, waited there behind every list of the title's next
//! frame already sent, so it reached the window late by the card's lag and
//! not at its step. The swap chain is made on a queue of its own instead,
//! of high priority, with nothing on it but the copies into the swap
//! chain's buffers and the presents: such a copy waits for the graphics
//! fence's value behind what wrote its picture and for nothing sent after.
//!
//! The title's own present still writes the buffer on the graphics queue,
//! where its planes are ordered with the lists that write them; this queue
//! waits for that list's fence value and presents.
//!
//! What a list here reads and a later list on the graphics queue writes
//! (frame generation's pictures, the performance panel's texture) is
//! ordered by `crate::host::Host::behind_presents`.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT_ALLOW_TEARING, IDXGISwapChain3};
use windows::core::Interface;

pub(crate) struct PresentQueue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The fence's last value signalled; held across each run of calls, so
    /// that a list, its signal and its present go to the queue together.
    sent: Mutex<u64>,
    /// What lists sent here may still name, each with the value behind the
    /// last list sent when it was let go ([`retire`]).
    named: Mutex<Vec<(u64, Named)>>,
}

struct Named(#[allow(dead_code)] Box<dyn std::any::Any>);

// SAFETY: host objects that are free-threaded, only dropped from here.
unsafe impl Send for Named {}
// SAFETY: a queue and a fence, both free-threaded.
unsafe impl Send for PresentQueue {}
// SAFETY: as above; the values are behind locks.
unsafe impl Sync for PresentQueue {}

static QUEUE: OnceLock<Option<PresentQueue>> = OnceLock::new();

/// The queue, made with the first swap chain; none if the device made
/// none, and then the swap chain presents from the graphics queue.
pub(crate) fn make(device: &ID3D12Device) -> Option<&'static PresentQueue> {
    QUEUE
        .get_or_init(|| {
            // SAFETY: plain object creation.
            let made = unsafe {
                device
                    .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                        ..Default::default()
                    })
                    .and_then(|queue| Ok((queue, device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)?)))
            };
            match made {
                Ok((queue, fence)) => {
                    Some(PresentQueue { queue, fence, sent: Mutex::new(0), named: Mutex::new(Vec::new()) })
                }
                Err(e) => {
                    tracing::warn!(error = %e, "present queue: not made; the swap chain presents from the graphics queue");
                    None
                }
            }
        })
        .as_ref()
}

/// The queue, if a swap chain was made on it.
pub(crate) fn get() -> Option<&'static PresentQueue> {
    QUEUE.get().and_then(Option::as_ref)
}

/// Drops `object`, which a list sent to the swap chain's queue may name,
/// once that list has run and then as `crate::host::retire` does.
pub(crate) fn retire<T: 'static>(object: T) {
    let Some(own) = get() else { return crate::host::retire(object) };
    let value = *own.sent();
    if own.completed() >= value {
        return crate::host::retire(object);
    }
    own.named.lock().unwrap_or_else(|e| e.into_inner()).push((value, Named(Box::new(object))));
}

impl PresentQueue {
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    fn sent(&self) -> std::sync::MutexGuard<'_, u64> {
        self.sent.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The fence's value behind the last list sent, and the one the card
    /// has reached.
    pub(crate) fn last(&self) -> u64 {
        *self.sent()
    }

    pub(crate) fn completed(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Presents `swap_chain`, whose current buffer `list` writes (a closed
    /// list of the caller's, run here) or a list on another queue wrote:
    /// behind `after`, a fence's value at or behind what the picture was
    /// written by. The fence's value behind `list`, which the caller keeps
    /// from being reset until the card has reached it.
    pub(crate) fn present(
        &self,
        after: Option<(&ID3D12Fence, u64)>,
        list: Option<&ID3D12GraphicsCommandList>,
        swap_chain: &IDXGISwapChain3,
    ) -> u64 {
        const FAILED: &str = "the swap chain's queue could not be given a picture";
        let mut sent = self.sent();
        // SAFETY: our queue and fence, a fence of the device at a value
        // whose signal is on its queue or lined up for it, and a closed
        // list of the device.
        let made = unsafe {
            (|| -> windows::core::Result<()> {
                if let Some((fence, value)) = after
                    && fence.GetCompletedValue() < value
                {
                    self.queue.Wait(fence, value)?;
                }
                if let Some(list) = list {
                    self.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
                    self.queue.Signal(&self.fence, *sent + 1)?;
                    *sent += 1;
                }
                Ok(())
            })()
        };
        if let Err(e) = made {
            crate::host::fail(format_args!("{FAILED} ({e})"));
        }
        let frame = crate::reflex::present_start();
        // SAFETY: the caller's swap chain, made on this queue.
        let _ = unsafe { swap_chain.Present(0, DXGI_PRESENT_ALLOW_TEARING) };
        crate::reflex::present_end(frame);
        let value = *sent;
        drop(sent);
        self.passed();
        value
    }

    /// What was let go while a list here might name it goes on once that
    /// list has run.
    fn passed(&self) {
        let reached = self.completed();
        let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        if named.is_empty() {
            return;
        }
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut *named).into_iter().partition(|(value, _)| *value <= reached);
        *named = kept;
        drop(named);
        for (_, object) in gone {
            crate::host::retire(object);
        }
    }

    /// Waits until the card has run everything sent here. Every list sent
    /// to the graphics queue has run (the caller settled): nothing here
    /// waits for a value not signalled.
    pub(crate) fn idle(&self) {
        let value = {
            let mut sent = self.sent();
            // SAFETY: our queue and fence.
            if unsafe { self.queue.Signal(&self.fence, *sent + 1) }.is_err() {
                return;
            }
            *sent += 1;
            *sent
        };
        // SAFETY: our fence; without an event the call comes back when the
        // value is reached.
        let _ = unsafe { self.fence.SetEventOnCompletion(value, HANDLE::default()) };
        self.passed();
    }
}

/// [`PresentQueue::idle`], if there is the queue.
pub(crate) fn idle() {
    if let Some(own) = get() {
        own.idle();
    }
}
