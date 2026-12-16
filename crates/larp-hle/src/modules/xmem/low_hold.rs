// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A run of the low 4 GiB kept for the title's 32-bit memory.
//!
//! The title reserves its 32-bit graphics memory (185 MiB of descriptors
//! first) minutes into the start; by then the graphics driver, its shader
//! cache views and our own heaps have taken what they liked of the low
//! 4 GiB, and on an unlucky layout no run of that size is left. So one is
//! reserved before the device exists and handed to the title when it asks.

use std::ffi::c_void;
use std::sync::Mutex;

use windows_sys::Win32::System::Memory::{
    MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_FREE, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, VirtualAlloc, VirtualAlloc2,
    VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::MIB;

/// What the host places reservations at.
const GRANULE: usize = 64 << 10;
const LOW_END: usize = 1 << 32;
/// The title's first and largest 32-bit reservation.
const DESCRIPTORS: usize = 185 * MIB;

#[derive(Clone, Copy)]
struct Run {
    start: usize,
    len: usize,
    /// Reserved as a placeholder, which the title's own placeholder
    /// reservation can take over without a moment of it being free.
    placeholder: bool,
}

static HELD: Mutex<Option<Run>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Run>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Holds a run before the graphics device and its driver are loaded.
pub fn before_device() {
    reserve(true);
}

/// Holds a run once the title's image is loaded, if none is held yet.
pub fn hold() {
    reserve(false);
}

fn reserve(early: bool) {
    let mut held = held();
    if held.is_some() {
        return;
    }
    for len in [512 * MIB, 384 * MIB, 256 * MIB, 192 * MIB, DESCRIPTORS] {
        // Late, a small run would only take from what the title can still
        // find by itself.
        if !early && len < 256 * MIB {
            break;
        }
        let run = if early { reserve_low(len, true) } else { None };
        if let Some(run) = run.or_else(|| reserve_low(len, false)) {
            *held = Some(run);
            tracing::info!(
                at = format_args!("{:#x}", run.start),
                mib = len / MIB,
                placeholder = run.placeholder,
                "low 4 GiB: held for the title's 32-bit memory"
            );
            return;
        }
    }
    let (largest, free) = free_low();
    tracing::warn!(
        largest_free_mib = largest / MIB,
        free_mib = free / MIB,
        "low 4 GiB: no suitable run left to hold for the title"
    );
}

fn reserve_low(len: usize, placeholder: bool) -> Option<Run> {
    let kind = if placeholder {
        MEM_RESERVE | MEM_RESERVE_PLACEHOLDER
    } else {
        MEM_RESERVE
    };
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: std::ptr::null_mut(),
        HighestEndingAddress: (LOW_END - 1) as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a reservation at an address of the host's choice; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            len,
            kind,
            PAGE_NOACCESS,
            &mut parameter,
            1,
        )
    };
    (!at.is_null()).then_some(Run {
        start: at as usize,
        len,
        placeholder,
    })
}

/// The start of the run held, for a placeholder reservation of `size` the
/// title makes in the low 4 GiB; the rest stays held.
pub(super) fn take_placeholder(size: usize) -> Option<usize> {
    if size < DESCRIPTORS || !size.is_multiple_of(GRANULE) {
        return None;
    }
    let mut held = held();
    let run = (*held)?;
    if !run.placeholder || size > run.len {
        return None;
    }
    if size < run.len {
        // SAFETY: splits our own placeholder in two; nothing is mapped in it.
        let split = unsafe {
            VirtualFree(
                run.start as *mut c_void,
                size,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if split == 0 {
            return None;
        }
        *held = Some(Run {
            start: run.start + size,
            len: run.len - size,
            ..run
        });
    } else {
        *held = None;
    }
    tracing::info!(
        at = format_args!("{:#x}", run.start),
        size,
        "low 4 GiB: placeholder transferred to the title"
    );
    Some(run.start)
}

/// After a reservation of the title failed: frees the run held if the
/// request is one it is kept for (32-bit memory at an address of the host's
/// choice, or an address inside the run), asks `again`, and holds the larger
/// part of what is left. Null if the run was not concerned or `again`
/// failed too.
pub(super) fn serve(
    base: usize,
    size: usize,
    low: bool,
    again: impl FnOnce() -> *mut c_void,
) -> *mut c_void {
    let mut held = held();
    let Some(Run { start, len, .. }) = *held else {
        return std::ptr::null_mut();
    };
    let inside = base != 0 && base < start + len && base.saturating_add(size) > start;
    if !(low && base == 0 || inside) {
        return std::ptr::null_mut();
    }
    // SAFETY: releases our own reservation, in which nothing is mapped.
    if unsafe { VirtualFree(start as *mut c_void, 0, MEM_RELEASE) } == 0 {
        return std::ptr::null_mut();
    }
    *held = None;
    let at = again() as usize;
    let first = at & !(GRANULE - 1);
    let left = if at == 0 {
        Some((start, len))
    } else {
        rest((start, len), (first, at + size - first))
    };
    if let Some((from, bytes)) = left {
        // SAFETY: reserves again what was ours a moment ago; a failure
        // (another thread took it) leaves nothing held.
        let again_held =
            unsafe { VirtualAlloc(from as *const c_void, bytes, MEM_RESERVE, PAGE_NOACCESS) };
        if !again_held.is_null() {
            *held = Some(Run {
                start: from,
                len: bytes,
                placeholder: false,
            });
        }
    }
    let still = held.map_or(0, |r| r.len / MIB);
    if at == 0 {
        tracing::warn!(
            size_mib = size / MIB,
            held_mib = still,
            "low 4 GiB: the run held is too small for the title"
        );
    } else {
        tracing::info!(
            at = format_args!("{at:#x}"),
            size_mib = size / MIB,
            held_mib = still,
            "low 4 GiB: a reservation of the title placed in the run held for it"
        );
    }
    at as *mut c_void
}

/// The larger part of `held` (start, length) that `used` leaves, in whole
/// granules.
fn rest(held: (usize, usize), used: (usize, usize)) -> Option<(usize, usize)> {
    let (start, end) = (held.0, held.0 + held.1);
    let (from, to) = (used.0, (used.0 + used.1).next_multiple_of(GRANULE));
    if to <= start || from >= end {
        return Some(held);
    }
    let head = (start, from.saturating_sub(start));
    let tail = (to.min(end), end.saturating_sub(to));
    let (at, bytes) = if head.1 >= tail.1 { head } else { tail };
    let bytes = bytes / GRANULE * GRANULE;
    (bytes > 0).then_some((at, bytes))
}

/// A 32-bit reservation of the title failed for good: what the low 4 GiB
/// still has.
pub(super) fn refused(size: usize) {
    let (largest, free) = free_low();
    tracing::warn!(
        size_mib = size / MIB,
        largest_free_mib = largest / MIB,
        free_mib = free / MIB,
        held_mib = held().map_or(0, |r| r.len / MIB),
        "low 4 GiB: a 32-bit reservation of the title refused"
    );
}

/// The largest free run of the low 4 GiB and all that is free there.
fn free_low() -> (usize, usize) {
    let (mut at, mut largest, mut free) = (0usize, 0usize, 0usize);
    while at < LOW_END {
        // SAFETY: plain data, filled by the call below.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space into `info`.
        let got = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.RegionSize == 0 {
            break;
        }
        let end = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .min(LOW_END);
        if info.State == MEM_FREE {
            let run = end - at;
            largest = largest.max(run);
            free += run;
        }
        at = end;
    }
    (largest, free)
}
