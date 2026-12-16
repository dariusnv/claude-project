// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The title's waits on one object look at the object for a moment before
//! they block.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46
//! (`crates/kelvaroq-hle/src/modules/system/waits.rs`, `waits/probe.rs`),
//! with its budget fixed at what it picks from 12 processors up and without
//! its counters. A wait the title's other thread satisfies within
//! microseconds, a job handed over or an event set right after, otherwise
//! costs a sleep and a wake, which under load is far longer than the wait
//! was for. An alertable wait and one with no timeout are the system's as
//! they are.
#![allow(non_snake_case)]

use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{self, INFINITE};

use crate::{HleModule, hle_export};

/// How long a wait looks at its object before it blocks.
const PROBE: Duration = Duration::from_micros(50);

/// `native(timeout)` for `ms`: with a timeout of 0 about once a microsecond
/// for [`PROBE`], then with what is left of `ms`. A probe that fails is the
/// wait's answer, with the last error it set.
fn wait(ms: u32, alertable: bool, mut native: impl FnMut(u32) -> u32) -> u32 {
    if ms == 0 || alertable {
        return native(ms);
    }
    let start = Instant::now();
    let mut next = Duration::ZERO;
    loop {
        let now = start.elapsed();
        if now >= PROBE {
            break;
        }
        if now < next {
            std::hint::spin_loop();
            continue;
        }
        let status = native(0);
        if status != WAIT_TIMEOUT {
            return status;
        }
        next = now + Duration::from_micros(1);
    }
    if ms == INFINITE {
        return native(INFINITE);
    }
    match ms - start.elapsed().as_millis().min(u128::from(ms)) as u32 {
        0 => WAIT_TIMEOUT,
        left => native(left),
    }
}

pub extern "system" fn WaitForSingleObject(handle: HANDLE, ms: u32) -> u32 {
    // SAFETY: the title's own call, passed on.
    wait(ms, false, |timeout| unsafe { Threading::WaitForSingleObject(handle, timeout) })
}

pub extern "system" fn WaitForSingleObjectEx(handle: HANDLE, ms: u32, alertable: i32) -> u32 {
    // SAFETY: the title's own call, passed on.
    wait(ms, alertable != 0, |timeout| unsafe { Threading::WaitForSingleObjectEx(handle, timeout, alertable) })
}

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(WaitForSingleObject), hle_export!(WaitForSingleObjectEx)],
    }
}
