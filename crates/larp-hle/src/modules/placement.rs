//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; on the host those numbers name other processors, so
//! the title's masks are not passed on and the host's scheduler spreads its
//! threads over all the process's processors. The older call for the same,
//! `SetThreadAffinityMask`, is answered likewise for whichever title image
//! or middleware makes it (as fablinoo/kelvaroq@0.3.1-test.46 does where it
//! places threads itself, `crates/kelvaroq-hle/src/modules/system/placement.rs`).
//!
//! The title also raises some of its threads above normal, as the console
//! schedules them. On the host they share sixteen processors with the
//! layer's own threads (recording, pipelines, streaming), which run at
//! normal or below and would wait behind them: a priority the title asks
//! for above normal is given as normal, but for time critical, which is
//! kept ([`SetThreadPriority`]; from fablinoo/kelvaroq@0.3.1-test.46,
//! `crates/kelvaroq-hle/src/modules/system/placement.rs` `given_priority`,
//! GPL-3.0-or-later, the Kelvaroq contributors).
//!
//! At its start the title turns the host's wake boost off for its whole
//! process (`SetProcessPriorityBoost(process, TRUE)`, its only call of it),
//! so every thread woken from a wait, the layer's too, waited its turn at
//! its base priority. The call is answered done and not passed on
//! ([`SetProcessPriorityBoost`]; from TrustNo1/Darner@31fd6961,
//! GPL-3.0-or-later).
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// The title's placement of a thread: not passed on (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    if previous.is_null() {
        return 1;
    }
    // What the thread has, as the call would have told it.
    let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
    get(thread, previous)
}

/// A title image's placement of a thread by mask: not passed on (the
/// module's text). The call's answer is the thread's mask before it; the
/// process's is given, which is what a thread nobody placed has. 0 (the
/// call failed) only if the host would not say.
pub extern "system" fn SetThreadAffinityMask(_thread: *mut c_void, _mask: usize) -> usize {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        return 0;
    }
    allowed
}

/// The priority a title thread is given for the one it asks for: its own up
/// to normal, normal for one above it, and time critical as asked. A value
/// that is no priority (the background modes) is passed on.
fn given_priority(asked: i32) -> i32 {
    const IDLE: i32 = -15;
    const NORMAL: i32 = 0;
    const TIME_CRITICAL: i32 = 15;
    if !(IDLE..TIME_CRITICAL).contains(&asked) {
        return asked;
    }
    asked.min(NORMAL)
}

/// The title's priority for a thread, held at normal at most (the module's
/// text). For an audio thread in the host's "Pro Audio" task it is kept
/// and not applied (`super::realtime::apply`).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let given = given_priority(priority);
    super::realtime::apply(thread, given, || set(thread, given))
}

/// The title's call turning the process's wake boost off: answered done,
/// and the boost every Windows process starts with is kept (the module's
/// text).
pub extern "system" fn SetProcessPriorityBoost(_process: *mut c_void, _disable: i32) -> i32 {
    1
}

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(SetThreadPriority),
            hle_export!(SetProcessPriorityBoost),
        ],
    }
}
