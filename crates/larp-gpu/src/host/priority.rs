// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The threads that carry submissions to the card and land them, in the
//! multimedia scheduler's "Games" task.
//!
//! Such a thread is on every frame's path and sleeps until it is given
//! work. At a priority the title's threads also have, it waited for a
//! processor behind the driver's compiler threads and whatever else the PC
//! ran. In the "Games" task Windows runs it ahead of those for as long as
//! it has work, and the audio threads' task stays ahead of it. Only on a
//! PC with more than twelve processors: with fewer, the title's own threads
//! need every one of them, and the thread keeps the priority it has.

use std::sync::OnceLock;

use windows_sys::Win32::Foundation::HANDLE;

type Join = unsafe extern "system" fn(task: *const u16, index: *mut u32) -> HANDLE;

fn join() -> Option<Join> {
    static JOIN: OnceLock<Option<usize>> = OnceLock::new();
    let found = *JOIN.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
        // SAFETY: a NUL-terminated name; System32 only.
        let module = unsafe { LoadLibraryExW(windows_sys::core::w!("avrt.dll"), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast()) }.map(|f| f as usize)
    });
    // SAFETY: the export's documented signature.
    found.map(|f| unsafe { std::mem::transmute::<usize, Join>(f) })
}

/// Enters the calling thread, one that never ends, in the "Games" task
/// where the PC has more than twelve processors. Its priority otherwise
/// stays what the caller set (`super::frame_priority`).
pub(crate) fn enter() {
    if std::thread::available_parallelism().map_or(1, usize::from) <= 12 {
        return;
    }
    if let Some(join) = join() {
        let mut task = 0;
        // SAFETY: a NUL-terminated task name and a place for its index. The
        // membership lasts as long as the thread, which the process ends.
        let _ = unsafe { join(windows_sys::core::w!("Games"), &mut task) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_task_is_joined_through_the_system_library() {
        let join = super::join().expect("avrt.dll exports AvSetMmThreadCharacteristicsW");
        let mut task = 0;
        // SAFETY: as in `enter`; this test's thread ends with the membership.
        let member = unsafe { join(windows_sys::core::w!("Games"), &mut task) };
        assert!(!member.is_null());
    }
}
