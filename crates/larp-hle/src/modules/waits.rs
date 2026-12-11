//! The title's `Sleep`, passed to the host.
#![allow(non_snake_case)]

use crate::{HleModule, hle_export};

/// `Sleep(ms)`.
extern "system" fn Sleep(ms: u32) {
    // SAFETY: plain wait.
    unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(Sleep)],
    }
}
