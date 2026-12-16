// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! `xaudio2_9.dll`: the host's XAudio2, which the title plays its videos'
//! sound through, behind a thin engine of ours.
//!
//! The API is the console's, but three things the title may pass are not
//! the host's: creation flags only the console knows (the host refuses the
//! whole call for one unknown bit), the console's name for an output device
//! (no device of the host has it), and a thread on which the console needs
//! no COM initialisation where the host does. Each failed the videos' sound
//! alone, with the picture going on. The engine drops the flags, asks for
//! Windows' default output, initialises COM and asks again when the host
//! says it is missing, and as a last resort asks for the output's own
//! channel count and rate. Every other method goes to the host as it is.
#![allow(non_snake_case)]
// Title code calls these through its import table and the engine's method
// table, passing pointers the real API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::xgameruntime::{Guid, HRESULT, S_OK};
use crate::{HleExport, HleModule};

const IID_UNKNOWN: Guid = Guid { data1: 0, data2: 0, data3: 0, data4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46] };
const IID_XAUDIO2: Guid =
    Guid { data1: 0x2B02_E3CF, data2: 0x2E0B, data3: 0x4EC3, data4: [0xBE, 0x45, 0x1B, 0x2A, 0x3F, 0xE7, 0x21, 0x0D] };

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const ERROR_MOD_NOT_FOUND: HRESULT = 0x8007_007E_u32 as i32;
const CO_E_NOTINITIALIZED: HRESULT = 0x8004_01F0_u32 as i32;

/// The creation flags the host's XAudio2 2.9 knows: for the engine
/// (`XAUDIO2_DEBUG_ENGINE` is long gone; 1.0 quantum, no virtual client,
/// no default processor), and for a mastering voice (no virtual client).
const ENGINE_FLAGS: u32 = 0x2000 | 0x8000 | 0x1_0000;
const MASTERING_FLAGS: u32 = 0x1_0000;
/// `AudioCategory_GameEffects`, the default stream category.
const GAME_EFFECTS: u32 = 6;

type Out = *mut *mut c_void;
/// A host object: its first field is its method table.
type Host = *mut *const usize;

/// Method `n` of the host object `this`.
///
/// # Safety
/// `this` is a live COM object whose method `n` has the signature `F`.
unsafe fn method<F: Copy>(this: Host, n: usize) -> F {
    // SAFETY: by the contract; `F` is a function pointer, as wide as the entry.
    unsafe { std::mem::transmute_copy(&*(*this).add(n)) }
}

pub extern "system" fn XAudio2Create(out: Out, flags: u32, processor: u32) -> HRESULT {
    static HOST: OnceLock<Option<usize>> = OnceLock::new();
    let Some(create) = *HOST.get_or_init(|| crate::host::function("xaudio2_9.dll", "XAudio2Create")) else {
        return ERROR_MOD_NOT_FOUND;
    };
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the host exports this function with this signature.
    let create: extern "system" fn(Out, u32, u32) -> HRESULT = unsafe { std::mem::transmute(create) };
    let hr = create(out, flags & ENGINE_FLAGS, processor);
    // SAFETY: checked above; the host wrote it or left it.
    let engine = unsafe { *out };
    if hr < 0 || engine.is_null() {
        tracing::warn!(hr = format_args!("{:#010x}", hr as u32), "videos' sound: the host gave no XAudio2 engine");
        return hr;
    }
    let ours = Box::new(Engine {
        methods: &METHODS,
        host: engine.cast(),
        refs: AtomicU32::new(1),
    });
    // SAFETY: as above.
    unsafe { out.write(Box::into_raw(ours).cast()) };
    hr
}

/// `IXAudio2`, in front of the host's.
#[repr(C)]
struct Engine {
    methods: &'static Methods,
    host: Host,
    refs: AtomicU32,
}

#[repr(C)]
struct Methods {
    query_interface: extern "system" fn(*mut Engine, *const Guid, Out) -> HRESULT,
    add_ref: extern "system" fn(*mut Engine) -> u32,
    release: extern "system" fn(*mut Engine) -> u32,
    register: extern "system" fn(*mut Engine, *mut c_void) -> HRESULT,
    unregister: extern "system" fn(*mut Engine, *mut c_void),
    source_voice:
        extern "system" fn(*mut Engine, Out, *const u8, u32, f32, *mut c_void, *const c_void, *const c_void) -> HRESULT,
    submix_voice: extern "system" fn(*mut Engine, Out, u32, u32, u32, u32, *const c_void, *const c_void) -> HRESULT,
    mastering_voice: extern "system" fn(*mut Engine, Out, u32, u32, u32, *const u16, *const c_void, u32) -> HRESULT,
    start: extern "system" fn(*mut Engine) -> HRESULT,
    stop: extern "system" fn(*mut Engine),
    commit: extern "system" fn(*mut Engine, u32) -> HRESULT,
    performance: extern "system" fn(*mut Engine, *mut c_void),
    debug: extern "system" fn(*mut Engine, *const c_void, *mut c_void),
}

static METHODS: Methods = Methods {
    query_interface,
    add_ref,
    release,
    register,
    unregister,
    source_voice,
    submix_voice,
    mastering_voice,
    start,
    stop,
    commit,
    performance,
    debug,
};

/// The host's engine behind ours.
fn host(this: *mut Engine) -> Host {
    // SAFETY: the title calls methods only on an engine it holds.
    unsafe { (*this).host }
}

extern "system" fn query_interface(this: *mut Engine, iid: *const Guid, out: Out) -> HRESULT {
    if iid.is_null() || out.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked above.
    let asked = unsafe { &*iid };
    if *asked == IID_UNKNOWN || *asked == IID_XAUDIO2 {
        add_ref(this);
        // SAFETY: checked above.
        unsafe { out.write(this.cast()) };
        return S_OK;
    }
    let host = host(this);
    // SAFETY: `IUnknown::QueryInterface` of the host's engine.
    let f: extern "system" fn(Host, *const Guid, Out) -> HRESULT = unsafe { method(host, 0) };
    f(host, iid, out)
}

extern "system" fn add_ref(this: *mut Engine) -> u32 {
    // SAFETY: as for `host`.
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "system" fn release(this: *mut Engine) -> u32 {
    // SAFETY: as for `host`.
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) } - 1;
    if left == 0 {
        // SAFETY: the last reference; made by `Box::into_raw` in `XAudio2Create`.
        let ours = unsafe { Box::from_raw(this) };
        // SAFETY: `IUnknown::Release` of the host's engine, held once by ours.
        let f: extern "system" fn(Host) -> u32 = unsafe { method(ours.host, 2) };
        f(ours.host);
    }
    left
}

extern "system" fn register(this: *mut Engine, callback: *mut c_void) -> HRESULT {
    let host = host(this);
    // SAFETY: `IXAudio2::RegisterForCallbacks`.
    let f: extern "system" fn(Host, *mut c_void) -> HRESULT = unsafe { method(host, 3) };
    f(host, callback)
}

extern "system" fn unregister(this: *mut Engine, callback: *mut c_void) {
    let host = host(this);
    // SAFETY: `IXAudio2::UnregisterForCallbacks`.
    let f: extern "system" fn(Host, *mut c_void) = unsafe { method(host, 4) };
    f(host, callback)
}

#[allow(clippy::too_many_arguments)]
extern "system" fn source_voice(
    this: *mut Engine,
    voice: Out,
    format: *const u8,
    flags: u32,
    ratio: f32,
    callback: *mut c_void,
    sends: *const c_void,
    effects: *const c_void,
) -> HRESULT {
    let host = host(this);
    // SAFETY: `IXAudio2::CreateSourceVoice`.
    let f: extern "system" fn(Host, Out, *const u8, u32, f32, *mut c_void, *const c_void, *const c_void) -> HRESULT =
        unsafe { method(host, 5) };
    f(host, voice, format, flags, ratio, callback, sends, effects)
}

#[allow(clippy::too_many_arguments)]
extern "system" fn submix_voice(
    this: *mut Engine,
    voice: Out,
    channels: u32,
    rate: u32,
    flags: u32,
    stage: u32,
    sends: *const c_void,
    effects: *const c_void,
) -> HRESULT {
    let host = host(this);
    // SAFETY: `IXAudio2::CreateSubmixVoice`.
    let f: extern "system" fn(Host, Out, u32, u32, u32, u32, *const c_void, *const c_void) -> HRESULT =
        unsafe { method(host, 6) };
    f(host, voice, channels, rate, flags, stage, sends, effects)
}

/// `IXAudio2::CreateMasteringVoice` on Windows' default output, whatever
/// device the title names: a console name is no device here.
#[allow(clippy::too_many_arguments)]
extern "system" fn mastering_voice(
    this: *mut Engine,
    voice: Out,
    channels: u32,
    rate: u32,
    flags: u32,
    _console_device: *const u16,
    effects: *const c_void,
    category: u32,
) -> HRESULT {
    let host = host(this);
    // SAFETY: `IXAudio2::CreateMasteringVoice`.
    let f: extern "system" fn(Host, Out, u32, u32, u32, *const u16, *const c_void, u32) -> HRESULT =
        unsafe { method(host, 7) };
    let flags = flags & MASTERING_FLAGS;
    let mut hr = f(host, voice, channels, rate, flags, std::ptr::null(), effects, category);
    if hr == CO_E_NOTINITIALIZED {
        // The voice opens the output through COM, on the title's thread.
        if let Some(init) = crate::host::function("combase.dll", "CoInitializeEx") {
            // SAFETY: the host exports this function with this signature.
            let init: extern "system" fn(*const c_void, u32) -> HRESULT = unsafe { std::mem::transmute(init) };
            init(std::ptr::null(), 0);
        }
        hr = f(host, voice, channels, rate, flags, std::ptr::null(), effects, category);
    }
    if hr < 0 {
        // The output's own channel count and rate, as a plain game stream.
        let first = hr;
        hr = f(host, voice, 0, 0, flags, std::ptr::null(), effects, GAME_EFFECTS);
        tracing::warn!(
            channels,
            rate,
            first = format_args!("{:#010x}", first as u32),
            hr = format_args!("{:#010x}", hr as u32),
            "videos' sound: the output refused the title's format; asked for its own"
        );
    }
    hr
}

extern "system" fn start(this: *mut Engine) -> HRESULT {
    let host = host(this);
    // SAFETY: `IXAudio2::StartEngine`.
    let f: extern "system" fn(Host) -> HRESULT = unsafe { method(host, 8) };
    f(host)
}

extern "system" fn stop(this: *mut Engine) {
    let host = host(this);
    // SAFETY: `IXAudio2::StopEngine`.
    let f: extern "system" fn(Host) = unsafe { method(host, 9) };
    f(host)
}

extern "system" fn commit(this: *mut Engine, operation: u32) -> HRESULT {
    let host = host(this);
    // SAFETY: `IXAudio2::CommitChanges`.
    let f: extern "system" fn(Host, u32) -> HRESULT = unsafe { method(host, 10) };
    f(host, operation)
}

extern "system" fn performance(this: *mut Engine, data: *mut c_void) {
    let host = host(this);
    // SAFETY: `IXAudio2::GetPerformanceData`.
    let f: extern "system" fn(Host, *mut c_void) = unsafe { method(host, 11) };
    f(host, data)
}

extern "system" fn debug(this: *mut Engine, config: *const c_void, reserved: *mut c_void) {
    let host = host(this);
    // SAFETY: `IXAudio2::SetDebugConfiguration`.
    let f: extern "system" fn(Host, *const c_void, *mut c_void) = unsafe { method(host, 12) };
    f(host, config, reserved)
}

pub(crate) fn module() -> HleModule {
    let address = XAudio2Create as *const () as usize;
    HleModule {
        dlls: &["xaudio2_9.dll", "xaudio2_9redist.dll"],
        // By ordinal 1 and by name: the same function on the console and here.
        exports: vec![HleExport { name: "#1", address }, HleExport { name: "XAudio2Create", address }],
    }
}
