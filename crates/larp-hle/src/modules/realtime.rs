// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The audio threads in the host's multimedia scheduling (MMCSS), task
//! "Pro Audio": the decoding threads of ours ([`decoder`]) and the title's mixer,
//! the thread that takes the decoder's output out of the rings
//! ([`mixer_consume`]). A member of the task keeps its turn when every
//! processor is busy with recording, pipelines and streaming, which a plain
//! priority above normal did not always give the decoder.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46,
//! `crates/kelvaroq-hle/src/modules/media/realtime_host.rs`, `realtime.rs`
//! and `priority.rs`, with its switches as fixed defaults (all on) and its
//! counters left out. A thread is raised to time critical before it joins,
//! so that the task's own priority is set from there, and is given a rank in
//! the task: the mixer above the decoder. While a thread is a member, a
//! priority the title sets for it is kept for later and not applied
//! ([`apply`]), since it would take the thread out of the task's level.
//!
//! Kelvaroq also puts the thread that fills the title's output stream in the
//! task. It knows that thread from its stand-in for the host's audio
//! endpoint objects, which this layer does not have (the title reaches the
//! host's WASAPI itself), so that thread is left as the title made it.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{
    CompareObjectHandles, DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_ACCESS_DENIED, HANDLE,
    SetLastError, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetThreadPriority, SetThreadPriority,
    THREAD_MODE_BACKGROUND_BEGIN, WaitForSingleObject,
};

/// `THREAD_PRIORITY_TIME_CRITICAL`.
const TIME_CRITICAL: i32 = 15;
/// The MMCSS task the audio threads join.
const TASK: &str = "Pro Audio";
/// How long after a refusal a thread asks again.
const RETRY_NS: u64 = 1_000_000_000;
/// The most threads taken for the title's mixer.
const MOST_MIXER_THREADS: u64 = 2;

type JoinFn = unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
type LeaveFn = unsafe extern "system" fn(*mut c_void) -> i32;
type RankFn = unsafe extern "system" fn(*mut c_void, i32) -> i32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Mixer,
    Decoder,
}

impl Role {
    /// The thread's rank in the task (`AVRT_PRIORITY`: high and normal).
    fn rank(self) -> i32 {
        match self {
            Self::Mixer => 2,
            Self::Decoder => 1,
        }
    }
}

/// Nanoseconds on a clock of this module's, never 0.
fn now_ns() -> u64 {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// A thread's membership of the task, left when dropped.
struct Membership {
    handle: *mut c_void,
    leave: LeaveFn,
}

impl Drop for Membership {
    fn drop(&mut self) {
        // SAFETY: the handle the join gave, left once.
        unsafe { (self.leave)(self.handle) };
    }
}

enum Joined {
    Member(Membership),
    Missing,
    Refused(Option<i32>),
}

/// The host's join and leave, if avrt.dll has them (said once if not).
fn avrt() -> Option<(JoinFn, LeaveFn)> {
    static AVRT: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    let (join, leave) = (*AVRT.get_or_init(|| {
        let found = crate::host::function("avrt.dll", "AvSetMmThreadCharacteristicsW")
            .zip(crate::host::function("avrt.dll", "AvRevertMmThreadCharacteristics"));
        if found.is_none() {
            tracing::warn!("audio: no MMCSS functions in avrt.dll; the audio threads keep their priority");
        }
        found
    }))?;
    // SAFETY: the addresses of avrt.dll's exports of these names, whose
    // signatures these are.
    Some(unsafe {
        (std::mem::transmute::<usize, JoinFn>(join), std::mem::transmute::<usize, LeaveFn>(leave))
    })
}

/// Has the calling thread join the task.
fn join() -> Joined {
    let Some((join, leave)) = avrt() else {
        return Joined::Missing;
    };
    let name: Vec<u16> = TASK.encode_utf16().chain([0]).collect();
    let mut index = 0u32;
    // SAFETY: a terminated name and a place for the task index.
    let handle = unsafe { join(name.as_ptr(), &mut index) };
    if handle.is_null() {
        Joined::Refused(std::io::Error::last_os_error().raw_os_error())
    } else {
        Joined::Member(Membership { handle, leave })
    }
}

/// Gives `member` the rank of `role` in the task; false if the host has no
/// such function or refuses.
fn set_rank(member: &Membership, role: Role) -> bool {
    static SET: OnceLock<Option<usize>> = OnceLock::new();
    let set = *SET.get_or_init(|| crate::host::function("avrt.dll", "AvSetMmThreadPriority"));
    set.is_some_and(|address| {
        // SAFETY: the address of avrt.dll's export of this name, whose
        // signature this is, and the handle of a live membership.
        unsafe { std::mem::transmute::<usize, RankFn>(address)(member.handle, role.rank()) != 0 }
    })
}

// The threads taken, and the title's priorities for them.

/// A thread raised to time critical for the task.
struct Active {
    thread: OwnedHandle,
    role: Role,
    /// The priority the thread had, or the last one the title set for it
    /// since: `None` if it was time critical already.
    resume: Option<i32>,
}

impl Active {
    fn matches(&self, thread: HANDLE) -> bool {
        // SAFETY: two thread handles; one of ours, one the caller's.
        unsafe { CompareObjectHandles(self.thread.as_raw_handle(), thread) != 0 }
    }

    fn running(&self) -> bool {
        // SAFETY: our own handle of the thread.
        unsafe { WaitForSingleObject(self.thread.as_raw_handle(), 0) != WAIT_OBJECT_0 }
    }
}

static THREADS: Mutex<Vec<Active>> = Mutex::new(Vec::new());

/// Takes the calling thread for `role` and raises it to time critical;
/// false if the role has its threads already, or the thread is not one for
/// it (a mixer below time critical: the title's mixer runs there).
fn enter(role: Role) -> std::io::Result<bool> {
    let mut active = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    active.retain(Active::running);
    let limit = match role {
        Role::Mixer => MOST_MIXER_THREADS,
        Role::Decoder => u64::MAX,
    };
    if active.iter().filter(|a| a.role == role).count() as u64 >= limit {
        return Ok(false);
    }
    // SAFETY: the calling thread's and process's pseudo handles.
    let (process, current) = unsafe { (GetCurrentProcess(), GetCurrentThread()) };
    // SAFETY: as above.
    let before = unsafe { GetThreadPriority(current) };
    if before == i32::MAX {
        return Err(std::io::Error::last_os_error());
    }
    if role == Role::Mixer && before < TIME_CRITICAL {
        return Ok(false);
    }
    let mut copy = std::ptr::null_mut();
    // SAFETY: a real handle of the calling thread, into `copy`.
    let ok = unsafe { DuplicateHandle(process, current, process, &mut copy, 0, 0, DUPLICATE_SAME_ACCESS) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the handle just made, owned from here.
    let thread = unsafe { OwnedHandle::from_raw_handle(copy) };
    let resume = (before < TIME_CRITICAL).then_some(before);
    // SAFETY: only the calling thread is raised, before MMCSS sets its own priority.
    if resume.is_some() && unsafe { SetThreadPriority(current, TIME_CRITICAL) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    active.push(Active { thread, role, resume });
    Ok(true)
}

/// How a thread may join for a role.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Admission {
    /// Taken ([`enter`]): time critical, ranked, asked again after a refusal.
    Protected,
    /// Not a thread for the role now.
    Ineligible,
    /// The thread could not be taken; it may still join as it is.
    Legacy,
}

fn admission(role: Role) -> Admission {
    match enter(role) {
        Ok(true) => Admission::Protected,
        Ok(false) => Admission::Ineligible,
        Err(error) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(?role, %error, "audio: using ordinary MMCSS scheduling"));
            Admission::Legacy
        }
    }
}

/// The title's `SetThreadPriority(thread, given)`, done by `set`: for a
/// thread taken for the task the priority is kept and not applied (and the
/// background mode refused), since the task's level is what the thread runs
/// at.
pub(super) fn apply(thread: HANDLE, given: i32, set: impl FnOnce() -> i32) -> i32 {
    if !matches!(given, -15 | -2..=2 | TIME_CRITICAL | THREAD_MODE_BACKGROUND_BEGIN) {
        return set();
    }
    let mut active = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(audio) = active.iter_mut().find(|a| a.matches(thread) && a.running()) else {
        drop(active);
        return set();
    };
    if given == THREAD_MODE_BACKGROUND_BEGIN {
        // SAFETY: the calling thread's last error.
        unsafe { SetLastError(ERROR_ACCESS_DENIED) };
        return 0;
    }
    audio.resume = Some(given);
    1
}

// A thread's place in the task.

/// The calling thread's membership of the task, asked for again after a
/// refusal ([`Task::retry`]).
pub(super) struct Task {
    who: &'static str,
    role: Role,
    protected: bool,
    member: Option<Membership>,
    /// When to ask again; `u64::MAX` for never.
    retry_at: u64,
}

impl Task {
    fn new(who: &'static str, role: Role, protected: bool) -> Self {
        let mut task = Self { who, role, protected, member: None, retry_at: 0 };
        task.retry();
        task
    }

    /// Joins the task if the thread is not a member and it is time to ask.
    pub(super) fn retry(&mut self) {
        if self.retry_at == u64::MAX {
            return;
        }
        let now = now_ns();
        if now < self.retry_at {
            return;
        }
        self.retry_at = u64::MAX;
        let who = self.who;
        match join() {
            Joined::Member(member) => {
                if self.protected && !set_rank(&member, self.role) {
                    tracing::warn!(thread = who, "audio: MMCSS kept the default task priority");
                }
                tracing::info!(thread = who, task = TASK, "audio: a thread joins its MMCSS task");
                self.member = Some(member);
            }
            Joined::Missing => {}
            Joined::Refused(error) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(thread = who, ?error, "audio: MMCSS refused a thread; it keeps its priority");
                });
                if self.protected {
                    self.retry_at = now.saturating_add(RETRY_NS);
                }
            }
        }
    }

    fn keep(self) -> Option<Self> {
        (self.protected || self.member.is_some()).then_some(self)
    }
}

/// Puts the calling thread, a decoding thread of ours named `who` (the XMA
/// decoder, a thread of `super::offload`), in the task at time critical.
/// The caller keeps the task and calls [`Task::retry`] on its rounds.
pub(super) fn decoder(who: &'static str) -> Task {
    let protected = admission(Role::Decoder) == Admission::Protected;
    if !protected {
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), TIME_CRITICAL) };
    }
    Task::new(who, Role::Decoder, protected)
}

thread_local! {
    // Never dropped: a title thread's membership ends with the thread, and
    // nothing of ours runs in its exit.
    static MIXER: RefCell<ManuallyDrop<Option<Task>>> = const { RefCell::new(ManuallyDrop::new(None)) };
    /// When this thread is next looked at for the mixer's place; `u64::MAX`
    /// for never.
    static MIXER_CHECK: Cell<u64> = const { Cell::new(0) };
}

static MIXER_PLACES: AtomicU64 = AtomicU64::new(0);

/// The calling thread takes XMA output out of a ring: it is the title's
/// mixer. A time-critical one (at most [`MOST_MIXER_THREADS`]) joins the
/// task; one that is not is looked at again a second later.
pub(super) fn mixer_consume() {
    let check = MIXER_CHECK.get();
    if check == u64::MAX {
        return;
    }
    let now = now_ns();
    if now < check {
        return;
    }
    MIXER_CHECK.set(u64::MAX);
    if let Some(mut task) = MIXER.with_borrow_mut(|held| held.take()) {
        task.retry();
        MIXER_CHECK.set(task.retry_at);
        MIXER.with_borrow_mut(|held| **held = Some(task));
        return;
    }
    let protected = match admission(Role::Mixer) {
        Admission::Protected => true,
        Admission::Ineligible => {
            MIXER_CHECK.set(now.saturating_add(RETRY_NS));
            return;
        }
        Admission::Legacy => {
            // SAFETY: the calling thread's pseudo handle.
            let priority = unsafe { GetThreadPriority(GetCurrentThread()) };
            let place = priority >= TIME_CRITICAL
                && MIXER_PLACES
                    .fetch_update(Relaxed, Relaxed, |n| (n < MOST_MIXER_THREADS).then_some(n + 1))
                    .is_ok();
            if !place {
                return;
            }
            false
        }
    };
    let task = Task::new("the title's mixer", Role::Mixer, protected);
    MIXER_CHECK.set(task.retry_at);
    MIXER.with_borrow_mut(|held| **held = task.keep());
}
