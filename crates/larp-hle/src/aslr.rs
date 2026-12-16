// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The game's process with bottom-up and high-entropy address
//! randomization on, whatever the system's setting.
//!
//! Windows can have both turned off system-wide (`MitigationOptions`). The
//! host then places every allocation without a fixed address (heaps, the
//! D3D12 runtime, the driver, thread stacks) from the lowest free address
//! up, inside the low 4 GiB, where the title's 32-bit memory must lie
//! (`modules::xmem`): over a long session a 32-bit allocation of the
//! title's can then fail. A process cannot change the policy for itself;
//! it is given at creation. So a `larp` that finds either off starts itself
//! again with both on ([`relaunch_if_off`]), waits, and ends with the
//! child's exit code; the child finds them on and runs the game.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46,
//! `engine/apps/kelvaroq-engine/src/engine_process.rs` and `aslr.rs`, whose
//! launcher starts its engine this way (always, `KELVAROQ_FORCE_BOTTOMUP_ASLR`
//! on by default).

use std::ffi::{OsStr, OsString};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{
    CREATE_UNICODE_ENVIRONMENT, CreateProcessW, DeleteProcThreadAttributeList,
    EXTENDED_STARTUPINFO_PRESENT, GetCurrentProcess, GetExitCodeProcess, GetProcessMitigationPolicy,
    INFINITE, InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY, PROCESS_INFORMATION,
    ProcessASLRPolicy, STARTF_USESTDHANDLES, STARTUPINFOEXW, WaitForSingleObject,
};

/// `PROCESS_CREATION_MITIGATION_POLICY_BOTTOM_UP_ASLR_ALWAYS_ON` and
/// `..._HIGH_ENTROPY_ASLR_ALWAYS_ON`.
const POLICY: u64 = 1 << 16 | 1 << 20;

fn checked(ok: i32) -> io::Result<()> {
    if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

/// Whether bottom-up and high-entropy randomization are on for this
/// process (`PROCESS_MITIGATION_ASLR_POLICY`'s bits 0 and 2).
fn effective() -> io::Result<(bool, bool)> {
    let mut flags = 0u32;
    // SAFETY: this process, and room for the policy's one word of flags.
    checked(unsafe {
        GetProcessMitigationPolicy(GetCurrentProcess(), ProcessASLRPolicy, (&raw mut flags).cast(), size_of_val(&flags))
    })?;
    Ok((flags & 1 != 0, flags & 4 != 0))
}

/// Says so in the log if this process runs with either randomization off:
/// the start again did not happen or did not take.
pub fn report() {
    match effective() {
        Ok((true, true)) => {}
        Ok((bottom_up, high_entropy)) => {
            tracing::warn!(bottom_up, high_entropy, "ASLR: off for this process; host allocations may compete for 32-bit addresses");
        }
        Err(error) => tracing::warn!(%error, "ASLR: process policy unavailable"),
    }
}

fn wide(text: &OsStr) -> io::Result<Vec<u16>> {
    let mut units: Vec<_> = text.encode_wide().collect();
    if units.contains(&0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "embedded NUL"));
    }
    units.push(0);
    Ok(units)
}

/// A command line of `program` and `args`, each quoted as the C runtime
/// reads them back.
fn command_line(program: &OsStr, args: &[OsString]) -> io::Result<Vec<u16>> {
    let mut line = Vec::new();
    let quote = u16::from(b'"');
    let slash = u16::from(b'\\');
    for arg in std::iter::once(program).chain(args.iter().map(OsString::as_os_str)) {
        if !line.is_empty() {
            line.push(u16::from(b' '));
        }
        line.push(quote);
        let mut pending = 0;
        for c in arg.encode_wide() {
            if c == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "NUL in argument"));
            }
            if c == slash {
                pending += 1;
                continue;
            }
            let count = if c == quote { 2 * pending + 1 } else { pending };
            line.extend(std::iter::repeat_n(slash, count));
            line.push(c);
            pending = 0;
        }
        line.extend(std::iter::repeat_n(slash, 2 * pending));
        line.push(quote);
    }
    line.push(0);
    Ok(line)
}

/// This process's environment with `add` set, as a block for the new
/// process (sorted by name, as the system wants it).
fn environment(add: Option<(&str, &str)>) -> io::Result<Vec<u16>> {
    let mut vars: Vec<_> = std::env::vars_os().collect();
    if let Some((name, value)) = add {
        vars.retain(|(key, _)| !key.eq_ignore_ascii_case(name));
        vars.push((name.into(), value.into()));
    }
    vars.sort_by_cached_key(|(name, _)| name.to_string_lossy().to_uppercase().encode_utf16().collect::<Vec<_>>());
    let mut block = Vec::new();
    for (mut key, value) in vars {
        key.push("=");
        key.push(value);
        block.extend(wide(&key)?);
    }
    if block.is_empty() {
        block.push(0);
    }
    block.push(0);
    Ok(block)
}

/// An inheritable copy of a standard handle, or of the null device where
/// this process has none.
fn duplicate(source: &dyn AsRawHandle, input: bool) -> io::Result<OwnedHandle> {
    let mut handle = source.as_raw_handle();
    let device;
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        device = std::fs::OpenOptions::new().read(input).write(!input).open("NUL")?;
        handle = device.as_raw_handle();
    }
    let mut copy = null_mut();
    // SAFETY: a handle of this process, copied into this process.
    unsafe {
        let me = GetCurrentProcess();
        checked(DuplicateHandle(me, handle, me, &mut copy, 0, 1, DUPLICATE_SAME_ACCESS))?;
        Ok(OwnedHandle::from_raw_handle(copy))
    }
}

/// A process attribute list with room for two attributes.
struct Attributes(Vec<usize>);

impl Attributes {
    fn new() -> io::Result<Self> {
        let mut bytes = 0;
        // SAFETY: the first call asks for the size, the second fills a
        // buffer of that size.
        unsafe {
            InitializeProcThreadAttributeList(null_mut(), 2, 0, &mut bytes);
            if bytes == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut list = vec![0usize; bytes.div_ceil(size_of::<usize>())];
            checked(InitializeProcThreadAttributeList(list.as_mut_ptr().cast(), 2, 0, &mut bytes))?;
            Ok(Self(list))
        }
    }

    fn ptr(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.0.as_mut_ptr().cast()
    }
}

impl Drop for Attributes {
    fn drop(&mut self) {
        // SAFETY: a list `new` initialised.
        unsafe { DeleteProcThreadAttributeList(self.ptr()) };
    }
}

/// Starts this executable with `args` and both randomizations on. The new
/// process gets this one's standard handles and working directory, its
/// environment with `add` set, and of this process's other handles only
/// `also` (inheritable ones). Gives the new process's handle.
pub(crate) fn spawn(args: &[OsString], add: Option<(&str, &str)>, also: &[HANDLE]) -> io::Result<OwnedHandle> {
    let exe = std::env::current_exe()?;
    let exe_wide = wide(exe.as_os_str())?;
    let mut line = command_line(exe.as_os_str(), args)?;
    let env = environment(add)?;
    let input = duplicate(&io::stdin(), true)?;
    let output = duplicate(&io::stdout(), false)?;
    let error = duplicate(&io::stderr(), false)?;
    let mut handles: Vec<HANDLE> = vec![input.as_raw_handle(), output.as_raw_handle(), error.as_raw_handle()];
    handles.extend_from_slice(also);
    let policy = POLICY;
    let mut list = Attributes::new()?;
    // SAFETY: plain data; all zero is valid for both.
    let (mut process, mut info): (PROCESS_INFORMATION, STARTUPINFOEXW) = unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
    // SAFETY: the attributes' data (`policy`, `handles`) and every string
    // live until the process is created; the handles are inheritable.
    unsafe {
        for (attribute, data, size) in [
            (PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY, (&raw const policy).cast::<std::ffi::c_void>(), size_of_val(&policy)),
            (PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.as_ptr().cast(), size_of_val(&handles[..])),
        ] {
            checked(windows_sys::Win32::System::Threading::UpdateProcThreadAttribute(
                list.ptr(),
                0,
                attribute as usize,
                data,
                size,
                null_mut(),
                null(),
            ))?;
        }
        info.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        info.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        info.StartupInfo.hStdInput = handles[0];
        info.StartupInfo.hStdOutput = handles[1];
        info.StartupInfo.hStdError = handles[2];
        info.lpAttributeList = list.ptr();
        checked(CreateProcessW(
            exe_wide.as_ptr(),
            line.as_mut_ptr(),
            null(),
            null(),
            1,
            CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            env.as_ptr().cast(),
            null(),
            &info.StartupInfo,
            &mut process,
        ))?;
        drop(OwnedHandle::from_raw_handle(process.hThread));
        Ok(OwnedHandle::from_raw_handle(process.hProcess))
    }
}

/// Whether the process that started this one runs the same executable
/// file name and is still there: this one is then the start again, or the
/// title's own relaunch.
fn started_by_ourselves() -> bool {
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
    };
    // SAFETY: a snapshot of the process list, owned and closed here.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return false;
    }
    // SAFETY: the snapshot just made.
    let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot) };
    let mut names = std::collections::HashMap::new();
    // SAFETY: plain data, sized as the calls want it.
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
    // SAFETY: a live snapshot and a sized entry.
    let mut more = unsafe { Process32FirstW(snapshot.as_raw_handle(), &mut entry) } != 0;
    while more {
        let len = entry.szExeFile.iter().position(|&c| c == 0).unwrap_or(entry.szExeFile.len());
        names.insert(entry.th32ProcessID, (entry.th32ParentProcessID, String::from_utf16_lossy(&entry.szExeFile[..len])));
        // SAFETY: as above.
        more = unsafe { Process32NextW(snapshot.as_raw_handle(), &mut entry) } != 0;
    }
    let Some((parent, own)) = names.get(&std::process::id()) else {
        return false;
    };
    names.get(parent).is_some_and(|(_, name)| name.eq_ignore_ascii_case(own))
}

/// The child the console's close waits for ([`on_console`]).
static CHILD: AtomicUsize = AtomicUsize::new(0);

/// The waiting process's answer to the console: Ctrl+C and Ctrl+Break are
/// the game's to act on (it is in the same console and gets them too), and
/// at a close, logoff or shutdown this process stays until the game has
/// ended, since its own end would end the game at once ([`keep_together`]).
unsafe extern "system" fn on_console(event: u32) -> i32 {
    // `CTRL_C_EVENT` and `CTRL_BREAK_EVENT`.
    if event > 1 {
        let child = CHILD.load(Ordering::Acquire) as HANDLE;
        if !child.is_null() {
            // SAFETY: the child's handle, open as long as this process runs.
            unsafe { WaitForSingleObject(child, INFINITE) };
        }
    }
    1
}

/// Ends `child` with this process, however this one ends: whoever stops
/// the process they started (a script, the task manager) stops the game.
/// What the game starts itself (the title's relaunch) is left out of that.
fn keep_together(child: HANDLE) {
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    // SAFETY: a job of our own, never closed: it lives as long as this
    // process, and its close is what ends the child.
    unsafe {
        let job = CreateJobObjectW(null(), null());
        if job.is_null() {
            return;
        }
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK;
        if SetInformationJobObject(job, JobObjectExtendedLimitInformation, (&raw const limits).cast(), size_of_val(&limits) as u32) != 0 {
            AssignProcessToJobObject(job, child);
        }
    }
}

/// If this process runs with bottom-up or high-entropy randomization off:
/// starts it again with both on, waits for that process and gives its exit
/// code, with which the caller ends. `None` if both are on, if this process
/// is itself such a start (the policy did not take: [`report`] says so
/// later), or if the start failed; the caller then runs the game itself.
/// Call before anything is logged or opened: the child does all of that.
pub fn relaunch_if_off() -> Option<i32> {
    if !matches!(effective(), Ok((bottom_up, high_entropy)) if !bottom_up || !high_entropy) || started_by_ourselves() {
        return None;
    }
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let child = spawn(&args, None, &[]).ok()?;
    CHILD.store(child.as_raw_handle() as usize, Ordering::Release);
    keep_together(child.as_raw_handle());
    // SAFETY: a handler that only waits for the child; the child's handle
    // stays open until this process ends.
    unsafe {
        windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(on_console), 1);
        let mut code = 1u32;
        if WaitForSingleObject(child.as_raw_handle(), INFINITE) == WAIT_OBJECT_0 {
            GetExitCodeProcess(child.as_raw_handle(), &mut code);
        }
        // The handle is not closed: the console's handler may still read it.
        std::mem::forget(child);
        Some(code as i32)
    }
}
