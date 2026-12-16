// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The NVIDIA driver's shader cache file of the game, kept from growing
//! without end.
//!
//! The driver keeps what it compiled for one program in one file of
//! `%LOCALAPPDATA%\NVIDIA\DXCache` (sixteen hex digits, `.nvph`) and maps it
//! whole at a start. Nothing bounds it when the driver's cache size is set
//! to unlimited, and every build of ours with other shader bytes leaves
//! entries in it that are never read again. So:
//!
//! * while the game runs, the file of that folder the driver has mapped
//!   into this process is found and its name kept in the cache folder
//!   ([`learn`]);
//! * at a start, before the device is made, a known file over this PC's
//!   threshold is set aside (renamed `.old`; the driver makes a new one),
//!   and one set aside seven days or longer ago is deleted ([`at_start`]).
//!
//! Only files known by their exact names from an earlier run are touched.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46,
//! `launcher/src/launcher/DriverCache.cs` (threshold, set aside, delete
//! later) and `engine/crates/kelvaroq-hle/src/settings/driver_cache.rs`
//! (the mapped files of the process). Its launcher also sets the file aside
//! whenever its shader cache changed with a version. That is not done here:
//! our builds change far more often, and the driver's cache is what makes
//! the pipelines of a new build compile quickly where their shaders did not
//! change.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The note's file in the cache folder: lines `known <name>` and
/// `aside <name> <seconds since 1970>`.
const NOTE: &str = "driver-cache.txt";
/// How long a file set aside is kept.
const KEPT_FOR: Duration = Duration::from_secs(7 * 24 * 3600);
/// The most names kept.
const KNOWN_MOST: usize = 16;
/// When, after the start, the mapped files are looked at: once the menu
/// has had the driver map its cache (`larp_gpu::drivercache`), and once
/// more for a slow first start.
const LOOKS: [Duration; 2] = [Duration::from_secs(120), Duration::from_secs(600)];

#[derive(Default, PartialEq, Clone)]
struct Note {
    known: Vec<String>,
    aside: Vec<(String, u64)>,
}

impl Note {
    fn read(path: &Path) -> Note {
        let mut note = Note::default();
        for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words[..] {
                ["known", name] if ours(name) => note.known.push(name.to_owned()),
                ["aside", name, at] if set_aside_name(name) => {
                    if let Ok(at) = at.parse() {
                        note.aside.push((name.to_owned(), at));
                    }
                }
                _ => {}
            }
        }
        note
    }

    fn write(&self, path: &Path) {
        let mut text = String::new();
        for name in &self.known {
            text += &format!("known {name}\n");
        }
        for (name, at) in &self.aside {
            text += &format!("aside {name} {at}\n");
        }
        if let Err(error) = std::fs::write(path, text) {
            tracing::warn!(%error, "driver cache: the note of its file was not written");
        }
    }
}

/// Whether `name` is a driver cache file's: sixteen hex digits and `.nvph`.
fn ours(name: &str) -> bool {
    name.strip_suffix(".nvph").is_some_and(|stem| {
        stem.len() == 16 && stem.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// Whether `name` is one a cache file is set aside under: its own, `.old`
/// and a number from 2 to 99 or none.
fn set_aside_name(name: &str) -> bool {
    name.split_once(".old").is_some_and(|(file, number)| {
        ours(file) && (number.is_empty() || number.parse::<u32>().is_ok_and(|n| (2..100).contains(&n) && !number.starts_with('0')))
    })
}

fn folder() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("NVIDIA").join("DXCache"))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

/// The size a cache file may have on this PC: 8 GiB with 16 GiB of memory
/// or less, 16 GiB up to 32 GiB, 32 GiB beyond.
fn threshold() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ram = if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { m.ullTotalPhys } else { 0 };
    let gib = (ram + (1 << 29)) >> 30;
    (if gib <= 16 { 8 } else if gib <= 32 { 16 } else { 32 }) << 30
}

/// Before the device is made: deletes what was set aside long enough ago
/// and sets aside a known file over the threshold, then has a thread learn
/// this run's file. `cache_dir` holds the note.
pub fn at_start(cache_dir: &Path) {
    let path = cache_dir.join(NOTE);
    let Some(folder) = folder() else { return };
    let before = Note::read(&path);
    let mut note = before.clone();
    let now = now();
    note.aside.retain(|(name, at)| {
        if now.saturating_sub(*at) < KEPT_FOR.as_secs() {
            return true;
        }
        match std::fs::remove_file(folder.join(name)) {
            Ok(()) => {
                tracing::info!(file = %name, "driver cache: deleted, set aside a week ago");
                false
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => {
                tracing::warn!(file = %name, %error, "driver cache: a file set aside was not deleted");
                true
            }
        }
    });
    let threshold = threshold();
    for name in &note.known {
        let from = folder.join(name);
        let bytes = std::fs::metadata(&from).map_or(0, |m| m.len());
        if bytes <= threshold {
            continue;
        }
        let free = (1..100).map(|n| format!("{name}.old{}", if n == 1 { String::new() } else { n.to_string() })).find(|to| !folder.join(to).exists());
        let Some(to) = free else { continue };
        match std::fs::rename(&from, folder.join(&to)) {
            Ok(()) => {
                tracing::warn!(file = %name, gib = bytes >> 30, kept_as = %to, "driver cache: over this PC's threshold, set aside; the driver makes a new one and compiles again what our own cache does not hold");
                note.aside.push((to, now));
            }
            Err(error) => tracing::warn!(file = %name, %error, "driver cache: over this PC's threshold, but not set aside"),
        }
    }
    if note != before {
        note.write(&path);
    }
    let spawned = std::thread::Builder::new().name("larp-driver-cache-file".into()).spawn(move || learn(&path, &folder));
    if let Err(error) = spawned {
        tracing::warn!(%error, "driver cache: no thread to find its file");
    }
}

/// Finds the cache files the driver has mapped into this process and adds
/// their names to the note.
fn learn(path: &Path, folder: &Path) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let mut waited = Duration::ZERO;
    for at in LOOKS {
        std::thread::sleep(at - waited);
        waited = at;
        let mut note = Note::read(path);
        let mut found = false;
        for name in mapped_cache_files(folder) {
            if note.known.contains(&name) {
                continue;
            }
            let bytes = std::fs::metadata(folder.join(&name)).map_or(0, |m| m.len());
            tracing::info!(file = %name, mib = bytes >> 20, "driver cache: the game's file");
            note.known.insert(0, name);
            found = true;
        }
        if found {
            note.known.truncate(KNOWN_MOST);
            note.write(path);
        }
    }
}

/// The names of the files of `folder` mapped into this process that are
/// driver cache files.
fn mapped_cache_files(folder: &Path) -> Vec<String> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // A mapped file's name comes with its volume's device in place of the
    // drive letter: the folder is compared from after the drive on.
    let folder = folder.to_string_lossy().to_lowercase();
    let Some((_, tail)) = folder.split_once(':') else { return Vec::new() };
    let tail = format!("{tail}\\");
    let mut names = Vec::new();
    let (mut at, mut base_seen) = (0usize, usize::MAX);
    let mut name = vec![0u16; 1024];
    loop {
        // SAFETY: plain data the call fills in.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: any address may be asked about.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let base = m.AllocationBase as usize;
        if m.Type == MEM_MAPPED && m.State != MEM_FREE && base != base_seen {
            base_seen = base;
            // SAFETY: an address of this process and a buffer of the length given.
            let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), m.BaseAddress, name.as_mut_ptr(), name.len() as u32) } as usize;
            let mapped = String::from_utf16_lossy(&name[..n.min(name.len())]).to_lowercase();
            if let Some((dir, file)) = mapped.rsplit_once('\\')
                && format!("{dir}\\").ends_with(&tail)
                && ours(file)
                && !names.iter().any(|known| known == file)
            {
                names.push(file.to_owned());
            }
        }
        match (m.BaseAddress as usize).checked_add(m.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    names
}
