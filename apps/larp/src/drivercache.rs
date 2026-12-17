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
//! * at a start, before the device is made, a known file over
//!   [`THRESHOLD`] is deleted (the driver makes a new one) ([`at_start`]).
//!
//! Only files known by their exact names from an earlier run are touched.
//!
//! From fablinoo/kelvaroq@0.3.1-test.46,
//! `launcher/src/launcher/DriverCache.cs` (threshold; it sets the file
//! aside for a week before deleting it) and
//! `engine/crates/kelvaroq-hle/src/settings/driver_cache.rs` (the mapped
//! files of the process). Its launcher also sets the file aside
//! whenever its shader cache changed with a version. That is not done here:
//! our builds change far more often, and the driver's cache is what makes
//! the pipelines of a new build compile quickly where their shaders did not
//! change.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// The note's file in the cache folder: lines `known <name>`.
const NOTE: &str = "driver-cache.txt";
/// The size a cache file may have (Kelvaroq's figure for 32 GiB of memory).
const THRESHOLD: u64 = 16 << 30;
/// The most names kept.
const KNOWN_MOST: usize = 16;
/// When, after the start, the mapped files are looked at: once the menu
/// has had the driver map its cache (`larp_gpu::drivercache`), and once
/// more for a slow first start.
const LOOKS: [Duration; 2] = [Duration::from_secs(120), Duration::from_secs(600)];

#[derive(Default)]
struct Note {
    known: Vec<String>,
}

impl Note {
    fn read(path: &Path) -> Note {
        let mut note = Note::default();
        for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            if let ["known", name] = words[..]
                && ours(name)
            {
                note.known.push(name.to_owned());
            }
        }
        note
    }

    fn write(&self, path: &Path) {
        let mut text = String::new();
        for name in &self.known {
            text += &format!("known {name}\n");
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

fn folder() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("NVIDIA").join("DXCache"))
}

/// Before the device is made: deletes a known file over [`THRESHOLD`],
/// then has a thread learn this run's file. `cache_dir` holds the note.
pub fn at_start(cache_dir: &Path) {
    let path = cache_dir.join(NOTE);
    let Some(folder) = folder() else { return };
    for name in &Note::read(&path).known {
        let from = folder.join(name);
        let bytes = std::fs::metadata(&from).map_or(0, |m| m.len());
        if bytes <= THRESHOLD {
            continue;
        }
        match std::fs::remove_file(&from) {
            Ok(()) => tracing::warn!(file = %name, gib = bytes >> 30, "driver cache: over its threshold, deleted; the driver makes a new one and compiles again what our own cache does not hold"),
            Err(error) => tracing::warn!(file = %name, %error, "driver cache: over its threshold, but not deleted"),
        }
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
