//! What is checked on this PC when a game starts, and said in the log and
//! on the screen if it is not as the game needs it. Nothing here changes a
//! setting: each warning says what the owner can change.
//!
//! * Room for memory ([`commit_room`]): a session takes about 31 GiB of
//!   commit. With a page file of a fixed size, Windows cannot grow it when
//!   that runs short, and three things of ours shrink with the room left
//!   (pipelines kept through a load, the texture staging budget, and at the
//!   limit the title's own commits fail). From
//!   fablinoo/kelvaroq@0.3.1-test.46, `launcher/src/launcher/CommitAdvice.cs`
//!   (GPL-3.0-or-later, the Kelvaroq contributors): its check before each
//!   game, without its offer to change the setting.
//! * The NVIDIA driver's shader heap for this executable
//!   ([`shader_heap`]): `larp.exe nv-profile --mb` sets it once, and a clean
//!   driver install or an executable under another name silently brings
//!   back the driver's 512 MiB, which fills up and ends the game with
//!   `0x887A0005`. From the same source, `launcher/src/launcher/NvProfile.cs`
//!   and `launcher/docs/nvidia-profile.md`: its check before each game. It
//!   applies the profile again when it is lost; here that stays with the
//!   owner (it needs administrator rights, and this PC's driver settings
//!   are theirs).

/// The commit a session needs to find available at its start.
const SESSION_BYTES: u64 = 31 << 30;

/// Runs the checks and gives what they found to the log and the screen.
pub fn run() {
    let warnings: Vec<String> = [commit_room(), shader_heap()].into_iter().flatten().collect();
    for warning in &warnings {
        tracing::warn!("{warning}");
    }
    if !warnings.is_empty() {
        larp_hle::overlay::warn_at_start(warnings);
    }
}

/// The warning for a page file of a fixed size with less than a session's
/// commit available.
fn commit_room() -> Option<String> {
    let fixed = fixed_page_file_bytes(&paging_files()?)?;
    let available = available_commit()?;
    (fixed > 0 && available < SESSION_BYTES).then(|| {
        format!(
            "Low on memory: the page file has a fixed size ({} GiB) and Windows has {} GiB left to give; a session takes about {} GiB. Set the page file to system managed size.",
            fixed >> 30,
            available >> 30,
            SESSION_BYTES >> 30
        )
    })
}

/// The least shader heap a session holds out with (what `nv-profile --mb
/// 1024` sets, for cards of 8 to 10 GB).
const HEAP_BYTES: u32 = 1 << 30;

/// The warning for a shader heap the driver's settings do not raise for
/// this executable.
fn shader_heap() -> Option<String> {
    let heap = crate::nvprofile::heap_at_start()?;
    (heap.unwrap_or(0) < HEAP_BYTES).then(|| {
        let now = match heap {
            Some(bytes) => format!("{} MiB", bytes >> 20),
            None => "not set, the driver's 512 MiB".to_owned(),
        };
        format!(
            "NVIDIA shader heap for {}: {now}. The game may end with 0x887A0005: run 2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat as administrator.",
            crate::nvprofile::own_name()
        )
    })
}

/// The memory the system can still hand out before its commit limit (RAM
/// plus page files).
fn available_commit() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPageFile)
}

/// The system's page file entries (`PagingFiles`), read only.
fn paging_files() -> Option<Vec<String>> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let key = wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    let value = wide("PagingFiles");
    let mut text = vec![0u16; 2048];
    let mut bytes = (text.len() * 2) as u32;
    // SAFETY: terminated names, and a buffer of `bytes` bytes for the value.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            text.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    text.truncate(bytes as usize / 2);
    Some(text.split(|&c| c == 0).filter(|e| !e.is_empty()).map(String::from_utf16_lossy).collect())
}

/// The page files' size together if every entry has a fixed size; 0 if
/// Windows manages one (no sizes, sizes of 0, or any drive); `None` if
/// there is no entry or one is not understood (a range counts: Windows
/// grows such a file).
fn fixed_page_file_bytes(entries: &[String]) -> Option<u64> {
    let mut total = 0u64;
    for entry in entries {
        let mut words = entry.split_whitespace();
        let path = words.next()?.to_ascii_lowercase();
        let (drive, rest) = path.split_at_checked(1)?;
        if rest != r":\pagefile.sys" {
            return None;
        }
        let (Some(min), Some(max)) = (words.next(), words.next()) else {
            return Some(0);
        };
        if drive == "?" {
            return Some(0);
        }
        let (min, max) = (min.parse::<u64>().ok()?, max.parse::<u64>().ok()?);
        if min != max {
            return None;
        }
        if max == 0 {
            return Some(0);
        }
        total = total.checked_add(max.checked_mul(1 << 20)?)?;
    }
    (total > 0).then_some(total)
}
