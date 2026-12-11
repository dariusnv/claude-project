//! `larp tdr`: Windows' GPU timeout (`TdrDelay`, `TdrDdiDelay`) for slow frames.
//!
//! Windows resets a GPU that does not answer within `TdrDelay` seconds
//! (2 by default). A heavy world frame or a long first-time pipeline build can
//! pass that, and the run ends in `0x887A0005`. `larp-gpu` (`tdr.rs`) already
//! names the values in the log; this sets them, as Administrator, so players
//! do not have to edit the registry by hand.
//!
//! - `larp tdr` says the values.
//! - `larp tdr --delay 10` sets `TdrDelay` and `TdrDdiDelay` to 10 s.
//!   `TdrLevel` is left alone, so a hung GPU is still reset, only later.
//! - `larp tdr --reset` deletes both, back to Windows' defaults.
//!
//! Windows reads them at boot: a change takes effect after a restart. They are
//! machine-wide, so nothing here runs on its own: `larp run` only offers it
//! (one Administrator prompt) at the start after a run that ended in a device
//! removal with a short `TdrDelay` (the mark `larp-gpu` leaves, see
//! `larp_gpu::TDR_REMOVAL_MARK`). `LARP_NO_ADVISOR=1` turns the offer off.

/// The values `--delay` accepts, seconds.
pub const DELAYS: std::ops::RangeInclusive<u32> = 2..=60;

/// Whether to offer `--delay 10` at the start: the last run left the mark,
/// the delay is still short, and the advisor is not silenced.
pub fn should_offer(marked: bool, delay: Option<u32>, no_advisor: Option<&str>) -> bool {
    marked
        && delay.unwrap_or(2) < larp_gpu::TDR_ROOMY_DELAY
        && !no_advisor.is_some_and(|v| v.trim() == "1")
}

pub fn check_delay(delay: u32) -> anyhow::Result<u32> {
    if DELAYS.contains(&delay) {
        Ok(delay)
    } else {
        anyhow::bail!(
            "--delay {delay}: use {} to {} seconds",
            DELAYS.start(),
            DELAYS.end()
        )
    }
}

#[cfg(windows)]
mod reg {
    use std::ffi::c_void;

    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
    const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
    const REG_DWORD: u32 = 4;
    pub const ERROR_SUCCESS: i32 = 0;
    pub const ERROR_FILE_NOT_FOUND: i32 = 2;
    pub const ERROR_ACCESS_DENIED: i32 = 5;

    pub const KEY: &str = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers";

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            key: isize,
            sub: *const u16,
            value: *const u16,
            flags: u32,
            kind: *mut u32,
            data: *mut c_void,
            size: *mut u32,
        ) -> i32;
        fn RegSetKeyValueW(
            key: isize,
            sub: *const u16,
            value: *const u16,
            kind: u32,
            data: *const c_void,
            size: u32,
        ) -> i32;
        fn RegDeleteKeyValueW(key: isize, sub: *const u16, value: *const u16) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    pub fn get(name: &str) -> Option<u32> {
        let (key, name) = (wide(KEY), wide(name));
        let mut value = 0u32;
        let mut size = size_of::<u32>() as u32;
        // SAFETY: zero-ended strings that live through the call, and room
        // for the DWORD's bytes.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                name.as_ptr(),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&raw mut value).cast(),
                &mut size,
            )
        };
        (status == ERROR_SUCCESS).then_some(value)
    }

    pub fn set(name: &str, value: u32) -> i32 {
        let (key, name) = (wide(KEY), wide(name));
        // SAFETY: zero-ended strings and the DWORD live through the call.
        unsafe {
            RegSetKeyValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                name.as_ptr(),
                REG_DWORD,
                (&raw const value).cast(),
                size_of::<u32>() as u32,
            )
        }
    }

    pub fn delete(name: &str) -> i32 {
        let (key, name) = (wide(KEY), wide(name));
        // SAFETY: zero-ended strings that live through the call.
        unsafe { RegDeleteKeyValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), name.as_ptr()) }
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ShellExecuteW(
            hwnd: *mut c_void,
            verb: *const u16,
            file: *const u16,
            params: *const u16,
            dir: *const u16,
            show: i32,
        ) -> isize;
    }

    /// Starts `exe params` as Administrator (Windows asks first). True if
    /// it was started.
    pub fn run_as_admin(exe: &std::path::Path, params: &str) -> bool {
        let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(params));
        // SAFETY: zero-ended strings that live through the call; no window.
        unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                params.as_ptr(),
                std::ptr::null(),
                0,
            ) > 32
        }
    }
}

#[cfg(windows)]
fn shown(value: Option<u32>) -> String {
    value.map_or_else(
        || "not set (Windows' default)".to_owned(),
        |v| format!("{v} s"),
    )
}

/// The `larp tdr` command.
#[cfg(windows)]
pub fn command(delay: Option<u32>, reset: bool) -> anyhow::Result<()> {
    let names = ["TdrDelay", "TdrDdiDelay"];
    if !reset && delay.is_none() {
        println!(
            "TdrLevel     {}",
            reg::get("TdrLevel")
                .map_or_else(|| "not set (3, recover)".to_owned(), |v| v.to_string())
        );
        println!(
            "TdrDelay     {} (Windows' default is 2 s)",
            shown(reg::get("TdrDelay"))
        );
        println!(
            "TdrDdiDelay  {} (Windows' default is 5 s)",
            shown(reg::get("TdrDdiDelay"))
        );
        return Ok(());
    }
    for name in names {
        let status = match delay {
            Some(d) => reg::set(name, check_delay(d)?),
            None => match reg::delete(name) {
                reg::ERROR_FILE_NOT_FOUND => reg::ERROR_SUCCESS,
                s => s,
            },
        };
        match status {
            reg::ERROR_SUCCESS => {}
            reg::ERROR_ACCESS_DENIED => {
                anyhow::bail!("{name}: writing HKLM\\{} needs Administrator", reg::KEY)
            }
            s => anyhow::bail!("{name}: the registry refused it (error {s})"),
        }
    }
    match delay {
        Some(d) => println!(
            "TdrDelay and TdrDdiDelay set to {d} s. Restart Windows for it to take effect."
        ),
        None => println!(
            "TdrDelay and TdrDdiDelay removed (Windows' defaults). Restart Windows for it to take effect."
        ),
    }
    Ok(())
}

/// At the start of `larp run`: if the last run left the mark, take it and,
/// when [`should_offer`], ask Windows to run `larp tdr --delay 10` as
/// Administrator. `exe` is the real `larp.exe`.
#[cfg(windows)]
pub fn offer(exe: Option<&std::path::Path>) {
    let Some(exe) = exe else { return };
    let Some(mark) = exe.parent().map(|d| d.join(larp_gpu::TDR_REMOVAL_MARK)) else {
        return;
    };
    let marked = std::fs::remove_file(&mark).is_ok();
    let delay = reg::get("TdrDelay");
    if !should_offer(
        marked,
        delay,
        std::env::var("LARP_NO_ADVISOR").ok().as_deref(),
    ) {
        return;
    }
    let to = larp_gpu::TDR_ROOMY_DELAY;
    println!(
        "gpu timeout    the last run ended in a device removal with TdrDelay {}: asking Windows to set {to} s as Administrator (takes effect after a restart)",
        shown(delay)
    );
    if !reg::run_as_admin(exe, &format!("tdr --delay {to}")) {
        println!(
            "gpu timeout    not set: the Administrator prompt was refused; `larp tdr --delay {to}` does it later"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offered_only_after_a_marked_removal_with_a_short_delay() {
        assert!(should_offer(true, None, None));
        assert!(should_offer(true, Some(2), None));
        assert!(!should_offer(true, Some(10), None));
        assert!(!should_offer(true, Some(60), None));
        assert!(!should_offer(false, None, None));
    }

    #[test]
    fn the_advisors_switch_turns_it_off() {
        assert!(!should_offer(true, None, Some("1")));
        assert!(should_offer(true, None, Some("0")));
    }

    #[test]
    fn delays_out_of_range_are_refused() {
        assert_eq!(check_delay(10).unwrap(), 10);
        assert_eq!(check_delay(2).unwrap(), 2);
        assert!(check_delay(1).is_err());
        assert!(check_delay(0).is_err());
        assert!(check_delay(61).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn reading_the_values_needs_no_rights() {
        // Whatever this PC has; it must not fail or need Administrator.
        let _ = reg::get("TdrDelay");
        let _ = reg::get("LarpTestNoSuchValue");
    }
}
