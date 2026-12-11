//! Native mod DLL loader for `larp`.
//!
//! Loads every `.dll` in `<larp-root>\mods`, in name order. The `.asi` files
//! there are left to `ViceHook.dll`, which loads every `.asi` beside it itself.

use std::path::{Path, PathBuf};

fn load_library(path: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: NUL-terminated UTF-16 path.
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        Err(unsafe { GetLastError() })
    } else {
        Ok(())
    }
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn file_stem(path: &Path) -> String {
    path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Loads the `.dll` mods of `<larp-root>\mods` (the folder above the
/// program's), in name order.
pub fn load_mods() {
    let Ok(exe) = std::env::current_exe() else { return };
    let Some(root) = exe.parent().and_then(Path::parent) else { return };
    let Ok(entries) = std::fs::read_dir(root.join("mods")) else { return };
    let mut dlls: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && has_ext(p, "dll"))
        .collect();
    dlls.sort();
    for dll in dlls {
        let name = file_stem(&dll);
        match load_library(&dll) {
            Ok(()) => {
                tracing::info!(mod_name = %name, path = %dll.display(), "mod loaded");
                eprintln!("Mod {name} loaded ({}).", dll.display());
            }
            Err(code) => {
                tracing::warn!(mod_name = %name, path = %dll.display(), error = code, "mod failed to load");
                eprintln!("Mod {name} did not load (Windows error {code}): running without it.");
            }
        }
    }
}
