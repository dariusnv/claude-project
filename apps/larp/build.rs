//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output where the two differ in content. A file that fails, or is misnamed,
//! fails the build. When none fails, an output whose source is gone (and a
//! `.dxil.part` left behind) is removed, so that no run loads it.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads;
//! `-Qstrip_debug` defensively ensures no debug container section is emitted
//! (without `-Zi`/`-Zs`, current SDK 10.0.26100 emits none, keeping `.dxil`
//! outputs byte-for-byte identical).
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

#[path = "build_support/shader_sources.rs"]
mod shader_sources;
use shader_sources::source_files;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
    println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    // `d3d12.dll` loads on its first use, not with the program.
    println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
    println!("cargo:rustc-link-arg-bins=delayimp.lib");
    commit();
    replacements();
}

/// The commit built, for the frame log's session line (`LARP_COMMIT`, a
/// value of the build, not one the program reads at run time): its short
/// hash, `+` where tracked files differ from it, `unknown` without git.
/// The script runs again when the commit or the index changes.
fn commit() {
    let git = |args: &[&str]| {
        Command::new("git").args(args).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
    };
    let commit = match git(&["rev-parse", "--short=10", "HEAD"]) {
        Some(hash) => {
            let changed = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            format!("{hash}{}", if changed { "+" } else { "" })
        }
        None => "unknown".to_owned(),
    };
    println!("cargo:rustc-env=LARP_COMMIT={commit}");
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        println!("cargo:rerun-if-changed={dir}/HEAD");
        println!("cargo:rerun-if-changed={dir}/index");
        if let Some(head) = git(&["symbolic-ref", "-q", "HEAD"]) {
            println!("cargo:rerun-if-changed={dir}/{head}");
        }
    }
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let mut command = Command::new(dxc);
    // No -validator-version pin: dxc 1.8 (the current Windows SDK) rejects
    // 1.9, and the DXIL it emits is what every existing replacement uses.
    command.args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"]);
    let run = command
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

/// How many dxc runs go at once. Large sources need no serial pass: dxc peaks
/// near 260 MB on the largest (3 MiB) source and near 110 MB on
/// `191ecaed66eea3b1`, so four workers stay near 1 GB. (#249 is the
/// driver's compiler at runtime, not dxc.)
const PARALLEL_JOBS: usize = 4;

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let mut files = source_files(&sources).unwrap_or_else(|e| {
        panic!(
            "{e}; include `shaders/replace` (also in sparse checkouts); refusing incomplete build"
        )
    });
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = None;
    newest_include(&shaders, &mut include);
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<(&Path, PathBuf, &'static str)> = Vec::new();
    // The names of the outputs that have a source.
    let mut made: HashSet<String> = HashSet::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            made.insert(format!("{name}.{kind}"));
            let to = out.join(format!("{name}.{kind}"));
            // by content, not by time: a sidecar restored with an older time (a copied
            // clone, a restored backup) must still replace a stale copy
            if std::fs::read(path).ok() != std::fs::read(&to).ok()
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        made.insert(format!("{name}.dxil"));
        let to = out.join(format!("{name}.dxil"));
        if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
            continue;
        }
        jobs.push((path.as_path(), to, profile));
    }
    if !jobs.is_empty() {
        let compiler = dxc();
        // Every job runs in the pool (see `PARALLEL_JOBS`), largest first, so
        // the longest compiles never start last and run alone.
        jobs.sort_by_cached_key(|(from, ..)| std::cmp::Reverse(std::fs::metadata(from).map_or(0, |m| m.len())));
        let workers = PARALLEL_JOBS.min(jobs.len());
        let next = AtomicUsize::new(0);
        let compile_failed = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(from, ref to, profile)) = jobs.get(index) else {
                            break;
                        };
                        if let Err(e) = compile(&compiler, from, to, profile) {
                            compile_failed.lock().unwrap().push((index, e));
                        }
                    }
                });
            }
        });
        let mut compile_failed = compile_failed.into_inner().unwrap();
        compile_failed.sort_by_key(|(index, _)| *index);
        failed.extend(compile_failed.into_iter().map(|(_, e)| e));
    }
    if failed.is_empty() {
        for entry in std::fs::read_dir(&out).into_iter().flatten().flatten() {
            let path = entry.path();
            let Some(file) = path.file_name().and_then(|f| f.to_str()) else {
                continue;
            };
            // The folder of the 2,097,152-slot heap's containers, which no
            // build makes and no run reads.
            if file == "heap-2097152" && path.is_dir() {
                if let Err(e) = std::fs::remove_dir_all(&path) {
                    failed.push(format!("{}: {e}", path.display()));
                }
                continue;
            }
            let output = file.ends_with(".dxil") || file.ends_with(".views") || file.ends_with(".interface") || file.ends_with(".dxil.part");
            if output && path.is_file() && !made.contains(file) && let Err(e) = std::fs::remove_file(&path) {
                failed.push(format!("{}: {e}", path.display()));
            }
        }
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}
