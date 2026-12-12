# AGENTS.md: rules for agents working on this fork

This fork of larp is cut down to one supported setup. Keep it that way unless the owner asks otherwise.

## The supported setup
- One machine: Windows 11, an RTX 5080 (16 GB, Resizable BAR on, driver 621 or later), a Ryzen 7 7800X3D (16 threads), 32 GB RAM, NVMe drives; the game's Xbox Series executable (build `b99f876b…`, 1.0.2.1; its hooks are in `larp_game::hooks`). Code assumes this machine: no checks or fallbacks for other GPUs, drivers, OS versions, core counts or memory sizes.
- Launch: `bin\larp.exe run <game exe> --console series-x --execute` (`docs\launchers\4-Play-SeriesX-Gamepad-Xbox.bat`). The CLI has `run` and `nv-profile` only (`apps/larp/src/main.rs`).
- An Xbox controller over XInput, with rumble. The keyboard is used only for the F10 settings menu and the mod menu key.
- Series X profile, DLSS (DLAA = `native`), borderless window, a frame-rate cap. F10 menu: `crates/larp-hle/src/settings/`, options in `crates/larp-game/src/settings.rs`.
- Mods from `mods\` (`apps/larp/src/mods.rs`); owned DLC from `LARP_OWNED` or `owned.txt` (`crates/larp-hle/src/modules/xstore.rs`).
- Environment variables the code reads: `LARP_CACHE_DIR`, `LARP_DATA_DIR`, `LARP_DLSS_PATH`, `LARP_OWNED`, and the internal `LARP_RELAUNCHED_FROM`. Do not add new ones.
- Do not bring back what was removed: AMD/Intel/Linux/Wine paths, keyboard and mouse play, PlayStation/SDL pads, Series S, frame generation, HDR, FSR and other upscalers, diagnostics builds, statistics and report-only log lines, other CLI commands, test suites. The one exception is the frame log (`crates/larp-gpu/src/perf.rs`), which the owner uses to measure each build in play: keep its columns and lines when you change the code it times.

## Hard rules
- **Never run `rustfmt` or `cargo fmt`**, and turn off format-on-save. The tree is not rustfmt-formatted; formatting it rewrites most files (about 32,000 extra lines). `rust-toolchain.toml` installs the rustfmt component anyway: do not use it.
- **Never write to `C:\Users\Darius\Desktop\larp` outside this `experiment` folder.** The parent folder is the owner's live game install (builds, saves, mods): read it if you must, never change it.
- **One cargo invocation at a time.** Builds and checks share a target folder and its lock; do not start a second one in parallel.
- **Keep `Cargo.lock` current.** Builds use `--locked`; a change to dependencies or crate versions updates `Cargo.lock` in the same change.
- Game-derived output (caches, dumps, extracted files) never goes inside the repository; larp refuses cache and data folders inside the tree (`.larp-root`).
- No game files, binaries (`.exe`, `.dll`, `.pdb`) or NVIDIA/Microsoft SDK files in the repository.

## Build
- Toolchain: from `rust-toolchain.toml` (1.98.1, `x86_64-pc-windows-msvc`).
- Build: `cargo build --release --locked`. `apps/larp/build.rs` also compiles `shaders/replace` into `target/shader-replace` with dxc (Windows SDK, or `DXC`), and fails the build if one shader fails.
- There are no tests: the owner removed them to keep the tree small. Done means the release build passes with no warnings; say what you ran and what only the owner can check in the game.

## Code notes
- The translator's sources are hashed verbatim into the translated-shader cache key (`.gitattributes` keeps them LF). Editing `crates/larp-shader/src` makes players' caches translate again; a new module there must be listed in `larp_shader::sources()` (`crates/larp-shader/src/lib.rs`).
- Hooks into the game are per build (`crates/larp-game`, `apps/larp/src/hooks.rs`); check the build hash before patching anything.
- Keep the docs (`README.md`, `docs/`) in line with the code when you change behaviour.
