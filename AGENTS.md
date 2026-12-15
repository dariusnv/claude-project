# AGENTS.md: rules for agents working on this fork

This fork of larp is cut down to one supported setup. Keep it that way unless the owner asks otherwise.

## The supported setup
- One machine: Windows 11, an RTX 5080 (16 GB, Resizable BAR on, driver 621 or later), a Ryzen 7 7800X3D (16 threads), 32 GB RAM, NVMe drives; the game's Xbox Series executable (build `b99f876b…`, 1.0.2.1; its hooks are in `larp_game::hooks`). Code assumes this machine: no checks or fallbacks for other GPUs, drivers, OS versions, core counts or memory sizes.
- Launch: `bin\larp.exe run <game exe> --console series-x --execute` (`docs\launchers\4-Play-SeriesX-Gamepad-Xbox.bat`). The CLI has `run` and `nv-profile` only (`apps/larp/src/main.rs`). `run --bench` (`docs\launchers\5-Bench-SeriesX-Gamepad-Xbox.bat`) is bench mode, off by default: it loads no mods, turns off the shortcuts an outside group's "4-Gate Benchmark Integrity" check names and logs `gates:` counter lines (`crates/larp-gpu/src/gates.rs`). Keep it: without the flag a run must behave exactly as before it existed, every difference stays behind `larp_gpu::gates::on()`, and its counter lines are the one more exception to "no statistics log lines" below.
- An Xbox controller over XInput, with rumble. The keyboard is used only for the F10 settings menu, the F9 performance panel (`crates/larp-gpu/src/hud.rs`) and the mod menu key.
- Series X profile, DLSS (DLAA = `native`), borderless window, a frame-rate cap, and DLSS frame generation as an F10 option that is off by default (`crates/larp-gpu/src/dlssfg.rs`). Off must cost nothing: while it is off the only code of it that runs is one test of one byte in the answer to the upscaler dispatch and one in the present (`larp_gpu::dlss::EXTRAS`); keep everything else of it (feature, textures, thread) made when it goes on and released when it goes off. F10 menu: `crates/larp-hle/src/settings/`, options in `crates/larp-game/src/settings.rs`.
- Mods from `mods\` (`apps/larp/src/mods.rs`); owned DLC from `LARP_OWNED` or `owned.txt` (`crates/larp-hle/src/modules/xstore.rs`).
- Environment variables the code reads: `LARP_CACHE_DIR`, `LARP_DATA_DIR`, `LARP_DLSS_PATH`, `LARP_OWNED`, and the internal `LARP_RELAUNCHED_FROM`. Do not add new ones.
- Do not bring back what was removed: AMD/Intel/Linux/Wine paths, keyboard and mouse play, PlayStation/SDL pads, Series S, HDR, FSR and other upscalers and frame generators (Streamline, FSR and other frame generation, the per-draw HUD-less capture and the frame generation environment variables stay out; DLSS frame generation through NGX is back at the owner's request), diagnostics builds, statistics and report-only log lines, other CLI commands, test suites. The one exception is the frame log (`crates/larp-gpu/src/perf.rs`), which the owner uses to measure each build in play: keep its columns and lines when you change the code it times.

## Testing in the game
- `C:\Users\Darius\Desktop\larp\experiment-bin` is the test install of this repo, set up like the owner's other installs: the launchers, `bin\` (with the D3D12 runtime, DLSS and the C++ runtime), `cache\`, `logs\`, `mods\` (Kerosene), `game-dir.txt`, and `data\` a junction to the shared `save\`.
- To install a build: `cargo build --release --locked`, then `pwsh -NoProfile -File install.ps1`. It copies `larp.exe`, `target\shader-replace` and the launchers, backs up `save\` to `..\backups\` first, and notes the commit in `experiment-bin\builds.txt`. Close the game first: a running `larp.exe` cannot be replaced.
- Run the game to test your changes whenever it helps; the PC plays it fine while you build and work. Start it with `experiment-bin\4-Play-SeriesX-Gamepad-Xbox.bat` and end it with `pwsh -NoProfile -File stop.ps1`, which closes it as the close button does and touches no other `larp.exe` (the owner may be playing another install). The log and the frame log (`perf-*.csv`) go to `experiment-bin\logs\`. Without a controller a run gets as far as the start screen; the first start after a change to the translator also translates about 19,000 shaders (about 17 minutes on this PC; later starts reach the start screen in about 20 seconds).
- `save\` is the only copy of the owner's saves (`install.ps1` backs it up): never delete it or write to it by hand. The owner's other installs (`..\builds\`, `larp.ps1`, `forks.json`) are theirs; change them only when asked.

## Hard rules
- **Never run `rustfmt` or `cargo fmt`**, and turn off format-on-save. The tree is not rustfmt-formatted; formatting it rewrites most files (about 32,000 extra lines). `rust-toolchain.toml` installs the rustfmt component anyway: do not use it.
- **Keep `Cargo.lock` current.** Builds use `--locked`; a change to dependencies or crate versions updates `Cargo.lock` in the same change.
- Game-derived output (caches, dumps, extracted files) never goes inside the repository; larp refuses cache and data folders inside the tree (`.larp-root`).
- No game files, binaries (`.exe`, `.dll`, `.pdb`) or NVIDIA/Microsoft SDK files in the repository.

## Build
- Toolchain: from `rust-toolchain.toml` (1.98.1, `x86_64-pc-windows-msvc`).
- Build: `cargo build --release --locked`. `apps/larp/build.rs` also compiles `shaders/replace` into `target/shader-replace` with dxc (Windows SDK, or `DXC`), and fails the build if one shader fails.
- Builds and checks share one target folder (`E:\cargo-target\main`, set by the global cargo config); cargo locks it, so a second build waits for the first.
- There are no tests: the owner removed them to keep the tree small. Done means the release build passes with no warnings, and, for a change to what runs in play, a start of the game from `experiment-bin` with no new errors in its log. Say what you ran and what only the owner can judge (how it plays, long sessions).

## Code notes
- The translator's sources are hashed verbatim into the translated-shader cache key (`.gitattributes` keeps them LF). Editing `crates/larp-shader/src` makes players' caches translate again; a new module there must be listed in `larp_shader::sources()` (`crates/larp-shader/src/lib.rs`).
- Hooks into the game are per build (`crates/larp-game`, `apps/larp/src/hooks.rs`); check the build hash before patching anything.
- Keep the docs (`docs/`, whose `README.md` was the front page) in line with the code when you change behaviour. The root `README.md` is the owner's: an emoji, the benchmark's FPS numbers and the warning for people who try to build this fork; keep that warning true when the setup changes.
