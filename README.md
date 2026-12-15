# 😋

FPS in the same benchmark on the same PC (Ryzen 7 7800X3D, RTX 5080, 2560×1440, DLSS quality; 60 fps cap before, 90 now):

| | before | now |
|---|---|---|
| Downtown, street level | 51.9 fps (19.40 ms) | 63.4 fps (15.78 ms) |
| GPU time per frame there | 19.19 ms | 14.90 ms |
| Fast drive at 180 km/h, CPU alone (1280×720) | 53.0 fps (18.87 ms) | 54.6 fps (18.32 ms) |

Downtown: 2026-12-15, 755 commits in, the mean of 24 runs (95th percentile frame 17.56 ms, 99th 18.69 ms). Fast drive: 2026-12-14, 542 commits in, not measured since.

## Before you try to build or run this

This fork is cut down to one PC and one copy of the game. Expect it not to work for you as is:

- **One CPU.** The Rust code and the bundled C++ are compiled for Zen 4 (`target-cpu=znver4`, AVX-512 and AVX2 in `.cargo/config.toml`). On an older or Intel CPU without those instructions, `larp.exe` can crash with an illegal-instruction error. Change or remove that line before you build.
- **One GPU.** Only an NVIDIA RTX 50 card with Resizable BAR and a recent driver is supported. AMD, Intel, Linux, Wine, FSR and every other upscaler path were removed, and there are no fallbacks or checks for other hardware.
- **One game build.** The hooks are for one Xbox Series X executable (1.0.2.1, build `b99f876b…`, `crates/larp-game`). Another version runs without them or breaks.
- **One setup.** Series X profile, DLSS, a borderless window, an Xbox controller over XInput. Keyboard and mouse play, PlayStation pads, Series S and HDR were removed. DLSS frame generation is an option of the settings menu, off unless asked for.
- **The build needs:** the pinned Rust toolchain (`rust-toolchain.toml`), the MSVC build tools, and a Windows SDK with `dxc` (or `DXC` set). Every replacement shader is compiled at build time, and one failure fails the build.
- **Running it needs files that aren't in the repo:** NVIDIA's DLSS DLL, the D3D12 Agility SDK runtime and the C++ runtime in `bin\`, and the game's own files. `install.ps1` copies the runtime from another install on the owner's PC (`..\builds\perf-stack`) into `..\experiment-bin`; it won't work anywhere else without editing.
- **No tests, no CI, no releases.** The tree is checked by building it and playing on the one PC above. The first start after a translator change translates about 19,000 shaders (about 17 minutes on that PC).
- **Don't run `cargo fmt`.** The tree isn't rustfmt-formatted, and formatting rewrites most files.

`AGENTS.md` has the full rules; `docs/` has setup, controls and troubleshooting.
