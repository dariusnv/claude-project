# 😋

> [!CAUTION]
> **This fork is built for one PC and one copy of the game. Nothing else is supported.**
> No help, no bug reports, no feature requests for any other hardware, game version or setup. Issues about them are closed without an answer. If it runs on your machine, that's luck.

## Benchmark

Same benchmark, same PC (Ryzen 7 7800X3D, RTX 5080, 2560×1440, DLSS Quality; 60 fps cap before, 90 now):

| | Before | Now | |
|---|---:|---:|---:|
| **Downtown, street level** | 51.9 fps (19.40 ms) | **63.4 fps** (15.78 ms) | +22% |
| **GPU time per frame there** | 19.19 ms | **14.90 ms** | −22% |
| **Fast drive at 180 km/h, CPU alone** (1280×720) | 53.0 fps (18.87 ms) | **54.6 fps** (18.32 ms) | +3% |

<sub>Downtown: 2026-12-15, 755 commits in, the mean of 24 runs (95th percentile frame 17.56 ms, 99th 18.69 ms). Fast drive: 2026-12-14, 542 commits in, not measured since.</sub>

## What it's built for

| | The only supported choice | Anything else |
|---|---|---|
| **CPU** | AMD Ryzen 7 7800X3D (Zen 4) | ❌ Compiled for Zen 4 (`target-cpu=znver4`, AVX-512). Older AMD and most Intel CPUs crash with an illegal-instruction error. |
| **GPU** | NVIDIA RTX 50 series, Resizable BAR on, driver 621 or later | ❌ AMD and Intel paths were removed. No fallbacks, no checks. |
| **OS** | Windows 11 | ❌ No Linux, Wine or Proton. |
| **Game** | The Xbox Series X executable, 1.0.2.1 (build `b99f876b…`) | ❌ The hooks are for this one build. Another version runs without them or breaks. |
| **Console profile** | Series X for play; Series S only for the benchmark's fair test (`--console series-s`) | ❌ Series S isn't a play setup. |
| **Upscaler** | DLSS (DLAA = `native`) | ❌ FSR and the other upscalers were removed. |
| **Frame generation** | DLSS frame generation, off by default (F10 menu) | ❌ No FSR or other frame generators. |
| **Input** | Xbox controller over XInput | ❌ No keyboard and mouse play, no PlayStation pads. |
| **Display** | Borderless window, SDR | ❌ No HDR. |

## Bench mode

`5-Bench-SeriesX-Gamepad-Xbox.bat` starts the game with `--bench`, and `6-Bench-SeriesS-Gamepad-Xbox.bat` does the same on the Series S profile, which is what the benchmark's fair test uses. That's for benchmark runs that must pass the "4-Gate Benchmark Integrity" check:

- every draw waits for its pipeline;
- ray-tracing structures are built before rays use them;
- presents wait for the GPU;
- shader loops aren't capped;
- mods are not loaded.

Each gate's counters go to the log as `gates:` lines. Bench mode is slower and isn't for play. Normal play (`4-Play-…`) is unchanged by it.

The [`bench-gates-1`](https://github.com/dariusnv/claude-project/releases/tag/bench-gates-1) release is the build that passed it.

## Before you try to build it

- **Toolchain:** the pinned Rust toolchain (`rust-toolchain.toml`), the MSVC build tools, and a Windows SDK with `dxc` (or `DXC` set). Every replacement shader is compiled at build time, and one failure fails the build.
- **Files that aren't in the repo:** NVIDIA's DLSS DLL, the D3D12 Agility SDK runtime and the C++ runtime in `bin\`, and the game's own files. `install.ps1` copies the runtime from another install on the owner's PC (`..\builds\perf-stack`) into `..\experiment-bin`; it won't work anywhere else without editing.
- **First start:** the first start after a translator change translates about 19,000 shaders (about 17 minutes on the PC above).
- **No tests, no CI.** The tree is checked by building it and playing on the one PC above.
- **Don't run `cargo fmt`.** The tree isn't rustfmt-formatted, and formatting rewrites most files.

`AGENTS.md` has the full rules; `docs/` has setup, controls and troubleshooting.
