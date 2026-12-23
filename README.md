# 😋

> [!IMPORTANT]
> **This fork is no longer maintained (December 2026).** Use [VODKA](https://github.com/skuza-oss/vodka) or larp instead. The owner moved to VODKA, which plays at a native 30 fps with the PS5 Pro settings.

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
| **Console profile** | Series X | ❌ The Series S profile was removed. |
| **Upscaler** | DLSS (DLAA = `native`) | ❌ FSR and the other upscalers were removed. |
| **Frame generation** | DLSS frame generation, off by default (F10 menu) | ❌ No FSR or other frame generators. |
| **Input** | Xbox controller over XInput | ❌ No keyboard and mouse play, no PlayStation pads. |
| **Display** | Borderless window, SDR, or HDR10 when Windows HDR is on at launch | ❌ One fixed HDR picture (PsychoV, 200-nit white, 450-nit peak), no options. |

## Bench mode

Bench mode (`--bench`) was removed. The [`bench-gates-1`](https://github.com/dariusnv/claude-project/releases/tag/bench-gates-1) release is the build that passed the "4-Gate Benchmark Integrity" check with it.

## Before you try to build it

- **Toolchain:** the pinned Rust toolchain (`rust-toolchain.toml`), the MSVC build tools, and a Windows SDK with `dxc` (or `DXC` set). Every replacement shader is compiled at build time, and one failure fails the build.
- **Files that aren't in the repo:** NVIDIA's DLSS DLL, the D3D12 Agility SDK runtime and the C++ runtime in `bin\`, and the game's own files. `install.ps1` copies the runtime from another install on the owner's PC (`..\builds\perf-stack`) into `..\experiment-bin`; it won't work anywhere else without editing.
- **First start:** the first start after a translator change translates about 19,000 shaders (about 17 minutes on the PC above).
- **No tests, no CI.** The tree is checked by building it and playing on the one PC above.
- **Don't run `cargo fmt`.** The tree isn't rustfmt-formatted, and formatting rewrites most files.

`AGENTS.md` has the full rules; `docs/` has setup, controls and troubleshooting.
