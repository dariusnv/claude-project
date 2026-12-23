# larp (single-setup fork)

This is a cut-down fork of larp, a translation layer that runs the Xbox Series X build of the game (`game_scarlett_master.exe`) natively on Windows from your own copy of the game files. Everything outside one setup has been removed: one GPU vendor, one controller type, one console profile for play and one upscaler.

**This repository contains no game files, code or assets.** You need your own copy of the game. The project is not affiliated with or endorsed by the game's developer or publisher.

## What it supports

- **Windows 11** (x64) with an **NVIDIA RTX** graphics card.
- **The game's Xbox Series executable.** At start larp prints `build Xbox Series master (<hash>)`. Any other executable prints `build unknown` and is not supported.
- **Series X profile.** The game sees an Xbox Series X.
- **An Xbox controller over XInput**, with rumble, the trigger motors included over USB (over Bluetooth Windows drives only the two grip motors). There are no keyboard or mouse controls for the game. The keyboard is only for the F10 settings menu, the F9 performance panel, F11 for a screenshot, the F1-F5 keys and the mod menu key (F4 in Kerosene).
- **DLSS** in place of the game's own upscaler. The settings menu offers its modes, and `native` is DLAA. The menu also has NVIDIA Reflex, DLSS frame generation (2x to 4x, off unless asked for), a frame-rate cap (30, 40, 60 or 90) and the output resolution.
- **A borderless window** that covers the monitor it opens on.
- **Mods** from `mods\`, such as Kerosene.
- **Owned DLC**, which you list yourself (see [Owned DLC](#owned-dlc)).

With Windows HDR on at launch, the game uses HDR10 with PsychoV tone mapping, 200-nit scene and UI white and a 450-nit peak. With it off, the game uses SDR.

AMD and Intel graphics cards, Linux, Wine and Proton are not supported. Neither are keyboard and mouse play, PlayStation and other non-XInput controllers, or FSR and the other upscalers and frame generators. The only `larp.exe` commands left are `run` and `nv-profile`.

## Building

You need:

- Rust through rustup. `rust-toolchain.toml` pins the toolchain (1.98.1, target `x86_64-pc-windows-msvc`), and rustup installs it on the first `cargo` call.
- The Visual Studio 2022 C++ build tools.
- The Windows SDK, for `dxc.exe`. The build uses the newest `dxc.exe` under `C:\Program Files (x86)\Windows Kits\10\bin`. To use another one, set `DXC` to its full path.

```powershell
cargo build --release --locked
```

The build makes `larp.exe` in cargo's target folder (`target\release\larp.exe` unless your Cargo config moves it). It also compiles the replacement shaders from `shaders\replace` into `target\shader-replace\` in this repository. The build fails if one of those shaders does not compile.

**Never run `rustfmt` or `cargo fmt` on this tree.** It is not rustfmt-formatted, and formatting it would rewrite most files (about 32,000 extra lines).

## Installing and running

Put the files in a folder of their own, outside this repository. larp refuses to keep its cache or data inside the source tree.

```text
Larp\
├── 1-Select-Game-Folder.bat              the launchers from docs\launchers
├── 2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat
├── 2b-Optional-Defender-Exclusion-RunAsAdmin.bat
├── 4-Play-SeriesX-Gamepad-Xbox.bat
├── game-dir.txt                          written by 1-Select-Game-Folder.bat
├── mods\                                 optional: Kerosene and other mods
└── bin\
    ├── larp.exe
    ├── owned.txt                         optional: owned DLC ids
    ├── shader-replace\                   a copy of target\shader-replace (all of it)
    ├── dlss\nvngx_dlss.dll               NVIDIA's DLSS model (not in this repository)
    └── D3D12\D3D12Core.dll               Microsoft's Agility SDK 1.620.2, with d3d12SDKLayers.dll
```

larp needs `D3D12\D3D12Core.dll` (Agility SDK 1.620). Take both files from `build\native\bin\x64` of the NuGet package `Microsoft.Direct3D.D3D12` version 1.620.2.

Then:

1. Run `1-Select-Game-Folder.bat` and pick the folder that holds `game_scarlett_master.exe`.
2. Run `2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat` once, as administrator. It raises the NVIDIA driver's shader heap for `larp.exe` (`larp.exe nv-profile --mb 2048`). This prevents `0x887A0005` device-removed crashes.
3. Start the game with `4-Play-SeriesX-Gamepad-Xbox.bat` (not as administrator). It runs:

   ```bat
   bin\larp.exe run "<game folder>\game_scarlett_master.exe" --execute
   ```

On the first start larp compiles the game's graphics pipelines, which takes a while, and shows a count across the top of the picture. The game gets no controller input until that is done. Later starts load the compiled pipelines from the cache. A new NVIDIA driver makes them compile again once.

`install.ps1` does all of this for the owner's test install, `..\experiment-bin` beside this repository: run it after a build to put that build in (see `AGENTS.md`).

More detail: [setup](setup-and-quickstart.md), [the launchers](launchers/README.md), [controller, settings menu and mods](controls-and-input.md), [command line and environment variables](environment-variables.md), [troubleshooting](troubleshooting-and-crashes.md).

## Where files go

| What | Where (with the launcher) | Without the launcher | Notes |
|---|---|---|---|
| Cache | `Larp\cache` | required: `LARP_CACHE_DIR` | Translated shaders, compiled pipelines, prepared game images. Safe to delete, but the next start compiles everything again. Set with `LARP_CACHE_DIR`. |
| Data | `Larp\data` | required: `LARP_DATA_DIR` | Holds the saves. Set with `LARP_DATA_DIR`. Each game has a folder named after its title id (`7952987A` for this game), with `saves\`, `storage\`, `temp\` and `settings.ini`. |
| Log | `Larp\logs\larp-seriesx-xbox-<date>-<time>.log` | the console window | Everything larp prints. The launcher writes it, not larp. |
| Frame log | `Larp\logs\perf-<date>-<time>.csv` | the cache folder | What each frame cost, one row per frame, and once a second where the player was, memory and streaming (`.sec.csv`). See [measuring a build](troubleshooting-and-crashes.md#measuring-a-build-the-frame-log). |

## The settings menu (F10)

Press **F10**, or **View + Menu** together on the controller, to open the menu over the game. Up and Down (or the d-pad) move through the options. Left and Right pick a value, Enter (or A) applies everything you picked, and Esc (or B) closes the menu. Values you picked but did not apply are dropped when the menu closes.

The menu lists the options of `settings.ini`. First come those whose effect is known: resolution, frame-rate cap, upscaler, DLSS mode, NVIDIA Reflex, DLSS frame generation, the game's render scale, anti-aliasing, motion blur, the vignette, the depth of field, the aim vignette, the heat haze, the film grain, the lens flare, the weather fix, the rain fix, the intro skip, gamma, sync interval, and crowd and traffic density. After them come about 80 of the game's own graphics settings, marked *untested* because their effect on a PC is not known. `default` keeps the game's own value, or larp's own default for the upscaler (DLSS), DLSS mode (performance), Reflex (off), frame generation (off), motion blur (off), the vignette (off), the depth of field (off), the aim vignette (off), the heat haze (on), the film grain (on), the lens flare (on), the weather fix (on), the rain fix (on), the intro skip (on) and some of the game's graphics settings (the PS5 Pro's shadow, ray tracing and lighting levels among them). The menu says whether each change applied at once or waits for the next start. See [the settings menu](controls-and-input.md#2-the-settings-menu-f10) for the full list.

Press **F11** for a screenshot: a PNG in `screenshots\` beside `bin\`, without the panels, with the HDR picture mapped so it looks right on an ordinary screen.

Press **F9** for the performance panel: frame rate and lows, CPU and GPU time per frame and which one limits the frame rate, render and output size with the DLSS mode, the card's memory, and a graph of the last 120 frames. It takes no input and can be shown with the menu. See [the performance panel](controls-and-input.md#3-the-performance-panel-f9).

F1 to F5 do what a mod menu would, with no mod: F1 god mode (on/off), F2 ignored by everyone and the police with no wanted level (on/off), F3 repairs your vehicle, F4 clears the wanted level, F5 teleports you (and your vehicle) to the map's waypoint. Kerosene uses F4, F3 and F1 too; see [F1-F5](controls-and-input.md#4-f1-f5-god-mode-ignored-repair-wanted-level-teleport).

## Mods

larp loads every `.dll` file in `Larp\mods\` before the game starts, in name order. `.asi` files there are left to `ViceHook.dll`, which loads them itself. Kerosene works this way: put `ViceHook.dll`, `Kerosene.asi` and the `Kerosene\` folder in `Larp\mods\`. Kerosene's menu opens with F4, or RB + d-pad left on the controller.

## Owned DLC

The game sees only the add-ons you name as owned. List their store ids, separated by commas, in the `LARP_OWNED` environment variable, or put them in `Larp\bin\owned.txt`, separated by commas or one per line. For example, `9PN4LLBR8RCH` is the Ultimate Edition Upgrade. Each id the game asks about is logged once, as `store: durable licence asked` with `owned=true` or `false`, so the log shows which ids it wants. Only list add-ons you own on your console account.

## Credits and license

This fork builds on:

- larp by CNF (`GPL-3.0-or-later`), and LarpCity, the community fork of it this one started from.
- [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors (`GPL-3.0-or-later`).
- [Darner](https://github.com/tyr0nsur/Darner) and contributors (`GPL-3.0-or-later`), the origin of `nv-profile` and other parts.
- [XCL](https://github.com/ivall/xcl) by ivall and contributors (`GPL-2.0-only`), used as a behavioural reference.

Licensed under **GPL-3.0-or-later**. See [LICENSE](../LICENSE).
