# larp (single-setup fork)

This is a cut-down fork of larp, a translation layer that runs the Xbox Series X build of the game (`game_scarlett_master.exe`) natively on Windows from your own copy of the game files. Everything outside one setup has been removed: one GPU vendor, one controller type, one console profile and one upscaler.

**This repository contains no game files, code or assets.** You need your own copy of the game. The project is not affiliated with or endorsed by the game's developer or publisher.

## What it supports

- **Windows 11** (x64) with an **NVIDIA RTX** graphics card.
- **The game's Xbox Series executable.** At start larp prints `build Xbox Series master (<hash>)`. Any other executable prints `build unknown` and is not supported.
- **Series X profile.** The game always sees an Xbox Series X. `--console series-x` is still accepted, and there is no other profile.
- **An Xbox controller over XInput**, with rumble. There are no keyboard or mouse controls for the game. The keyboard is only for the F10 settings menu and the mod menu key (F4 in Kerosene).
- **DLSS** in place of the game's own upscaler. The settings menu offers its modes, and `native` is DLAA. The menu also has NVIDIA Reflex, a frame-rate cap (30, 40 or 60) and the output resolution.
- **A borderless window** that covers the monitor it opens on.
- **Mods** from `mods\`, such as Kerosene.
- **Owned DLC**, which you list yourself (see [Owned DLC](#owned-dlc)).

AMD and Intel graphics cards, Linux, Wine and Proton are not supported. Neither are keyboard and mouse play, PlayStation and other non-XInput controllers, the Series S profile, frame generation, HDR, or FSR and the other upscalers. The only `larp.exe` commands left are `run` and `nv-profile`.

## Building

You need:

- Rust through rustup. `rust-toolchain.toml` pins the toolchain (1.98.1, target `x86_64-pc-windows-msvc`), and rustup installs it on the first `cargo` call.
- The Visual Studio 2022 C++ build tools.
- The Windows SDK, for `dxc.exe`. The build uses the newest `dxc.exe` under `C:\Program Files (x86)\Windows Kits\10\bin`. To use another one, set `DXC` to its full path.

```powershell
cargo build --release --locked
cargo nextest run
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
    ├── shader-replace\                   a copy of target\shader-replace (all of it, subfolders too)
    ├── dlss\nvngx_dlss.dll               NVIDIA's DLSS model (not in this repository)
    └── D3D12\D3D12Core.dll               Microsoft's Agility SDK 1.620.2, with d3d12SDKLayers.dll
```

Without `D3D12\D3D12Core.dll`, larp falls back to the Direct3D 12 runtime that comes with Windows and says so at start. Take both files from `build\native\bin\x64` of the NuGet package `Microsoft.Direct3D.D3D12` version 1.620.2.

Then:

1. Run `1-Select-Game-Folder.bat` and pick the folder that holds `game_scarlett_master.exe`.
2. Run `2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat` once, as administrator. It raises the NVIDIA driver's shader heap for `larp.exe` (`larp.exe nv-profile --mb 2048`, or 1024 on cards with 8 to 10 GB). This prevents `0x887A0005` device-removed crashes.
3. Start the game with `4-Play-SeriesX-Gamepad-Xbox.bat` (not as administrator). It runs:

   ```bat
   bin\larp.exe run "<game folder>\game_scarlett_master.exe" --console series-x --execute
   ```

On the first start larp compiles the game's graphics pipelines, which takes a while, and shows a count across the top of the picture. The game gets no controller input until that is done. Later starts load the compiled pipelines from the cache. A new NVIDIA driver makes them compile again once.

More detail: [setup](docs/setup-and-quickstart.md), [the launchers](docs/launchers/README.md), [controller, settings menu and mods](docs/controls-and-input.md), [command line and environment variables](docs/environment-variables.md), [troubleshooting](docs/troubleshooting-and-crashes.md).

## Where files go

| What | Where (with the launcher) | Without the launcher | Notes |
|---|---|---|---|
| Cache | `Larp\cache` | `%LOCALAPPDATA%\larp\cache` | Translated shaders, compiled pipelines, prepared game images. Safe to delete, but the next start compiles everything again. Set with `LARP_CACHE_DIR`. |
| Data | `Larp\data` | `%LOCALAPPDATA%\larp\data` | Holds the saves. Set with `LARP_DATA_DIR`. Each game has a folder named after its title id (8 hex digits, printed at start), with `saves\`, `storage\`, `temp\`, `settings.ini` and `crashes.log`. |
| Log | `Larp\logs\larp-seriesx-xbox-<date>-<time>.log` | the console window | Everything larp prints. The launcher writes it, not larp. |
| Stall report | `Larp\data\stalls.log` | only when `LARP_DATA_DIR` is set | Written when no frame has started for 20 seconds. It says what larp's threads were waiting for. The same lines go to the log. |

## The settings menu (F10)

Press **F10**, or **View + Menu** together on the controller, to open the menu over the game. Up and Down (or the d-pad) move through the options. Left and Right pick a value, Enter (or A) applies everything you picked, and Esc (or B) closes the menu. Values you picked but did not apply are dropped when the menu closes.

The menu lists the options of `settings.ini`. First come those whose effect is known: resolution, frame-rate cap, upscaler, DLSS mode, NVIDIA Reflex, the game's render scale, anti-aliasing, motion blur, gamma and sync interval. After them come about 80 of the game's own graphics settings, marked *untested* because their effect on a PC is not known. `default` keeps the game's own value, or larp's own default for the upscaler (DLSS), DLSS mode (performance) and Reflex (on). The menu says whether each change applied at once or waits for the next start. See [the settings menu](docs/controls-and-input.md#2-the-settings-menu-f10) for the full list.

## Mods

larp loads every `.dll` and `.asi` file in `Larp\mods\` before the game starts. It also looks in `Larp\bin\mods\` and `%LOCALAPPDATA%\larp\mods`, and skips a file name it has already loaded from an earlier folder. When `ViceHook.dll` is in a mods folder, larp loads it and leaves the `.asi` files beside it to ViceHook, which loads them itself. Kerosene works this way: put `ViceHook.dll`, `Kerosene.asi` and the `Kerosene\` folder in `Larp\mods\`. Kerosene's menu opens with F4, or RB + d-pad left on the controller.

## Owned DLC

The game sees only the add-ons you name as owned. List their store ids, separated by commas, in the `LARP_OWNED` environment variable, or put them in `Larp\bin\owned.txt`, separated by commas or one per line. For example, `9PN4LLBR8RCH` is the Ultimate Edition Upgrade. Each id the game asks about is logged once, as `store: durable licence asked` with `owned=true` or `false`, so the log shows which ids it wants. Only list add-ons you own on your console account.

## Credits and license

This fork builds on:

- larp by CNF (`GPL-3.0-or-later`), and LarpCity, the community fork of it this one started from.
- [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors (`GPL-3.0-or-later`).
- [Darner](https://github.com/tyr0nsur/Darner) and contributors (`GPL-3.0-or-later`), the origin of `nv-profile` and other parts.
- [XCL](https://github.com/ivall/xcl) by ivall and contributors (`GPL-2.0-only`), used as a behavioural reference.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
