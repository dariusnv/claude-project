# Setup

## 1. What you need

- Windows 11, an NVIDIA RTX graphics card and a current NVIDIA driver.
- An Xbox controller (or another pad Windows sees as one through XInput).
- Your own unpacked copy of the game: the folder that holds `game_scarlett_master.exe`, its `.rpf` archives, its `data\` folder and `MicrosoftGame.config`. larp reads the title id and the save quota from `MicrosoftGame.config`. Without it the game runs under title id `00000000`, with no storage quota.
- The larp folder described below.

## 2. The larp folder

Make a folder for larp anywhere outside the source repository, for example `D:\Larp`:

```text
Larp\
├── 1-Select-Game-Folder.bat
├── 2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat
├── 2b-Optional-Defender-Exclusion-RunAsAdmin.bat
├── 4-Play-SeriesX-Gamepad-Xbox.bat
├── 5-Bench-SeriesX-Gamepad-Xbox.bat   optional: bench mode (see launchers\README.md)
├── 6-Bench-SeriesS-Gamepad-Xbox.bat   optional: bench mode as a Series S (see launchers\README.md)
├── mods\                      optional (see controls-and-input.md)
└── bin\
    ├── larp.exe               target\release\larp.exe from the build
    ├── owned.txt              optional: owned DLC ids (see the README)
    ├── shader-replace\        target\shader-replace from the build, all of it
    ├── dlss\nvngx_dlss.dll    NVIDIA's DLSS model
    └── D3D12\                 D3D12Core.dll and d3d12SDKLayers.dll from Microsoft's Agility SDK 1.620.2
```

- The `.bat` files are in `docs\launchers` in the repository. Copy them into the top of the folder.
- `larp.exe` and `shader-replace\` come from `cargo build --release --locked` (see the README). Copy `shader-replace\` whole.
- The DLSS model and the Agility SDK files are not in the repository. The Agility SDK files are in the NuGet package `Microsoft.Direct3D.D3D12` 1.620.2, under `build\native\bin\x64`. larp needs them.
- The launcher makes `cache\`, `data\`, `logs\` and `mods\` itself on its first run.

## 3. First start

1. **Pick the game folder.** Run `1-Select-Game-Folder.bat` and choose the folder that holds `game_scarlett_master.exe`. It writes the path to `game-dir.txt`. To write that file by hand, put the full path on the first line and save it as UTF-8 without a byte order mark.
2. **Raise the NVIDIA shader heap (once).** Right-click `2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat` and choose **Run as administrator**. It sets 2048 MiB. The driver's default of 512 MiB fills up and ends the game with `0x887A0005` (device removed). From an administrator PowerShell the same is `& "D:\Larp\bin\larp.exe" nv-profile --mb 2048`, and `nv-profile` alone shows the setting.
3. **Optional:** `2b-Optional-Defender-Exclusion-RunAsAdmin.bat` (as administrator) excludes `cache\pipelines` from Windows Defender's real-time scanning, or removes that exclusion again.
4. **Play.** Double-click `4-Play-SeriesX-Gamepad-Xbox.bat`. Do not run it as administrator.
5. **Wait for the pipelines.** On the first start larp compiles the game's graphics pipelines and shows a count across the top of the picture. Until the count is done, the game is held at its menu and gets no controller input. The count goes away when it is done. Later starts load the compiled pipelines from `cache\pipelines` and are much shorter. After an NVIDIA driver update, the pipelines are compiled again once, because they are kept per graphics card and driver.

The window is borderless and covers the monitor it opens on. Press F10 (or View + Menu on the controller) for the settings menu. See [controls-and-input.md](controls-and-input.md).

## 4. Updating larp

Replace `bin\larp.exe` and `bin\shader-replace\` with the new build's. `cache\` and `data\` stay. When a new build changes the shader translation, the first start translates and compiles again.

## 5. Saves and settings

Saves are in `data\<title id>\saves` and `data\<title id>\storage`. The title id of this game is `7952987A`. The same folder holds `settings.ini` (the F10 menu's options).

- Deleting `cache\` never touches saves.
- With less than 4 GiB free on the drive of `cache\`, larp stops writing to it until there is room again, so that saves and logs keep theirs. The game runs on; what was not written is translated and compiled again at the next start.
- To move or back up saves, copy both `saves` and `storage`, keeping the same folder level (`data\<title id>\saves`, not `data\<title id>\<title id>\saves`). Close the game first.

## 6. Running without the launcher

From PowerShell, in the `Larp` folder:

```powershell
$env:LARP_CACHE_DIR = "$PWD\cache"
$env:LARP_DATA_DIR = "$PWD\data"
$env:LARP_DLSS_PATH = "$PWD\bin\dlss"
& .\bin\larp.exe run "D:\Games\GameFolder\game_scarlett_master.exe" --console series-x --execute
```

larp stops with an error when `LARP_CACHE_DIR` or `LARP_DATA_DIR` is not set; the launcher sets both. `bin\dlss\` and `bin\shader-replace\` beside `larp.exe` are found without variables. See [environment-variables.md](environment-variables.md).
