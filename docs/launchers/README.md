# Launchers

Plain `.bat` files for the top of your larp folder, next to `bin\`. Copy all four there. See [setup](../setup-and-quickstart.md) for the whole folder layout.

| File | Run as | What it does |
|---|---|---|
| `1-Select-Game-Folder.bat` | you | Opens a folder picker. If the chosen folder holds `game_scarlett_master.exe`, it writes the folder's path to `game-dir.txt` (UTF-8, no byte order mark). |
| `2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat` | administrator, once | Asks for 2048 MiB (cards with 12 GB or more) or 1024 MiB (8 to 10 GB), runs `bin\larp.exe nv-profile --mb <size>`, then shows the result with `bin\larp.exe nv-profile`. This raises the NVIDIA driver's shader heap for `larp.exe` and prevents `0x887A0005` device-removed crashes. |
| `2b-Optional-Defender-Exclusion-RunAsAdmin.bat` | administrator, optional | Adds or removes a Windows Defender real-time scanning exclusion for `cache\pipelines` only. |
| `4-Play-SeriesX-Gamepad-Xbox.bat` | you (not as administrator) | Starts the game. |

## What the play launcher does

1. Reads the game folder from `game-dir.txt`, and stops with a message if the file or `game_scarlett_master.exe` is missing.
2. Makes `cache\`, `data\`, `logs\` and `mods\` beside itself if they are missing.
3. Sets `LARP_CACHE_DIR` to `cache\`, `LARP_DATA_DIR` to `data\`, `LARP_DLSS_PATH` to `bin\dlss` and `LARP_SHADER_REPLACE` to `bin\shader-replace`.
4. Runs `bin\larp.exe run "<game folder>\game_scarlett_master.exe" --console series-x --execute` and copies everything larp prints to `logs\larp-seriesx-xbox-<date>-<time>.log`.
5. Keeps its window open if larp ends with an error, so you can read it.

To give larp another setting, add a `set` line beside the others. For example, `set "LARP_OWNED=9PN4LLBR8RCH"` names an add-on you own. You can also list owned add-ons in `bin\owned.txt` and leave the launcher as it is. [environment-variables.md](../environment-variables.md) lists every variable larp reads. Any other `LARP_*` variable does nothing.
