# Troubleshooting

## Where to look

- **The log:** `Larp\logs\larp-seriesx-xbox-<date>-<time>.log`, one per start. It holds everything larp prints. The launcher writes it.

When the game ends with an error, the launcher window stays open (`Press any key`), so you can read the last lines.

## The launcher window closes or stops at once

- `ERROR: game-dir.txt not found!`: run `1-Select-Game-Folder.bat` first.
- `ERROR: game_scarlett_master.exe not found at: ...`: `game-dir.txt` points at the wrong folder. Run `1-Select-Game-Folder.bat` again and pick the folder that holds the `.exe`.
- `Error: no replacement shaders: none of these folders exists: ...`: `bin\shader-replace\` is missing. Copy `target\shader-replace` from the build into `bin\` (see [setup](setup-and-quickstart.md#2-the-larp-folder)).
- `refusing to use ... for game-derived data: it is inside the larp source tree`: the larp folder, or the cache or data folder, is inside the source repository. Move it out.

## No input at the start

On the first start, after an NVIDIA driver update, and after a larp build that changed the shader translation, larp compiles the game's pipelines and shows a count across the top of the picture. The game gets no input until that is done. The log then says `pipelines: every queued one is made, the title gets its input`.

If the controller still does nothing after that, check that Windows sees it as an Xbox (XInput) controller. larp reads no other kind.

## `0x887A0005` (device removed), exit code `-2005270523`

On NVIDIA this is almost always the driver's shader heap, 512 MiB by default, filling up once the game has loaded its pipelines. Run `2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat` as administrator, or from an administrator PowerShell:

```powershell
& "D:\Larp\bin\larp.exe" nv-profile --mb 2048
```

Use `--mb 1024` on cards with 8 to 10 GB. `larp.exe nv-profile` without `--mb` shows whether the setting applies to `larp.exe`. It should say 1024 or 2048 MiB, not the driver's 512.

## DLSS is not used

At start the log has a line beginning with `dlss`. If it goes on with `DLSS: ...`, DLSS is in use. If it says `not used: <reason>`, the game runs its own upscaler instead. Common reasons:

- `DLSS is not there: ... no NGX core`: the NVIDIA driver's DLSS part was not found. Update or reinstall the NVIDIA driver.
- `DLSS is not available (...; model folder none: LARP_DLSS_PATH unset)` or a wrong folder: put `nvngx_dlss.dll` in `bin\dlss\`. The launcher points `LARP_DLSS_PATH` there.
- `no hooks for this build`: the game executable is not the build larp knows. The `build` line at start says `unknown`.

## The game freezes for about 30 seconds, then closes

The game has its own hang watchdog. When the game's main loop has not moved on for 30 seconds, the watchdog ends the process with a write to address 0. larp keeps the watchdog fed while a draw waits for a pipeline being compiled. Start again: compiled pipelines are kept in `cache\pipelines`, so the next start carries on where this one stopped. If it happens again at the same place, the end of the log says what larp was doing.

## No sound

If the log says `audio: the title found no audio output it could use and runs without sound`, the game could not set up the default playback device. It keeps running without sound, possibly until the playback device changes or you restart the game. Check the default playback device in Windows' sound settings, then restart the game.


## Starting over

- Deleting `Larp\cache` is safe: saves are in `Larp\data`. The next start translates and compiles everything again, which takes long.
- Deleting `data\<title id>\settings.ini` resets the F10 menu's options. larp writes a fresh one at the next start.
