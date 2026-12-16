# Troubleshooting

## Where to look

- **The log:** `Larp\logs\larp-seriesx-xbox-<date>-<time>.log`, one per start. It holds everything larp prints. The launcher writes it.
- **The frame log:** `Larp\logs\perf-<date>-<time>.csv`, one per start, beside the log. See [measuring a build](#measuring-a-build-the-frame-log).

When the game ends with an error, the launcher window stays open (`Press any key`), so you can read the last lines.

## Measuring a build (the frame log)

Every start writes one row per frame to `Larp\logs\perf-<date>-<time>.csv` (the log's `perf           frame log:` line names the file). Every 10 seconds the log gets a `perf           10 s:` line for that stretch, and every minute a `perf           session` line for the whole session: frame rate, 1% low and 0.1% low (the rate of the 99th and 99.9th percentile frame time), frame and busy time percentiles, and how many frames took longer than 33.3 ms. To compare two builds, play the same stretch of the game with each and compare the session lines and the CSVs.

Beside it, `perf-<date>-<time>.spikes.txt` holds a block for each late frame (longer than 1.4 times the median of the 30 before it, and by more than 4 ms): for each of the layer's threads, its time by kind of work in that frame against the 8 frames before, how many and the longest; its pieces of work of 0.1 ms or more; and the call stacks sampled in the frame (one thread inside the layer's work every 2 ms), named from `larp.pdb` beside `larp.exe`. Every minute a summary follows: where the samples of the late frames were, against all samples. The file appears at the first late frame.

| Column | Meaning |
|---|---|
| `frame`, `t_s` | Frame number and seconds since the first frame. |
| `frame_ms` | Present to present. |
| `pace_ms` | How long the game slept on its frame clock before presenting: the headroom under the frame-rate cap. Near 0 means the frame was late. |
| `busy_ms` | `frame_ms` minus `pace_ms`: the time the frame really took. |
| `cpu_ms` | CPU time of all of larp's and the game's threads together during the frame. |
| `draw_ms` | larp translating draws and dispatches (with mesh and indirect ones) onto the host's command lists. |
| `state_ms` | larp recording the other commands, which set what draws use, and DLSS. |
| `copy_ms` | Copies, barriers, clears, resolves and discards. |
| `list_ms` | Closing and resetting command lists. |
| `submit_ms` | Submitting command lists. |
| `present_ms` | The present: what the queues still held, and the wait in Windows' present when the card is behind. A high value means the GPU is the limit. |
| `stall_ms` | Game threads waiting for a pipeline to be compiled. |
| `translate_ms` | Translating shaders that were not in the cache. |
| `wait_ms` | A submission or the present waiting for the card: for work sent ahead to finish, or for a submission that is waited for. Not counted in `submit_ms` or `present_ms`. |
| `draws` … `translations` | Counts in the frame: draws (mesh dispatches among them), dispatches, indirect executions, lists closed, submissions, pipeline waits, shader translations. |

The `_ms` columns from `draw_ms` on are larp's own time, summed over all the threads that did it (so they can add up to more than `frame_ms`), each without the time of the others inside it. A thread passes on its sums every few milliseconds, so a little of one frame's work can show in the next. GPU time is not measured; `present_ms` stands in for it.

## The launcher window closes or stops at once

- `ERROR: game-dir.txt not found!`: run `1-Select-Game-Folder.bat` first.
- `ERROR: game_scarlett_master.exe not found at: ...`: `game-dir.txt` points at the wrong folder. Run `1-Select-Game-Folder.bat` again and pick the folder that holds the `.exe`.
- `Error: no replacement shaders: none of these folders exists: ...`: `bin\shader-replace\` is missing. Copy `target\shader-replace` from the build into `bin\` (see [setup](setup-and-quickstart.md#2-the-larp-folder)).
- `refusing to use ... for game-derived data: it is inside the larp source tree`: the larp folder, or the cache or data folder, is inside the source repository. Move it out.

## No input at the start

On the first start, after an NVIDIA driver update, and after a larp build that changed the shader translation, larp compiles the game's pipelines and shows a count across the top of the picture. The game gets no input until that is done. The count goes away when it is done.

If the controller still does nothing after that, check that Windows sees it as an Xbox (XInput) controller. larp reads no other kind.

## `0x887A0005` (device removed), exit code `-2005270523`

On NVIDIA this is almost always the driver's shader heap, 512 MiB by default, filling up once the game has loaded its pipelines. Run `2-Fix-NVIDIA-ShaderHeap-RunAsAdmin.bat` as administrator, or from an administrator PowerShell:

```powershell
& "D:\Larp\bin\larp.exe" nv-profile --mb 2048
```

`larp.exe nv-profile` without `--mb` shows whether the setting applies to `larp.exe`. It should say 2048 MiB, not the driver's 512.

larp also looks at this setting at every start. If it is missing or under 1024 MiB (after a clean driver install, or when `larp.exe` was renamed), the log has a warning and the same line shows on the screen for 15 seconds shortly after the game's first frames. larp does not change the setting itself.

## Low on memory at the start

If the Windows page file has a fixed size and less than 31 GiB of memory is left to give when the game starts, the log has a warning that begins with `Low on memory`, and the same line shows on the screen for 15 seconds. A session takes about that much; with less the game loads pipelines and textures more slowly and can run out of memory. Set the page file to "System managed size" in Windows (System, Advanced system settings, Performance, Advanced, Virtual memory) and restart, or close other programs. larp does not change the setting itself.

## DLSS is not used

If the log has a line `dlss           not used: <reason>` at start, the game runs its own upscaler instead; without that line DLSS is in use. Common reasons:

- `DLSS is not there: ... no NGX core`: the NVIDIA driver's DLSS part was not found. Update or reinstall the NVIDIA driver.
- `DLSS is not available (...; model folder none: LARP_DLSS_PATH unset)` or a wrong folder: put `nvngx_dlss.dll` in `bin\dlss\`. The launcher points `LARP_DLSS_PATH` there.

## The game freezes for about 30 seconds, then closes

The game has its own hang watchdog. When the game's main loop has not moved on for 30 seconds, the watchdog ends the process with a write to address 0. larp keeps the watchdog fed while a draw waits for a pipeline being compiled. Start again: compiled pipelines are kept in `cache\pipelines`, so the next start carries on where this one stopped. If it happens again at the same place, the end of the log says what larp was doing.

## No sound

If the game could not set up the default playback device, it keeps running without sound, possibly until the playback device changes or you restart the game. Check the default playback device in Windows' sound settings (setting its spatial sound once, then back to Off, has fixed it), then restart the game.


## Two `larp.exe` processes

Windows can have two parts of address randomization (bottom-up and high-entropy ASLR) turned off for the whole system. The game needs them on: without them Windows places its own memory in the low 4 GiB, where part of the game's memory has to be, and a long session can run out of room there. When `larp.exe run --execute` finds either off, it starts itself again with both on and waits. Task Manager then shows two `larp.exe` processes: the one that waits, which uses almost no memory, and the game. Ending the one that waits ends the game too, and its exit code is the game's. If the log has a line that begins with `ASLR: off for this process`, the second start did not work and the game runs without them.

## A long first load after `driver cache: ... set aside`

The NVIDIA driver keeps what it compiled for the game in one file of `%LOCALAPPDATA%\NVIDIA\DXCache`. larp notes that file's name while the game runs. When the file is over 8 GiB on a PC with 16 GiB of memory or less, 16 GiB with up to 32 GiB, or 32 GiB beyond that, the next start renames it to `.old` and the log says `driver cache: over this PC's threshold, set aside`. The driver then makes a new file, and that one start loads longer. The `.old` file is deleted at a start 7 days later. larp touches no other file there.

## Starting over

- Deleting `Larp\cache` is safe: saves are in `Larp\data`. The next start translates and compiles everything again, which takes long.
- Deleting `data\<title id>\settings.ini` resets the F10 menu's options. larp writes a fresh one at the next start.
