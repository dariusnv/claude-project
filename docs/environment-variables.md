# Command line and environment variables

## Commands

`larp.exe` has two commands. `larp.exe --help` and `larp.exe <command> --help` list them, and `larp.exe --version` prints the version.

| Command | What it does |
|---|---|
| `larp.exe run "<game folder>\game_scarlett_master.exe" --console series-x --execute` | Runs the game. This is what `4-Play-SeriesX-Gamepad-Xbox.bat` runs. |
| `larp.exe run "<game exe>"` | Without `--execute`: loads the game executable and binds its imports, prints what it found (the build, the title id, the storage folder, any missing imports), then stops. A quick check that the game files and larp fit together. |
| `larp.exe run "<game exe>" --execute -- <arguments>` | Everything after `--` is passed to the game as its command line. |
| `larp.exe run "<game exe>" --console series-x --execute --bench` | Bench mode, which `5-Bench-SeriesX-Gamepad-Xbox.bat` runs: every draw waits for its pipeline, ray-tracing dispatches are not dropped, a present waits for its queue's GPU waits, translated loops have no iteration cap and mesh dispatches are passed whole; one `gates: G<n> ...` line per gate is written to the log every 10 seconds and at the end. It is slower and may stutter or hang the GPU, and its translated shaders are cached apart from the play mode's. Without the flag nothing of it runs. |
| `larp.exe nv-profile` | Shows the NVIDIA shader heap setting (driver setting `0x001ABC0F`) that applies to `larp.exe`. No administrator rights needed. |
| `larp.exe nv-profile --mb 2048` (or `--mb 1024`) | Creates or updates the driver profile `Larp (shader heap)` with that heap size for `larp.exe`. Use 2048 on cards with 12 GB or more and 1024 on cards with 8 to 10 GB. Run it from an administrator prompt. |
| `larp.exe nv-profile --remove` | Removes the `Larp (shader heap)` profile. Run it from an administrator prompt. |
| `--exe <name>` (with `nv-profile`) | Adds another executable name to the profile or the check, beside `larp.exe`. Can be given more than once. |

`--console` accepts only `series-x`, and it can be left out: the game always sees an Xbox Series X.

## Environment variables

larp reads only these. Any other `LARP_*` variable from older guides or launchers does nothing.

| Variable | Value | Default | What it does |
|---|---|---|---|
| `LARP_CACHE_DIR` | a folder | required (the launcher sets `Larp\cache`) | Where translated shaders, compiled pipelines and prepared game images are kept. Safe to delete; the next start compiles again. |
| `LARP_DATA_DIR` | a folder | required (the launcher sets `Larp\data`) | Where saves and `settings.ini` are kept, in a folder per title id. |
| `LARP_DLSS_PATH` | a folder | `dlss\` beside `larp.exe`, if it exists (the launcher sets `bin\dlss`) | The folder where NVIDIA's DLSS looks for its model (`nvngx_dlss.dll`). |
| `LARP_OWNED` | store ids, separated by commas | none | The add-ons (DLC) you own, for example `9PN4LLBR8RCH`. When it is unset or blank, larp reads `owned.txt` beside `larp.exe` instead (ids separated by commas or lines). |
| `LARP_RELAUNCHED_FROM` | (internal) | | larp sets this itself when the game restarts itself. Do not set it. |

The `LARP_CACHE_DIR` and `LARP_DATA_DIR` values are used as they are: write `set "LARP_CACHE_DIR=D:\larp cache"`, with the quotes around the whole assignment. Neither folder may be inside the larp source tree: larp stops with an error if it is.

To set one of these for the launcher, add a line such as `set "LARP_OWNED=9PN4LLBR8RCH"` beside the other `set` lines in `4-Play-SeriesX-Gamepad-Xbox.bat`. A variable set in your Windows user environment also reaches larp through the launcher.

## For building

`DXC` names the `dxc.exe` that compiles the replacement shaders during `cargo build`. Unset, the build takes the newest one in the Windows SDK (`C:\Program Files (x86)\Windows Kits\10\bin\<version>\x64\dxc.exe`), and then `dxc` on the path.
