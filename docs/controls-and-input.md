# Controller, settings menu and mods

## 1. Controller and keyboard

- **Play with an Xbox controller.** larp reads pads through XInput only, in up to four slots, so it sees Xbox controllers and pads that Windows presents as one. PlayStation and other pads are not read directly. A pad plugged in while the game runs is found within about a second.
- **Rumble** works on XInput pads. larp stops the motors when the game exits, and when you press Ctrl+C in or close the console window.
- **While no pad is connected**, the game is shown a pad at rest.
- **At the first start**, the game gets no input until pipeline compilation is done (the count across the top of the picture).
- **There are no keyboard or mouse controls for the game.** larp maps no keys or mouse buttons to the pad. The keyboard is for the settings menu (below), the performance panel (F9), screenshots (F11), the profiler's range capture (F8, only while the GPU profiler reads the card's counters), the F1-F5 keys (god mode, ignored, repair, wanted level, teleport) and a mod's own menu key, such as Kerosene's F4. larp reads keys only while its window is in the foreground.

## 2. The settings menu (F10)

| Action | Keyboard | Controller |
|---|---|---|
| Open or close the menu | F10 | View + Menu together |
| Move up and down the list | Up, Down | d-pad up, down |
| Pick a value for the option the cursor is on | Left, Right | d-pad left, right |
| Apply every value picked | Enter | A |
| Close without applying | Esc | B |

While the menu is open, the game gets no keys and sees the pads at rest. After it closes, the buttons still held are kept from the game until you let go of them.

Left and Right go through `default` and then each value the option offers, wrapping around. A picked value shows in a different colour until you apply it. Closing the menu, with F10, Esc or B, drops values you picked but did not apply. The last line of the menu says what Enter did: `Applied N`, or `Saved N for the next start`.

### The options

The menu shows the options of `settings.ini` in two groups. The header shows the group of the option the cursor is on.

**Picture** (effect known):

| Option (file key) | Values | Takes effect |
|---|---|---|
| Resolution (`resolution`) | 3840x2160, 2560x1440, 1920x1080, 1664x936, 1280x720 | next start |
| Frame-rate cap (`frame_rate`) | 30, 40, 60, 90 | at once |
| Upscaler (`upscaler`) | `off` (the game's own), `dlss`; default `dlss` | at once |
| DLSS mode (`upscaler_mode`) | native (DLAA), ultra quality, quality, balanced, performance, ultra performance; default `performance` | at once |
| DLSS reactive mask (`dlss_reactive_mask`) | off, on; default `on` (DLSS gets the game's mask of fog, particles and water, where the new frame is to win over the frames before; off leaves them to DLSS alone) | at once |
| DLSS sharpening (`dlss_sharpening`) | off, 0.1 to 1; default `off` (DLSS's picture sharpened after the upscale with AMD FidelityFX CAS; DLSS has no sharpening of its own) | at once |
| DLSS Ray Reconstruction (`dlss_ray_reconstruction`) | off, on; default `on` (while ray tracing is on, NVIDIA's Ray Reconstruction denoises and upscales in DLSS's place, from the game's G-buffer; needs `nvngx_dlssd.dll` beside DLSS's model, and DLSS Super Resolution answers wherever it cannot) | at once |
| Ray Reconstruction preset (`dlss_rr_preset`) | auto, d, e, f; default `auto` (preset F, the newest model, at every mode; d, e, f ask that preset at every mode) | at once |
| Texture bias under the upscaler (`texture_bias`) | game, auto, 0.25, 0.5, 0.75, 1; default `game` (the title's own bias for its upscaler, -1.58 at quality; auto eases it by the render scale, to -1 at quality; a number eases it by that many levels, never past none) | at once |
| NVIDIA Reflex (`reflex`) | off, on, boost; default `off` (on costs 3 to 6 fps while the card is the limit) | at once |
| DLSS frame generation (`frame_generation`) | off, 2x, 3x, 4x; default `off` (frames generated between the game's own; needs DLSS as the upscaler and `nvngx_dlssg.dll` beside `larp.exe` or in the DLSS folder; never more frames than the screen's refresh rate takes, so with a 90 cap 2x needs a 180 Hz screen) | at once |
| Render scale, the game's own (`scaling_mode`) | 1/1 to 29/30 | at once; not used while DLSS upscales |
| Temporal anti-aliasing (`taa`) | 0, 1, 2 | at once; leave at `default` with DLSS |
| Motion blur (`motion_blur`), its limit and scale | off/on, default `off`; 4 to 32; 0.25 to 2 | at once |
| Vignette (`vignette`) | off, on; default `off` (the game's darkening toward the screen's edges; off skips it) | next start |
| Depth of field (`depth_of_field`) | off, on; default `off` (the game's blur of what is out of focus; off keeps everything in focus) | next start |
| Heat haze (`heat_haze`) | off, on; default `on` (the game's shimmer of hot air; off never renders it) | at once |
| Aim vignette (`aim_vignette`) | off, on; default `off` (the game's dark vignette when aiming or moving fast; off skips it and the exposure shift that comes with it) | at once |
| Film grain (`film_grain`) | off, on; default `on` (the game's film grain; off sets its strength to 0) | at once |
| Lens flare (`lens_flare`) | off, on; default `on` (the game's lens flares from the sun and bright lights; off sets their intensity to 0) | at once |
| Weather fix (`weather_fix`) | off, on; default `on` (the game keeps its season in the first chapter's winter and some weather a script forced; on moves the season on to the story's chapter, only forward, lets go of forced weather left after a save or a whole in-game day, and clears expired holds, so showers and storms come back; a season already moved stays when you turn it off) | at once |
| Rain fix (`rain_fix`) | off, on; default `on` (the season cycles' rain, drizzle, shower, heavy rain, thunderstorm and tropical storm weather clouds over but does not rain in the game; on gives each the game's own rain of its kind; off leaves them dry) | at once |
| Skip intro (`skip_intro`) | off, on; default `on` (skips the game's 4K intro movie at start, straight on to the start screen; no other movie is skipped and no file changed) | next start |
| GPU profiler (`gpu_profiler`) | off, on; default `off`, where none of it runs (on costs frame time: it writes, beside the frame log, the card's time per pass in every frame, list by list, with the layer's own work under names of its own (`larp:`) and the moment each list went to its queue, to `perf-*.gpu.bin`; every thread's processor time, context switches and state (running, ready, waiting and for what kind of thing) at each frame's end, the layer's pieces of work and its waits with what each waited for, every call to a queue, the heap's blocks per thread and the process's memory, to `perf-*.cpu.bin`; and, where NVIDIA's Nsight Perf library `nvperf_grfx_host.dll` is in `nvperf\` beside `larp.exe`, every counter of the card's the library samples, a thousand times a second, to `perf-*.hw.bin`; while those are read, F8 takes a range capture to `perf-*.ranges-<n>.bin`: every counter the card has, for the frame, each pass in it and each draw or dispatch in a pass (which unit of the card limits it, how full the shader cores were, what their warps waited for); it has two parts, the frame and its passes and then the draws, of some hundred frames each, the draws' slow ones (two minutes or so), and the picture should stand still meanwhile, since each frame gives a part of the counters; the draws' part needs some gigabytes the system can still commit, and where it has not got them the passes' part is taken alone; the console says when it begins, when its frames are done and, a minute or two later, when its file is written, and the game has to stay open until then; lists on the compute queue are not in it; `python -I tools/gpuprof.py` reads them: `merge` for one table per frame (the card's busy and idle time, the idle time by what the card waited for, the game's and the layer's share of its work, the threads, memory) with a summary, `diff` for two sessions, `trace` for a stretch to look at in ui.perfetto.dev, `summary` and `compare` for the passes, `counters` and `counters-compare` for the counters, `ranges` and `ranges-compare` for a range capture, `occupancy` for how full its passes have the shader cores and what limits that) | the passes at once, the counters at the next start |
| Gamma (`gamma`) | 0 to 30 (the game's default 15 is gamma 2.4) | at once |
| Sync interval (`sync_interval`) | 1 to 4 | at once; only matters while the frame-rate cap is 0 |
| Crowd density (`crowd_density`), traffic density (`traffic_density`) | 0% to 150% (0, 10, 25, 40, 50, 65, 75, 85, 100, 125, 150); default 100% | at once if a density other than 100% was set at the start, else next start |

DLSS mode sets the render size as a part of the output size: native 1 (DLAA, anti-aliasing only), ultra quality 0.77, quality 0.667, balanced 0.58, performance 0.5, ultra performance 0.333.

For the upscaler, the DLSS mode, the render scale, anti-aliasing, the motion blur switch and the sync interval, "at once" means the game makes its renderer's resources again. If DLSS is not available, a change to the upscaler or the DLSS mode waits for the next start, and the menu says so.

Crowd density scales the people walking about and at scenario points, traffic density the vehicles on the roads and parked, as a part of the game's own; fewer cost less CPU. larp multiplies what the game's population density getters return, so the game spawns fewer (or more) of them; it removes none itself, and the ones already there go the game's usual way. The getters are hooked only when a density other than 100% is set at the start; at 100% the game's code is left as it was.

**Untested** (about 80 options): the game's own graphics settings, such as shadow, reflection, water and texture-distance settings, whose effect on a PC is not known. Change one at a time and set it back to `default` if the picture or the frame rate gets worse.

larp has a default of its own for some of the game's settings; the rest are left to the game, which runs its Series X values. The menu shows a default of larp's as `default (...)` and the game's own as `title (...)`:

| Settings | Default | Why |
|---|---|---|
| `directional_shadow_quality`, `local_shadow_quality` | `low` | as on the PS5 Pro, which traces its shadows |
| `rt_directional_shadows`, `rt_local_shadows`, `global_illumination_quality`, `shadow_alpha_shadow_quality` | `high` | PS5 Pro |
| `rt_lod_light_shadows` | `on` | PS5 Pro |
| `bvh_quality` | `ultra` | PS5 Pro |
| `shadow_long_shadows`, `map_msaa`, `volumetrics_raymarch_resolution_unclamped` | `on` | preference |
| `fur_display_quality` | `high` | preference |
| `people_texture_limit`, `people_props_texture_limit` | `ultra` | preference |
| `motion_blur` | `off` | preference |

### The settings file

The options live in `settings.ini` in the data folder: `data\<title id>\settings.ini`, next to the saves. larp writes it with every option at `default` when it is missing, with a comment above each option that names its values and when it takes effect. You can edit it by hand while the game is closed:

```ini
[picture]
upscaler_mode = native
frame_rate = 60
```

`default` (or a missing line) is larp's own default where the option has one (the tables above), and keeps the game's own value where it has none. The menu changes only the line of the option it sets, and keeps your comments. Unknown keys and values are ignored, and the menu keeps their lines.

## 3. The performance panel (F9)

F9 shows and hides a small panel of numbers over the game, to see what a setting costs while you play. It takes no input: the game keeps the pad and the keys, and it can be open together with the settings menu (it then moves to the top right corner). Its background is see-through. The numbers are those of the frame log, made again four times a second:

- frame rate over the last half second and the mean frame time; the 1% and 0.1% lows over the last five seconds;
- the worst frame of the last five seconds, the frames longer than 25 ms in them, `pace` (how long the game slept on its frame-rate cap per frame: the headroom under the cap), and the shaders translated in the last second;
- `CPU`: the frame's time less the pace, the part of it that was larp's own work (`layer`), and the CPU time of all the process's threads per frame;
- `GPU`: the card's busy time per frame, measured with the card's timestamps around every list larp sends while the panel shows, and how much of the time the card was busy; `bound` says what limits the frame rate: `GPU` (busy 90% of the time or more), `cap` (the game sleeps a millisecond or more a frame), else `CPU`; the Reflex mode;
- the render size, the output size and the DLSS mode, and the frame-rate cap;
- the card's memory in use and the budget Windows gives the game (in GiB), and draws and dispatches per frame;
- while the crowd or traffic density applied is not 100%, a `density` line with both;
- a graph of the last 120 frames' times (green up to 16.7 ms, yellow up to 21 ms, orange up to 25 ms, red above; top 33.3 ms), with lines at 16.7 ms (60 fps) and 20.8 ms (48 fps);
- under `ABOVE SERIES X`, one a line, the settings that `settings.ini` or larp's own defaults set above the game's own Series X values, the name in grey and the value in green (`DLSS NATIVE`, `REFLECTIONS ULTRA`, ...). `DLSS NATIVE` shows while `upscaler_mode` is `native` and the upscaler is not off: the game's own upscaler renders below the output size. Another option shows when its value is better for the picture than the game's own, the value the menu shows as `title (...)`: a higher quality level, a switch on, a longer distance, a larger size or a higher cap; for decoration texture shift, lens flare resolution shift, small object cull size and variable-rate shading lower is better. Options that are not about picture quality are never listed (upscaler and its mode but for DLAA, Reflex, the game's render scale, TAA, motion blur, gamma, sync interval, desired frame rate, preset, asynchronous compute, transfer queues, damage models, texture upgrades a frame, sharpening, texture level bias, vignette, aim vignette, heat haze). An option at `default` is listed only where larp's own default is above the game's value. An option that takes effect at the next start counts with its value in the file. Until the game's first settings apply, when its values are not known yet, an option shows unless its value is the lowest the menu offers. The list is made again when the settings change, not while the panel draws.

Hidden, the panel costs one flag read per frame and per list larp opens. Shown, the card's timestamps add three commands to each list larp sends.

## 4. F1-F5: god mode, ignored, repair, wanted level, teleport

These keys do what a mod menu's options of the same name do, without a menu and without ViceHook or any other mod. Each press shows a short note at the top of the picture for a moment, the toggles with `on` or `off`.

| Key | What it does |
|---|---|
| F1 | God mode, on and off: the player can't be hurt. |
| F2 | Ignored by everyone and the police, on and off. While it is on, the wanted level stays at none: no stars come, and any you had are cleared. Off gives back the game's own limit. |
| F3 | Repairs the vehicle you are in once: body, engine, fuel tank, tyres and windows, and washes it. |
| F4 | Clears the wanted level once. |
| F5 | Takes you, with the vehicle you are in, to the waypoint set on the map, and puts you on the ground there. Where the area hasn't loaded yet, it waits for the ground for up to 10 seconds; on water it puts you on the surface; if no ground comes, or the ground gives way within a few seconds, it takes you back to where you were. |

God mode and the ignore toggle are applied again twice a second while they are on, because the game's own scripts set those states back; they are not saved, and are off at the next start. While neither is on and no key was pressed, nothing of this runs but the read of the five keys. The keys work only for the game build larp knows; for another build a press shows `F1-F5: not available for this build of the game`.

F4 and F2 clear the wanted level, but not the game's search of an area that can follow it (red stars, and on the map "The cops are actively looking for you in this area"); larp leaves that to the game.

**With Kerosene.** Both read the same keys: Kerosene's menu opens with F4, and its own keys under larp include F4 (to the waypoint), F3 (undo the teleport) and F1 (auto drive). A press of one of those does larp's action and Kerosene's. To keep them apart, set `menu_key`, `waypoint_key`, `undo_teleport_key` and `auto_drive_key` to other keys in `mods\Kerosene\settings.ini`, or leave Kerosene out.

## 5. Mods

larp loads every `.dll` in `mods\` in the larp folder (beside `bin\`; the launcher makes it) before the game starts, in name order. A mod that fails to load is reported as `Mod <name> did not load (Windows error <code>): running without it.`, and the game starts anyway.

**ViceHook and Kerosene.** larp never loads `.asi` files: `ViceHook.dll` loads the `.asi` files beside it itself. For Kerosene, put `ViceHook.dll`, `Kerosene.asi` and the `Kerosene\` folder in `mods\`. Kerosene's menu opens with F4, or RB + d-pad left on the controller.
