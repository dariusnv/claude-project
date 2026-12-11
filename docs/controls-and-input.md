# Controller, settings menu and mods

## 1. Controller and keyboard

- **Play with an Xbox controller.** larp reads pads through XInput only, in up to four slots, so it sees Xbox controllers and pads that Windows presents as one. PlayStation and other pads are not read directly. A pad plugged in while the game runs is found within about a second.
- **Rumble** works on XInput pads. larp stops the motors when the game exits, and when you press Ctrl+C in or close the console window.
- **While no pad is connected**, the game is shown a pad at rest.
- **At the first start**, the game gets no input until pipeline compilation is done (the count across the top of the picture).
- **There are no keyboard or mouse controls for the game.** larp maps no keys or mouse buttons to the pad. The keyboard is for the settings menu (below) and for a mod's own menu key, such as Kerosene's F4. larp reads keys only while its window is in the foreground.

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
| Frame-rate cap (`frame_rate`) | 30, 40, 60 | at once |
| Upscaler (`upscaler`) | `off` (the game's own), `dlss`; default `dlss` | at once |
| DLSS mode (`upscaler_mode`) | native (DLAA), ultra quality, quality, balanced, performance, ultra performance; default `performance` | at once |
| NVIDIA Reflex (`reflex`) | off, on, boost; default `on` | at once |
| Render scale, the game's own (`scaling_mode`) | 1/1 to 29/30 | at once; not used while DLSS upscales |
| Temporal anti-aliasing (`taa`) | 0, 1, 2 | at once; leave at `default` with DLSS |
| Motion blur (`motion_blur`), its limit and scale | off/on; 4 to 32; 0.25 to 2 | at once |
| Gamma (`gamma`) | 0 to 30 (the game's default 15 is gamma 2.4) | at once |
| Sync interval (`sync_interval`) | 1 to 4 | at once; only matters while the frame-rate cap is 0 |

DLSS mode sets the render size as a part of the output size: native 1 (DLAA, anti-aliasing only), ultra quality 0.77, quality 0.667, balanced 0.58, performance 0.5, ultra performance 0.333.

For the upscaler, the DLSS mode, the render scale, anti-aliasing, the motion blur switch and the sync interval, "at once" means the game makes its renderer's resources again. If DLSS is not available, a change to the upscaler or the DLSS mode waits for the next start, and the menu says so.

**Untested** (about 80 options): the game's own graphics settings, such as shadow, reflection, water and texture-distance settings, whose effect on a PC is not known. Change one at a time and set it back to `default` if the picture or the frame rate gets worse.

### The settings file

The options live in `settings.ini` in the data folder: `data\<title id>\settings.ini`, next to the saves. larp writes it with every option at `default` when it is missing, with a comment above each option that names its values and when it takes effect. You can edit it by hand while the game is closed:

```ini
[picture]
upscaler_mode = native
frame_rate = 60
```

`default` (or a missing line) keeps the game's own value, or larp's own default for the upscaler, the DLSS mode and Reflex. The menu changes only the line of the option it sets, and keeps your comments. Unknown keys and values are reported in the log and ignored. A few untested options were renamed. A file with an old key still loads, and the line is saved again under the new key.

## 3. Mods

larp loads `.dll` and `.asi` mods itself, before the game starts. It looks in these folders, in this order:

1. `mods\` in the larp folder (beside `bin\`; the launcher makes it)
2. `bin\mods\`
3. `%LOCALAPPDATA%\larp\mods`

Within a folder the files load in name order. A file name already loaded from an earlier folder is skipped. A mod that fails to load is reported as `Mod <name> did not load (Windows error <code>): running without it.`, and the game starts anyway.

**ViceHook and Kerosene.** A folder with `ViceHook.dll` in it is a ViceHook plugin folder. larp loads `ViceHook.dll` and leaves the `.asi` files beside it to ViceHook, which loads them itself. If `ViceHook.dll` fails to load, larp loads those `.asi` files itself. For Kerosene, put `ViceHook.dll`, `Kerosene.asi` and the `Kerosene\` folder in `mods\`. Kerosene's menu opens with F4, or RB + d-pad left on the controller. To have larp alone load a standalone `.asi`, put it in a mods folder without ViceHook, such as `%LOCALAPPDATA%\larp\mods`.
