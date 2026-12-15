# Series S fair test, 2026-12-15

Build: [bench-gates-2](https://github.com/dariusnv/claude-project/releases/tag/bench-gates-2), started with `6-Bench-SeriesS-Gamepad-Xbox.bat` (Series S profile, bench mode, no mods).
PC: Ryzen 7 7800X3D, RTX 5080, 32 GB RAM.
Settings: 1920×1080, the game's own upscaler, console default graphics, no frame generation, no Reflex, 90 fps cap.

| Run | Length | Average | 1% low | Frames under 50 ms | Gate counters |
|---|---:|---:|---:|---:|---|
| [Cold boot + prologue](prologue-to-prison.log) ([frames](prologue-to-prison-frames.csv)) | 3 min | 82.6 fps | 59.6 | 99.97% | all 0 |
| [City, 5 min](city-fair-test.log) ([frames](city-fair-test-frames.csv)) | 5 min | 65.1 fps | 43.8 | 99.91% | all 0 |

`empty_tlas_binds` is an extra counter of this fork, not a skip; `skipped` stays 0.
