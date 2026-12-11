# What the fork is doing at run time

Working notes from play tests of this fork on the test PC (Windows 11, RTX 4070,
Ryzen 5 7600, Series S preset, existing warm cache). Everything here is read out
of the run's log with `analyze-log.ps1`; nothing is guessed. Nothing in this file
is user-facing.

## The two runs this is based on

| Log | Launcher | fps (last 12 samples) | ms/frame | draws | card busy |
|---|---|---|---|---|---|
| `larp-seriess-kbm-20261210-010517.log` | Series S, keyboard+mouse | 38.6 | 26.3 | 4,255 | 93% |
| `larp-seriess-xbox-20261210-011355.log` | Series S, gamepad (xbox prompts) | 31.9 | 31.5 | 8,652 | 87% |

Both runs: menu/title at 60 fps (16.7 ms) and then the streaming-heavy in-world
scene at 30-40 fps. Frame pacing in the KBM run: median 30.7 ms, 95th 37.7 ms,
99th 39.8 ms, longest 40.0 ms over 163 frames; the second window median 30.9,
95th 42.4, 99th 51.7, longest 62.4 ms over 159 frames. Card memory grew 645 MB
to 6,690 MB of an 11,242 MB budget during the run, with 779 MB of host copies
of title memory alive. Jobs: `CopiesHeap 63/3/18 ms` (runs/mean/most), `Arena`
and `UploadHeap` with nothing failed. RAM above its floor. `shader_cache_misses=0`,
`created_without_blob=0`: the pipeline blob cache is doing its job, nothing is
translated to disk at run time.

So: **the scene is card-bound, not processor-bound** (prepare is 5-7 ms of a
26-31 ms frame). The wins left on this machine are on the card side of the
frame or in the number of draws (4,255 to 8,652 a frame), not in the CPU work
the bandaid ports target.

## Issues found, by what the log says

### 1. Audio: no output at all (P1, user-visible)

```
WARN larp::hooks: audio: the title found no audio output it could use and runs
without sound (it may stay silent until the playback device changes or the
game restarts)
```

Once per run, at exit. The title runs the whole session mute. The hook is
`aud_engine_set_no_output_q` in `apps/larp/src/hooks.rs`, which reports the
title's own decision, so the layer is only the messenger: the title did not find
a device it could open. Not seen in earlier runs of older builds on this PC, so
it is worth reproducing (`LARP_AUDIO_*` switches, another playback device)
before changing anything.

### 2. Indirect executions dropped (P2, fidelity)

```
WARN larp_gpu::list: indirect execution: dropped (said once per signature)
  stride=12 args=[[10, 0, ...]] max=1 address=Some("0x148c02320") counted=false
```

Three times in the KBM run (strides 12, 20 and 16: mesh dispatch, indexed draw,
draw). `list.rs::execute_indirect` records one per signature and drops what the
host cannot run: the kind has to match the bound pipeline (`draw.rs::execute_indirect`
`matches_kind`: mesh needs a mesh pipeline, dispatch needs a compute one) and the
host pipeline has to exist. Three per four minutes is small, but a dropped
indirect draw is missing geometry, and the only reason recorded is "pipeline
mismatch" or "no pipeline" without saying which in a release build.

Next step is already prepared: `D:\Games\Larp\3-Play-SeriesS-KBM-diag.bat` runs
the shipped diagnostics binary, whose frame reports carry `take_drops()` with the
reason and the pipeline's shader hashes, so the next session names the reason.
(The diag launcher is a local file, not part of the repo's launcher set.)

### 3. Title view slots past the provided region (P3, probably benign)

```
WARN larp_gpu::descriptor::host: host view heap: title slots past 606782 read a
null slot count=1245184 end=606782
```

The title reads view slots past the end the layer gives it (606,782 of a
1,245,184-slot heap) and gets the null slot. Needs a look at
`probe_view_limit()` (`manifest.rs::translation_settings` hashes the same
limits) to say whether the boundary is set too small or the title's read is
genuinely out of range. Nothing visible was reported missing in the run.

### 4. No SDL3 (P3, feature gap)

```
WARN larp_hle::modules::gameinput: host pads: from XInput, which sees no
DualShock 4 or DualSense: SDL3.dll not loaded from D:\Games\Larp\bin\SDL3.dll
(os error 126); LARP_SDL_PATH names its folder
```

The release does not ship `SDL3.dll`, so DualShock 4 / DualSense pads are not
seen and pads come from XInput (Xbox pads work). Either ship the DLL in the
release zip or say in the launcher README that DS4/DualSense needs
`LARP_SDL_PATH`.

### 5. Settings the layer overrides at start (P3, noted, not a bug)

```
settings the title's first settings apply: ours put in: frame_rate 60 (the
title's 30), desired_fps 60 (the title's 30), object_detail_distance 0.5 (the
title's 1)
```

The layer's first settings replace three of the title's own. `object_detail_distance`
at half means less object detail than the title asks for: that is a deliberate
perf choice in this fork, but it is the one line in the log that changes how the
game looks, so it stays on the list.

## Not issues

- `host DLL: outside the host policy, refused dll="rpcrt4.dll"` - the layer
  refusing a host DLL the title asked for; it is the policy working.
- `pipeline warm manifest: ... written anew` on the first run of each new build
  and on each launcher switch - fixed for the launcher switch by #24 (the input
  knobs no longer key the identity); the first-run-of-a-new-build case is the
  executable hash and stays.
- `LARP_D3D12_BACKGROUND=0` doing nothing without Developer Mode (#22).
- SDL/XInput pad gaps for Xbox pads.

## How we work: you play, I read the log

1. You run a launcher (the diag one when we are chasing a drop reason) for a
   few minutes in the scene we care about, then close it. Nothing else to do.
2. I run `analyze-log.ps1 -Newest 1` on the log it wrote, plus the targeted
   greps the issue needs, and answer with: what the run did, what changed, and
   what to try next.
3. Anything that looks like a fix becomes one small PR against `Yahiake/larpicity`
   with the log line as evidence, one change per PR so history stays clean.
4. Bandaid stays the reference: when a fix is proposed we check what its tree
   does about the same thing (`D:\Games\repos\bandaid`), and `bandaid-port-matrix.md`
   carries why a port is taken, deferred or dropped.

## An outside tester's 44-minute run (perf-stack/21052c57)

Series X, 2560x1440, DLSS Quality, frame generation 2x, `stream_budget 4000`,
warm cache, RTX 4060 Ti 16 GB in a QEMU/KVM VM. Their summary: smooth the whole
session, stutter and lower FPS in the crowded city (about 18 fps base), no
artifacts. From their log, verified with `analyze-log.ps1`:

| Their claim | The log |
|---|---|
| 0 errors | **5 `ERROR` lines**: four `regions: an ask through a window of title memory outside buffers reads part of a buffer the GPU owns` and one `regions: title memory read inside a buffer the GPU owns` - both the stale-GPU-memory class upstream #5071 fixes. Landed here as #30. |
| base fps median 20.7, p5 18.0, p95 29.3, card ~100% busy, CPU ~7 ms | matches: the last 12 samples average 30 fps / 33.3 ms with 8,219 draws and 75% card busy (a frame-capped section) |
| 2 hitches (1.45 s, 270 ms), up to 19,608 refusals / 14 GB a minute where the stream budget was full | the log's own warning: `pipelines: Windows commit headroom below 4 GiB; trimming cold graphics PSOs via LRU` at 00:57:59, i.e. the machine's commit charge, not the layer |
| VRAM 8.4 -> 11.5 GB of ~14.4 GB | card memory 1,022 -> 7,954 MB of an 11,175 MB budget in the log's count; `object_detail_distance` and the tester's `stream_budget 4000` are the levers they control |
| 3x `indirect execution: dropped` | the same three signatures as ours (strides 12, 20 and 16), once each, mesh dispatch and two draws |
| `LARP_OPT_RECORD_PRIORITY mode=0` | their log says it, so their runs did **not** have the recording threads raised - worth asking which launcher they used |

Two things this run settles:

- **The `title slots past 606782 read a null slot` warning is benign.**
  Upstream dissected it (#2085): `end=606782` is `title_end(1_000_000)`
  minus the host's own regions, the same constant on every capped host, and it
  appears on RTX 4080s that render the phone fine. Our issue 3 above is closed
  as a non-issue.
- **The stale-GPU-memory errors are a real bug with an upstream fix**, and the
  tester's log had them while reporting none. Ported as #30.

## A device removal on AMD (RX 6700 XT, 12 GB), 34 seconds in

Series X, `larp-seriesx-xbox-20261210-112652.log`. The run ends in
`0x887A0005` - device removed, "an invalid command passed by the calling
application" - with 9 submissions unfinished and 7 flights in the air. What the
removal log names:

```text
device removal: the submitting thread was between submissions (9 submissions
started and not finished), of 0 lists, for 3.3 ms; pipelines: make of
6a1769adad478233e3c2a96b15192c02 [mesh da22b2adfd4f76d3, pixel d4f7cbbbf181e452]
running for 93.4 ms on thread 29612, make of 54c261086749efd0c0346601b121f196
[mesh 319ea2cfd3d294a6, pixel 05dffa358c51a83e] running for 87.3 ms ... and
make of 84315016cd3ea9ddc9afc0d7bd07798f [mesh 5cbcffe7dfa18da4,
pixel 909d7b7af414d9e0] running for 85.4 ms
in the line at the removal, submission 2723 (graphics queue, fence 3372),
list 1 (2 of 32 as they run): pipelines {"[compute 3cf39f4495b908d0]", ...
"[layer: host ray-tracing builds]", "[layer: position copies]"}
```

Three pipelines were still being compiled at the removal, five compute
pipelines were in flight in one list, and the log says `no debug layer messages`
- which needs `LARP_D3D12_DEBUG=1`, and `0x887A0005` per house rules needs
`LARP_D3D12_DRED=1` to name the command. **That is the ask for this tester's
next run**: both variables set, a save at the point it dies, and the DRED
breadcrumbs.

What this log also carries, and what is already fixed:

- The **same four compute programs** that fail to translate on a 64-lane host
  (`a wave sum of 16-bit floats where not every lane runs` at 0x22c and 0x360,
  `a lane mask holding lanes elsewhere read as data` at 0x13c8 and 0x1f98),
  with two of their replacements unused because the program does not
  translate. #32 (upstream `750aabb`) is the fix; this build predates it. A
  64-lane host was running with four of its draws dropped every run.
- `indirect execution: dropped` x4 - the same three signatures as every other
  run, once each.

Unproven either way: whether the removal follows from the dropped draws. The
51-minute run on the 7900 GRE had the same refusals and no removal, so the
correlation is weak; the DRED run is what settles it. Nothing in this log says
the layer sent a command it should not have, and until the DRED breadcrumbs
name one, it stays an open question rather than a diagnosed bug.

## The three dropped indirect signatures: what the logs do and do not say

Every run on every machine we have logs for - the two local runs, the tester's
44-minute Series X session, the 51-minute RX 7900 GRE session and the RX 6700
XT run that ended in a device removal - drops the same three signatures, once
each per session:

| Kind | Stride | Layout seen (varies) |
|---|---|---|
| mesh dispatch (10) | 12 | `[[10, 0, 4220872367, 32764]]`, `[[10, 0, 3792594607, 32765]]`, `[[10, 0, 2173265583, 32766]]` |
| indexed draw (1) | 20 | `[[1, 32764, 4171262116, 32764]]`, `[[1, 32765, 3742984356, 32765]]` |
| draw (0) | 16 | `[[0, 32765, 8, 0]]`, `[[0, 32764, 8, 0]]` - always `8, 0` |
| dispatch (2) | 12 | `[[2, 13, 0, 0]]` - only in the run that ended in a device removal |

Four things the logs settle, and one they do not:

1. **It is not the pipeline queue.** At every drop, the frame lines either side
   report `0 pipelines being made` (checked in all four logs, at each of the
   nine drops). So the drop is not "the host pipeline is not made yet", which
   was the obvious guess.
2. **The argument descriptions are the title's, and their trailing dwords are
   uninitialized.** `signature::layout` hands back what `CreateCommandSignature`
   was given: the argument's type first, then up to three more dwords. The three
   dropped signatures carry `32764`-`32767` (`0x7FFC`-`0x7FFF`) in one of those
   dwords on every machine, and a 32-bit value that differs on every run
   (`4220872367`, `3792594607`, `2173265583`) - the shape of memory nobody
   wrote. The draw signature's dwords are always `8, 0`, which is at least
   stable.
3. **One of the three is a documented shortcut.** The draw signature (kind 0)
   with the title's rectangle topology is exactly the case the code says it
   does not draw: "in a pipeline without that [geometry] stage, a rectangle
   with no per-vertex inputs is drawn as its first triangle, and one with
   vertex buffers is not drawn" (`draw.rs`, `execute_indirect`). So that one is
   a known limitation, not a bug.
4. **They cluster at world events, not at random.** In the RX 7900 GRE's
   51-minute run all three fall in a 170 ms window; in the RX 6700 XT run all
   three (plus a fourth) fall in the second before the device removal; in our
   own runs they sit at world entry and again minutes in.
5. **What is still unknown is which of the remaining reasons fires** - a
   pipeline kind mismatch (`matches_kind`: a mesh dispatch needs a mesh
   pipeline bound), or a skipped/builder pipeline. A release build records only
   "dropped"; the diagnostics build records the reason and the pipeline's
   shader hashes, and that is PR #27, already in `main` and in
   `perf-stack/99571734`. **So the ask is one diag-build run**, not a guess.

## A crash inside AMD's shader compiler, 21 seconds into a cold launch

`larp-seriesx-xbox-20261210-144032.log`: **RX 9060 XT (RDNA4), 16 GB**, our
`perf-stack/7a593d48` x86-64-v3 build, and a cold cache
(`dstorage store: new ... emptied_mb=0`).

```text
07:40:56.234  INFO ... shader replaced hash="47c46db387f30d7e" stage="compute"
              file=...\bin\shader-replace\heap-2097152\47c46db387f30d7e.compute.dxil
07:40:56.253  INFO ... shader replaced hash="c44697c4f620d86e" stage="compute"
07:40:57.056  INFO ... 25.4 fps, 39.3 ms/frame ..., 3 draws/frame; dropped per frame:
              0 without a host pipeline (57164 being made) ...
07:40:57.056  larp: first-chance exception 0xc0000005 at amdxc64.dll+0x861b9f
              (read 0x8: nothing mapped there)
              #0-#27 amdxc64.dll, #28-#35 D3D12Core.dll, #36-#39 larp.exe
07:40:58.313  INFO title: BacktraceBreakpad ... Added file 'upload_file_minidump'
```

The stack is entirely AMD's DXIL compiler (`amdxc64`) and D3D12's core, with the
layer at the bottom - i.e. the crash is inside the driver's compiler, on the
cold pipeline queue, 0.8 s after the last of eight of **the tester's own
replacement DXILs** were loaded and reported `digest="kept"`.

Two things this log *confirms*, and one it does not:

- **#32 works on an AMD host.** Zero `does not translate` lines, no refusals:
  the four compute programs a 64-lane host used to drop now translate on RDNA4.
- **#35 is live**: `driver shader cache: its views taken out of the working set,
  looks 60 s apart (LARP_DRIVER_CACHE_TRIM)` is in the log.
- **Not caused by our change.** The refusal paths that #32 opened do produce a
  few more DXIL blobs for AMD to compile per session (four programs that were
  dropped before), but 0.8 s after a replacement DXIL from the tester's own
  folder is loaded, with 57,164 pipelines queued and a cold cache, the faulting
  address is a null read in the driver. Upstream tracks this exact signature -
  #4027 (closed as a duplicate of #2801, still open): "Crash in amdxc64.dll
  (0xc0000005) on AMD RX 9070 XT during shader compilation".

**The three experiments for this tester, in order:** (1) simply re-launch -
upstream's own AMD reporter got in after several tries, the queue makes progress
each time; (2) if it crashes again, launch a second time on the same build so
the warm manifest is used (57,164 pipelines become a few hundred); (3) if it
still crashes, rename `bin\shader-replace` away for one run, which separates
their replacements from the title's own shaders.

## The 20.7-second gap, and what it was (a tester's RTX 4080 SUPER review)

`perf-stack/7a593d48`, Series X 1080p, cap 60, Streamline 3x, three sessions.
The clearest stall report we have had:

```text
stall: no frame begun for 20 s (frame 11812); the submitting thread is between
submissions (of 0 lists) for 20123 ms
  ... dstorage 2 last held the guard lock, 9.6 s earlier
```

The submitting thread was idle *between* submissions - not itself at a lock. A
DirectStorage thread had held the guards' lock (`crate::watch`'s, taken by
`watch::writing` to open guard blocks for our write into title memory), and
that starves the title's frame threads, so no frames ever reached the
submitter. Not shaders: `shader_cache_misses=0`, `created_without_blob=0`, 0
pipelines being made. One session, not repeated, on a cold 46 GB decoded store
with 3,669 placed-copy fallbacks in that session.

The report named the last taker of the lock, but the stall ended before the
*second* report, and only the second dumped every thread's stack. #40 dumps them
at the first report too, so the next one names the waiter's own stack as well as
the lock's last taker.

**The ask for that tester, one run:** keep the same build, and if a gap of 20 s
happens again, the log will now carry every thread's stack at the first report.
`LARP_STALL_S=5` lowers the threshold to 5 s if they want to catch a 2 s-class
gap as well.

### What the same review settles about this round

- **#30 works, and its limit is known.** Their own table: the
  "window reads part of a GPU buffer" errors went from 14 and 6 per session on
  `99571734` to **0** on both `7a593d48` sessions. The "read inside a GPU
  buffer" line persists at one per session - that one is a *counted* diagnostic
  (`copy_mapped` reports it and still performs the copy, by upstream's design),
  not a dropped fault.
- **#35 works and is not the stall.** It took 4096 MB and 1024 MB views out of
  the working set (13390 -> 11283 MB, then 12995 -> 12104 MB), minutes away
  from the 20 s gap.
- **#38 correctly did not trim their store**: 46.1 GB of a 256 GB cap with the
  drive still roomy, which is the case #38 is meant to leave alone.
- **No perf regression**, and none was claimed: city median 36.6-37.3 fps on
  both builds, card 96-98%, prepare ~4 ms. These were correctness fixes.

## Open questions for the next sessions

- **The AMD device removal** (above): re-run with `LARP_D3D12_DRED=1` and
  `LARP_D3D12_DEBUG=1` on, with a save at the point it dies. The removal log
  already names three pipelines being compiled and one list's five compute
  pipelines, which is where DRED points next.
- **The 64-lane host's four refused programs**: #32 lands the retry, so the
  next AMD run should show zero `does not translate` lines. Ask for one.
- Does the audio warning follow the machine (another playback device) or the
  build? Reproduce with the diag build and, if it repeats, check what device
  the title asks for. (A run with the diag build logged no audio warning at
  all, and the user hears sound, so this looks like a shutdown-time message.)
- What are the three dropped indirect signatures? The diag build now records
  the roots of a dropped indirect dispatch (#27).
- Is 606,782 the right title view-heap boundary? Closed above: upstream says
  the warning is a constant of the host's view-heap layout, not a measurement
  of the title, and it appears on machines where the phone renders fine.
- **The three dropped indirect signatures**: which reason fires - kind
  mismatch, or skipped/builder - is recorded by a diagnostics build since #27.
  One diag-build run answers it. Two of the three are already explained
  (uninitialized argument descriptions, and the rectangle shortcut); do not
  spend more time guessing.
- Card-bound at 30-40 fps: the lever left is draws per frame, so the next port
  candidate is not a CPU-work cut. Bandaid's answer to draw count is
  `LARP_HOST_DEDUPE`/`LARP_TRIM` (matrix rows 8 and 14), which the matrix
  already defers as "measure first".
- The tester's crowded-city stutter tracks their `stream_budget 4000` and the
  machine's commit charge, both outside the layer; ask them for a run with the
  budget raised before treating it as a layer issue.
