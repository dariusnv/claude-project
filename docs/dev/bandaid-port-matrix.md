# Porting the bandaid performance work

Working notes for bringing the measured CPU-work cuts from the `bandaid`
reference tree into this fork. Nothing here is user-facing.

## What the reference is

- Squashed snapshot: root `98502da7`, head `efa018ba`, 9 commits, ~888
  files / 1.05M lines.
- Credits name larpcity/larp v1.3.0, but its tree does not match any upstream
  commit: the closest is `b8c34eb5` (2026-12-05) with 222 differing source
  files. There is no merge base, so every port is a hand merge, not a cherry
  pick.
- This fork: base `4cca8375` (2026-12-08), main `3b5cd5d1` (2026-12-09).
  Upstream head is `7158a12f` (2026-12-09), i.e. the fork's base is one day
  behind, not one release behind.
- The reference's own conclusion: while streaming, a frame is bound by the
  total processor work in it, not by any one wait. Moving work or changing
  priorities did not shorten frames; doing less work did. Its default
  switches are therefore mostly work *cuts*.

## What the fork already has

These are already equivalent or stronger, so they are not on the port list:

| Reference | Fork equivalent |
| --- | --- |
| `LARP_FEED_SEND=prepared` | `host/sendprep.rs` (submission split, groups sent as prepared) |
| `LARP_COPY_FAST` | `copy_stream.rs` + `LARP_OPT_COPY_BATCH` (sort/cluster/coalesce) |
| `LARP_TEX_AHEAD` | `mips.rs` (level uploads and card copies queued ahead of the submission) |
| `LARP_UPLOAD_AHEAD`, `LARP_UPLOAD_SINGLEFLIGHT`, `LARP_COPIES_PLACED` | `ahead.rs`, `ownedslab.rs`, `texevents.rs`, `heaps.rs` |
| `LARP_PIPE_PRELOAD`, `LARP_KEEP_DRAWN_PIPELINES` | `pipeline/created.rs` + `manifest.rs` + `drawn-pipelines.txt` (stronger) |
| `LARP_FIRST_DRAW` | `LARP_KEEP_DRAWN_PIPELINES` |
| `LARP_EXEC_BATCH` | cut-at-waits + `submit_cut` + `sendprep` (different model) |
| `LARP_PIPELINE_WAIT_MS=0`, `LARP_QUAD_VARIANT_WAIT` | already present, opt-in |
| `LARP_OPT_RELEASE_HELD`, list reuse, skip untouched lists | `perf_flags.rs` |
| Frame generation (MVFG, DLSS-G, FSR, DittoSR), HDR, sharpening, exposure | `mvfg.rs`, `dlfg.rs`/`slfg.rs`/`fsrfg.rs`, `hdr.rs`, `sharpen.rs` |
| DualSense, prompts, HUD placement, mouse camera | present |

## Gaps, by expected value on a CPU-bound frame

Frame profile used for the ratings: RTX 4070, Ryzen 5 7600, 1080p-class
output, Series S preset, ~34 ms/frame, ~7,500 draws, card busy 74-82 %, i.e.
processor-bound with the card waiting for lists.

| # | Reference change | Where | Risk | Expected | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | `LARP_INPLACE=1`: cache write-backs and transient releases are copied by the card from the title's memory where it lies, no processor copy and no upload memory | `inplace.rs` (531) + `heapfeed.rs` hooks + `xmem.rs` section hooks | medium-high | Its own note: the upload copy is ~14 ms/frame of title-thread time in a heavy scene | **Abort**, see below |
| 2 | `LARP_D3D12_BACKGROUND=0`: the runtime's background shader/defrag threads are off | one call in `host.rs` | low | 30-150 ms of processor a frame in bursts, on other threads competing with the frame | **Done, #18/#22**, opt-in: the runtime answers the call only in Windows' Developer Mode |
| 3 | `LARP_ARENA_KEEP=<MB>`: given-back arena pages stay committed instead of decommit + fresh commit | `pager.rs` | low-medium | fewer `VirtualFree`/commit round trips while streaming | **Port**, 256 MB |
| 4 | Audio: `LARP_OPUS=lib`, decoders reused, `LARP_APU_AHEAD`, `LARP_DSP_AHEAD`, `LARP_AUDIO_MIX_UNLOCK` | `larp-formats`, `larp-hle` | medium | decode + mix off the title's frame thread | **Port audio-side only if INPLACE lands** |
| 5 | `LARP_INFLATE=libdeflate`, `LARP_BCPACK_AVX2=1` | new `larp-deflate`, `bcpack_fast` | medium | fewer milliseconds in streaming decompression; byte-identical | Port after 2-3 |
| 6 | Thread placement: `THREADS_AUTO`, `CORES=smt`, `XLATE_PLACE=slow-first`, `CHAIN_PRIO=title`, `LOCK_BOOST`, `NO_BOOST`, `QOS=high` | `cpus.rs` (455) + `front.rs` | medium | measured by the reference as neutral-to-small on its own; useful only when cores are contended | Port the cheap process-wide parts only |
| 7 | `LARP_HEAP_AHEAD`, `LARP_HEAP_LOOKS=lean`, `LARP_MADE_YIELD`: the frame's pass over the view heap's buffer views runs ahead on its own thread | `heapahead.rs` (354) | medium | removes a once-a-frame scan from the submitter | Evaluate against `descriptor.rs` cost |
| 8 | `LARP_HOST_DEDUPE`, `LARP_TRIM`: skip state a host list already has; drop bookkeeping nothing reads | `host.rs`, `list.rs` | medium-high | per-draw saving, but touches the state model | Defer; measure first |
| 9 | `LARP_DEFER`, `LARP_REPLAY=lean`, `LARP_EXEC_HELP` | `defer.rs` (1521) + `list.rs`/`draw.rs`/`descriptor.rs` | **high** | moves translation off the title threads and cuts lock takes, but the fork's list model (cut at waits, pooled states, sendprep) is a different design | **Abort**: no merge base, would rewrite the recording core |
| 10 | `LARP_PATCH_CLZERO`, `LARP_INSN_RECORD`: rewrite the title's zeroing loops at first fault | `hle` code patching | **high** | small, and touches title code | Abort |
| 11 | `LARP_VIEW_LEAKS`, `LARP_VIEW_FINISH_GUARD` | `titleviews`/finish job | medium-high | long-session memory, not frame time | Later |
| 12 | `LARP_DRIVER_CACHE_TRIM`, `LARP_BACKBUFFER_BUDGET` | host/present | low-medium | VRAM headroom | Later |
| 13 | `LARP_WEATHER_FIX`, vibrance postfx, DLSS-RR | ported modules | low-medium | visuals / stability, not CPU | Separate visual PRs |
| 14 | `LARP_CARD_MARKS=lists`, shards, `HELD_LATELY`, `REGIONS_FAST`, `SPIN_YIELD`, `HOT_COUNTERS`, `DSTORAGE_SCRATCH` | — | — | the reference measured these as no gain | Skip; the fork also takes card timestamps only when profiling |

## Evaluated and dropped: `LARP_INPLACE`

The contained part, `inplace.rs`, ports cleanly: its `open`/`place`/`windows_of`,
the per-window placed-resource cache and `sources` are pure D3D12 and title
address arithmetic. The two integrations it needs are what stopped it here:

- **Views.** The reference asks `titleviews::runs` for a range's runs of
  (section, offset, address, bytes). This fork's `titleviews` has no such
  query: it exposes `shown`, `aliases_of_range` and the view recording, so
  `runs` would have to be written against the fork's `Views` and its
  `SHOWN` seqlock, and every miss would silently fall back to a copy.
- **Queue and retirement.** The reference's `Queued` carries an `inplace`
  flag, and its retirement keeps the section alive until the copy has run.
  This fork's `Queued` is coalescing (`pieces`, `trim_queued`, arena gaps,
  `Staging::taken`) and has no such flag; `arena: None` is supported, but
  retirement of a placed buffer that outlives a section has no path today.
- **Section lifetime.** The reference hooks `xmem`'s `SEC_COMMIT` section
  creation and teardown. This fork's `xmem` maps placeholders and pool
  sections (`SEC_RESERVE`) through a different `Slice`/`Physical` model;
  a placed resource left pointing at a freed section is a device removal,
  the one failure class this stack exists to avoid.

Expected gain is one number from the reference: ~14 ms/frame of title-thread
time in a heavy scene, on frames that measure several hundred ms while
streaming. That is not worth rewriting the feed's retirement and the section
lifetime model, so the port is dropped rather than attempted.

## Porting rules for this fork

- Default in code stays unchanged; the launchers turn a port on with a
  `LARP_*` switch, so a bad port can be rolled back without a rebuild.
- One switch, one commit, one PR.
- Each port keeps the reference's exact output: byte-identical copies,
  identical command streams where the reference claims it.
- Per-crate tests, then the full workspace, then a play test, before a
  `perf-stack/<sha>` release with both CPU baselines.

## Order

1. `LARP_D3D12_BACKGROUND=0` (launcher-gated, low risk). **Done, #18.**
2. `LARP_ARENA_KEEP=256` (launcher-gated, low risk). **Done, #19.**
3. `LARP_INPLACE=1`. **Dropped**, see above.
4. Audio and storage work only if 1-2 measure clean; neither is in this round.

## What came from upstream instead, and why

Ports are not only from the reference tree: upstream `larpcity/larp` has moved
on since the reference snapshot, and its own fixes are the better source when
they exist. Landed here, each cherry-picked by hand (no merge base), one PR
each, tests then a play test then a release:

| Upstream | What | Landed |
|---|---|---|
| `750aabb` (#39) | translate the compute programs a 64-lane host refused | **#32** - four programs and their draws were being dropped on AMD |
| #5071 (#3064) | skip untouched heap-pass slots over GPU-owned memory | **#30** - the `regions` stale-read errors a tester's log carried |
| #3043 | the bind path's COM calls, clones and heap traffic | **#28** |
| #3395 | name the roots of a dropped indirect dispatch | **#27** - diagnostics only |
| #2228 | say which pads larp reads when SDL is absent | **#26** |

## Deferred, with the reason

Nothing below is "maybe later" hand-waving: each was opened, read against this
fork's tree and its measured workload, and stopped for a stated reason.

| Candidate | Why deferred |
|---|---|
| Upstream #2634 (alias-pool eviction on renderer reset, +867/-71 over 7 files) | It sits on a `poolheap` this fork does not have: upstream's module now carries placement ids, superseded heaps and a stale-before timer, and ours is 12 functions of placement lookup. Porting it means porting that redesign first. Upstream's own measurement is on 8 GB cards (VRAM settling, FPS back from 8-9 to 25-28); every machine reporting here is 12-16 GB, and no log of ours shows the leak. Revisit with an 8 GB log. |
| Upstream #3462 (pooled list buffers, free-listed slabs, +1492/-473 over 9 files) | An allocator rewrite of the recording path, and the measured frame here is card-bound with 3-7 ms of processor time in it: the CPU side it cuts is not what bounds us. A card-bound frame needs fewer draws, which is #5071's and #32's class of fix, not less allocation. |
| `LARP_INFLATE=libdeflate`, `LARP_BCPACK_AVX2` (reference rows 5) | libdeflate is a vendored third-party C tree plus a `build.rs` that compiles it - a build-system dependency for a path our logs show as a few ms a frame, on a frame that is card-bound. Byte-identical output makes it verifiable, but the benefit here is not measurable. |
| `LARP_HEAP_AHEAD`, `LARP_HEAP_LOOKS=lean`, `LARP_MADE_YIELD` (reference row 7) | The heap pass is our once-a-frame scan, and moving it off the submitting thread is a real cut - of the 3-7 ms of processor time we already have. Not the bottleneck. |
| `LARP_CULL_FIRST` (upstream #4772) | Fidelity switch with no symptom in any log we have: nothing is dropped for a skipped culling pipeline here. |
| Upstream #716 (split oversized indirect dispatches in four, not two) | Above 1440p render size. Our runs are 1080p, the tester's 2560x1440. Needs upstream's `crate::indirect`, which this fork does not have. |
| Upstream `b99238c7` (#5646, lock-free `card_dirty` fast path and zero-alloc watch range scans, +575 over `shadow.rs` and `watch.rs`) | Written against a refactor this fork does not have: its first hunk is `card_dirty_from<T>` and `note_carded_in<T>`, where our `shadow.rs` still has the single `card_dirty` (line 486). Porting it means porting that refactor first, i.e. two hot-path changes. It is also the most correctness-critical code in the crate - the write-watch that keeps host copies fresh, the exact class of bug #30 fixed - and our frame is card-bound with 3-7 ms of processor time in it, so the saving it targets is not what bounds us. Revisit with a frame-time profile that shows the submit path, or with an upstream commit that brings `card_dirty_from` here first. |
