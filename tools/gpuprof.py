"""Reads the profiler's files. They lie beside the frame log (perf-<date>-<time>.csv) under its name:

  .gpu.bin   the passes' times on the card, list by list (crates/larp-gpu/src/gpuprof.rs)
  .cpu.bin   the threads' time, work and waits, the calls to the queues, the heap and memory (crates/larp-gpu/src/cpuprof.rs)
  .hw.bin    the card's counters (crates/larp-gpu/src/nvperf.rs)

A session is given as any of its files, or as what their names begin with. After an @ it is cut to a stretch of
itself, and the files written carry the stretch in their names:

  <session>@<from s>+<seconds>   the seconds into the session, as the frame log counts them
  <session>@flight               the flight the benchmark recorded beside the session (its scenario.jsonl, whose
                                 times are the performance counter's; @flight2 is a track's second flight)

A session of a flight is mostly the load and the menus, so its means say little uncut.

  python -I tools/gpuprof.py merge <session>
      Everything per frame in one table, <session>.frames.csv: the frame log's row; the card's busy and idle time, the
      idle time by what the card waited for; the card's time by whose work it was (the game's, the layer's) and by
      queue; the processor's time by thread; the heap and memory; the card's units. <session>.summary.json sums it
      up, <session>.threads.csv has every thread, <session>.gaps.csv the longest idle gaps.
  python -I tools/gpuprof.py diff <base session> <new session>
      Two sessions' summaries number by number, their passes and their threads. Writes <new>.diff.json.
  python -I tools/gpuprof.py trace <session> <from s> <seconds>
      That stretch as a trace for ui.perfetto.dev: each queue's lists and passes, the idle gaps and why, the threads'
      work and waits, the calls to the queues, the frames. Writes <session>.trace.json.
  python -I tools/gpuprof.py summary <session>
      The session's passes by the card's time, and the card's time per frame as the lists were recorded.
      Writes <session>.gpu.frames.csv, <session>.gpu.passes.csv and <session>.gpu.summary.json.
  python -I tools/gpuprof.py compare <base session> <new session>
      Pass by pass, where the card's time changed between two sessions. Writes <new>.gpu.compare.json.
  python -I tools/gpuprof.py late <session>
      The late frames: which passes took more than their session mean.
  python -I tools/gpuprof.py counters <session>
      The card's units by how near their peak they ran (the unit nearest it limits the card), what the card
      worked on, and every value sampled. Writes <session>.hw.values.csv, <session>.hw.summary.json and
      <session>.hw.frames.csv: the headline per frame.
  python -I tools/gpuprof.py counters-compare <base session> <new session>
      Value by value, where the card's counters changed between two sessions. Writes <new>.hw.compare.json.
  python -I tools/gpuprof.py ranges <session>.ranges-<n>.bin
      A range capture (F8 in the game while the card's counters are read; crates/larp-gpu/src/nvperf/ranges.rs):
      for the frame, each pass in it and each draw or dispatch in a pass, the card's time, how near its peak each
      unit ran and which was nearest (the limiter), how full the shader cores were, what held their new warps up
      (the occupancy's limiters, as the library counts them) and what their warps waited for. Beside a pass's
      time as a range stands its time by its timestamps in the seconds before the capture, where the session's
      .gpu.bin lies beside it: the card finishes a range before it starts the next, so a pass of many short runs
      takes several times as long as a range as it does in a frame. A capture has two parts, the frame with its
      passes and the draws, and the second may be missing. Writes <capture>.passes.csv, <capture>.draws.csv,
      <capture>.values.csv (every value of every range) and <capture>.summary.json.
  python -I tools/gpuprof.py occupancy <session>.ranges-<n>.bin
      The same capture's frame and longest passes by how full they have the shader cores: the warps in flight and
      the register file by shader stage, the registers a thread and the threads a warp has, the compute groups,
      the stores of the texture unit, what held new warps up and what warps in flight waited for, and per pass a
      line that says what limits its occupancy: the warps a core has places for, its registers, its places for
      compute groups, a store, or work that reaches the cores too thinly to fill them. The library's counts of
      what a new compute warp waited for are checked against how full the thing they name is. Writes
      <capture>.occupancy.md.
  python -I tools/gpuprof.py ranges-compare <base capture> <new capture>
      Two captures pass by pass, and the frame value by value. Writes <new capture>.compare.json.

Times are ms. A pass's time per frame is its time over all the session's frames, the ones it did not run in too.

Beside each mean stands a median (p50): of a pass's, the median of its seconds' means. A time longer than the session
itself is left out and counted: until the recorder asked for every one of a block's timestamps, a block could be read
while the card was still writing it (about one in a session), and gave its frame and one pass the card's whole clock.

The card is busy from a list's first timestamp to its last, on the graphics or the compute queue (the copy queue's
lists are counted apart). An idle gap is the time between two such stretches, and is the next list's to explain:

  up to the moment the list went to its queue, the card waited for the processor, and what for is read off the
  threads at that time, the first of these that some thread was in:
    present      the swap chain's Present
    cpu_submit   a submission on its way (the layer's)
    cpu_stall    a wait for a pipeline to be compiled
    pace         the title's sleep on its frame clock: the frame-rate cap
    cpu_wait     a wait for the card (a fence): the thread not yet woken, or the fence another queue's
    cpu_layer    the layer's other work on the way to a queue
    cpu_other    none of them: the game's own work (and the layer's pieces under 25 microseconds)
  from then to the list's start the list waited in its queue:
    queue_wait   for a fence another queue signals, until that queue reached the signal
    start        for the driver and Windows to start it
  unknown        the list's call to its queue was not seen
"""

import bisect
import csv
import heapq
import json
import math
import mmap
import struct
import sys
from array import array
from pathlib import Path

NAME, FRAME, SECOND, LATE, BACK, CLOCKS = 1, 2, 3, 4, 5, 6
# The queues as the files number them, plus one.
QUEUES = ["unknown", "graphics", "compute", "copy"]
# Who recorded a list: the title (0), the layer with passes in it, the layer timed whole.
TITLE = 0
WHOSE = ("the title", "the layer", "the layer")
KINDS = ["game", "layer", "unnamed"]
ENDINGS = (".gpu.bin", ".cpu.bin", ".hw.bin", ".spikes.txt", ".frames.csv", ".threads.csv", ".gaps.csv", ".summary.json", ".csv")


def base_of(path):
    """What the names of a session's files begin with, from any of them (without the stretch it is cut to)."""
    path = str(path).partition("@")[0]
    return next((path[: -len(e)] for e in ENDINGS if path.endswith(e)), path)


def out_of(path):
    """What the names of the files written for a session begin with: the session's, and the stretch it is cut to."""
    cut = str(path).partition("@")[2]
    return base_of(path) + ("." + cut.replace("+", "-") if cut else "")


def stretch_of(path, gpu):
    """The stretch the session at `path` is cut to, as seconds into it (from, to); None for the whole of it. `gpu`: its
    passes' file read, for the clocks: the benchmark's times are the performance counter's."""
    cut = str(path).partition("@")[2]
    if not cut:
        return None
    if not cut.startswith("flight"):
        start, _, length = cut.partition("+")
        return float(start), float(start) + float(length)
    with open(Path(base_of(path)).parent / "scenario.jsonl", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    # A flight: from its phase's beginning to the finish that follows.
    begin = [e for e in events if e["event"] == "phase" and e["name"] == "flight"][int(cut[6:] or 1) - 1]
    end = next(e for e in events[events.index(begin) :] if e["event"] == "finish")
    time = Time(gpu["clocks"], gpu["frequency"], [(f["end_tsc"], f["t_s"]) for f in gpu["frames"]])
    return tuple(time.seconds(time.counter(e["qpc_ticks"] * gpu["clocks"][0]["per_second"] / e["qpc_hz"])) for e in (begin, end))


def opened(path):
    """A file's bytes, mapped: a session's run to hundreds of megabytes."""
    with open(path, "rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if f.seek(0, 2) else b""


def records(data, at):
    """The records from `at`: each one's kind, where its body begins and its length. A session cut short ends in half a
    record."""
    while at + 5 <= len(data):
        kind, size = struct.unpack_from("<BI", data, at)
        at += 5
        if at + size > len(data):
            return
        yield kind, at, size
        at += size


def read(path):
    """The passes' file: its names, frames, seconds, late frames and clocks, of the stretch the session is cut to
    (`stretch_of`). The blocks stay in the file (`blocks`)."""
    given, path = path, base_of(path) + ".gpu.bin"
    data = opened(path)
    magic = bytes(data[:8])
    if magic not in (b"LARPGPU1", b"LARPGPU2"):
        sys.exit(f"{path}: not a pass profiler file")
    old = magic == b"LARPGPU1"
    frequency = [struct.unpack_from("<Q", data, 8)[0], 0, 0] if old else list(struct.unpack_from("<3Q", data, 8))
    session = {"path": path, "data": data, "frequency": frequency, "names": {}, "frames": [], "seconds": [], "late": [], "clocks": [], "back": []}
    for kind, at, size in records(data, 16 if old else 32):
        if kind == BACK:
            session["back"].append((at, size))
            continue
        body = data[at : at + size]
        if kind == NAME:
            session["names"][struct.unpack_from("<I", body)[0]] = body[4:].decode("utf-8", "replace")
        elif kind == FRAME:
            if old:
                index, t, frame, whole, ran, total, lists, lost = struct.unpack("<IdffffHH", body)
                end = 0
            else:
                index, t, end, frame, whole, ran, total, lists, lost = struct.unpack("<IdQffffHH", body)
            session["frames"].append({"frame": index, "t_s": t, "end_tsc": end, "frame_ms": frame, "gpu_whole_ms": whole, "gpu_ran_ms": ran, "gpu_sum_ms": total, "lists": lists, "lost": lost})
        elif kind == SECOND:
            t, frames = struct.unpack_from("<dI", body)
            passes = {p: (f, r, ms, most) for p, f, r, ms, most in struct.iter_unpack("<IIIff", body[12:])}
            session["seconds"].append({"t_s": t, "frames": frames, "passes": passes})
        elif kind == LATE:
            passes = {p: (r, ms) for p, r, ms in struct.iter_unpack("<IIf", body[4:])}
            session["late"].append({"frame": struct.unpack_from("<I", body)[0], "passes": passes})
        elif kind == CLOCKS:
            before, counter, after, per_second = struct.unpack_from("<4Q", body)
            queues = {q: (card, processor) for q, card, processor in struct.iter_unpack("<BQQ", body[32:])}
            session["clocks"].append({"before": before, "qpc": counter, "after": after, "per_second": per_second, "queues": queues})
    # A block read while the card was still writing it has its first timestamps as zero, and the time from there to
    # the next one is all the card's clock ever ran: its frame's lists and one of its passes have that in their sums.
    # No list runs longer than the session: such times are left out, and counted.
    limit = (session["frames"][-1]["t_s"] + 60.0) * 1e3 if session["frames"] else math.inf
    # The stretch the session is cut to: its frames, the seconds wholly in it (a second's record is of the frames
    # written in the second before it) and its late frames.
    session["stretch"] = stretch = stretch_of(given, session)
    if stretch:
        inside = lambda t: stretch[0] < t <= stretch[1]
        session["frames"] = [f for f in session["frames"] if inside(f["t_s"])]
        session["seconds"] = [s for s in session["seconds"] if inside(s["t_s"] - 1.0) and inside(s["t_s"])]
        kept = {f["frame"] for f in session["frames"]}
        session["late"] = [l for l in session["late"] if l["frame"] in kept]
    left_out = {"frames": 0, "passes_in_a_second": 0, "passes_in_a_late_frame": 0}
    for f in session["frames"]:
        if f["gpu_whole_ms"] > limit:
            f.update(gpu_whole_ms=None, gpu_ran_ms=None, gpu_sum_ms=None)
            left_out["frames"] += 1
    for second in session["seconds"]:
        second["left_out"] = [p for p, (_, _, ms, _) in second["passes"].items() if ms > limit]
        for p in second["left_out"]:
            del second["passes"][p]
        left_out["passes_in_a_second"] += len(second["left_out"])
    for l in session["late"]:
        passes = {p: v for p, v in l["passes"].items() if v[1] <= limit}
        left_out["passes_in_a_late_frame"] += len(l["passes"]) - len(passes)
        l["passes"] = passes
    session["left_out"] = left_out
    return session


def left_out_of(session):
    """What `read` left out of a session, in words; nothing where it left nothing out."""
    said = [f"{count} {what.replace('_', ' ')}" for what, count in session["left_out"].items() if count]
    return f"left out, as longer than the session itself (a block read while the card wrote it): {', '.join(said)}" if said else ""


def kind_of(name):
    """Whose work a pass is: the game's, the layer's own, or a list's work between named passes."""
    if name.startswith("larp:"):
        return "layer"
    return "unnamed" if name == "(unnamed)" else "game"


def percentile(values, p):
    values = sorted(values)
    return values[round((len(values) - 1) * p)] if values else 0.0


def passes_of(session):
    """Per pass name: its time per frame and how that time moved from second to second."""
    frames = sum(s["frames"] for s in session["seconds"])
    out = {}
    of = lambda p: out.setdefault(session["names"].get(p, f"#{p}"), {"ms": 0.0, "ranges": 0, "ran_in": 0, "most_ms": 0.0, "per_second": {}, "frames_left_out": 0})
    for second in session["seconds"]:
        for p, (ran_in, ranges, ms, most) in second["passes"].items():
            o = of(p)
            o["ms"] += ms
            o["ranges"] += ranges
            o["ran_in"] += ran_in
            o["most_ms"] = max(o["most_ms"], most)
            o["per_second"][second["t_s"]] = ms / max(second["frames"], 1)
        # A second `read` left the pass out of is none of the pass's seconds, and its frames none of its frames.
        for p in second["left_out"]:
            o = of(p)
            o["per_second"][second["t_s"]] = None
            o["frames_left_out"] += second["frames"]
    rows = []
    for name, o in out.items():
        # Seconds it did not run in count as zero.
        seconds = [v for s in session["seconds"] if (v := o["per_second"].get(s["t_s"], 0.0)) is not None]
        over = max(frames - o["frames_left_out"], 1)
        mean = o["ms"] / over
        var = sum((v - mean) ** 2 for v in seconds) / max(len(seconds) - 1, 1)
        rows.append(
            {
                "pass": name,
                "kind": kind_of(name),
                "ms_per_frame": mean,
                "p50_second": percentile(seconds, 0.5),
                "p99_second": percentile(seconds, 0.99),
                "most_in_a_frame_ms": o["most_ms"],
                "ranges_per_frame": o["ranges"] / over,
                "frames_ran_in": o["ran_in"] / over,
                "sd_second": math.sqrt(var),
                "seconds": len(seconds),
            }
        )
    rows.sort(key=lambda r: -r["ms_per_frame"])
    return rows, frames


def card_of(session):
    """The card's time per frame over the session, each frame's lists as they were recorded: the means, and the
    medians (p50) beside them."""
    f = session["frames"]
    timed = [x for x in f if x["gpu_whole_ms"] is not None]
    mean = lambda key, of=timed: sum(x[key] for x in of) / max(len(of), 1)
    median = lambda key, of=timed: percentile([x[key] for x in of], 0.5)
    idle = [x["gpu_whole_ms"] - x["gpu_ran_ms"] for x in timed]
    at_once = [x["gpu_sum_ms"] - x["gpu_ran_ms"] for x in timed]
    return {
        "frames": len(f),
        "frame_ms": mean("frame_ms", f),
        "frame_p50_ms": median("frame_ms", f),
        "gpu_whole_ms": mean("gpu_whole_ms"),
        "gpu_whole_p50_ms": median("gpu_whole_ms"),
        "gpu_ran_ms": mean("gpu_ran_ms"),
        "gpu_ran_p50_ms": median("gpu_ran_ms"),
        "gpu_idle_in_frame_ms": sum(idle) / max(len(idle), 1),
        "gpu_idle_in_frame_p50_ms": percentile(idle, 0.5),
        "gpu_idle_in_frame_p99_ms": percentile(idle, 0.99),
        "gpu_two_queues_at_once_ms": sum(at_once) / max(len(at_once), 1),
        "gpu_two_queues_at_once_p50_ms": percentile(at_once, 0.5),
        "gpu_ran_share_of_frame": mean("gpu_ran_ms") / max(mean("frame_ms"), 1e-9),
        "gpu_ran_p50_share_of_frame": median("gpu_ran_ms") / max(median("frame_ms"), 1e-9),
        "lists_per_frame": mean("lists", f),
        "blocks_lost": sum(x["lost"] for x in f),
        "frames_left_out": len(f) - len(timed),
    }


def write_csv(path, rows):
    if rows:
        names = list(dict.fromkeys(name for row in rows for name in row))
        with open(path, "w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=names, restval="")
            writer.writeheader()
            writer.writerows(rows)


def print_passes(rows):
    print(f"{'pass':<56} {'ms/frame':>9} {'share':>6} {'p50 s':>7} {'p99 s':>7} {'most':>7} {'ranges':>7}")
    total = sum(r["ms_per_frame"] for r in rows) or 1.0
    for r in rows[:40]:
        print(f"{r['pass'][:56]:<56} {r['ms_per_frame']:9.3f} {r['ms_per_frame'] / total:6.1%} {r['p50_second']:7.3f} {r['p99_second']:7.3f} {r['most_in_a_frame_ms']:7.3f} {r['ranges_per_frame']:7.1f}")
    print("(p50 s, p99 s: the median and the 99th percentile of the pass's ms per frame from second to second)")


def summary(path):
    session = read(path)
    base = out_of(path)
    rows, frames = passes_of(session)
    card = card_of(session)
    by_kind, by_kind_p50 = {}, {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0.0) + r["ms_per_frame"]
        by_kind_p50[r["kind"]] = by_kind_p50.get(r["kind"], 0.0) + r["p50_second"]
    # (A frame whose card's time `read` left out has none.)
    timed = lambda x: x["gpu_whole_ms"] is not None
    frames_csv = [dict(x, gpu_idle_ms=x["gpu_whole_ms"] - x["gpu_ran_ms"] if timed(x) else None, gpu_overlap_ms=x["gpu_sum_ms"] - x["gpu_ran_ms"] if timed(x) else None) for x in session["frames"]]
    write_csv(base + ".gpu.frames.csv", frames_csv)
    write_csv(base + ".gpu.passes.csv", rows)
    out = {"card": card, "by_kind_ms_per_frame": by_kind, "by_kind_p50_ms_per_frame": by_kind_p50, "passes": rows, "late_frames": len(session["late"]), "left_out": session["left_out"]}
    Path(base + ".gpu.summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{session['path']}: {card['frames']} frames, {frames} in whole seconds, {len(rows)} passes, {len(session['late'])} late frames")
    if left_out_of(session):
        print(left_out_of(session))
    print(f"{'per frame, ms':<32} {'mean':>8} {'median':>8}")
    for key, text in (("frame", "frame"), ("gpu_ran", "card ran lists"), ("gpu_idle_in_frame", "idle between a frame's lists"), ("gpu_two_queues_at_once", "two queues at once")):
        print(f"{text:<32} {card[key + '_ms']:8.2f} {card[key + '_p50_ms']:8.2f}")
    print(f"the card ran lists {card['gpu_ran_share_of_frame']:.0%} of the frame (by the medians {card['gpu_ran_p50_share_of_frame']:.0%}); idle between a frame's lists p99 {card['gpu_idle_in_frame_p99_ms']:.2f} ms")
    print("by whose work, ms per frame: " + ", ".join(f"{k} {v:.2f} (the medians' sum {by_kind_p50[k]:.2f})" for k, v in sorted(by_kind.items())))
    print_passes(rows)


def passes_compared(base, new):
    """Two sessions' passes (`passes_of`) pass by pass, the largest change first."""
    base, new = {r["pass"]: r for r in base}, {r["pass"]: r for r in new}
    rows = []
    for name in sorted(set(base) | set(new)):
        a, b = base.get(name), new.get(name)
        ms_a, ms_b = (a["ms_per_frame"] if a else 0.0), (b["ms_per_frame"] if b else 0.0)
        # The change against the spread of the seconds' means in both sessions (Welch's t).
        se = math.sqrt(sum((r["sd_second"] ** 2) / max(r["seconds"], 1) for r in (a, b) if r))
        rows.append(
            {
                "pass": name,
                "kind": kind_of(name),
                "base_ms": ms_a,
                "new_ms": ms_b,
                "delta_ms": ms_b - ms_a,
                "delta_pct": (ms_b - ms_a) / ms_a * 100 if ms_a > 0 else None,
                "t": (ms_b - ms_a) / se if se > 0 else None,
                "base_p50_ms": a["p50_second"] if a else 0.0,
                "new_p50_ms": b["p50_second"] if b else 0.0,
                "ranges_base": a["ranges_per_frame"] if a else 0.0,
                "ranges_new": b["ranges_per_frame"] if b else 0.0,
            }
        )
    rows.sort(key=lambda r: -abs(r["delta_ms"]))
    return rows


def print_compared(rows):
    print(f"total of passes              {sum(r['base_ms'] for r in rows):8.3f} -> {sum(r['new_ms'] for r in rows):8.3f}   (of their medians {sum(r['base_p50_ms'] for r in rows):.3f} -> {sum(r['new_p50_ms'] for r in rows):.3f})")
    print(f"{'pass':<56} {'base':>8} {'new':>8} {'delta':>8} {'%':>7} {'t':>6} {'p50 base':>9} {'p50 new':>8} {'delta':>8}  ranges")
    for r in rows[:40]:
        pct = f"{r['delta_pct']:+.1f}" if r["delta_pct"] is not None else "new"
        t = f"{r['t']:+.1f}" if r["t"] is not None else "-"
        print(
            f"{r['pass'][:56]:<56} {r['base_ms']:8.3f} {r['new_ms']:8.3f} {r['delta_ms']:+8.3f} {pct:>7} {t:>6} {r['base_p50_ms']:9.3f} {r['new_p50_ms']:8.3f} {r['new_p50_ms'] - r['base_p50_ms']:+8.3f}"
            f"  {r['ranges_base']:.1f} -> {r['ranges_new']:.1f}"
        )
    print("(p50: the median of the pass's ms per frame from second to second; |t| under 3 is within the sessions' own second-to-second spread; play differs between sessions, so read shares and repeat)")


def compare(base_path, new_path):
    base, new = read(base_path), read(new_path)
    rows = passes_compared(passes_of(base)[0], passes_of(new)[0])
    card = {"base": card_of(base), "new": card_of(new)}
    out = {"base": base["path"], "new": new["path"], "card": card, "passes": rows, "left_out": {"base": base["left_out"], "new": new["left_out"]}}
    Path(out_of(new_path) + ".gpu.compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for which, session in (("base", base), ("new", new)):
        if left_out_of(session):
            print(f"{which}: {left_out_of(session)}")
    print(f"{'per frame, ms':<28} {'base':>8}    {'new':>8}  {'delta':>9}   {'p50 base':>8}    {'p50 new':>8}  {'delta':>9}")
    for key in ("frame", "gpu_ran", "gpu_idle_in_frame", "gpu_two_queues_at_once"):
        (a, b), (a50, b50) = [[card[which][key + end] for which in ("base", "new")] for end in ("_ms", "_p50_ms")]
        print(f"{key + '_ms':<28} {a:8.3f} -> {b:8.3f}  ({b - a:+.3f})   {a50:8.3f} -> {b50:8.3f}  ({b50 - a50:+.3f})")
    print_compared(rows)


def late(path):
    session = read(path)
    rows, _ = passes_of(session)
    mean = {r["pass"]: r["ms_per_frame"] for r in rows}
    frames = {f["frame"]: f for f in session["frames"]}
    if left_out_of(session):
        print(left_out_of(session))
    for l in session["late"]:
        f = frames.get(l["frame"], {})
        # (A frame whose card's time `read` left out has none.)
        ran, whole = f.get("gpu_ran_ms") or 0.0, f.get("gpu_whole_ms") or 0.0
        print(f"frame {l['frame']} at {f.get('t_s', 0):.2f} s: {f.get('frame_ms', 0):.1f} ms, card ran {ran:.1f} ms, idle between lists {whole - ran:.1f} ms")
        over = sorted(((ms - mean.get(session["names"].get(p, f"#{p}"), 0.0), session["names"].get(p, f"#{p}"), ms) for p, (_, ms) in l["passes"].items()), reverse=True)
        for delta, name, ms in over[:6]:
            if delta > 0.05:
                print(f"    {name[:56]:<56} {ms:7.2f} ms ({delta:+.2f} over its mean)")


# The processor's file.

SITE, THREAD, CPU_FRAME, SUMS, SPANS, CALLS, TIMES, READING = 1, 2, 3, 4, 5, 6, 7, 8
# A call's kind.
LISTS, SIGNAL, WAIT, PRESENT = 1, 2, 3, 4
CALLED = ["?", "ExecuteCommandLists", "Signal", "Wait", "Present"]


def read_cpu(path, stretch):
    """The processor's file, of the `stretch` of the session given (None: all of it; the readings of the threads are
    all kept, a thread's state at one being what the next goes by). A thread is known by its place in `who`: Windows
    gives an ended thread's number to a new one."""
    data = opened(path)
    if bytes(data[:8]) != b"LARPCPU2":
        sys.exit(f"{path}: not the profiler's file of the processor (an older build's begins LARPCPU1)")
    spans = {"thread": array("I"), "site": array("B"), "core": array("B"), "start": array("Q"), "ticks": array("Q"), "what": array("Q"), "value": array("Q")}
    calls = {"kind": array("B"), "queue": array("B"), "lists": array("H"), "thread": array("I"), "start": array("Q"), "ticks": array("Q"), "fence": array("Q"), "value": array("Q")}
    session = {"path": str(path), "sites": {}, "who": [], "frames": [], "readings": [], "sums": [], "spans": spans, "calls": calls, "times": []}
    who = session["who"]
    # A number's thread now; the one that had it before, until the sampler's last line of that one; those that left.
    now, before, gone = {}, {}, set()

    def thread(number):
        if number not in now:
            now[number] = len(who)
            who.append({"id": number, "name": "", "where": "?", "start": 0})
        return now[number]

    for kind, at, size in records(data, 8):
        if kind == SITE:
            session["sites"][data[at]] = data[at + 1 : at + size].decode("utf-8", "replace")
        elif kind == THREAD:
            number, start = struct.unpack_from("<IQ", data, at)
            name, _, where = data[at + 12 : at + size].decode("utf-8", "replace").partition("\t")
            key = now.get(number)
            known = who[key] if key is not None and key not in gone else None
            # The same thread again, looked up or named since; else a new one with the number.
            if known and (known["where"] == "?" or (known["start"] == start and name and not known["name"])):
                known.update(name=name, where=where, start=start)
            else:
                if known:
                    before[number] = key
                now[number] = len(who)
                who.append({"id": number, "name": name, "where": where, "start": start})
        elif kind == CPU_FRAME:
            head = struct.unpack_from("<IdQfQQQQ", data, at)
            session["frames"].append(dict(zip(("frame", "t_s", "end_tsc", "frame_ms", "vram_budget", "vram", "shared_budget", "shared"), head)))
        elif kind == READING:
            head = struct.unpack_from("<IQQIQQHH", data, at)
            reading = dict(zip(("frame", "began_tsc", "ended_tsc", "page_faults", "working_set", "private"), head))
            lines, heap = at + 44, at + 44 + 19 * head[6]
            reading["threads"] = threads = []
            for number, flags, cycles, switches, state, wait in struct.iter_unpack("<IBQIBB", data[lines:heap]):
                key = thread(number)
                if flags & 4:
                    key = before.pop(number, key)
                    gone.add(key)
                threads.append((key, flags, cycles, switches, state, wait))
            reading["heap"] = [(thread(number), *given) for number, *given in struct.iter_unpack("<IIIQ", data[heap : heap + 20 * head[7]])]
            session["readings"].append(reading)
        elif kind == SUMS:
            frame, number, cycles = struct.unpack_from("<IIQ", data, at)
            session["sums"].append((frame, thread(number), cycles, list(struct.iter_unpack("<BIQQ", data[at + 16 : at + size]))))
        elif kind == SPANS:
            for number, site, core, start, ticks, what, value in struct.iter_unpack("<IBBxxQQQQ", data[at : at + size]):
                for column, v in zip(spans.values(), (thread(number), site, core, start, ticks, what, value)):
                    column.append(v)
        elif kind == CALLS:
            for what, queue, lists, number, start, ticks, fence, value in struct.iter_unpack("<BBHIQQQQ", data[at : at + size]):
                for column, v in zip(calls.values(), (what, queue, lists, thread(number), start, ticks, fence, value)):
                    column.append(v)
        elif kind == TIMES:
            threads = [(thread(number), priority, kernel, user, cycles) for number, priority, kernel, user, cycles in struct.iter_unpack("<IiQQQ", data[at + 8 : at + size])]
            session["times"].append((struct.unpack_from("<d", data, at)[0], threads))
    if stretch:
        session["frames"] = [f for f in session["frames"] if stretch[0] < f["t_s"] <= stretch[1]]
        kept = {f["frame"] for f in session["frames"]}
        session["sums"] = [of for of in session["sums"] if of[0] in kept]
        session["times"] = [of for of in session["times"] if stretch[0] <= of[0] <= stretch[1]]
    return session


# What starts a thread says whose it is, where it has no name of the layer's.
DRIVER = ("nv", "d3d1", "dxgi", "dxcore", "dcomp", "igd", "amd", "ati")


def class_of(thread):
    """Whose thread: the game's (started at an address of the title's image, which the loader makes as
    larp-image-<hash>.dll, and its main thread, which the loader names), the layer's (started in larp.exe: the ones
    it names `larp-`, and those that do the console's own work for the title, the audio decoders and the storage's),
    the driver's and Direct3D's, the system's pool's, or another's."""
    module = thread["where"].split("+")[0].lower()
    if module.startswith("larp-image-") or thread["name"] == "title-main":
        return "game"
    if module.endswith(".exe"):
        return "layer"
    if module.startswith(DRIVER):
        return "driver"
    return "pool" if module == "ntdll.dll" else "other"


def most_of(cpu):
    """Per thread, the timed work it spent the most time at ("" where it did none)."""
    ticks = [{} for _ in cpu["who"]]
    for _, key, _, of_sites in cpu["sums"]:
        for site, _, t, _ in of_sites:
            ticks[key][site] = ticks[key].get(site, 0) + t
    return [cpu["sites"].get(max(t, key=t.get), "") if t else "" for t in ticks]


def label_of(thread, most):
    """A thread's name, else where it starts; the title's threads have no names and all start at one address, so
    they are told apart by the work they were timed at most (`most_of`)."""
    name = thread["name"] or thread["where"]
    if not thread["name"] and thread["where"].lower().startswith("larp-image-"):
        name = f"title ({most or 'none of the timed work'})"
    return f"{name} [{thread['id']}]"


# The clocks.


class Line:
    """One clock against another, from pairs of readings: straight between two pairs, and past the ends as the nearest two
    run (with one pair alone, at `slope`)."""

    def __init__(self, pairs, slope):
        self.xs, self.ys = [], []
        for x, y in sorted(pairs):
            if not self.xs or x > self.xs[-1]:
                self.xs.append(x)
                self.ys.append(y)
        self.slopes = [(y1 - y0) / (x1 - x0) for x0, x1, y0, y1 in zip(self.xs, self.xs[1:], self.ys, self.ys[1:])] or [slope]

    def __call__(self, x):
        i = min(max(bisect.bisect_right(self.xs, x) - 1, 0), len(self.slopes) - 1)
        return self.ys[i] + (x - self.xs[i]) * self.slopes[i]


class Time:
    """The session's clocks brought to one: seconds into the session, as the frame log counts them. `frames`: the
    time-stamp counter and the seconds at frames' ends."""

    def __init__(self, clocks, frequency, frames):
        if len(frames) < 2 or not clocks:
            sys.exit("too short a session: no two frames, or no reading of the clocks (an older build's file has none)")
        middles = [((c["before"] + c["after"]) / 2, c["qpc"]) for c in clocks]
        per_second = clocks[0]["per_second"]
        self.tsc0, self.s0 = frames[0]
        # The time-stamp counter's ticks in a second.
        if middles[-1][1] > middles[0][1]:
            self.rate = (middles[-1][0] - middles[0][0]) * per_second / (middles[-1][1] - middles[0][1])
        else:
            self.rate = (frames[-1][0] - frames[0][0]) / (frames[-1][1] - frames[0][1])
        # The performance counter to the time-stamp counter.
        self.counter = counter = Line([(q, t) for t, q in middles], self.rate / per_second)
        # Per queue, its timestamps to seconds; and how far its clock ran from its stated rate between two readings,
        # parts in a million (the readings' own error is in it).
        self.queues, self.drift = {}, {}
        for q in range(3):
            pairs = [c["queues"][q] for c in clocks if q in c["queues"]]
            if pairs and frequency[q]:
                line = Line([(card, self.seconds(counter(processor))) for card, processor in pairs], 1 / frequency[q])
                self.queues[q + 1] = line
                self.drift[QUEUES[q + 1]] = max(abs(s * frequency[q] - 1) for s in line.slopes) * 1e6
        # A list whose queue is not known ran on the graphics queue or the compute queue, whose clocks are one.
        if 1 in self.queues:
            self.queues[0] = self.queues[1]

    def seconds(self, tsc):
        return self.s0 + (tsc - self.tsc0) / self.rate


def frames_of(rows, time):
    """The frames as stretches of the session: each from the end of the one before to its own."""
    F = {"index": [], "start": [], "end": [], "ms": [], "at": {}}
    for r in rows:
        end = time.seconds(r["end_tsc"])
        follows = F["index"] and F["index"][-1] == r["frame"] - 1
        F["start"].append(F["end"][-1] if follows else end - r["frame_ms"] / 1e3)
        F["end"].append(end)
        F["at"][r["frame"]] = len(F["index"])
        F["index"].append(r["frame"])
        F["ms"].append(r["frame_ms"])
    return F


def spread(F, t0, t1):
    """The frames a stretch falls in, with the seconds of it in each."""
    out = []
    i = bisect.bisect_right(F["end"], t0)
    while i < len(F["end"]) and F["start"][i] < t1:
        o = min(t1, F["end"][i]) - max(t0, F["start"][i])
        if o > 0:
            out.append((i, o))
        i += 1
    return out


# The card's lists.


def blocks(gpu, time):
    """The blocks that came back, each: its number, its list's first block, the frame it was opened in, who recorded it,
    its queue, when its list went there (the time-stamp counter), its first timestamp in seconds (None: of a queue
    without a clock), a tick in seconds, and where its ranges lie in the file and how many. A block whose first
    timestamp is zero was read while the card was still writing it: it is left out, and `gpu["blocks_left_out"]`
    counts them."""
    data, frequency = gpu["data"], gpu["frequency"]
    left_out = 0
    for at, size in gpu["back"]:
        stop = at + size
        while at + 32 <= stop:
            number, first, frame, who, queue, ranges, sent, start = struct.unpack_from("<IIIBBBxQQ", data, at)
            if start:
                line = time.queues.get(queue)
                yield number, first, frame, who, queue, sent, line and line(start), 1 / (frequency[max(queue, 1) - 1] or 1), at + 32, ranges
            else:
                left_out += 1
            at += 32 + 8 * ranges
    gpu["blocks_left_out"] = left_out


def lists_of(gpu, time, F):
    """The lists the blocks make, each the stretch of the session it ran over on its queue, with when it went there; and
    per frame the seconds the card worked by whose work it was (the copy queue's lists apart, in their own stretches)."""
    data = gpu["data"]
    kinds = {p: KINDS.index(kind_of(name)) for p, name in gpu["names"].items()}
    n, starts, ends = len(F["end"]), F["start"], F["end"]
    work = [[0.0] * n for _ in KINDS]
    L = {"queue": array("B"), "who": array("B"), "frame": array("I"), "sent": array("d"), "start": array("d"), "end": array("d"), "ranges": array("I")}
    lists, cover = {}, {"blocks": 0, "blocks_of_a_queue_without_a_clock": 0}
    for number, first, frame, who, queue, sent, t0, per_tick, at, ranges in blocks(gpu, time):
        cover["blocks"] += 1
        if t0 is None:
            cover["blocks_of_a_queue_without_a_clock"] += 1
            continue
        sums = [0, 0, 0]
        if who == TITLE:
            for p, ticks in struct.iter_unpack("<II", data[at : at + 8 * ranges]):
                sums[kinds.get(p, 0)] += ticks
        else:
            # A list of the layer's own: all of it is the layer's.
            sums[1] = sum(ticks for _, ticks in struct.iter_unpack("<II", data[at : at + 8 * ranges]))
        total = sum(sums)
        t1 = t0 + total * per_tick
        if queue != 3 and total:
            i = bisect.bisect_right(ends, t0)
            if i < n and starts[i] <= t0 and t1 <= ends[i]:
                for k in range(3):
                    work[k][i] += sums[k] * per_tick
            else:
                for i, o in spread(F, t0, t1):
                    for k in range(3):
                        work[k][i] += sums[k] * per_tick * o / (t1 - t0)
        i = lists.get(first)
        if i is None:
            lists[first] = len(L["start"])
            for column, v in zip(L.values(), (queue, who, frame, time.seconds(sent) if sent else -1.0, t0, t1, ranges)):
                column.append(v)
            # (A list's blocks come back within a few frames of one another.)
            if len(lists) > 1 << 18:
                lists = {f: i for f, i in lists.items() if number - f < 1 << 17}
        else:
            L["start"][i] = min(L["start"][i], t0)
            L["end"][i] = max(L["end"][i], t1)
            L["ranges"][i] += ranges
    cover["blocks_read_half_written"] = gpu["blocks_left_out"]
    cover["lists"] = len(L["start"])
    cover["lists_of_a_queue_not_known"] = sum(q == 0 for q in L["queue"])
    return L, work, cover


def stretches(L, queues):
    """The stretches the card ran lists of `queues` over, in time's order, each with the list it began with."""
    out = []
    for i in sorted((i for i in range(len(L["start"])) if L["queue"][i] in queues), key=L["start"].__getitem__):
        s, e = L["start"][i], L["end"][i]
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, i])
    return out


def together(pieces):
    """Stretches as the starts and the ends of what they cover."""
    starts, ends = [], []
    for s, e in sorted(pieces):
        if ends and s <= ends[-1]:
            ends[-1] = max(ends[-1], e)
        elif e > s:
            starts.append(s)
            ends.append(e)
    return starts, ends


def cut(pieces, starts, ends):
    """`pieces` (stretches in order, apart) against the stretches `together` gave: what of them lies inside those, and
    what outside."""
    inside, outside = [], []
    for a, b in pieces:
        i = bisect.bisect_right(ends, a)
        while i < len(starts) and starts[i] < b:
            s, e = max(starts[i], a), min(ends[i], b)
            if s > a:
                outside.append((a, s))
            inside.append((s, e))
            a = e
            i += 1
        if a < b:
            outside.append((a, b))
    return inside, outside


# What the processor was at.

# What a kind of work is to the card's wait, where it is on the way to a queue (the rest is in the background).
IN = {"submit": "cpu_submit", "stall": "cpu_stall", "pace": "pace", "wait": "cpu_wait", "card-wait": "cpu_wait", "fence-wait": "cpu_wait"}
IN.update({site: "cpu_layer" for site in ("draw", "state", "copy", "list", "present", "translate", "wide", "relay", "land")})
# The first of these that some thread was in is what the card waited for.
ORDER = ["present", "cpu_submit", "cpu_stall", "pace", "cpu_wait", "cpu_layer"]
CAUSES = ["pace", "present", "cpu_submit", "cpu_stall", "cpu_wait", "cpu_layer", "cpu_other", "queue_wait", "start", "unknown"]
ROLLED = {
    "the frame-rate cap and the present": ("pace", "present"),
    "the processor, late with the next list": ("cpu_submit", "cpu_stall", "cpu_wait", "cpu_layer", "cpu_other"),
    "the queue: another queue's fence, the list's start": ("queue_wait", "start"),
    "not known": ("unknown",),
}
# Idle gaps by length, seconds: up to each of these, and longer.
LENGTHS = [50e-6, 200e-6, 1e-3, 4e-3]
LENGTH_NAMES = ["under 0.05 ms", "0.05 to 0.2 ms", "0.2 to 1 ms", "1 to 4 ms", "over 4 ms"]


def innermost(spans):
    """A thread's pieces of work (start, end, site), which lie inside one another, as stretches of the innermost."""
    out, inside, at = [], [], 0
    for start, end, site in sorted(spans, key=lambda s: (s[0], -s[1])):
        while inside and inside[-1][0] <= start:
            e, s = inside.pop()
            if e > at:
                out.append((at, e, s))
                at = e
        if inside:
            if start > at:
                out.append((at, start, inside[-1][1]))
            end = min(end, inside[-1][0])
        at = start
        inside.append((end, site))
    while inside:
        e, s = inside.pop()
        if e > at:
            out.append((at, e, s))
            at = e
    return out


def state_of(cpu, time):
    """Per cause of `ORDER`, the stretches some thread was in it (`together`)."""
    spans, calls, sites = cpu["spans"], cpu["calls"], cpu["sites"]
    by_thread = {}
    for thread, site, start, ticks in zip(spans["thread"], spans["site"], spans["start"], spans["ticks"]):
        by_thread.setdefault(thread, []).append((start, start + ticks, site))
    pieces = {cause: [] for cause in ORDER}
    for of_thread in by_thread.values():
        for start, end, site in innermost(of_thread):
            cause = IN.get(sites.get(site))
            if cause:
                pieces[cause].append((time.seconds(start), time.seconds(end)))
    for kind, start, ticks in zip(calls["kind"], calls["start"], calls["ticks"]):
        if kind == PRESENT:
            pieces["present"].append((time.seconds(start), time.seconds(start + ticks)))
    return {cause: together(pieces[cause]) for cause in ORDER}


def queues_of(cpu, L, time):
    """What the calls to the queues say of a list's wait in its queue: `release(i)` gives when the fences list `i` was
    sent behind were reached and the queue that signalled the last of them (below zero: none is known); `cover` counts
    the calls whose lists have no timestamps."""
    calls = cpu["calls"]
    # Per queue, its lists' times of going there in order, and the latest end among the lists up to each: a signal on
    # a queue is reached when the lists sent before it are done.
    sent, done = {}, {}
    for q in (1, 2, 3):
        of_queue = sorted((L["sent"][i], L["end"][i]) for i in range(len(L["sent"])) if L["queue"][i] == q and L["sent"][i] >= 0)
        sent[q] = [s for s, _ in of_queue]
        done[q], latest = [], -math.inf
        for _, end in of_queue:
            latest = max(latest, end)
            done[q].append(latest)
    signals, called, waits = {}, {q: [] for q in (1, 2, 3)}, {q: [] for q in (1, 2, 3)}
    cover = {"calls_with_lists": 0, "calls_with_lists_without_timestamps": 0, "lists_sent": 0, "lists_sent_without_timestamps": 0, "waits_of_a_queue": 0, "waits_for_a_signal_not_seen": 0}
    rows = sorted(zip(calls["start"], calls["kind"], calls["queue"], calls["lists"], calls["fence"], calls["value"]))
    for start, kind, queue, lists, fence, value in rows:
        t = time.seconds(start)
        if kind == SIGNAL:
            k = bisect.bisect_right(sent[queue], t) - 1 if queue in sent else -1
            signals.setdefault(fence, []).append((value, max(t, done[queue][k]) if k >= 0 else t, queue))
        elif kind == LISTS and queue in called:
            called[queue].append(t)
            # (A list is told the time just before its call is made.)
            with_stamps = bisect.bisect_right(sent[queue], t) - bisect.bisect_left(sent[queue], t - 5e-6)
            cover["calls_with_lists"] += 1
            cover["calls_with_lists_without_timestamps"] += with_stamps == 0
            cover["lists_sent"] += lists
            cover["lists_sent_without_timestamps"] += max(lists - with_stamps, 0)
    for of_fence in signals.values():
        of_fence.sort()
    for start, kind, queue, lists, fence, value in rows:
        if kind == WAIT and queue in waits:
            of_fence = signals.get(fence, [])
            k = bisect.bisect_left(of_fence, (value,))
            cover["waits_of_a_queue"] += 1
            cover["waits_for_a_signal_not_seen"] += k == len(of_fence)
            if k < len(of_fence):
                waits[queue].append((time.seconds(start), of_fence[k][1], of_fence[k][2]))
    waited = {q: [w[0] for w in waits[q]] for q in waits}

    def release(i):
        queue, at = L["queue"][i], L["sent"][i]
        if queue not in called or at < 0:
            return -1.0, 0
        k = bisect.bisect_left(called[queue], at) - 1
        last = called[queue][k] if k >= 0 else -math.inf
        behind = waits[queue][bisect.bisect_right(waited[queue], last) : bisect.bisect_left(waited[queue], at)]
        return max(((reached, by) for _, reached, by in behind), default=(-1.0, 0))

    return release, cover


def why(g0, g1, sent, reached, state):
    """An idle gap's time by cause, as (from, to, cause): the gap ends with a list that went to its queue at `sent`
    (below zero: not known) behind fences reached at `reached`."""
    if sent < 0:
        return [(g0, g1, "unknown")]
    at = min(max(sent, g0), g1)
    out, left = [], [(g0, at)] if at > g0 else []
    for cause in ORDER:
        if left and cause in state:
            inside, left = cut(left, *state[cause])
            out += [(a, b, cause) for a, b in inside]
    out += [(a, b, "cpu_other") for a, b in left]
    if g1 > at:
        go = min(max(reached, at), g1)
        if go > at:
            out.append((at, go, "queue_wait"))
        if g1 > go:
            out.append((go, g1, "start"))
    return out


def idle_of(L, F, state, release):
    """The card's busy seconds per frame (the graphics and the compute queue's lists) and its gaps per frame; its idle
    seconds per frame by cause, by gap length and cause, and by the queue a fence was waited for; the longest gaps;
    and where the session's lists begin and end."""
    n = len(F["end"])
    main = stretches(L, (0, 1, 2))
    busy, gaps = [0.0] * n, [0] * n
    for s, e, _ in main:
        for i, o in spread(F, s, e):
            busy[i] += o
    idle = {cause: [0.0] * n for cause in CAUSES}
    by_length = {cause: [0.0] * len(LENGTH_NAMES) for cause in CAUSES}
    by_queue, longest = {}, []
    # (The frames may be a stretch of the session: a gap counts as far as it lies in them.)
    lo, hi = (F["start"][0], F["end"][-1]) if n else (0.0, 0.0)
    for (_, g0, _), (g1, _, i) in zip(main, main[1:]):
        if g1 <= lo or g0 >= hi:
            continue
        reached, by = release(i) if release else (-1.0, 0)
        split, length = {}, bisect.bisect_left(LENGTHS, g1 - g0)
        for a, b, cause in why(g0, g1, L["sent"][i], reached, state):
            a, b = max(a, lo), min(b, hi)
            if b <= a:
                continue
            split[cause] = split.get(cause, 0.0) + b - a
            by_length[cause][length] += b - a
            for k, o in spread(F, a, b):
                idle[cause][k] += o
        if "queue_wait" in split:
            by_queue[QUEUES[by]] = by_queue.get(QUEUES[by], 0.0) + split["queue_wait"]
        k = bisect.bisect_right(F["end"], g0)
        if k < n and F["start"][k] <= g0:
            gaps[k] += 1
        if len(longest) < 2000:
            heapq.heappush(longest, (g1 - g0, g0, i, split))
        elif g1 - g0 > longest[0][0]:
            heapq.heapreplace(longest, (g1 - g0, g0, i, split))
    edges = (main[0][0], main[-1][1]) if main else (0.0, 0.0)
    return {"busy": busy, "gaps": gaps, "idle": idle, "by_length": by_length, "by_queue": by_queue, "longest": sorted(longest, reverse=True), "edges": edges}


def analysed(path):
    """A session's files read and brought to one clock: the frames, the lists, the idle gaps, the threads."""
    base = base_of(path)
    if not Path(base + ".gpu.bin").exists():
        sys.exit(f"{base}.gpu.bin is not there: the profiler did not run in that session")
    gpu = read(path)
    cpu = read_cpu(base + ".cpu.bin", gpu["stretch"]) if Path(base + ".cpu.bin").exists() else None
    rows = cpu["frames"] if cpu and cpu["frames"] else gpu["frames"]
    time = Time(gpu["clocks"], gpu["frequency"], [(f["end_tsc"], f["t_s"]) for f in rows])
    F = frames_of(rows, time)
    L, work, cover = lists_of(gpu, time, F)
    state, release = {}, None
    if cpu:
        state = state_of(cpu, time)
        release, of_calls = queues_of(cpu, L, time)
        cover.update(of_calls)
    return {"base": base, "out": out_of(path), "gpu": gpu, "cpu": cpu, "rows": rows, "time": time, "F": F, "L": L, "work": work, "cover": cover, "state": state, "release": release, "card": idle_of(L, F, state, release)}


def log_of(base, rows):
    """The frame log's rows by the profiler's number of their frames: the log counts its rows from one, the profiler the
    frames from the title's first. A frame's seconds and time, which both have, tell how far the two are apart."""
    if not Path(base + ".csv").exists():
        return {}
    with open(base + ".csv", newline="", encoding="utf-8") as f:
        log = list(csv.DictReader(f))
    seconds = [float(r["t_s"]) for r in log]
    for row in rows[:64]:
        k = bisect.bisect_left(seconds, row["t_s"] - 0.00051)
        while k < len(log) and seconds[k] <= row["t_s"] + 0.00051:
            if abs(float(log[k]["frame_ms"]) - row["frame_ms"]) <= 0.00051:
                return {int(r["frame"]) + row["frame"] - int(log[k]["frame"]): r for r in log}
            k += 1
    return {}


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def stats(rows, name):
    """A column over the frames that have it: its mean, the standard error of that from the means of whole seconds
    (frames next to one another are alike), and where its frames lie."""
    values, seconds = [], {}
    for row in rows:
        v = row.get(name)
        if isinstance(v, (int, float)):
            values.append(v)
            second = seconds.setdefault(int(row["t_s"]), [0.0, 0])
            second[0] += v
            second[1] += 1
    if not values:
        return None
    means = [total / count for total, count in seconds.values()]
    centre = sum(means) / len(means)
    se = math.sqrt(sum((m - centre) ** 2 for m in means) / max(len(means) - 1, 1) / len(means))
    return {"mean": sum(values) / len(values), "se": se, "p50": percentile(values, 0.5), "p95": percentile(values, 0.95), "p99": percentile(values, 0.99), "max": max(values), "frames": len(values)}


def threads_of(A, rows_at):
    """Every thread over the session, the most of the processor first; and into `rows_at` (the frames' rows in their
    order) the processor's time by whose thread it was, the switches, the heap and memory.

    The threads are read at each frame's end; what a reading has since the one before goes to the frames between
    the two, by their lengths (one frame, unless a reading was missed). Windows counts a thread's cycles when it
    leaves its processor: a thread found running at two readings with no switch between ran through, so it is given
    the whole stretch ahead of its count, and that is taken off what it shows later. One that began a run before a
    frame's end and ended it after has all of that run in the later frame."""
    cpu, time, F = A["cpu"], A["time"], A["F"]
    who, n = cpu["who"], len(F["end"])
    ms = 1e3 / time.rate
    classes = [class_of(thread) for thread in who]
    names = ("game", "layer", "driver", "pool", "other")
    per_thread = [{} for _ in who]
    # Per thread: what it had run when first read (ms), its switches, the heap's blocks given, taken back and bytes,
    # and the readings that found it running and ready for a processor.
    whole = [[0.0, 0.0, 0.0, 0.0, 0.0, 0, 0] for _ in who]
    of_class = {name: [0.0] * n for name in names}
    sums = {name: [0.0] * n for name in ("cpu_new_threads_ms", "context_switches", "heap_blocks_given", "heap_blocks_taken", "heap_bytes_given", "page_faults")}
    # Those running at the last reading and those ready for a processor; and of a thread given a stretch ahead of
    # its count, the cycles owed.
    running, ready, ahead = set(), set(), {}
    last, inside = None, 0
    for reading in cpu["readings"]:
        if last is not None:
            a, b = bisect.bisect_right(F["index"], last["frame"]), bisect.bisect_right(F["index"], reading["frame"])
            # (A second reading at one frame's end is that frame's too.)
            a -= a == b and b > 0 and F["index"][b - 1] == reading["frame"]
            span = sum(F["ms"][a:b])
            shares = [(i, F["ms"][i] / span) for i in range(a, b)]

            def give(key, value):
                for i, share in shares:
                    per_thread[key][i] = per_thread[key].get(i, 0.0) + value * share
                    of_class[classes[key]][i] += value * share

            def add(name, value):
                for i, share in shares:
                    sums[name][i] += value * share

            ticks = reading["began_tsc"] - last["began_tsc"]
            through = set(running)
            for key, flags, cycles, switches, _, _ in reading["threads"]:
                through.discard(key)
                if flags & 1:
                    # (All it ever ran, not this frame's.)
                    whole[key][0] += cycles * ms * bool(shares)
                    add("cpu_new_threads_ms", cycles * ms)
                    continue
                owed = ahead.pop(key, 0)
                if cycles < owed:
                    ahead[key] = owed - cycles
                give(key, max(cycles - owed, 0) * ms)
                whole[key][1] += switches * bool(shares)
                add("context_switches", switches)
            for key in through:
                ahead[key] = ahead.get(key, 0) + ticks
                give(key, ticks * ms)
            for key, *given in reading["heap"]:
                for k, name in enumerate(("heap_blocks_given", "heap_blocks_taken", "heap_bytes_given")):
                    whole[key][2 + k] += given[k] * bool(shares)
                    add(name, given[k])
            add("page_faults", reading["page_faults"] - last["page_faults"] & 0xFFFFFFFF)
            for i, _ in shares:
                rows_at[i].update(working_set_mb=reading["working_set"] / 2**20, private_mb=reading["private"] / 2**20, cpu_read_over_frames=b - a)
        for key, flags, _, _, state, _ in reading["threads"]:
            running.discard(key)
            ready.discard(key)
            if not flags & 4:
                (running if state == 2 else ready if state == 1 else set()).add(key)
        at = F["at"].get(reading["frame"])
        if at is not None:
            inside += 1
            for found, k in ((running, 5), (ready, 6)):
                for key in found:
                    whole[key][k] += 1
            rows_at[at].update(
                threads_running_at_end=len(running),
                threads_ready_at_end=len(ready),
                cpu_read_after_ms=(reading["began_tsc"] - cpu["frames"][at]["end_tsc"]) * ms,
                cpu_read_took_ms=(reading["ended_tsc"] - reading["began_tsc"]) * ms,
            )
        last = reading
    ran = [0] * n
    for values in per_thread:
        for i, v in values.items():
            ran[i] += v > 0
    for at, frame in enumerate(cpu["frames"]):
        row = rows_at[at]
        row.update({f"cpu_{name}_threads_ms": of_class[name][at] for name in names})
        row.update(cpu_threads_ms=sum(of_class[name][at] for name in names), threads_ran=ran[at])
        row.update({name: values[at] for name, values in sums.items()})
        row.update(vram_mb=frame["vram"] / 2**20, vram_budget_mb=frame["vram_budget"] / 2**20, shared_mb=frame["shared"] / 2**20)
    # What the threads that time work summed up, per thread and kind of work; and per frame the background's kinds,
    # which the frame log has no columns for.
    sites = cpu["sites"]
    logged = {"draw", "state", "copy", "list", "submit", "present", "stall", "translate", "wait", "pace"}
    timed = [{} for _ in who]
    for frame, key, _, of_sites in cpu["sums"]:
        at = F["at"].get(frame)
        for site, count, ticks, most in of_sites:
            name = sites.get(site, f"site {site}")
            sum_ = timed[key].setdefault(name, [0, 0, 0])
            sum_[0] += count
            sum_[1] += ticks
            sum_[2] = max(sum_[2], most)
            if at is not None and name not in logged:
                column = f"{name.replace('-', '_')}_ms"
                rows_at[at][column] = rows_at[at].get(column, 0.0) + ticks * ms
    # Kernel and user time and the priority, from the first and the last reading of each thread's times.
    times = {}
    for _, threads in cpu["times"]:
        for key, priority, kernel, user, _ in threads:
            times.setdefault(key, [kernel, user])[2:] = [kernel, user, priority]
    table = []
    total = sum(sum(values.values()) + of[0] for values, of in zip(per_thread, whole)) or 1.0
    does = most_of(cpu)
    for key, thread in enumerate(who):
        values = sorted(v for v in per_thread[key].values() if v > 0)
        first, switches, given, taken, size, found_running, found_ready = whole[key]
        if not values and not first and not given and not taken:
            continue
        # Over all the frames, those it did not run in too.
        at99 = round((n - 1) * 0.99) - (n - len(values))
        row = {
            "thread": label_of(thread, does[key]),
            "class": classes[key],
            "starts_at": thread["where"],
            "ms_per_frame": (sum(values) + first) / n,
            "share": (sum(values) + first) / total,
            "p99_ms": values[at99] if at99 >= 0 else 0.0,
            "most_ms": values[-1] if values else 0.0,
            "frames_ran_in": len(values) / n,
            "ms_before_first_read": first,
            "switches_per_frame": switches / n,
            "running_at_frame_ends": found_running / max(inside, 1),
            "ready_at_frame_ends": found_ready / max(inside, 1),
            "heap_blocks_given_per_frame": given / n,
            "heap_blocks_taken_per_frame": taken / n,
            "heap_bytes_given_per_frame": size / n,
        }
        if key in times:
            k0, u0, k1, u1, priority = times[key]
            row.update(priority=priority, kernel_share=(k1 - k0) / (k1 - k0 + u1 - u0) if k1 - k0 + u1 - u0 else 0.0)
        for name, (count, ticks, most) in timed[key].items():
            row[f"{name}_ms_per_frame"] = ticks * ms / n
            row[f"{name}_per_frame"] = count / n
            row[f"{name}_longest_ms"] = most * ms
        table.append((row, per_thread[key]))
    table.sort(key=lambda t: -t[0]["ms_per_frame"])
    # The busiest threads have columns of their own in the frames' table.
    for row, values in table[:12]:
        for at, v in values.items():
            rows_at[at][f"cpu: {row['thread']}"] = v
    return [row for row, _ in table]


def merged(path):
    """A session as `merge` writes it: the frames' rows, the summary, the threads and the longest gaps."""
    A = analysed(path)
    base, gpu, cpu, time, F, L, card = A["base"], A["gpu"], A["cpu"], A["time"], A["F"], A["L"], A["card"]
    n = len(F["end"])
    log = log_of(base, A["rows"])
    recorded = {f["frame"]: f for f in gpu["frames"]}
    queues = {queue: [0.0] * n for queue in (1, 2, 3)}
    for queue, busy in queues.items():
        for s, e, _ in stretches(L, (queue,)):
            for i, o in spread(F, s, e):
                busy[i] += o
    started = [0] * n
    for s in L["start"]:
        i = bisect.bisect_right(F["end"], s)
        if i < n and F["start"][i] <= s:
            started[i] += 1
    rows = []
    for at, index in enumerate(F["index"]):
        row = {"frame": "", "index": index, "t_s": round(F["end"][at], 6), "frame_ms": F["ms"][at]}
        for name, text in log.get(index, {}).items():
            if name not in ("t_s", "frame_ms"):
                row[name] = int(text) if name == "frame" else number(text)
        of_card = {"gpu_busy_ms": card["busy"][at] * 1e3, "gpu_idle_ms": max(F["ms"][at] - card["busy"][at] * 1e3, 0.0), "gpu_idle_gaps": card["gaps"][at]}
        of_card.update({f"idle_{cause}_ms": card["idle"][cause][at] * 1e3 for cause in CAUSES})
        of_card.update({f"gpu_{QUEUES[queue]}_queue_ms": busy[at] * 1e3 for queue, busy in queues.items()})
        of_card.update({f"gpu_{kind}_ms": A["work"][k][at] * 1e3 for k, kind in enumerate(KINDS)})
        of_card["gpu_lists_started"] = started[at]
        # (Where the session's lists reach: a frame before the first or after the last has no card's time.)
        row.update(of_card if card["edges"][0] <= F["start"][at] and F["end"][at] <= card["edges"][1] else dict.fromkeys(of_card, ""))
        if index in recorded:
            row.update(gpu_recorded_ms=recorded[index]["gpu_ran_ms"], gpu_recorded_lists=recorded[index]["lists"], gpu_blocks_lost=recorded[index]["lost"])
        rows.append(row)
    threads = threads_of(A, rows) if cpu else []
    units = {}
    if Path(base + ".hw.bin").exists():
        hw = read_counters(base, gpu["stretch"])
        units, head = counters_summary(hw)
        frames = [{"frame": index, "t_s": F["end"][at], "frame_ms": F["ms"][at]} for at, index in enumerate(F["index"])]
        for row, of_frame in zip(rows, per_frame(hw, head, frames)):
            row.update({f"hw: {name}": v for name, v in of_frame.items() if name not in ("frame", "t_s", "frame_ms") and v != ""})
    # The summary.
    columns = {name: s for name in dict.fromkeys(name for row in rows for name in row) if name not in ("frame", "index", "t_s") and (s := stats(rows, name))}
    mean = lambda name: columns[name]["mean"] if name in columns else 0.0
    idle = {cause: mean(f"idle_{cause}_ms") for cause in CAUSES}
    whole = sum(idle.values()) or 1.0
    with_card = max(columns.get("gpu_busy_ms", {}).get("frames", 0), 1)
    lo, hi = (F["start"][0], F["end"][-1]) if n else (0.0, 0.0)
    waits = [max(L["start"][i] - L["sent"][i], 0.0) * 1e3 for i in range(len(L["sent"])) if L["sent"][i] >= 0 and L["queue"][i] != 3 and lo <= L["start"][i] <= hi]
    summary = {
        "session": base,
        "stretch_s": gpu["stretch"],
        "out": A["out"],
        "frames": n,
        "seconds": F["end"][-1] - F["start"][0] if n else 0.0,
        "card": {
            "busy_ms": mean("gpu_busy_ms"),
            "idle_ms": mean("gpu_idle_ms"),
            "busy_share_of_frame": mean("gpu_busy_ms") / max(mean("frame_ms"), 1e-9),
            "idle_gaps_per_frame": mean("gpu_idle_gaps"),
            "idle_ms_by_cause": idle,
            "idle_share_by_cause": {cause: v / whole for cause, v in idle.items()},
            "idle_ms_rolled_up": {name: sum(idle[c] for c in causes) for name, causes in ROLLED.items()},
            "idle_ms_by_gap_length": {LENGTH_NAMES[k]: {cause: of[k] * 1e3 / with_card for cause, of in card["by_length"].items() if of[k]} for k in range(len(LENGTH_NAMES))},
            "idle_ms_behind_a_fence_of": {queue: v * 1e3 / with_card for queue, v in card["by_queue"].items()},
            "work_ms_by_whose": {kind: mean(f"gpu_{kind}_ms") for kind in KINDS},
            "queue_ms": {QUEUES[queue]: mean(f"gpu_{QUEUES[queue]}_queue_ms") for queue in queues},
            "list_from_its_call_to_its_start_ms": {"p50": percentile(waits, 0.5), "p95": percentile(waits, 0.95), "p99": percentile(waits, 0.99)},
        },
        "units": units,
        "columns": columns,
        "passes": passes_of(gpu)[0],
        "threads": threads,
        "cover": dict(A["cover"], blocks_lost=sum(f["lost"] for f in gpu["frames"]), clock_drift_ppm=time.drift, tsc_per_second=time.rate),
        "left_out": gpu["left_out"],
    }
    gaps = []
    for length, g0, i, split in card["longest"]:
        at = bisect.bisect_right(F["end"], g0)
        gap = {"t_s": round(g0, 6), "ms": length * 1e3, "index": F["index"][at] if at < n else "", "ended_by_a_list_of": WHOSE[L["who"][i]], "on_queue": QUEUES[L["queue"][i]]}
        gap["its_call_before_its_start_ms"] = (g0 + length - L["sent"][i]) * 1e3 if L["sent"][i] >= 0 else ""
        gap.update({f"{cause}_ms": split.get(cause, 0.0) * 1e3 for cause in CAUSES})
        gaps.append(gap)
    return rows, summary, threads, gaps


def merge(path):
    rows, summary, threads, gaps = merged(path)
    base, card = summary["out"], summary["card"]
    write_csv(base + ".frames.csv", rows)
    write_csv(base + ".threads.csv", threads)
    write_csv(base + ".gaps.csv", gaps)
    Path(base + ".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    c = lambda name: summary["columns"].get(name, {"mean": 0.0, "p99": 0.0})
    print(f"{base}: {summary['frames']} frames over {summary['seconds']:.1f} s; frame {c('frame_ms')['mean']:.2f} ms (p99 {c('frame_ms')['p99']:.2f})")
    print(f"\nthe card per frame: busy {card['busy_ms']:.2f} ms ({card['busy_share_of_frame']:.0%} of the frame), idle {card['idle_ms']:.2f} ms in {card['idle_gaps_per_frame']:.1f} gaps")
    print("  queues: " + ", ".join(f"{queue} {v:.2f} ms" for queue, v in card["queue_ms"].items()) + "; whose work: " + ", ".join(f"{kind} {v:.2f} ms" for kind, v in card["work_ms_by_whose"].items()))
    print("  a list from its call to its start: " + ", ".join(f"{p} {v:.3f} ms" for p, v in card["list_from_its_call_to_its_start_ms"].items()))
    print("\nwhat the card waited for, ms per frame:")
    for name, causes in ROLLED.items():
        print(f"  {name:<52} {card['idle_ms_rolled_up'][name]:7.3f}")
        for cause in causes:
            if card["idle_ms_by_cause"][cause] >= 0.0005:
                print(f"      {cause:<48} {card['idle_ms_by_cause'][cause]:7.3f}  {card['idle_share_by_cause'][cause]:6.1%}")
    for queue, v in card["idle_ms_behind_a_fence_of"].items():
        print(f"  (queue_wait behind a fence the {queue} queue signals: {v:.3f})")
    print("\nidle time by the gap's length, ms per frame:")
    for name, of in card["idle_ms_by_gap_length"].items():
        print(f"  {name:<16} {sum(of.values()):7.3f}   " + ", ".join(f"{cause} {v:.3f}" for cause, v in sorted(of.items(), key=lambda x: -x[1])[:4]))
    if threads:
        print(f"\n{'thread':<44} {'whose':<7} {'ms/frame':>9} {'share':>6} {'p99':>7} {'switches':>9} {'running':>8} {'ready':>6} {'heap blocks/frame':>18}")
        for t in threads[:24]:
            print(
                f"{t['thread'][:44]:<44} {t['class']:<7} {t['ms_per_frame']:9.3f} {t['share']:6.1%} {t['p99_ms']:7.3f} {t['switches_per_frame']:9.1f}"
                f" {t['running_at_frame_ends']:8.0%} {t['ready_at_frame_ends']:6.0%} {t['heap_blocks_given_per_frame']:18.1f}"
            )
        print("(switches: its context switches per frame; running, ready: the frames' ends that found it on a processor, or waiting for one)")
        by_class = {}
        for t in threads:
            by_class[t["class"]] = by_class.get(t["class"], 0.0) + t["ms_per_frame"]
        print("by whose thread, ms per frame: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(by_class.items(), key=lambda x: -x[1])))
        print(
            f"at a frame's end {c('threads_running_at_end')['mean']:.1f} threads ran and {c('threads_ready_at_end')['mean']:.1f} waited for a processor; "
            f"{c('context_switches')['mean']:.0f} context switches per frame; the threads were read {c('cpu_read_after_ms')['mean']:.3f} ms after the frame's end "
            f"(p99 {c('cpu_read_after_ms')['p99']:.3f}), which took {c('cpu_read_took_ms')['mean']:.3f} ms"
        )
        print(
            f"heap: {c('heap_blocks_given')['mean']:.0f} blocks and {c('heap_bytes_given')['mean'] / 1024:.0f} KiB given per frame; page faults {c('page_faults')['mean']:.1f} per frame; "
            f"private {c('private_mb')['mean']:.0f} MiB, the card's memory {c('vram_mb')['mean']:.0f} of {c('vram_budget_mb')['mean']:.0f} MiB"
        )
    print("\ncover: " + ", ".join(f"{k.replace('_', ' ')} {round(v, 1) if isinstance(v, float) else v}" for k, v in summary["cover"].items() if not isinstance(v, dict)))
    print("clocks: the queues' timestamps against their stated rate, parts in a million: " + ", ".join(f"{q} {v:.1f}" for q, v in summary["cover"]["clock_drift_ppm"].items()))
    print()
    print_passes(summary["passes"])


def diff(base_path, new_path):
    (_, a, _, _), (_, b, _, _) = merged(base_path), merged(new_path)
    rows = []
    for name, x in a["columns"].items():
        y = b["columns"].get(name)
        if y:
            se = math.sqrt(x["se"] ** 2 + y["se"] ** 2)
            rows.append(
                {"column": name, "base": x["mean"], "new": y["mean"], "delta": y["mean"] - x["mean"], "t": (y["mean"] - x["mean"]) / se if se > 0 else None}
                | {"base_p50": x["p50"], "new_p50": y["p50"], "base_p99": x["p99"], "new_p99": y["p99"]}
            )
    print(f"{'per frame':<44} {'base':>10} {'new':>10} {'delta':>10} {'%':>7} {'t':>6} {'p50 base':>10} {'p50 new':>10} {'p99 base':>10} {'p99 new':>10}")
    for r in rows:
        pct = f"{r['delta'] / r['base'] * 100:+.1f}" if r["base"] else "-"
        t = f"{r['t']:+.1f}" if r["t"] is not None else "-"
        print(f"{r['column'][:44]:<44} {r['base']:10.3f} {r['new']:10.3f} {r['delta']:+10.3f} {pct:>7} {t:>6} {r['base_p50']:10.3f} {r['new_p50']:10.3f} {r['base_p99']:10.3f} {r['new_p99']:10.3f}")
    print("(t: the change against the spread of both sessions' whole seconds; under 3 it is within that spread)\n")
    # The threads by name: their numbers differ from session to session.
    by_name = lambda summary: {name: sum(t["ms_per_frame"] for t in summary["threads"] if t["thread"].rsplit(" [", 1)[0] == name) for name in {t["thread"].rsplit(" [", 1)[0] for t in summary["threads"]}}
    ta, tb = by_name(a), by_name(b)
    threads = sorted(({"thread": name, "base_ms": ta.get(name, 0.0), "new_ms": tb.get(name, 0.0), "delta_ms": tb.get(name, 0.0) - ta.get(name, 0.0)} for name in set(ta) | set(tb)), key=lambda r: -abs(r["delta_ms"]))
    if threads:
        print(f"{'thread':<56} {'base':>8} {'new':>8} {'delta':>8}")
        for r in threads[:24]:
            print(f"{r['thread'][:56]:<56} {r['base_ms']:8.3f} {r['new_ms']:8.3f} {r['delta_ms']:+8.3f}")
        print()
    passes = passes_compared(a["passes"], b["passes"])
    print_compared(passes)
    Path(b["out"] + ".diff.json").write_text(json.dumps({"base": a["session"], "new": b["session"], "per_frame": rows, "card": {"base": a["card"], "new": b["card"]}, "threads": threads, "passes": passes}, indent=1), encoding="utf-8")


def trace(path, start, seconds):
    """A stretch of the session as trace events (Chrome's format, which ui.perfetto.dev reads): microseconds."""
    A = analysed(path)
    gpu, cpu, time, F, L = A["gpu"], A["cpu"], A["time"], A["F"], A["L"]
    t0, t1 = float(start), float(start) + float(seconds)
    events = []
    name = lambda pid, tid, text: events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": text}})
    piece = lambda pid, tid, text, a, b, **args: events.append({"name": text, "ph": "X", "pid": pid, "tid": tid, "ts": a * 1e6, "dur": max(b - a, 0.0) * 1e6, "args": args})
    for pid, text in ((1, "the card"), (2, "the processor"), (3, "frames")):
        events.append({"name": "process_name", "ph": "M", "pid": pid, "args": {"name": text}})
    for queue in (1, 2, 3):
        name(1, queue, f"{QUEUES[queue]} queue")
    name(1, 9, "idle: what the card waited for")
    name(3, 1, "frames")
    for at, index in enumerate(F["index"]):
        if F["end"][at] > t0 and F["start"][at] < t1:
            piece(3, 1, f"frame {index}", F["start"][at], F["end"][at], ms=F["ms"][at])
    # The lists, and inside them their passes.
    for i in range(len(L["start"])):
        if L["end"][i] > t0 and L["start"][i] < t1:
            sent = (L["start"][i] - L["sent"][i]) * 1e3 if L["sent"][i] >= 0 else None
            piece(1, L["queue"][i] or 1, f"{WHOSE[L['who'][i]]}'s list", L["start"][i], L["end"][i], opened_in_frame=L["frame"][i], from_its_call_to_its_start_ms=sent, ranges=L["ranges"][i])
    for _, _, _, _, queue, _, at, per_tick, where, ranges in blocks(gpu, time):
        # (A block's ranges are over in a second.)
        if at is None or at > t1 or at + 1.0 < t0:
            continue
        for p, ticks in struct.iter_unpack("<II", gpu["data"][where : where + 8 * ranges]):
            if at + ticks * per_tick > t0 and at < t1:
                piece(1, queue or 1, gpu["names"].get(p, f"#{p}"), at, at + ticks * per_tick)
            at += ticks * per_tick
    main = stretches(L, (0, 1, 2))
    for (_, g0, _), (g1, _, i) in zip(main, main[1:]):
        if g1 > t0 and g0 < t1:
            reached, _ = A["release"](i) if A["release"] else (-1.0, 0)
            for a, b, cause in why(g0, g1, L["sent"][i], reached, A["state"]):
                piece(1, 9, cause, a, b)
    if cpu:
        spans, calls, who = cpu["spans"], cpu["calls"], cpu["who"]
        seen = set()
        for thread, site, core, at, ticks, what, value in zip(*spans.values()):
            a, b = time.seconds(at), time.seconds(at + ticks)
            if b > t0 and a < t1:
                seen.add(thread)
                about = {1: "submissions sent ahead, to land", 2: f"the card: the fence of queue {what >> 8 & 0xff} to reach {value}", 3: f"the title's fence {what >> 8:#x} to reach {value}"}.get(what & 0xff)
                piece(2, thread + 1, cpu["sites"].get(site, f"site {site}"), a, b, processor=core, **({"waited_for": about} if about else {}))
        for kind, queue, lists, thread, at, ticks, fence, value in zip(*calls.values()):
            a, b = time.seconds(at), time.seconds(at + ticks)
            if b > t0 and a < t1:
                seen.add(thread)
                piece(2, thread + 1, CALLED[kind], a, b, queue=QUEUES[queue], lists=lists, **({"fence": f"{fence:#x}", "value": value} if fence else {}))
        does = most_of(cpu)
        for thread in seen:
            name(2, thread + 1, label_of(who[thread], does[thread]))
    out = A["out"] + ".trace.json"
    Path(out).write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}), encoding="utf-8")
    print(f"{out}: {len(events)} events from {t0:.3f} s to {t1:.3f} s; open it at ui.perfetto.dev")


# The card's units, and the values of the first turn that say how near its peak each ran: the largest of a unit's
# is the unit's (NVIDIA's "peak performance percentage" method; the lists follow the SDK's Top-Level Triage).
PEAK = ".avg.pct_of_peak_sustained_elapsed"
UNITS = {
    "shader cores (SM)": ["sm__inst_executed_realtime", "sm__inst_executed_pipe_aluheavy_realtime", "sm__inst_executed_pipe_fma_realtime", "sm__pipe_fma_cycles_active_realtime", "sm__inst_executed_pipe_fmaheavy_realtime", "sm__inst_executed_pipe_xu_realtime"],
    "texture units and L1 (L1TEX)": ["l1tex__data_pipe_tex_wavefronts", "l1tex__data_pipe_lsu_wavefronts", "l1tex__f_wavefronts_realtime"],
    "L2 cache (LTS)": ["lts__t_sectors_realtime"],
    "video memory (DRAM)": ["dram__bytes"],
    "PCIe": ["pcie__throughput"],
    "ray tracing cores (RTCORE)": ["rtcore__cycles_executed"],
    "raster and output": ["raster__throughput_realtime", "prop__throughput", "zrop__throughput", "crop__throughput"],
}
WORK = {
    "drawing (3D)": "fe__cycles_active_queue_sync_subchannel_3d",
    "compute, the drawing queue's": "gr__compute_cycles_active_queue_sync",
    "compute, the other queue's": "gr__compute_cycles_active_queue_async",
    "copies": "gpu__engine_cycles_active_any_syncce",
    "front end waiting for the pipeline to drain": "fe__cycles_stalled_cmd_wfi_queue_sync",
}


def read_counters(path, stretch):
    """The session's samples per turn, of the `stretch` of it given (None: all of it): (start, end, values) on the
    card's clock (ns)."""
    path = base_of(path) + ".hw.bin"
    data = Path(path).read_bytes()
    if data[:8] != b"LARPHW01":
        sys.exit(f"{path}: not a counters file")
    interval, count = struct.unpack_from("<II", data, 8)
    at, names = 16, []
    for _ in range(count):
        (size,) = struct.unpack_from("<H", data, at)
        names.append(data[at + 2 : at + 2 + size].decode("utf-8", "replace"))
        at += 2 + size
    (count,) = struct.unpack_from("<I", data, at)
    at, turns = at + 4, []
    for _ in range(count):
        (size,) = struct.unpack_from("<I", data, at)
        turns.append(struct.unpack_from(f"<{size}I", data, at + 4))
        at += 4 + 4 * size
    layouts = [struct.Struct(f"<HQQ{len(t)}f") for t in turns]
    session = {"path": str(path), "interval_ns": interval, "names": names, "turns": turns, "clock": [], "samples": [[] for _ in turns]}
    while at + 5 <= len(data):
        kind, size = struct.unpack_from("<BI", data, at)
        at += 5
        if at + size > len(data):
            break  # the session ended in the middle of a record
        if kind == 1:
            session["clock"].append(struct.unpack_from("<dQ", data, at))
        elif kind == 2:
            (turn,) = struct.unpack_from("<H", data, at)
            record = layouts[turn].unpack_from(data, at)
            session["samples"][turn].append((record[1], record[2], record[3:]))
        at += size
    if stretch and session["clock"]:
        # (The first record of the clock places the card's clock in the session's seconds.)
        at_s, card_ns = session["clock"][0]
        session["samples"] = [[v for v in samples if stretch[0] < at_s + (v[1] - card_ns) / 1e9 <= stretch[1]] for samples in session["samples"]]
    return session


def counters_of(path):
    """The counters of the session at `path`, of the stretch it is cut to (the passes' file's clocks place it)."""
    return read_counters(path, read(path)["stretch"] if "@" in str(path) else None)


def values_of(session):
    """Every value over the session: the samples it was in, its mean, 95th percentile and most."""
    rows = []
    for turn, numbers in enumerate(session["turns"]):
        samples = session["samples"][turn]
        for place, number in enumerate(numbers):
            column = [v[2][place] for v in samples if not math.isnan(v[2][place])]
            if column:
                rows.append({"value": session["names"][number], "turn": turn, "samples": len(column), "mean": sum(column) / len(column), "p95": percentile(column, 0.95), "max": max(column)})
    return rows


def headline_of(session):
    """Per sample of the first turn: how near its peak each unit ran, and what the card worked on (percent)."""
    place = {session["names"][number]: at for at, number in enumerate(session["turns"][0])}
    units = {unit: [place[m + PEAK] for m in members if m + PEAK in place] for unit, members in UNITS.items()}
    work = {what: place[m + PEAK] for what, m in WORK.items() if m + PEAK in place}
    hit = place.get("lts__average_t_sector_hit_rate_realtime.ratio")
    rows = []
    for start, end, v in session["samples"][0]:
        row = {"start": start, "end": end}
        row.update({unit: max((v[at] for at in ats), default=0.0) for unit, ats in units.items()})
        row["limiter"] = max(units, key=lambda unit: row[unit])
        row.update({what: v[at] for what, at in work.items()})
        row["L2 hit rate"] = 100.0 * v[hit] if hit is not None else math.nan
        rows.append(row)
    return rows


def counters_summary(session):
    head = headline_of(session)
    n = max(len(head), 1)
    out = {"samples": len(head), "interval_ms": session["interval_ns"] / 1e6, "turns": len(session["turns"]), "values": len(session["names"]), "units": {}, "work": {}}
    for unit in UNITS:
        column = [r[unit] for r in head]
        out["units"][unit] = {"mean_pct_of_peak": sum(column) / n, "p95_pct_of_peak": percentile(column, 0.95), "limits_in_share_of_samples": sum(r["limiter"] == unit for r in head) / n}
    for what in list(WORK) + ["L2 hit rate"]:
        column = [r[what] for r in head if what in r and not math.isnan(r[what])]
        out["work"][what] = sum(column) / max(len(column), 1)
    return out, head


def per_frame(session, head, frames):
    """The headline per frame (of each its number, the seconds at its end and its time): the clock's records place the
    samples."""
    if not session["clock"] or not head:
        return [{} for _ in frames]
    at_s, card_ns = session["clock"][0]
    keys = [k for k in head[0] if k not in ("start", "end", "limiter")]
    rows, sample = [], 0
    for f in frames:
        begin, end = f["t_s"] - f["frame_ms"] / 1e3, f["t_s"]
        inside = []
        while sample < len(head) and at_s + (head[sample]["end"] - card_ns) / 1e9 <= end:
            if at_s + (head[sample]["end"] - card_ns) / 1e9 > begin:
                inside.append(head[sample])
            sample += 1
        row = {"frame": f["frame"], "t_s": f["t_s"], "frame_ms": f["frame_ms"], "samples": len(inside)}
        row.update({k: (sum(r[k] for r in inside) / len(inside) if inside else "") for k in keys})
        row["limiter"] = max(UNITS, key=lambda unit: row[unit]) if inside else ""
        rows.append(row)
    return rows


def counters(path):
    session = counters_of(path)
    out, head = counters_summary(session)
    rows = values_of(session)
    print(f"{out['samples']} samples of the headline every {out['interval_ms']:g} ms; {len(rows)} of {out['values']} values read over {out['turns']} turns\n")
    print(f"{'unit':<32} {'mean':>7} {'p95':>7}   limits the card in")
    for unit, u in sorted(out["units"].items(), key=lambda x: -x[1]["mean_pct_of_peak"]):
        print(f"{unit:<32} {u['mean_pct_of_peak']:6.1f}% {u['p95_pct_of_peak']:6.1f}%   {100 * u['limits_in_share_of_samples']:5.1f}% of samples")
    print("\n(percent of the unit's peak; under 60% everywhere means the card waited or its work was badly shaped)\n")
    for what, mean in out["work"].items():
        print(f"{what:<44} {mean:6.1f}%")
    base = out_of(path)
    write_csv(base + ".hw.values.csv", sorted(rows, key=lambda r: r["value"]))
    Path(base + ".hw.summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    # The headline per frame, where the passes' file gives the frames.
    if Path(base_of(path) + ".gpu.bin").exists():
        write_csv(base + ".hw.frames.csv", [row for row in per_frame(session, head, read(path)["frames"]) if row])


def counters_compare(base_path, new_path):
    base, new = ({r["value"]: r for r in values_of(counters_of(p))} for p in (base_path, new_path))
    rows = [{"value": v, "base": base[v]["mean"], "new": new[v]["mean"], "delta": new[v]["mean"] - base[v]["mean"]} for v in base if v in new]
    shares = sorted((r for r in rows if r["value"].endswith(PEAK) or r["value"].endswith(".ratio")), key=lambda r: -abs(r["delta"]))
    print(f"{'value (percent of peak, or a ratio)':<84} {'base':>9} {'new':>9} {'delta':>9}")
    for r in shares[:60]:
        print(f"{r['value'][:84]:<84} {r['base']:9.3f} {r['new']:9.3f} {r['delta']:+9.3f}")
    Path(out_of(new_path) + ".hw.compare.json").write_text(json.dumps({"base": str(base_path), "new": str(new_path), "values": rows}, indent=1), encoding="utf-8")


# A range capture (crates/larp-gpu/src/nvperf/ranges.rs). How near its peak a unit ran in a range are its values
# the library names <unit>__throughput (the largest of them), and what the shader cores' warps waited for is the
# share of the active warps that did.
STALLED = ("smsp__warp_issue_stalled_", "_per_warp_active.ratio")
# What held the shader cores' new warps up (the occupancy's limiters), as the share of the range's cycles a start
# waited for it: per shader stage the registers, the warps' places, a compute group's shared memory and the like, and
# for the stages before the pixel shader and for the pixel shader the store of their inputs (ISBE, TRAM).
HELD = [("tpc__warp_launch_cycles_stalled_", PEAK), ("tpc__pe2sm_", "_cycles_stalled" + PEAK)]
# A range's other columns: each the first of these values the capture has, times a factor.
SHAPE = [
    ("gpu_active_ms", ["gpu__time_active.sum"], 1e-6),
    ("sm_active_pct", ["sm__cycles_active" + PEAK], 1),
    ("warps_active_pct", ["sm__warps_active" + PEAK], 1),
    ("warps_eligible_pct", ["smsp__warps_eligible" + PEAK], 1),
    ("issue_active_pct", ["sm__issue_active" + PEAK], 1),
    ("inst_per_issue", ["smsp__inst_issued_per_issue_active.ratio"], 1),
    ("warps_cs_pct", ["tpc__warps_active_shader_cs" + PEAK], 1),
    ("warps_ps_pct", ["tpc__warps_active_shader_ps" + PEAK], 1),
    ("warps_vtg_pct", ["tpc__warps_active_shader_vtg" + PEAK], 1),
    ("threads_per_warp", ["sm__average_threads_launched_per_warp.ratio"], 1),
    ("threads_per_warp_cs", ["sm__average_threads_launched_per_warp_shader_cs.ratio"], 1),
    ("threads_per_warp_ps", ["tpc__average_threads_launched_per_warp_shader_ps.ratio"], 1),
    ("threads_per_warp_ps_covered", ["tpc__average_threads_launched_per_warp_shader_ps_killmask_off.ratio"], 1),
    ("threads_per_warp_vs", ["sm__average_threads_launched_per_warp_shader_vs.ratio"], 1),
    ("register_file_pct", ["tpc__sm_rf_registers_allocated" + PEAK], 1),
    ("register_file_cs_pct", ["tpc__sm_rf_registers_allocated_shader_cs" + PEAK], 1),
    ("register_file_ps_pct", ["tpc__sm_rf_registers_allocated_shader_ps" + PEAK], 1),
    ("register_file_vtg_pct", ["tpc__sm_rf_registers_allocated_shader_vtg" + PEAK], 1),
    ("register_file_3d_pct", ["tpc__sm_rf_registers_allocated_shader_3d" + PEAK], 1),
    ("registers_per_thread", ["tpc__average_registers_per_thread.ratio"], 1),
    ("registers_per_thread_3d", ["tpc__average_registers_per_thread_shader_3d.ratio"], 1),
    ("registers_per_thread_cs", ["tpc__average_registers_per_thread_shader_cs.ratio"], 1),
    ("registers_per_thread_ps", ["tpc__average_registers_per_thread_shader_ps.ratio"], 1),
    ("registers_per_thread_vtg", ["tpc__average_registers_per_thread_shader_vtg.ratio"], 1),
    ("warps_launched", ["sm__warps_launched.sum"], 1),
    ("groups_launched", ["gr__ctas_launched.sum"], 1),
    ("groups_launched_pct", ["gr__ctas_launched" + PEAK], 1),
    ("groups_active_pct", ["tpc__ctas_active" + PEAK], 1),
    ("sharedmem_bytes_per_group", ["tpc__average_sharedmem_bytes_per_cta.ratio"], 1),
    ("tram_bytes_per_warp", ["tpc__average_tram_bytes_per_warp.ratio"], 1),
    ("isbe_bytes_per_warp", ["tpc__average_isbe_bytes_per_warp.ratio"], 1),
    ("warp_latency_cycles", ["smsp__average_warp_latency.ratio"], 1),
    ("inst_executed", ["sm__inst_executed.sum"], 1),
    ("l1_hit_rate", ["l1tex__t_sector_hit_rate.ratio"], 1),
    ("l2_hit_rate", ["lts__average_t_sector_hit_rate.ratio", "lts__average_t_sector_hit_rate_realtime.ratio"], 1),
    ("dram_read_mb", ["dram__bytes_op_read.sum"], 2**-20),
    ("dram_write_mb", ["dram__bytes_op_write.sum"], 2**-20),
    ("rays", ["rtcore__rays.sum"], 1),
]
# And its columns that are one value over another, times a factor. A pair of shader cores' texture unit cuts two
# stores out of its memory beside its cache: one for the compute groups' shared memory and the outputs of the stages
# before the pixel shader (ISBE), one for the pixel shader's inputs (TRAM). How full each is, in percent, and how
# many KiB the cache and each store have (all three are cut anew as the work changes).
STORE = "tpc__l1tex_sram_bytes_mem_untagged_data_"
OVER = [
    ("shared_store_full_pct", STORE + "shared_allocated.sum", STORE + "shared_realtime.sum", 100),
    ("tram_full_pct", STORE + "tram_allocated.sum", STORE + "tram_realtime.sum", 100),
    ("l1_cache_kb", "tpc__l1tex_sram_bytes_mem_tagged_realtime.sum", "tpc__cycles_elapsed.sum", 2**-10),
    ("shared_store_kb", STORE + "shared_realtime.sum", "tpc__cycles_elapsed.sum", 2**-10),
    ("tram_kb", STORE + "tram_realtime.sum", "tpc__cycles_elapsed.sum", 2**-10),
]


def names_in(data, at):
    """A list of names in a capture's file from `at`, and where the list ends."""
    (count,) = struct.unpack_from("<I", data, at)
    at, names = at + 4, []
    for _ in range(count):
        (size,) = struct.unpack_from("<H", data, at)
        names.append(bytes(data[at + 2 : at + 2 + size]).decode("utf-8", "replace"))
        at += 2 + size
    return names, at


def read_ranges(path):
    """A capture's file: the values' names, what the capture says of itself and of each of its parts (the frame and
    its passes, then the draws; a capture of the first kind, LARPRNG1, is one part of every depth), and each range's
    names (the frame's, the pass's, the draw's) with its values."""
    data = opened(path)
    kind = bytes(data[:8])
    if kind not in (b"LARPRNG1", b"LARPRNG2"):
        sys.exit(f"{path}: not a range capture")
    values, at = names_in(data, 8)
    left_out, at = names_in(data, at)
    passes, count = struct.unpack_from("<II", data, at)
    at, size, parts, ranges, left = at + 8, 4 * len(values), [], [], 0
    if kind == b"LARPRNG1":
        parts, count = [{"least": 1, "depths": count, "why": ""}], 1
    try:
        for n in range(count):
            if kind == b"LARPRNG2":
                least, depths, length = struct.unpack_from("<HHH", data, at)
                parts.append({"least": least, "depths": depths, "why": bytes(data[at + 6 : at + 6 + length]).decode("utf-8", "replace")})
                at += 6 + length
                if parts[n]["why"]:
                    continue
                parts[n]["session_mb"], parts[n]["behind"] = struct.unpack_from("<II", data, at)
                at += 8
            part = parts[n]
            # (Until all of it is read: the game may have ended while the file was written.)
            part["cut"] = True
            part["first_frame"], part["ranges_dropped"], part["mark_bytes_dropped"], frames = struct.unpack_from("<QIQI", data, at)
            part["begun"] = list(struct.unpack_from(f"<{frames}I", data, at + 24))
            at += 24 + 4 * frames
            (left,) = struct.unpack_from("<I", data, at)
            part["ranges"], at = left, at + 4
            while left:
                names, to = [], at + 1
                for _ in range(data[at]):
                    (length,) = struct.unpack_from("<H", data, to)
                    names.append(bytes(data[to + 2 : to + 2 + length]).decode("utf-8", "replace"))
                    to += 2 + length
                if to + size > len(data):
                    raise IndexError
                # (A part has the ranges of its depths; the library may list the ones above them, with no values.)
                if len(names) >= part["least"]:
                    row = array("f")
                    row.frombytes(data[to : to + size])
                    ranges.append((tuple(names), row))
                at, left = to + size, left - 1
            part["cut"] = False
    except (IndexError, struct.error):
        pass
    return {
        "path": str(path),
        "values": values,
        "left_out": left_out,
        "config_passes": passes,
        "parts": parts,
        "parts_cut": count - len(parts),
        "first_frame": parts[0].get("first_frame", 0) if parts else 0,
        "ranges": ranges,
        "ranges_cut": left,
    }


def shaped(capture):
    """Per range its row: the card's time, how near its peak each unit ran and which was nearest, how full the shader
    cores were and what their warps waited for."""
    place = {name: at for at, name in enumerate(capture["values"])}
    units = {}
    for name, at in place.items():
        unit, found, rest = name.partition("__throughput")
        if found and rest.endswith(PEAK) and "internal_activity" not in rest:
            units.setdefault(unit, []).append(at)
    stalls = {name[len(STALLED[0]) : -len(STALLED[1])]: at for name, at in place.items() if name.startswith(STALLED[0]) and name.endswith(STALLED[1])}
    # (A reason with a pipe's name behind it is a part of the reason without it, and "selected" is the warp that
    # was given the turn: neither is a wait of its own.)
    waits_for = [r for r in stalls if r != "selected" and not any(r.startswith(other + "_") for other in stalls)]
    held = {}
    for name, at in place.items():
        for head, tail in HELD:
            if name.startswith(head) and name.endswith(tail):
                held[name[len(head) : -len(tail)].replace("shader_", "").replace("_allocation", "")] = at
    # (A stage's value without a reason is the sum of its reasons', and "vtg" the sum of the stages before the pixel
    # shader: neither is a limiter of its own.)
    holds = [h for h in held if h != "vtg" and not any(other.startswith(h + "_reason_") for other in held)]
    # The warps each stage started in a range. A stage that started none was not held up in it, and the compute
    # stage's counts run on while the drawing stages have the shader cores (to a third or more of a pass that has no
    # dispatch in it): they say something only where compute started most of the warps.
    started = {stage: place.get(f"sm__warps_launched_shader_{stage}.sum") for stage in ("cs", "ps", "vs", "gs", "tcs", "tes")}
    shape = [(column, next((place[n] for n in names if n in place), None), by) for column, names, by in SHAPE]
    over = [(column, place.get(top), place.get(bottom), by) for column, top, bottom, by in OVER]
    time = place["gpu__time_duration.sum"]
    rows = []
    for names, v in capture["ranges"]:
        known = lambda at: at is not None and not math.isnan(v[at])
        row = {
            "range": "/".join(names[1:]) or names[0],
            "depth": len(names),
            "pass": names[1] if len(names) > 1 else "",
            "draw": names[2] if len(names) > 2 else "",
            "kind": kind_of(names[1]) if len(names) > 1 else "",
            "gpu_ms": v[time] / 1e6,
        }
        near = {unit: max(v[at] for at in ats if known(at)) for unit, ats in units.items() if any(known(at) for at in ats)}
        row["limiter"] = max(near, key=near.get) if near else ""
        row["limiter_pct"] = near[row["limiter"]] if near else ""
        row["under_peak"] = int(bool(near) and row["limiter_pct"] < 60.0)
        row.update({unit + "_pct": near.get(unit, "") for unit in sorted(units)})
        row.update({column: (v[at] * by if known(at) else "") for column, at, by in shape})
        row.update({column: (v[top] / v[bottom] * by if known(top) and known(bottom) and v[bottom] > 0 else "") for column, top, bottom, by in over})
        waits = sorted(((v[stalls[r]], r) for r in waits_for if known(stalls[r])), reverse=True)
        for n in range(3):
            row[f"wait_{n + 1}"], row[f"wait_{n + 1}_share"] = (waits[n][1], waits[n][0]) if n < len(waits) else ("", "")
        launched = {stage: v[at] for stage, at in started.items() if known(at) and v[at] > 0}
        ran = set(launched)
        if 2 * launched.get("cs", 0) < sum(launched.values()):
            ran.discard("cs")
        if ran - {"cs", "ps"}:
            ran.add("vtg")
        row["stages"] = " ".join(sorted(ran))
        row.update({"warps_launched_" + stage: launched.get(stage, 0) for stage in ("cs", "ps", "vs")})
        most = sorted(((v[held[h]], h) for h in holds if h.split("_")[0] in ran and known(held[h])), reverse=True)
        for n in range(2):
            row[f"held_{n + 1}"], row[f"held_{n + 1}_pct"] = (most[n][1].replace("_reason", ""), most[n][0]) if n < len(most) and most[n][0] >= 0.5 else ("", "")
        row.update({"stalled_" + r: (v[at] if known(at) else "") for r, at in sorted(stalls.items())})
        row.update({"held_" + h.replace("_reason", ""): (v[at] if known(at) else "") for h, at in sorted(held.items())})
        rows.append(row)
    return rows


def timed_of(capture):
    """Per pass its time and how often it ran per frame by its timestamps, where the session's passes' file lies
    beside the capture: what the passes take in frames no capture slows. Each is the median of its seconds' means
    over the twelve seconds before the capture began, since the capture's start stalls the card in one or two."""
    base = capture["path"].split(".ranges-")[0]
    if not Path(base + ".gpu.bin").exists():
        return {}
    session = read(base)
    began = next((f["t_s"] for f in session["frames"] if f["frame"] >= capture["first_frame"]), 0.0)
    seconds = [s for s in session["seconds"] if began - 12.0 <= s["t_s"] - 1.0 and s["t_s"] <= began]
    of = {}
    for at, second in enumerate(seconds):
        for p, (_, ran, ms, _) in second["passes"].items():
            times, runs = of.setdefault(session["names"].get(p, f"#{p}"), ([0.0] * len(seconds), [0.0] * len(seconds)))
            times[at] += ms / max(second["frames"], 1)
            runs[at] += ran / max(second["frames"], 1)
    return {name: (percentile(times, 0.5), percentile(runs, 0.5)) for name, (times, runs) in of.items()}


def text(value, form):
    return format(value, form) if value != "" else "-"


def print_ranges(rows):
    print(f"{'pass':<40} {'ms':>7} {'alone':>7} {'runs':>6}  {'nearest its peak':<12} {'SM':>5} {'warps':>6} {'thr/warp':>8}  {'new warps held up by':<34} warps waited for")
    for r in rows[:60]:
        waits = ", ".join(f"{r[f'wait_{n}']} {r[f'wait_{n}_share']:.0%}" for n in (1, 2, 3) if r[f"wait_{n}"])
        held = ", ".join(f"{r[f'held_{n}'].replace('_', ' ')} {r[f'held_{n}_pct']:.0f}%" for n in (1, 2) if r[f"held_{n}"])
        limiter = f"{r['limiter']} {text(r['limiter_pct'], '.0f')}%"
        print(f"{r['range'][:40]:<40} {text(r['timestamps_ms'], '7.3f'):>7} {r['gpu_ms']:7.3f} {text(r['runs_per_frame'], '6.1f'):>6}  {limiter:<12} {text(r.get('sm_active_pct', ''), '.0f'):>4}% {text(r['warps_active_pct'], '.0f'):>5}% {text(r['threads_per_warp'], '.1f'):>8}  {held:<34} {waits}")


def laid_out(capture):
    """A capture's rows: the frame's; the passes' by what each costs a frame (its timestamps' time; alone, for a pass
    the capture saw and the frames before it did not or with no passes' file, its range's); the draws' in their
    passes' order; and the passes' times by their timestamps."""
    rows = shaped(capture)
    timed = timed_of(capture)
    frame = next((r for r in rows if r["depth"] == 1), None)
    if frame is None:
        sys.exit(f"{capture['path']}: no range of a frame in it")
    frame["timestamps_ms"], frame["runs_per_frame"] = (sum(ms for ms, _ in timed.values()), 1.0) if timed else ("", "")
    passes = [r for r in rows if r["depth"] == 2]
    for r in passes:
        r["timestamps_ms"], r["runs_per_frame"] = timed.get(r["pass"], ("", ""))
    passes.sort(key=lambda r: -(r["timestamps_ms"] if r["timestamps_ms"] != "" else r["gpu_ms"]))
    order = {r["pass"]: n for n, r in enumerate(passes)}
    draws = sorted((r for r in rows if r["depth"] == 3), key=lambda r: (order.get(r["pass"], len(order)), int(r["draw"][1:]) if r["draw"][1:].isdigit() else 0))
    in_draws = {}
    for r in draws:
        in_draws[r["pass"]] = in_draws.get(r["pass"], 0.0) + r["gpu_ms"]
    for r in passes:
        r["draws_ms"] = in_draws.get(r["pass"], "")
    return frame, passes, draws, timed


def parts_of(capture):
    """What a capture says of each of its parts, and the same as lines."""
    parts, lines = [], []
    for part in capture["parts"]:
        depths = [part["least"], part["least"] + part["depths"] - 1]
        what = " and ".join(["the frame", "its passes", "the draws"][depths[0] - 1 : depths[1]])
        if part["why"] or "begun" not in part:
            parts.append({"depths": depths, "not_taken_because": part["why"] or "the file ends before it"})
            lines.append(f"{what}: not taken: {parts[-1]['not_taken_because']}")
            continue
        begun = sorted(part["begun"])
        parts.append(
            {
                "depths": depths,
                "frames": len(begun),
                "first_frame": part["first_frame"],
                "ranges_begun_per_frame": {"least": begun[0] if begun else 0, "median": percentile(begun, 0.5), "most": begun[-1] if begun else 0},
                "ranges_dropped": part["ranges_dropped"],
                "mark_bytes_dropped": part["mark_bytes_dropped"],
                "session_mb": part.get("session_mb", ""),
                "passes_the_card_was_behind_at_most": part.get("behind", ""),
                "ranges_in_the_file": part["ranges"],
                "cut_off": part["cut"],
            }
        )
        line = f"{what}: {len(begun)} frames from frame {part['first_frame']}, which began {begun[0] if begun else 0} to {begun[-1] if begun else 0} ranges each; {part['ranges_dropped']} ranges and {part['mark_bytes_dropped']} bytes of marks dropped"
        if "session_mb" in part:
            line += f"; the library's session took {part['session_mb']} MiB, and the card was {part['behind']} passes behind at most"
        lines.append(line)
    return parts, lines


def ranges(path):
    capture = read_ranges(path)
    frame, passes, draws, timed = laid_out(capture)
    parts, lines = parts_of(capture)
    out = {
        "capture": capture["path"],
        "values": len(capture["values"]),
        "metrics_the_profiler_takes_in_no_pass": capture["left_out"],
        "passes_of_the_counters": capture["config_passes"],
        "parts": parts,
        "first_frame": capture["first_frame"],
        "ranges": {"frame": 1, "passes": len(passes), "draws": len(draws)},
        "ranges_cut_off_the_file": capture["ranges_cut"],
        "frame_gpu_ms": frame["gpu_ms"],
        "passes_gpu_ms": sum(r["gpu_ms"] for r in passes),
        "draws_gpu_ms": sum(r["gpu_ms"] for r in draws),
        "by_kind_gpu_ms": {kind: sum(r["gpu_ms"] for r in passes if r["kind"] == kind) for kind in KINDS},
        "passes_timestamps_ms": sum(ms for ms, _ in timed.values()),
        "by_kind_timestamps_ms": {kind: sum(ms for name, (ms, _) in timed.items() if kind_of(name) == kind) for kind in KINDS},
        "passes_with_every_unit_under_60_pct": {"passes": sum(r["under_peak"] for r in passes), "gpu_ms": sum(r["gpu_ms"] for r in passes if r["under_peak"]), "timestamps_ms": sum(r["timestamps_ms"] for r in passes if r["under_peak"] and r["timestamps_ms"] != "")},
        "frame": frame,
        "passes": passes,
    }
    base = str(path)[: -len(".bin")] if str(path).endswith(".bin") else str(path)
    write_csv(base + ".passes.csv", [frame] + passes)
    write_csv(base + ".draws.csv", draws)
    with open(base + ".values.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["range", "depth"] + capture["values"])
        for names, v in capture["ranges"]:
            writer.writerow(["/".join(names), len(names)] + ["" if math.isnan(x) else f"{x:.7g}" for x in v])
    Path(base + ".summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{capture['path']}: {out['values']} values of {len(passes)} passes and {len(draws)} draws; {len(capture['left_out'])} metrics not taken")
    for line in lines:
        print("  " + line)
    if capture["ranges_cut"] or capture["parts_cut"]:
        print(f"the file ends early: {capture['ranges_cut']} ranges of the part it ends in are missing (the game was closed while the capture was written)")
    print(f"the frame {frame['gpu_ms']:.3f} ms as one range; its passes each alone {out['passes_gpu_ms']:.3f} ms" + (f", by their timestamps before the capture {out['passes_timestamps_ms']:.3f} ms" if timed else "") + f"; their draws each alone {out['draws_gpu_ms']:.3f} ms")
    kinds = out["by_kind_timestamps_ms"] if timed else out["by_kind_gpu_ms"]
    print("by whose work, ms: " + ", ".join(f"{k} {v:.3f}" for k, v in kinds.items()))
    under = out["passes_with_every_unit_under_60_pct"]
    print(f"every unit under 60% of its peak in {under['passes']} of {len(passes)} passes: " + (f"{under['timestamps_ms']:.3f} of {out['passes_timestamps_ms']:.3f} ms\n" if timed else f"{under['gpu_ms']:.3f} of {out['passes_gpu_ms']:.3f} ms\n"))
    print_ranges([frame] + passes)
    print("\nms: the pass's time per frame by its timestamps, in the seconds before the capture. alone: its ranges' time. The card")
    print("finishes a range before it starts the next, so that time is how long the work takes with nothing beside it: the same as")
    print("the timestamps' for a pass of a few long runs, several times it for a pass of many short ones, whose draws the card")
    print("otherwise overlaps. The percentages are of the range's time: of the unit's peak, and of the cycles a new warp was held up.")
    print("A long pass with every unit far under its peak is where the card is wasted.")


# What holds a stage's new warps up, as the occupancy's tables and lines call it: the column of `shaped` it is in,
# what the warp waits for (none: the library gives a stage's sum with no reason), and the kind of limit it is.
LIMITS = {
    "cs": [
        ("cs_register", "registers", "registers"),
        ("cs_shmem", "its group's shared memory", "the compute groups' shared memory"),
        ("cs_warp", "a warp's place", "warps' places"),
        ("cs_cta", "a group's place", "the compute groups' places"),
        ("cs_barrier", "a barrier of its group's", "the compute groups' barriers"),
    ],
    "ps": [
        ("ps_register", "registers", "registers"),
        ("ps_warp", "a warp's place", "warps' places"),
        ("ps_ooo_warp_completion", "the pixel warps before it, which end in order", "the order pixel warps end in"),
        ("ps_tram", "the store of its inputs (TRAM)", "the pixel shader's inputs (TRAM)"),
        ("ps_tram_fill", "the filling of the store of its inputs (TRAM)", "the pixel shader's inputs (TRAM)"),
    ],
    "vtg": [
        ("vtg_isbe", "the store of its outputs (ISBE)", "the vertex stages' outputs (ISBE)"),
        ("vs", None, "the vertex stages, no reason given"),
        ("gs", None, "the vertex stages, no reason given"),
        ("tcs", None, "the vertex stages, no reason given"),
        ("tes", None, "the vertex stages, no reason given"),
    ],
}
STAGES = {"cs": "compute", "ps": "pixel", "vtg": "vertex"}
# A new warp held up in this share of the time the shader cores work limits the occupancy; in this share, it is named.
LIMITING, NAMED = 25.0, 10.0
# A pass with this share of the warps in flight that a core can hold of its work is at what the core can hold.
AT = 0.75
# A count of the compute stage's waits is believed where what it names is this full, in percent, while the cores work.
BACKED = 50.0
# How many of a capture's passes the occupancy's file has.
LONGEST = 25


def peaks_of(capture):
    """What a shader core holds, from the frame's sums, their percentages of the peak and the cores' cycles: warps,
    registers and compute groups (the last two are counted per pair of cores). None for one the capture has not."""
    place = {name: at for at, name in enumerate(capture["values"])}
    frame = next((v for names, v in capture["ranges"] if len(names) == 1), None)

    def held(name):
        ats = [place.get(n) for n in (name + ".sum", name + PEAK, "sm__cycles_elapsed.sum")]
        if frame is None or any(at is None or math.isnan(frame[at]) or frame[at] <= 0 for at in ats):
            return None
        total, pct, cycles = (frame[at] for at in ats)
        return total / (pct / 100 * cycles)

    return held("sm__warps_active"), held("tpc__sm_rf_registers_allocated"), held("tpc__ctas_active")


def at_work(r, slots):
    """A range's shader cores while they have a warp at all, since a pass of many short runs is mostly the waits
    between its ranges: what a percent of the range's time is of that time, the warps in flight in a core, how full
    its register file is, and the warps that fit a core whose file is full of this range's. None: no shader ran."""
    busy, warps, file = r["sm_active_pct"], r["warps_active_pct"], r["register_file_pct"]
    if not r["warps_launched"] or "" in (busy, warps) or busy <= 0:
        return None
    # (Over 100 where the frames the capture took the range's values in differed.)
    busy = min(busy, 100.0)
    share = lambda pct: min(100.0 * pct / busy, 100.0) if pct != "" else 0.0
    fit = min(slots * warps / file, slots) if file not in ("", 0) else slots
    return share, share(warps) * slots / 100, share(file), fit


def limit_of(r, slots, places):
    """What limits a pass's occupancy: the kind of limit, and a line. A shader core has place for `slots` warps and
    for `places` compute groups."""
    work = at_work(r, slots)
    if work is None:
        return "no shader runs in it", "no shader runs in it: the shader cores are not what it takes its time on"
    share, full, filled, fit = work
    busy, stages = min(r["sm_active_pct"], 100.0), r["stages"].split()
    store, tram, groups = share(r["shared_store_full_pct"]), share(r["tram_full_pct"]), share(r["groups_active_pct"])
    whole = "pass" if r["depth"] > 1 else "frame"
    count = lambda v: format(v, ".0f") if v != "" else "?"

    # The warps a core can hold of this pass's work: as many as it has places for, as its register file takes and, of
    # compute groups, as the groups it has places for are. The ones within a tenth of the least are what is tight.
    per_group = r["warps_launched_cs"] / r["groups_launched"] if "cs" in stages and r["groups_launched"] else 0.0
    caps = {"warps' places": slots, "registers": slots * r["warps_active_pct"] / r["register_file_pct"] if r["register_file_pct"] else math.inf}
    if places and per_group:
        caps["the compute groups' places"] = places * per_group
    room = min(caps.values())
    tight = [name for name, cap in caps.items() if cap <= 1.1 * room]

    # The compute stage's counts are high in passes that cannot be waiting for what they name (a dozen warps in
    # empty cores "wait for registers"), so each is believed only where what it names is half full while the cores
    # work, and a barrier only where a twentieth of the warps in flight wait at one.
    at_barrier = r.get("stalled_barrier", "") or 0.0
    backed = {
        "cs_register": (filled, f"the register file is {filled:.0f}% full"),
        "cs_warp": (100 * full / slots, f"{full:.1f} of {slots:.0f} warps are in flight"),
        "cs_shmem": (store if r["sharedmem_bytes_per_group"] else 0.0, f"the store it is in is {store:.0f}% full"),
        "cs_cta": (groups, f"{groups:.0f}% of the groups' places are taken"),
        "cs_barrier": (100.0 if at_barrier >= 0.05 else 0.0, f"{at_barrier:.1%} of the warps in flight are at one"),
    }
    held, doubted = [], []
    for stage in (s for s in LIMITS if s in stages):
        for column, words, kind in LIMITS[stage]:
            pct = r.get("held_" + column, "")
            if pct != "" and share(pct) >= NAMED:
                (held if backed.get(column, (100.0,))[0] >= BACKED else doubted).append((share(pct), pct, stage, column, words, kind))
    # (A core's places and its registers run out together where the registers allow as many warps as it has places.)
    first = "_warp" if "warps' places" in tight else "_register"
    held.sort(key=lambda h: (-h[0], not h[3].endswith(first), h[3]))
    doubted.sort(key=lambda h: (-h[0], not h[3].endswith("_register"), h[3]))

    def registers(stage):
        if stage == "cs":
            return f"{count(r['registers_per_thread_cs'])} registers a thread"
        own = f"{count(r['registers_per_thread_ps'])} by the pixel shader's own counter" if "ps" in stages else f"{count(r['registers_per_thread_vtg'])} by the vertex stages' own counter"
        return f"{count(r['registers_per_thread_3d'])} registers a thread by the register file ({own})"

    def waits(h):
        line = f"a new {STAGES[h[2]]} warp waited for {h[4] or 'something the library does not name'} in {h[1]:.0f}% of the {whole}, {h[0]:.0f}% of the time the cores worked"
        if h[3] == "cs_warp" and per_group >= 4:
            return line + f" (its groups are {per_group:.0f} warps each, and a group starts when a core has place for all of them)"
        size, of, level = {
            "cs_shmem": (r["sharedmem_bytes_per_group"], "group", store),
            "ps_tram": (r["tram_bytes_per_warp"], "warp", tram),
            "ps_tram_fill": (r["tram_bytes_per_warp"], "warp", tram),
            "vtg_isbe": (r["isbe_bytes_per_warp"], "warp", store),
        }.get(h[3], ("", "", 0.0))
        return line + (f" ({size:.0f} bytes a {of}; the store is {level:.0f}% full while the cores work)" if size != "" else "")

    main = "cs" if "cs" in stages else "ps"
    also = lambda rest: ("; also held up by " + ", ".join(f"{h[4] or 'something the library does not name'} ({STAGES[h[2]]}) {h[0]:.0f}%" for h in rest[:3])) if rest else ""
    thin = False
    if full >= AT * room:
        if "warps' places" in tight:
            kind, line = "full", f"full: {full:.1f} of {slots:.0f} warps are in flight while the cores work"
            if "registers" in tight:
                # (Then a wait for a place and one for registers are one wait.)
                line += f", and at {registers(main)} they fill the register file to {filled:.0f}%"
                held = [h for h in held if not h[3].endswith("_register") or not any(o[3] == h[2] + "_warp" for o in held)]
        else:
            kind, why = " and ".join(tight), []
            if "registers" in tight:
                why.append(f"{registers(main)} let {fit:.0f} of {slots:.0f} warps fit a shader core")
            if "the compute groups' places" in tight:
                why.append(f"a core has places for {places:.0f} compute groups, here of {per_group:.1f} warps each" + ("" if "registers" in tight else f", so for {places * per_group:.0f} warps"))
            line = f"{kind}: " + ", and ".join(why) + f": {full:.1f} are in flight while the cores work"
        line += ("; " + waits(held[0]) + also(held[1:])) if held else "; no wait of a new warp's is counted in a tenth of that time"
    elif held and held[0][0] >= LIMITING:
        top, kind = held[0], held[0][5]
        if top[3].endswith("_register"):
            line = f"registers, at times: {registers(top[2])} let {fit:.0f} of {slots:.0f} warps fit a shader core, and {full:.1f} are in flight while the cores work; {waits(top)}{also(held[1:])}"
        else:
            line = f"{kind}: {waits(top)}{also(held[1:])}; {full:.1f} warps are in flight while the cores work"
            if room < 0.9 * slots:
                line += f", of the {room:.0f} that " + " and ".join(tight) + " let fit a core"
    else:
        thin = True
        named = f"at most by {held[0][4] or 'something the library does not name'} ({STAGES[held[0][2]]}) in {held[0][0]:.0f}% of the time the cores worked" if held else "by nothing in a tenth of the time the cores worked"
        line = f"not the shader cores' resources: new warps were held up {named}. The cores had no warp at all in {100 - busy:.0f}% of the {whole} and {full:.1f} of {slots:.0f} when they had"
        if r["warps_launched"] < 1000 and r["warp_latency_cycles"] != "" and r["warp_latency_cycles"] > 100000:
            kind = "few warps that run long"
            line += f": it starts {r['warps_launched']:.0f} warps and each stays {r['warp_latency_cycles'] / 1e6:.2f} million cycles, so its time is how long its few threads run"
        elif r["warps_launched_ps"] and r["threads_per_warp_ps_covered"] != "" and r["threads_per_warp_ps_covered"] < 24:
            kind = "work that reaches the cores thinly"
            line += f": the work reaches them slowly and thinly, {r['threads_per_warp_ps_covered']:.0f} covered pixels in a pixel warp of 32"
        else:
            kind = "work that reaches the cores thinly"
            line += ": the work reaches them slowly"
        if room < 0.9 * slots:
            line += f"; were it there, {' and '.join(tight)} would let {room:.0f} of {slots:.0f} warps fit a core" + (f": {registers(main)}" if "registers" in tight else "")
    if thin and doubted and doubted[0][0] >= LIMITING:
        d = doubted[0]
        level, state = backed[d[3]]
        line += f"; the library counts a wait for {d[4]} in {d[1]:.0f}% of the {whole}, which " + ("can hold at times at most" if level >= BACKED / 2 else "cannot be") + f": {state} while the cores work"
    # (Neither can be fuller than the share of the cycles the cores have a warp in.)
    if r["sm_active_pct"] > 105 or max(r["warps_active_pct"], r["register_file_pct"] or 0.0) > 1.05 * r["sm_active_pct"]:
        line += " (its values do not fit each other: the frames the capture took them in differed)"
    if r["wait_1"]:
        line += f"; warps in flight waited mostly for {r['wait_1']} ({r['wait_1_share']:.0%})"
    return kind, line


def occupancy(path):
    capture = read_ranges(path)
    frame, passes, _, timed = laid_out(capture)
    slots, registers, places = peaks_of(capture)
    if slots is None or registers is None:
        sys.exit(f"{path}: the frame's range has not the values that give a shader core's size")
    rows = [frame] + passes[:LONGEST]
    limits = [limit_of(r, slots, places) for r in passes]
    num = lambda v, form=".1f": format(v, form) if v != "" else "-"
    pct = lambda v: num(v) + "%" if v != "" else "-"
    out = ["# Occupancy of the shader cores, pass by pass", ""]
    out.append(f"From `{Path(capture['path']).name}` (`python -I tools/gpuprof.py occupancy`): the frame and its {min(LONGEST, len(passes))} longest passes of {len(passes)}, by " + ("the card's time per frame in the seconds before the capture (timestamps)." if timed else "their ranges' time."))
    out.append(f"A shader core (SM) of this card has place for {slots:.0f} warps" + (f" and {places:.0f} compute groups" if places else "") + f", and {registers:.0f} registers, by the frame's own sums: {slots:.0f} warps of 32 threads fit while a thread has {registers / slots / 32:.1f} registers or fewer" + (f", and compute groups of one warp fill {places:.0f} of the {slots:.0f} places at most." if places else "."))
    out += ["", "The capture:", ""] + ["- " + line for line in parts_of(capture)[1]]

    out += ["", "## What limits each pass's occupancy", ""]
    work = at_work(frame, slots)
    if work is not None:
        _, full, filled, fit = work
        waits = ", ".join(f"{frame[f'wait_{n}']} ({frame[f'wait_{n}_share']:.0%})" for n in (1, 2, 3) if frame[f"wait_{n}"])
        out.append(f"The frame: a shader core had a warp in {min(frame['sm_active_pct'], 100.0):.0f}% of it, and then {full:.1f} of {slots:.0f} warps in flight and its register file {filled:.0f}% full, at {num(frame['registers_per_thread'], '.0f')} registers a thread over all its passes, by which {fit:.0f} of {slots:.0f} warps fit. Warps in flight waited mostly for {waits}. What held new warps up is told pass by pass: the frame's sums mix its passes, and the compute stage's counts run on under the drawing passes.")
        out.append("")
    out += [f"{n + 1}. `{r['range']}` ({num(r['timestamps_ms'] if timed else r['gpu_ms'], '.3f')} ms): {limits[n][1]}." for n, r in enumerate(rows[1:])]

    out += ["", "## In sum", ""]
    by = {}
    for r, (kind, _) in zip(passes, limits):
        ms = r["timestamps_ms"] if timed else r["gpu_ms"]
        if ms != "":
            total = by.setdefault(kind, [0, 0.0])
            total[0], total[1] = total[0] + 1, total[1] + ms
    out.append("All the frame's passes by what limits their occupancy, and " + ("what they take of a frame by their timestamps:" if timed else "their ranges' time:"))
    out += ["", "| the occupancy's limit | passes | ms |", "|---|---:|---:|"]
    out += [f"| {kind} | {count} | {ms:.3f} |" for kind, (count, ms) in sorted(by.items(), key=lambda item: -item[1][1])]
    out.append(f"| all | {sum(count for count, _ in by.values())} | {sum(ms for _, ms in by.values()):.3f} |")

    out += ["", "## How full the shader cores are", ""]
    out.append("| # | pass | ms | alone | runs | SM busy | warps | cs | ps | vtg | reg file | cs | ps | vtg | 3d | in flight | file then | fit |")
    out.append("|---:|---|" + "---:|" * 16)
    for n, r in enumerate(rows):
        work = at_work(r, slots)
        cells = [str(n) if n else "", f"`{r['range']}`", num(r["timestamps_ms"], ".3f"), num(r["gpu_ms"], ".3f"), num(r["runs_per_frame"])]
        cells += [pct(r[c]) for c in ("sm_active_pct", "warps_active_pct", "warps_cs_pct", "warps_ps_pct", "warps_vtg_pct", "register_file_pct", "register_file_cs_pct", "register_file_ps_pct", "register_file_vtg_pct", "register_file_3d_pct")]
        cells += [format(work[1], ".1f"), format(work[2], ".0f") + "%", format(work[3], ".0f")] if work else ["-", "-", "-"]
        out.append("| " + " | ".join(cells) + " |")

    out += ["", "## Registers, threads, groups and stores", ""]
    out.append("| # | pass | reg/thread | cs | ps | vtg | 3d | thr/warp | cs | ps | covered | vs | warps started | cycles a warp stays | groups started | of the peak rate | groups' places | shared memory, bytes a group | TRAM, bytes a warp | ISBE, bytes a warp | shared store full | TRAM full | cache / shared store / TRAM, KiB |")
    out.append("|---:|---|" + "---:|" * 21)
    for n, r in enumerate(rows):
        cells = [str(n) if n else "", f"`{r['range']}`"]
        cells += [num(r[c]) for c in ("registers_per_thread", "registers_per_thread_cs", "registers_per_thread_ps", "registers_per_thread_vtg", "registers_per_thread_3d", "threads_per_warp", "threads_per_warp_cs", "threads_per_warp_ps", "threads_per_warp_ps_covered", "threads_per_warp_vs")]
        cells += [num(r["warps_launched"], ",.0f"), num(r["warp_latency_cycles"], ",.0f"), num(r["groups_launched"], ",.0f"), pct(r["groups_launched_pct"]), pct(r["groups_active_pct"])]
        cells += [num(r[c], ",.0f") for c in ("sharedmem_bytes_per_group", "tram_bytes_per_warp", "isbe_bytes_per_warp")]
        cells += [pct(r["shared_store_full_pct"]), pct(r["tram_full_pct"]), " / ".join(num(r[c], ".0f") for c in ("l1_cache_kb", "shared_store_kb", "tram_kb"))]
        out.append("| " + " | ".join(cells) + " |")

    out += ["", "## What held new warps up, and what warps in flight waited for", ""]
    out.append("| # | pass | cs register | shmem | warp | cta | barrier | ps register | warp | order | tram | tram fill | vtg isbe | vs | warps in flight waited for |")
    out.append("|---:|---|" + "---:|" * 12 + "---|")
    for n, r in enumerate(rows):
        stages = r["stages"].split()
        cells = [str(n) if n else "", f"`{r['range']}`"]
        cells += [num(r.get("held_" + column, ""), ".0f") if stage in stages else "-" for stage in LIMITS for column, _, _ in LIMITS[stage] if column not in ("gs", "tcs", "tes")]
        waits = sorted(((r[c], c[len("stalled_") :]) for c in r if c.startswith("stalled_") and r[c] != "" and c != "stalled_selected" and not c.endswith(("_pipe_l1tex", "_pipe_mio"))), reverse=True)
        cells.append(", ".join(f"{name} {share:.0%}" for share, name in waits[:5] if share >= 0.005))
        out.append("| " + " | ".join(cells) + " |")

    out += ["", "## How to read it", ""]
    out += [
        "- ms: the pass's time per frame by its timestamps, in the seconds before the capture. alone: its ranges' time in the capture, where the card finishes a range before it starts the next: a pass of many short runs is several times longer so, and most of that is the waits. runs: how often it began per frame.",
        "- SM busy: the share of the pass's cycles a shader core had a warp at all (`sm__cycles_active`). warps: `sm__warps_active`, percent of the peak; cs, ps, vtg: `tpc__warps_active_shader_*`, the same by stage. reg file: `tpc__sm_rf_registers_allocated`, the share of the register file taken, and `tpc__sm_rf_registers_allocated_shader_*`, the same by stage. All are of the range's whole time, its waits too.",
        "- in flight, file then: the warps in a core and how full its register file is while the cores work: warps and reg file over SM busy. fit: the warps a core holds when its register file is full of this pass's warps (warps over reg file, times the peak).",
        "- reg/thread: `tpc__average_registers_per_thread` and `..._shader_*`. The ps and vtg counters read a quarter of what the register file shows for the drawing stages (3d, which with cs adds up to the whole): fit and the lines go by the file.",
        "- thr/warp: the threads a warp starts with, of 32 (`sm__average_threads_launched_per_warp` and `..._shader_*`, `tpc__average_threads_launched_per_warp_shader_ps`); covered: those of a pixel warp that are pixels of the triangle, the others being the helpers of their quads.",
        "- warps started, groups started: `sm__warps_launched`, `gr__ctas_launched`, in the one frame each was counted in, and the groups' as a percent of the peak rate. cycles a warp stays: `smsp__average_warp_latency`. groups' places: `tpc__ctas_active`, percent of the peak, of the range's whole time.",
        "- The stores: a pair of shader cores' texture unit cuts two stores out of its 256 KiB beside its cache, anew as the work changes: one for the compute groups' shared memory and the vertex stages' outputs (ISBE), one for the pixel shader's inputs (TRAM). How full each is (`tpc__l1tex_sram_bytes_mem_untagged_data_*_allocated` over `..._realtime`), of the range's whole time, and the three sizes.",
        "- What held new warps up: `tpc__warp_launch_cycles_stalled_shader_*_reason_*` and `tpc__pe2sm_*_cycles_stalled`, the percent of the pass's cycles a new warp of the stage waited for that (a cycle counts for every reason it waited for). A stage that started no warps has `-`, and so has compute where the drawing stages started most of the warps: its counts run on under them.",
        "- Warps in flight waited for: `smsp__warp_issue_stalled_*_per_warp_active`, the share of the warps in flight that waited for it. long_scoreboard: a texture or memory read; short_scoreboard: another memory operation; wait: a fixed latency; not_selected: its turn (each quarter of a core issues one instruction a cycle); no_instruction: the fetch of its code; tex_throttle, lg_throttle, mio_throttle: a place in a queue of the texture or memory units; barrier: its group's other warps.",
        f"- The lines. A core can hold as many of a pass's warps as it has places for, as its register file takes (fit) and, of compute groups, as the groups it has places for are; what is within a tenth of the least of these is tight. A pass with {AT:.0%} of that in flight while the cores work is at it: full, or at its registers, or at its groups' places. A pass below it is limited by what held a new warp up in {LIMITING:.0f}% or more of the time the cores worked (the percent of the pass over SM busy), and what did in {NAMED:.0f}% or more is named. Otherwise the cores are not what holds the pass up: the work reaches them too slowly to fill them.",
        f"- The compute stage's counts are not all believed. They are high in passes that cannot be waiting for what they name: a dozen warps in empty cores are counted as waiting for registers and for a warp's place nearly all the pass, and every compute pass as waiting for shared memory and a barrier in a tenth of it, the ones with neither too. So a compute count stands in a line only where what it names is {BACKED:.0f}% full or more while the cores work (the register file, the warps' places, the shared store, the groups' places), a barrier only where a twentieth of the warps in flight wait at one; a count left out for that is told where it would have been the limit.",
        "- A value is from one frame of the capture's and another from another, so a pass that does not repeat from frame to frame has values that do not fit each other; its line says so.",
    ]
    base = str(path)[: -len(".bin")] if str(path).endswith(".bin") else str(path)
    Path(base + ".occupancy.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def ranges_compare(base_path, new_path):
    captures = [read_ranges(p) for p in (base_path, new_path)]
    base, new = ({r["range"]: r for r in shaped(c) if r["depth"] <= 2} for c in captures)
    rows = []
    for name in sorted(set(base) | set(new)):
        a, b = base.get(name, {}), new.get(name, {})
        row = {"range": name, "base_ms": a.get("gpu_ms", 0.0), "new_ms": b.get("gpu_ms", 0.0)}
        row["delta_ms"] = row["new_ms"] - row["base_ms"]
        for key in dict.fromkeys(list(a) + list(b)):
            if key not in ("range", "depth", "pass", "draw", "kind", "gpu_ms"):
                row["base_" + key], row["new_" + key] = a.get(key, ""), b.get(key, "")
        rows.append(row)
    rows.sort(key=lambda r: -abs(r["delta_ms"]))
    print(f"{'pass':<44} {'base':>8} {'new':>8} {'delta':>8}  nearest its peak             SM              warps")
    for r in rows[:50]:
        pair = lambda key, form: f"{text(r.get('base_' + key, ''), form)} -> {text(r.get('new_' + key, ''), form)}"
        limiter = f"{r.get('base_limiter', '') or '-'} {text(r.get('base_limiter_pct', ''), '.0f')} -> {r.get('new_limiter', '') or '-'} {text(r.get('new_limiter_pct', ''), '.0f')}"
        print(f"{r['range'][:44]:<44} {r['base_ms']:8.3f} {r['new_ms']:8.3f} {r['delta_ms']:+8.3f}  {limiter:<28} {pair('sm_active_pct', '.0f'):<15} {pair('warps_active_pct', '.0f')}")
    # The frame value by value.
    frames = [next(({n: x for n, x in zip(c["values"], v)} for names, v in c["ranges"] if len(names) == 1), {}) for c in captures]
    values = [{"value": n, "base": frames[0][n], "new": frames[1][n], "delta": frames[1][n] - frames[0][n]} for n in frames[0] if n in frames[1] and not math.isnan(frames[0][n]) and not math.isnan(frames[1][n])]
    out = str(new_path)[: -len(".bin")] if str(new_path).endswith(".bin") else str(new_path)
    Path(out + ".compare.json").write_text(json.dumps({"base": str(base_path), "new": str(new_path), "ranges": rows, "frame_values": values}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    commands = {
        "merge": (merge, 1),
        "diff": (diff, 2),
        "trace": (trace, 3),
        "summary": (summary, 1),
        "compare": (compare, 2),
        "late": (late, 1),
        "counters": (counters, 1),
        "counters-compare": (counters_compare, 2),
        "ranges": (ranges, 1),
        "occupancy": (occupancy, 1),
        "ranges-compare": (ranges_compare, 2),
    }
    if len(sys.argv) < 2 or sys.argv[1] not in commands or len(sys.argv) != 2 + commands[sys.argv[1]][1]:
        sys.exit(__doc__)
    commands[sys.argv[1]][0](*sys.argv[2:])
