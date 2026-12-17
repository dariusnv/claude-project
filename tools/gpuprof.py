"""Reads the profiler's files: the passes' (perf-<date>-<time>.gpu.bin, crates/larp-gpu/src/gpuprof.rs) and the
card's counters' (perf-<date>-<time>.hw.bin, crates/larp-gpu/src/nvperf.rs).

  python -I tools/gpuprof.py summary <session.gpu.bin>
      The session's passes by the card's time, and the card's busy and idle time per frame.
      Writes <session>.gpu.frames.csv, <session>.gpu.passes.csv and <session>.gpu.summary.json beside it.
  python -I tools/gpuprof.py compare <base.gpu.bin> <new.gpu.bin>
      Pass by pass, where the card's time changed between two sessions. Writes <new>.gpu.compare.json.
  python -I tools/gpuprof.py late <session.gpu.bin>
      The late frames: which passes took more than their session mean.
  python -I tools/gpuprof.py counters <session.hw.bin>
      The card's units by how near their peak they ran (the unit nearest it limits the card), what the card
      worked on, and every value sampled. Writes <session>.hw.values.csv and <session>.hw.summary.json, and,
      where the session's .gpu.bin is beside it, <session>.hw.frames.csv: the headline per frame.
  python -I tools/gpuprof.py counters-compare <base.hw.bin> <new.hw.bin>
      Value by value, where the card's counters changed between two sessions. Writes <new>.hw.compare.json.

Times are ms. A pass's time per frame is its time over all the session's frames, the ones it did not run in too.
"""

import csv
import json
import math
import struct
import sys
from pathlib import Path

NAME, FRAME, SECOND, LATE = 1, 2, 3, 4


def read(path):
    data = Path(path).read_bytes()
    if data[:8] != b"LARPGPU1":
        sys.exit(f"{path}: not a pass profiler file")
    session = {"path": str(path), "frequency": struct.unpack_from("<Q", data, 8)[0], "names": {}, "frames": [], "seconds": [], "late": []}
    at = 16
    while at + 5 <= len(data):
        kind, size = struct.unpack_from("<BI", data, at)
        at += 5
        body = data[at : at + size]
        if len(body) < size:
            break  # the session ended in the middle of a record
        at += size
        if kind == NAME:
            session["names"][struct.unpack_from("<I", body)[0]] = body[4:].decode("utf-8", "replace")
        elif kind == FRAME:
            index, t, frame, whole, ran, total, lists, lost = struct.unpack("<IdffffHH", body)
            session["frames"].append({"frame": index, "t_s": t, "frame_ms": frame, "gpu_whole_ms": whole, "gpu_ran_ms": ran, "gpu_sum_ms": total, "lists": lists, "lost": lost})
        elif kind == SECOND:
            t, frames = struct.unpack_from("<dI", body)
            passes = {p: (f, r, ms, most) for p, f, r, ms, most in struct.iter_unpack("<IIIff", body[12:])}
            session["seconds"].append({"t_s": t, "frames": frames, "passes": passes})
        elif kind == LATE:
            passes = {p: (r, ms) for p, r, ms in struct.iter_unpack("<IIf", body[4:])}
            session["late"].append({"frame": struct.unpack_from("<I", body)[0], "passes": passes})
    return session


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
    for second in session["seconds"]:
        for p, (ran_in, ranges, ms, most) in second["passes"].items():
            name = session["names"].get(p, f"#{p}")
            o = out.setdefault(name, {"ms": 0.0, "ranges": 0, "ran_in": 0, "most_ms": 0.0, "per_second": {}})
            o["ms"] += ms
            o["ranges"] += ranges
            o["ran_in"] += ran_in
            o["most_ms"] = max(o["most_ms"], most)
            o["per_second"][second["t_s"]] = ms / max(second["frames"], 1)
    rows = []
    for name, o in out.items():
        # Seconds it did not run in count as zero.
        seconds = [o["per_second"].get(s["t_s"], 0.0) for s in session["seconds"]]
        mean = o["ms"] / max(frames, 1)
        var = sum((v - mean) ** 2 for v in seconds) / max(len(seconds) - 1, 1)
        rows.append(
            {
                "pass": name,
                "kind": kind_of(name),
                "ms_per_frame": mean,
                "p50_second": percentile(seconds, 0.5),
                "p99_second": percentile(seconds, 0.99),
                "most_in_a_frame_ms": o["most_ms"],
                "ranges_per_frame": o["ranges"] / max(frames, 1),
                "frames_ran_in": o["ran_in"] / max(frames, 1),
                "sd_second": math.sqrt(var),
                "seconds": len(seconds),
            }
        )
    rows.sort(key=lambda r: -r["ms_per_frame"])
    return rows, frames


def card_of(session):
    """The card's time per frame over the session."""
    f = session["frames"]
    n = max(len(f), 1)
    mean = lambda key: sum(x[key] for x in f) / n
    idle = [x["gpu_whole_ms"] - x["gpu_ran_ms"] for x in f]
    return {
        "frames": len(f),
        "frame_ms": mean("frame_ms"),
        "gpu_whole_ms": mean("gpu_whole_ms"),
        "gpu_ran_ms": mean("gpu_ran_ms"),
        "gpu_idle_in_frame_ms": sum(idle) / n,
        "gpu_idle_in_frame_p99_ms": percentile(idle, 0.99),
        "gpu_two_queues_at_once_ms": mean("gpu_sum_ms") - mean("gpu_ran_ms"),
        "gpu_ran_share_of_frame": mean("gpu_ran_ms") / max(mean("frame_ms"), 1e-9),
        "lists_per_frame": mean("lists"),
        "blocks_lost": sum(x["lost"] for x in f),
    }


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def beside(path, ending):
    path = str(path)
    return (path[: -len(".gpu.bin")] if path.endswith(".gpu.bin") else path) + ending


def summary(path):
    session = read(path)
    rows, frames = passes_of(session)
    card = card_of(session)
    by_kind = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0.0) + r["ms_per_frame"]
    frames_csv = [dict(x, gpu_idle_ms=x["gpu_whole_ms"] - x["gpu_ran_ms"], gpu_overlap_ms=x["gpu_sum_ms"] - x["gpu_ran_ms"]) for x in session["frames"]]
    write_csv(beside(path, ".gpu.frames.csv"), frames_csv)
    write_csv(beside(path, ".gpu.passes.csv"), rows)
    Path(beside(path, ".gpu.summary.json")).write_text(json.dumps({"card": card, "by_kind_ms_per_frame": by_kind, "passes": rows, "late_frames": len(session["late"])}, indent=1), encoding="utf-8")
    print(f"{path}: {card['frames']} frames, {frames} in whole seconds, {len(rows)} passes, {len(session['late'])} late frames")
    print(
        f"per frame: frame {card['frame_ms']:.2f} ms; card ran lists {card['gpu_ran_ms']:.2f} ms ({card['gpu_ran_share_of_frame']:.0%} of the frame), "
        f"idle between a frame's lists {card['gpu_idle_in_frame_ms']:.2f} ms (p99 {card['gpu_idle_in_frame_p99_ms']:.2f}), two queues at once {card['gpu_two_queues_at_once_ms']:.2f} ms"
    )
    print("by whose work, ms per frame: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(by_kind.items())))
    print(f"{'pass':<56} {'ms/frame':>9} {'share':>6} {'p99 s':>7} {'most':>7} {'ranges':>7}")
    total = sum(r["ms_per_frame"] for r in rows) or 1.0
    for r in rows[:40]:
        print(f"{r['pass'][:56]:<56} {r['ms_per_frame']:9.3f} {r['ms_per_frame'] / total:6.1%} {r['p99_second']:7.3f} {r['most_in_a_frame_ms']:7.3f} {r['ranges_per_frame']:7.1f}")


def compare(base_path, new_path):
    (base, _), (new, _) = passes_of(read(base_path)), passes_of(read(new_path))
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
                "ranges_base": a["ranges_per_frame"] if a else 0.0,
                "ranges_new": b["ranges_per_frame"] if b else 0.0,
            }
        )
    rows.sort(key=lambda r: -abs(r["delta_ms"]))
    card = {"base": card_of(read(base_path)), "new": card_of(read(new_path))}
    Path(beside(new_path, ".gpu.compare.json")).write_text(json.dumps({"base": str(base_path), "new": str(new_path), "card": card, "passes": rows}, indent=1), encoding="utf-8")
    for key in ("frame_ms", "gpu_ran_ms", "gpu_idle_in_frame_ms", "gpu_two_queues_at_once_ms"):
        print(f"{key:<28} {card['base'][key]:8.3f} -> {card['new'][key]:8.3f}  ({card['new'][key] - card['base'][key]:+.3f})")
    print(f"total of passes              {sum(r['base_ms'] for r in rows):8.3f} -> {sum(r['new_ms'] for r in rows):8.3f}")
    print(f"{'pass':<56} {'base':>8} {'new':>8} {'delta':>8} {'%':>7} {'t':>6}  ranges")
    for r in rows[:40]:
        pct = f"{r['delta_pct']:+.1f}" if r["delta_pct"] is not None else "new"
        t = f"{r['t']:+.1f}" if r["t"] is not None else "-"
        print(f"{r['pass'][:56]:<56} {r['base_ms']:8.3f} {r['new_ms']:8.3f} {r['delta_ms']:+8.3f} {pct:>7} {t:>6}  {r['ranges_base']:.1f} -> {r['ranges_new']:.1f}")
    print("(|t| under 3 is within the sessions' own second-to-second spread; play differs between sessions, so read shares and repeat)")


def late(path):
    session = read(path)
    rows, _ = passes_of(session)
    mean = {r["pass"]: r["ms_per_frame"] for r in rows}
    frames = {f["frame"]: f for f in session["frames"]}
    for l in session["late"]:
        f = frames.get(l["frame"], {})
        print(f"frame {l['frame']} at {f.get('t_s', 0):.2f} s: {f.get('frame_ms', 0):.1f} ms, card ran {f.get('gpu_ran_ms', 0):.1f} ms, idle between lists {f.get('gpu_whole_ms', 0) - f.get('gpu_ran_ms', 0):.1f} ms")
        over = sorted(((ms - mean.get(session["names"].get(p, f"#{p}"), 0.0), session["names"].get(p, f"#{p}"), ms) for p, (_, ms) in l["passes"].items()), reverse=True)
        for delta, name, ms in over[:6]:
            if delta > 0.05:
                print(f"    {name[:56]:<56} {ms:7.2f} ms ({delta:+.2f} over its mean)")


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


def read_counters(path):
    """The session's samples per turn: (start, end, values) on the card's clock (ns)."""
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
    return session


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


def counters(path):
    session = read_counters(path)
    out, head = counters_summary(session)
    rows = values_of(session)
    print(f"{out['samples']} samples of the headline every {out['interval_ms']:g} ms; {len(rows)} of {out['values']} values read over {out['turns']} turns\n")
    print(f"{'unit':<32} {'mean':>7} {'p95':>7}   limits the card in")
    for unit, u in sorted(out["units"].items(), key=lambda x: -x[1]["mean_pct_of_peak"]):
        print(f"{unit:<32} {u['mean_pct_of_peak']:6.1f}% {u['p95_pct_of_peak']:6.1f}%   {100 * u['limits_in_share_of_samples']:5.1f}% of samples")
    print("\n(percent of the unit's peak; under 60% everywhere means the card waited or its work was badly shaped)\n")
    for what, mean in out["work"].items():
        print(f"{what:<44} {mean:6.1f}%")
    base = str(path)[: -len(".hw.bin")] if str(path).endswith(".hw.bin") else str(path)
    write_csv(base + ".hw.values.csv", sorted(rows, key=lambda r: r["value"]))
    Path(base + ".hw.summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    # The headline per frame, where the passes' file gives the frames and the clock records place them.
    if Path(base + ".gpu.bin").exists() and session["clock"] and head:
        frames = read(base + ".gpu.bin")["frames"]
        at_s, card_ns = session["clock"][0]
        keys = [k for k in head[0] if k not in ("start", "end", "limiter")]
        per_frame, sample = [], 0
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
            per_frame.append(row)
        write_csv(base + ".hw.frames.csv", per_frame)


def counters_compare(base_path, new_path):
    base, new = ({r["value"]: r for r in values_of(read_counters(p))} for p in (base_path, new_path))
    rows = [{"value": v, "base": base[v]["mean"], "new": new[v]["mean"], "delta": new[v]["mean"] - base[v]["mean"]} for v in base if v in new]
    shares = sorted((r for r in rows if r["value"].endswith(PEAK) or r["value"].endswith(".ratio")), key=lambda r: -abs(r["delta"]))
    print(f"{'value (percent of peak, or a ratio)':<84} {'base':>9} {'new':>9} {'delta':>9}")
    for r in shares[:60]:
        print(f"{r['value'][:84]:<84} {r['base']:9.3f} {r['new']:9.3f} {r['delta']:+9.3f}")
    out = str(new_path)[: -len(".hw.bin")] if str(new_path).endswith(".hw.bin") else str(new_path)
    Path(out + ".hw.compare.json").write_text(json.dumps({"base": str(base_path), "new": str(new_path), "values": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    commands = {"summary": (summary, 1), "compare": (compare, 2), "late": (late, 1), "counters": (counters, 1), "counters-compare": (counters_compare, 2)}
    if len(sys.argv) < 2 or sys.argv[1] not in commands or len(sys.argv) != 2 + commands[sys.argv[1]][1]:
        sys.exit(__doc__)
    commands[sys.argv[1]][0](*sys.argv[2:])
