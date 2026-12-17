"""Reads the pass profiler's files (perf-<date>-<time>.gpu.bin, crates/larp-gpu/src/gpuprof.rs).

  python -I tools/gpuprof.py summary <session.gpu.bin>
      The session's passes by the card's time, and the card's busy and idle time per frame.
      Writes <session>.gpu.frames.csv, <session>.gpu.passes.csv and <session>.gpu.summary.json beside it.
  python -I tools/gpuprof.py compare <base.gpu.bin> <new.gpu.bin>
      Pass by pass, where the card's time changed between two sessions. Writes <new>.gpu.compare.json.
  python -I tools/gpuprof.py late <session.gpu.bin>
      The late frames: which passes took more than their session mean.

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


if __name__ == "__main__":
    commands = {"summary": (summary, 1), "compare": (compare, 2), "late": (late, 1)}
    if len(sys.argv) < 2 or sys.argv[1] not in commands or len(sys.argv) != 2 + commands[sys.argv[1]][1]:
        sys.exit(__doc__)
    commands[sys.argv[1]][0](*sys.argv[2:])
