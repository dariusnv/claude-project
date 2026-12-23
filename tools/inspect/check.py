"""Checks one stop of an inspect flight: python check.py <folder of a stop> [<folder for its pictures>]

Reads the bursts crates/larp-gpu/src/inspect.rs writes, prints one line for each check that found
something (with the place, in pixels), and draws the black and white views with the places boxed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

B = 8  # the pixels of a side of a block: a shadow tile's, and the unit places are found in


def load(d, k, name, size):
    f = d / f"{k}-{name}.raw"
    if not f.exists():
        return None
    w, h = size
    if name == "depth":
        return np.fromfile(f, "<f4").reshape(h, w, 2)[..., 0]
    return np.fromfile(f, "<f2").reshape(h, w, 4).astype("f4")


def lum(c):
    return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722


def log(y):
    return np.log2(np.maximum(np.nan_to_num(y), 1e-4))


def blocks(mask):
    """The share of each block's pixels that are set."""
    h, w = (n // B * B for n in mask.shape)
    return mask[:h, :w].reshape(h // B, B, w // B, B).mean((1, 3))


def places(hot, least):
    """The groups of touching blocks with at least `least` blocks: (blocks, x0, y0, x1, y1), largest first."""
    todo = {tuple(p) for p in np.argwhere(hot)}
    found = []
    while todo:
        stack = [todo.pop()]
        group = []
        while stack:
            y, x = stack.pop()
            group.append((y, x))
            for q in ((y + a, x + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
                if q in todo:
                    todo.remove(q)
                    stack.append(q)
        if len(group) >= least:
            ys, xs = zip(*group)
            found.append((len(group), min(xs) * B, min(ys) * B, max(xs) * B + B, max(ys) * B + B))
    return sorted(found, reverse=True)


def tile_edges(y):
    """Blocks where a brightness step runs along a tile's edge and turns its corner, in a picture smooth beside it."""
    ways = []
    for turned in (False, True):
        z = y.T if turned else y
        z = z[: z.shape[0] // B * B]
        d = z[:, 3:-2] - z[:, 2:-3]
        beside = np.maximum(abs(z[:, 2:-3] - z[:, 1:-4]), abs(z[:, 4:-1] - z[:, 3:-2]))
        d = d.reshape(-1, B, d.shape[1])
        step = abs(d.mean(1))
        s = (step > 0.12) & (step > 4 * beside.reshape(d.shape).mean(1)) & (d.std(1) < 0.5 * step)
        x = np.arange(s.shape[1]) + 3  # the pixel right of the step
        on = np.zeros((s.shape[0], z.shape[1] // B), bool)
        at = x[(x % B == 0) & (x // B < on.shape[1])]
        on[:, at // B] = s[:, at - 3]
        ways.append(on.T if turned else on)
    # A straight edge of the scene can lie on the grid by chance; a staircase along it does not.
    corner = np.zeros_like(ways[0])
    across, down = (np.pad(w, 1) for w in ways)
    for a in range(3):
        for c in range(3):
            corner |= down[a : a + corner.shape[0], c : c + corner.shape[1]] & ways[0]
            corner |= across[a : a + corner.shape[0], c : c + corner.shape[1]] & ways[1]
    return corner


def warp(a, mx, my):
    """`a` read where each pixel was: the nearest pixel, and whether it was on the screen."""
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = np.rint(xx + mx).astype(int), np.rint(yy + my).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return a[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], inside


def camera_motion(depth, now, before):
    """Where each pixel of a still world was a frame ago, less where it is, in pixels, and its distance."""
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w].astype("f4")
    clip = np.stack([(xx + 0.5) / w * 2 - 1, 1 - (yy + 0.5) / h * 2, depth, np.ones_like(depth)], -1)
    to_view = np.linalg.inv(np.array(now["clip"], "f8"))
    view = clip @ to_view.astype("f4")
    view /= view[..., 3:]
    back = np.linalg.inv(np.array(now["view"], "f8")) @ np.array(before["view"], "f8") @ np.array(before["clip"], "f8")
    was = view @ back.astype("f4")
    was = was[..., :2] / was[..., 3:]
    return ((was[..., 0] + 1) / 2 * w - 0.5 - xx, (1 - was[..., 1]) / 2 * h - 0.5 - yy, abs(view[..., 2]))


def check(d, pictures):
    frames = [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))]
    k = len(frames) - 1
    now, before = frames[k], frames[k - 1]
    size, out = now["render"], now["output"]
    found = []

    def report(what, hot, least=3):
        for n, *box in places(hot, least)[:5]:
            found.append((what, n, box))

    names = ["color", "depth", "motion", "diffuse", "specular", "normals", "hit", "specmotion", "opaque", "transparency"]
    now_t = {n: load(d, k, n, size) for n in names}
    for n, a in now_t.items():
        if a is not None:
            bad = ~np.isfinite(a if a.ndim == 2 else a.sum(-1))
            report(f"broken numbers in {n}", blocks(bad) > 0, 1)
            if n in ("color", "hit"):
                report(f"negative {n}", blocks(np.nan_to_num(a if a.ndim == 2 else a[..., :3].min(-1)) < -1e-3) > 0.1)
    outputs = [lum(load(d, i, "output", out)) for i in range(k + 1)]
    report("broken numbers in output", blocks(~np.isfinite(outputs[k])) > 0, 1)
    lit = log(outputs[k])
    views = {"picture": lit}
    if now_t["diffuse"] is None:
        print(f"{d.name}: no Ray Reconstruction guides: only the picture was checked")
    else:
        motion, depth = now_t["motion"], now_t["depth"]
        mx, my = (motion[..., i] * now["scale"][i] for i in (0, 1))
        cx, cy, far = camera_motion(depth, now, before)
        sky = (depth <= 0) | (far > 0.98 * max(now["planes"]))
        still_camera = np.hypot(cx, cy)[~sky].max(initial=0) < 0.3
        moving = np.hypot(mx - cx, my - cy) > 0.5
        moving[sky] = False
        # The albedo has no noise and no light in it: the picture the vectors are held against.
        paint, last = (log(lum(a) + 0.02) for a in (now_t["diffuse"], load(d, k - 1, "diffuse", size)))
        by_vector, inside = warp(last, mx, my)
        by_camera, _ = warp(last, cx, cy)
        off, off_camera, off_still = abs(paint - by_vector), abs(paint - by_camera), abs(paint - last)
        better = np.minimum(off_camera, off_still)
        report("motion vector wrong", blocks(moving & inside & (off > 0.4) & (better < 0.1)) > 0.3)
        # Something else at a place nothing moves near: a model or a level of detail swapped.
        near = np.zeros_like(blocks(moving), bool)
        b = np.pad(blocks(moving) > 0, 2)
        for a in range(5):
            for c in range(5):
                near |= b[a : a + near.shape[0], c : c + near.shape[1]]
        old, _ = warp(camera_motion(load(d, k - 1, "depth", size), before, before)[2], cx, cy)
        swapped = inside & ~sky & (abs(np.log2(far / np.maximum(old, 1e-3))) > 0.15) & (off_camera > 0.3)
        report("popped in or changed detail", (blocks(swapped) > 0.5) & ~near)
        if size == out:
            # The light alone, as far as the picture gives it: the picture over the paint under it.
            light = lit - log(lum(now_t["diffuse"]) + lum(now_t["specular"]) + 0.02)
            views["light and shadow"] = light
            report("square tile edges", tile_edges(light), 4)
        if still_camera and k >= 3:
            a, b_, c, e = (log(o) for o in outputs[k - 3 : k + 1])
            there, back, again = b_ - a, c - b_, e - c
            flips = (abs(there) > 0.4) & (abs(back) > 0.4) & (abs(again) > 0.4) & (there * back < 0) & (back * again < 0)
            if size == out:
                flips &= ~moving
            report("flicker", blocks(flips) > 0.4)
        views["distance and detail"] = -np.log2(np.maximum(far, 0.1))
        views["motion vectors"] = np.log2(np.hypot(mx, my) + 0.02)
        views["motion not the camera's"] = np.log2(np.hypot(mx - cx, my - cy) * ~sky + 0.02)
        views["paint"] = paint
        if now_t["hit"] is not None:
            views["reflection distance"] = -np.log2(np.abs(now_t["hit"][..., 0]) + 0.05)
        views["mirror strength"] = log(lum(now_t["specular"]) + 0.01)
    for what, n, (x0, y0, x1, y1) in found:
        print(f"{d.name}: {what}: {n} blocks in {x0},{y0} - {x1},{y1}")
    if not found:
        print(f"{d.name}: nothing found")
    sheet = Image.new("RGB", (3 * 853, (len(views) + 2) // 3 * 480))
    for i, (name, v) in enumerate(views.items()):
        v = np.nan_to_num(v)
        low, high = np.percentile(v[::4, ::4], (1, 99.5))
        im = Image.fromarray((np.clip((v - low) / max(high - low, 1e-3), 0, 1) * 255).astype("u1")).convert("RGB")
        im.save(pictures / f"{d.name} {name}.png")
        draw = ImageDraw.Draw(im)
        for _, _, box in found:
            draw.rectangle([box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6], outline=(255, 40, 40), width=6)
        im = im.resize((853, 480))
        ImageDraw.Draw(im).text((8, 6), name, fill=(255, 220, 0), stroke_width=2, stroke_fill=(0, 0, 0), font_size=22)
        sheet.paste(im, (i % 3 * 853, i // 3 * 480))
    sheet.save(pictures / f"{d.name}.png")


if __name__ == "__main__":
    stop = Path(sys.argv[1])
    to = Path(sys.argv[2]) if len(sys.argv) > 2 else stop
    to.mkdir(parents=True, exist_ok=True)
    check(stop, to)
