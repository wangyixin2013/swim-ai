"""Test a new clip using a fixed camera or a textured strip of stationary scenery.
Select a waist box and, for moving cameras, a region that stays on the pool background."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .background import refreshed_pool
from .export import save
from .motion import calculate
from .paths import new_run
from .tracking import co, lk, sam, seed
from .video import pick, read


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)

    parser.add_argument("--method", choices=["both", "ai", "opencv"], default="opencv")
    parser.add_argument(
        "--fixed", action="store_true", help="Stationary camera, no pan correction"
    )
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--smooth", type=float, default=0.45)
    parser.add_argument("--boxes", type=Path, help="Reuse selections from boxes.json")
    args = parser.parse_args(argv)
    if not (
        0 <= args.start
        and 0 < args.seconds <= 60
        and 1 <= args.fps <= 120
        and args.smooth > 0
    ):
        parser.error("Check interval, fps and smoothing settings.")
    path = args.video
    if not path.is_file():
        parser.error(f"Video does not exist: {path}")
    print("Reading", path, flush=True)
    frames, t = read(path, args)
    H, W = frames.shape[1:3]
    print(
        f"{len(t)} frames at {1 / (t[1] - t[0]):.2f} fps, interval {t[0]:.2f} to {t[-1]:.2f} s, {W} x {H}"
    )
    out = new_run("analyze")
    out.mkdir(parents=True)
    if args.boxes:
        boxes = json.loads(args.boxes.read_text())
    else:
        boxes = {}
        if args.method != "opencv" and not args.no_sam:
            boxes["swimmer"] = pick(frames[0], "1 - Entire swimmer")
        boxes["torso"] = pick(
            frames[0], "2 - Tight box around textured waist or swimsuit"
        )
        if not args.fixed:
            boxes["band"] = pick(
                frames[0],
                "Pool background strip - different features can pass through it",
            )
    if not args.fixed and "band" not in boxes:
        parser.error("Use a boxes.json created by run_pan.py with a background band.")
    if "torso" not in boxes or (
        args.method != "opencv" and not args.no_sam and "swimmer" not in boxes
    ):
        parser.error("Missing torso or swimmer selection in boxes.json")
    for x, y, w, h in boxes.values():
        if min(x, y) < 0 or min(w, h) < 5 or x + w > W or y + h > H:
            raise ValueError("Invalid selection for this resolution.")
    (out / "boxes.json").write_text(json.dumps(boxes, indent=2))
    (out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    mask = None
    if args.method != "opencv":
        import torch

        device = "cuda" if not args.cpu and torch.cuda.is_available() else "cpu"
        print("AI device:", device, flush=True)
        if not args.no_sam:
            print("Segmenting first frame with SAM 2.1 Tiny...", flush=True)
            mask = sam(frames[0], boxes["swimmer"], device)
    torso = seed(frames[0], boxes["torso"], mask)
    n = len(torso)
    pts = torso
    if not args.fixed:
        pool, valid = refreshed_pool(frames, boxes["band"])
        hits = (valid[1:] & valid[:-1]).sum(axis=1)
        print(f"Pool motion found on {(hits > 0).sum()}/{len(hits)} frame pairs.")
        if not hits.any():
            print(
                "No consistent background. Try a wider textured region or another clip. No speed reported."
            )
            print("Selections saved in", out)
            return 2
    preview = frames[0].copy()
    if mask is not None:
        preview[mask] = preview[mask] * 0.65 + np.array([50, 75, 0])
    for k, p in enumerate(pts):
        cv2.circle(
            preview,
            tuple(p.astype(int)),
            2,
            (160, 255, 75) if k < n else (40, 200, 255),
            -1,
        )
    if not args.fixed:
        x, y, w, h = boxes["band"]
        cv2.rectangle(preview, (x, y), (x + w, y + h), (60, 201, 255), 2)
    cv2.imwrite(str(out / "initial_points.png"), preview)
    print("Results:", out, flush=True)

    def emit(key, title, tr, vis):
        if not args.fixed:
            tr = np.concatenate((tr, pool), axis=1)
            vis = np.concatenate((vis, valid), axis=1)
        vis = vis.copy()
        vis &= (
            (tr[:, :, 0] >= 0)
            & (tr[:, :, 0] < W)
            & (tr[:, :, 1] >= 0)
            & (tr[:, :, 1] < H)
        )
        data = calculate(t, tr, vis, n, args.smooth)
        good = np.isfinite(data["speed_px_s"]).sum()
        print(f"{title}: {good}/{len(t)} speed samples usable", flush=True)
        if not np.isfinite(data["relative_percent"]).any():
            print("Relative curve withheld due to gaps or insufficient travel.")
        try:
            save(out / key, frames, tr, vis, n, data, title)
        except ValueError as exc:
            if good:
                raise
            print(exc)
        return good

    successes = []
    if args.method != "ai":
        lt, lv = lk(frames, pts)
        successes.append(emit("opencv", "OpenCV LK", lt, lv))
    if args.method != "opencv":
        print("Running CoTracker3 offline...", flush=True)
        ct, cv = co(frames, pts, device)
        successes.append(emit("cotracker", "CoTracker3", ct, cv))
    if not any(successes):
        print("No usable speeds. Review initial_points.png and velocity.csv.")
        return 2
    print("Review tracking.mp4 before interpreting any curve.")
    return 0
