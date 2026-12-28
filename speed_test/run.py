"""StrokeLab: short, single-shot swimming velocity experiments."""

import argparse, datetime, json, os
from pathlib import Path
from trackers import cv2, np, co, lk, sam, seed
from motion import calculate
from export import save

ROOT = Path(__file__).resolve().parent


def read(path, args):
    cap = cv2.VideoCapture(str(path))
    rate = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not 0 < rate < 1000:
        raise ValueError("Cannot open video. Try an H.264 MP4.")
    step = max(1, round(rate / args.fps))
    first = round(args.start * rate)
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames = []
    for i in range(round(args.seconds * rate)):
        if not cap.grab():
            break
        if i % step:
            continue
        ok, im = cap.retrieve()
        if not ok:
            raise ValueError("Video decoding failed.")
        h, w = im.shape[:2]
        scale = min(1, 960 / max(w, h))
        frames.append(
            cv2.resize(
                im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
        )
        if len(frames) >= 120:
            break
    cap.release()
    if len(frames) < 6:
        raise ValueError("Need at least six frames. Check start time and video length.")
    return np.stack(frames), (first + np.arange(len(frames)) * step) / rate


def pick(im, title):
    print(title, "- drag a rectangle and press Enter.", flush=True)
    box = tuple(
        map(int, cv2.selectROI(title, im, showCrosshair=True, fromCenter=False))
    )
    cv2.destroyAllWindows()
    if min(box[2:]) < 5:
        raise ValueError("Selection cancelled or too small.")
    return box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path)
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--method", choices=["both", "ai", "opencv"], default="both")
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
    args = parser.parse_args()
    if not (
        0 <= args.start
        and 0 < args.seconds <= 60
        and 1 <= args.fps <= 120
        and args.smooth > 0
    ):
        parser.error("Check interval, fps and smoothing settings.")
    if args.example:
        path = ROOT / "sample.mp4"
        args.start = 0
    elif args.video:
        path = args.video
    else:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename

        root = tk.Tk()
        root.withdraw()
        file = askopenfilename(title="Choose swim video")
        root.destroy()
        if not file:
            return
        path = Path(file)
    frames, t = read(path, args)
    H, W = frames.shape[1:3]
    print(
        f"{len(t)} frames at {1 / (t[1] - t[0]):.2f} fps, interval {t[0]:.2f} to {t[-1]:.2f} s, {W} x {H}"
    )
    out = ROOT / "results" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    if args.boxes:
        boxes = json.loads(args.boxes.read_text())
    elif args.example:
        boxes = {
            "swimmer": [376, 207, 154, 92],
            "torso": [429, 248, 43, 28],
            "pool": [70, 109, 40, 32],
        }
    else:
        boxes = {}
        if args.method != "opencv" and not args.no_sam:
            boxes["swimmer"] = pick(frames[0], "1 - Entire swimmer")
        boxes["torso"] = pick(
            frames[0], "2 - Tight box around textured waist or swimsuit"
        )
        if not args.fixed:
            boxes["pool"] = pick(
                frames[0], "3 - Stationary pool detail visible for entire shot"
            )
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
    pts = torso if args.fixed else np.vstack([torso, seed(frames[0], boxes["pool"])])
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
    cv2.imwrite(str(out / "initial_points.png"), preview)
    print("Results:", out, flush=True)

    def emit(key, title, tr, vis):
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
            print(exc)

    if args.method != "ai":
        lt, lv = lk(frames, pts)
        emit("opencv", "OpenCV LK", lt, lv)
    if args.method != "opencv":
        print("Running CoTracker3 offline...", flush=True)
        ct, cv = co(frames, pts, device)
        emit("cotracker", "CoTracker3", ct, cv)
        if args.method == "both" and not args.fixed:
            emit(
                "hybrid",
                "LK torso + CoTracker pool",
                np.concatenate((lt[:, :n], ct[:, n:]), axis=1),
                np.concatenate((lv[:, :n], cv[:, n:]), axis=1),
            )
    print("Review tracking.mp4 before interpreting any curve.")


if __name__ == "__main__":
    main()
