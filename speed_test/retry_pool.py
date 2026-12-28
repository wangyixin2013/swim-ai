"""Put next to run_pan.py. Reuse saved CoTracker torso tracks; recompute only pool motion."""

import argparse
import datetime
import json
from pathlib import Path
import numpy as np
import cv2
from run_pan import read, refreshed_pool, pick
from motion import calculate
from export import save

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "result",
        type=Path,
        nargs="?",
        default=ROOT / "results" / "20261226_024421_428497",
    )
    p.add_argument(
        "--pick", action="store_true", help="Select a different area of pool tiles"
    )
    p.add_argument(
        "--video", type=Path, help="Original unedited video from the failed run"
    )
    args = p.parse_args()
    source = args.result
    prev = source / "cotracker"
    if not (prev / "points.npz").exists():
        p.error(
            "Cannot find cotracker/points.npz. Pass the original timestamped results folder as the first argument."
        )
    opts = argparse.Namespace(**json.loads((source / "settings.json").read_text()))
    with np.load(prev / "points.npz", allow_pickle=False) as data:
        n = int(data["torso_count"].item())
        tr = data["xy"][:, :n].copy()
        vis = data["visible"][:, :n].copy()
    old = np.genfromtxt(prev / "velocity.csv", delimiter=",", names=True)
    video = args.video or (Path(opts.video) if opts.video else None)
    if video is None or not video.is_file():
        import tkinter as tk
        from tkinter.filedialog import askopenfilename

        root = tk.Tk()
        root.withdraw()
        f = askopenfilename(title="Select the SAME original video used for this run")
        root.destroy()
        if not f:
            return
        video = Path(f)
    frames, t = read(video, opts)
    H, W = frames.shape[1:3]
    first = cv2.imread(str(source / "initial_points.png"))
    if (
        len(t) != len(tr)
        or len(t) != len(old)
        or not np.allclose(t, old["seconds"], atol=1e-5)
        or (first is not None and first.shape[:2] != (H, W))
    ):
        p.error(
            "Frame size or timeline differs. Select the original video with no edits."
        )
    # Verify the original selection against the saved preview, excluding mask overlays.
    if first is not None:
        dif = np.abs(first.astype(np.int16) - frames[0])
        if np.mean(np.max(dif, axis=2) < 10) < 0.45:
            p.error("The first frame differs from the saved preview. Check your video.")
    if args.pick or source.name != "20261226_024421_428497":
        box = pick(
            frames[0], "Tall strip of tiles - avoid swimmer, text and floating ropes"
        )
    else:
        # Left-hand strip in this portrait clip. Avoid hands at the top.
        box = (1, int(0.23 * H), int(0.26 * W), int(0.74 * H))
    out = source / ("pool_retry_" + datetime.datetime.now().strftime("%H%M%S_%f"))
    out.mkdir()
    x, y, w, h = box
    img = frames[0].copy()
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 201, 255), 2)
    cv2.imwrite(str(out / "region.png"), img)
    pool, valid = refreshed_pool(frames, box)
    xy = np.concatenate((tr, pool), axis=1)
    seen = np.concatenate((vis, valid), axis=1)
    result = calculate(t, xy, seen, n, opts.smooth)
    good = np.isfinite(result["reference_dx"][1:])
    print("Background motion:", good.sum(), "of", len(good), "pairs")
    print("Speed estimates:", np.isfinite(result["speed_px_s"]).sum(), "of", len(t))
    print("Saved to", out)
    try:
        save(out, frames, xy, seen, n, result, "CoTracker torso + tile flow")
    except ValueError as exc:
        print(exc)
    if not np.isfinite(result["relative_percent"]).any():
        print(
            "No full relative curve. If the area is unsuitable try python retry_pool.py --pick"
        )
    if (out / "tracking.mp4").exists():
        print(
            "Verify yellow points stay on tiles and green points follow the waist. An unbroken track can still drift."
        )


if __name__ == "__main__":
    main()
