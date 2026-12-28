"""Local tile matching test for the portrait clip. Uses saved CoTracker tracks."""

if __name__ == "__main__":
    print("Starting tile test...", flush=True)
import csv, sys, json, datetime
from collections import Counter
from pathlib import Path
from argparse import Namespace
import cv2
import numpy as np
from run_pan import read
from motion import calculate
from export import save

ROOT = Path(__file__).resolve().parent


def match(a, b, x, y, r, sx, sy):
    h, w = a.shape
    left, top = max(0, x - r - sx), max(0, y - r - sy)
    patch = a[y - r : y + r + 1, x - r : x + r + 1]
    area = b[top : y + r + sy + 1, left : x + r + sx + 1]
    if patch.std() < 3:
        return None
    scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(scores)
    if peak < 0.55:
        return None
    scores[max(0, v - 4) : v + 5, max(0, u - 4) : u + 5] = -1
    if peak - scores.max() < 0.035:
        return None
    return (left + u + r, top + v + r)


def pair(a, b):
    h, w = a.shape
    r = max(6, round(w * 0.055))
    sx, sy = max(12, round(w * 0.055)), round(h * 0.075)
    pairs = []
    stats = Counter()
    for y in range(int(0.16 * h), int(0.93 * h), 2 * r):
        for x in np.linspace(r + 1, int(0.26 * w) - r, 3, dtype=int):
            stats["tested"] += 1
            q = match(a, b, x, y, r, sx, sy)
            if q is None:
                continue
            stats["distinct"] += 1
            p = match(b, a, *q, r, sx, sy)
            if p is None or np.hypot(p[0] - x, p[1] - y) > 2.5:
                continue
            stats["roundtrip"] += 1
            pairs.append(((x, y), q))
    if len(pairs) < 4:
        return None, stats, "too few reversible matches"
    z = np.array(pairs, dtype=np.float32)
    d = z[:, 1] - z[:, 0]
    votes = np.linalg.norm(d[:, None] - d[None, :], axis=2) <= 3.5
    subset = z[votes[votes.sum(1).argmax()]]
    stats["agree"] = len(subset)
    if len(subset) < max(4, 0.55 * len(z)):
        return None, stats, "conflicting motion"
    if np.ptp(subset[:, 0, 1]) < 0.22 * h:
        return None, stats, "matches clustered"
    subset = subset[np.argsort(subset[:, 0, 1])]
    return (
        subset[np.linspace(0, len(subset) - 1, min(8, len(subset)), dtype=int)],
        stats,
        "accepted",
    )


def locate(opts):
    if len(sys.argv) > 1:
        return Path(sys.argv[1].strip('"'))
    if opts.video and Path(opts.video).is_file():
        return Path(opts.video)
    files = sorted(
        f
        for f in (ROOT / "input").glob("*")
        if f.suffix.lower() in {".mov", ".mp4", ".avi", ".mkv", ".webm", ".m4v"}
    )
    for i, f in enumerate(files, 1):
        print(i, f.name)
    if len(files) == 1:
        return files[0]
    ans = (
        input("Enter original clip number or paste its full path here: ")
        .strip()
        .strip('"')
    )
    if ans.isdigit() and 1 <= int(ans) <= len(files):
        return files[int(ans) - 1]
    return Path(ans)


def main():
    src = ROOT / "results" / "20261226_024421_428497"
    opts = Namespace(**json.loads((src / "settings.json").read_text()))
    path = locate(opts)
    print("Reading", path, flush=True)
    if not path.is_file():
        sys.exit("Video missing. Pass the full path after tile_test.py")
    frames, t = read(path, opts)
    first = cv2.imread(str(src / "initial_points.png"))
    old = np.genfromtxt(src / "cotracker" / "velocity.csv", delimiter=",", names=True)
    if (
        first is None
        or first.shape != frames[0].shape
        or len(t) != len(old)
        or not np.allclose(t, old["seconds"], atol=1e-5)
        or np.mean(cv2.absdiff(first, frames[0]).max(2) < 10) < 0.45
    ):
        sys.exit(
            "Video check failed. Use the original clip and saved initial_points.png."
        )
    with np.load(src / "cotracker" / "points.npz", allow_pickle=False) as data:
        n = int(data["torso_count"].item())
        xy = np.zeros((len(t), n + 24, 2), np.float32)
        seen = np.zeros(xy.shape[:2], bool)
        xy[:, :n] = data["xy"][:, :n]
        seen[:, :n] = data["visible"][:, :n]
    out = src / ("tiles_" + datetime.datetime.now().strftime("%H%M%S_%f"))
    out.mkdir()
    print("Saving to", out, flush=True)
    reasons = Counter()
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    with (out / "diagnostics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        keys = ["tested", "distinct", "roundtrip", "agree"]
        writer.writerow(["seconds", *keys, "status"])
        for i, (a, b) in enumerate(zip(gray, gray[1:])):
            z, counts, status = pair(a, b)
            reasons[status] += 1
            writer.writerow([t[i + 1], *[counts[k] for k in keys], status])
            if z is not None:
                start = n + 8 * (i % 3)
                xy[i : i + 2, start : start + len(z)] = z.transpose(1, 0, 2)
                seen[i : i + 2, start : start + len(z)] = True
            if (i + 1) % 15 == 0:
                print("Pairs checked:", i + 1, flush=True)
    print("Tile matching:", dict(reasons))
    result = calculate(t, xy, seen, n, opts.smooth)
    print(
        "Usable background pairs:",
        np.isfinite(result["reference_dx"][1:]).sum(),
        "of",
        len(t) - 1,
    )
    print("Speed samples:", np.isfinite(result["speed_px_s"]).sum(), "of", len(t))
    try:
        save(out, frames, xy, seen, n, result, "CoTracker + tiles")
    except ValueError:
        if np.isfinite(result["speed_px_s"]).any():
            raise
        print("No usable speed. See diagnostics.csv.")
        return
    print("Inspect tracking.mp4 for drift. This is an image-plane estimate only.")


if __name__ == "__main__":
    main()
