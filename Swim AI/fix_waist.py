"""SwimAI Motion update. Run with Python in the original SwimAI folder.
No downloads or dependencies. Only bundled project files are updated.
"""
from pathlib import Path

from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil

import sys



def project():
    for root in (Path(__file__).resolve().parent, Path.cwd()):
        if all((root / name).is_file() for name in
               ("start.bat", "backend/main.py", "frontend/src/main.tsx",
                "vision/strokelab/tracking.py", "database/store.py")):
            return root.resolve()
    raise ValueError("Put this script beside the original start.bat, then try again.")


def digest(data):
    return sha256(data).hexdigest()


def update():
    root = project()
    print("Project:", root)
    changes = {}
    for name, item in PATCH.items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("Unexpected path: " + name)
        old = path.read_bytes() if path.is_file() else None
        if old is not None:
            if digest(old) == item["new"]:
                continue
            if digest(old.replace(b"\r\n", b"\n")) != item["old"]:
                raise ValueError("Local changes detected in " + name + ". No files changed.")
        new=item["source"].encode("utf-8")
        if digest(new) != item["new"]:
            raise ValueError("Incompatible app files. No files changed: " + name)
        changes[name] = (old, new)

    if not changes:
        print("Waist tracking fix is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".motion-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".motion-backup-", dir=root))
        print("Backup:", backup)
        for name, (old, new) in changes.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(new)
            if old is not None:
                saved = backup / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / name, saved)
        (backup / "added.txt").write_text("\n".join(n for n,(old,_) in changes.items() if old is None), encoding="utf-8")
        applied = []
        try:
            for name, (old, new) in changes.items():
                path = root / name
                if (path.read_bytes() if path.exists() else None) != old:
                    raise ValueError("File changed during setup: " + name)
                path.parent.mkdir(parents=True, exist_ok=True)
                (stage / name).replace(path)
                applied.append(name)
                if path.read_bytes() != new:
                    raise OSError("Could not verify " + name)
        except BaseException:
            for name in reversed(applied):
                path = root / name
                if changes[name][0] is None:
                    path.unlink(missing_ok=True)
                else:
                    shutil.copy2(backup / name, path)
            raise
    print("Waist tracking fix installed. Run .\\start.bat and open a saved clip.")


# Plain Python source for the three affected files.
PATCH = {}
PATCH['vision/suit.py'] = {
    'old': None,
    'new': 'd6df0aa909d99dc8fffd24b468b7a38f94ee4b664fe114243d7d1c493c7b41af',
    'source': r'''"""Reacquire a compact, contrasting dark swimsuit when feature tracks disappear."""

import cv2
import numpy as np


def suit_centres(frames, box):
    x, y, w, h = box
    center = np.array([x + w / 2, y + h / 2])
    span = max(w, h)
    # Limit the search near the last observation, avoiding distant pool markings.
    radius = min(max(18, round(0.95 * span)), max(18, round(frames.shape[2] * 0.06)))
    H, W = frames.shape[1:3]
    locations = np.full((len(frames), 2), np.nan)
    misses = 0
    for i, frame in enumerate(frames):
        cx, cy = np.rint(center).astype(int)
        x0, x1 = max(0, cx - radius), min(W, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(H, cy + radius + 1)
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.3).astype(float)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
        area = gray[d2 < radius**2]
        median = np.median(area)
        cut = min(145, median - 20)
        weights = np.maximum(0, cut - gray) * np.exp(-d2 / (2 * (radius * 0.55) ** 2))
        weights[d2 > radius**2] = 0
        if weights.sum() < max(100, 0.38 * radius**2) or np.sum(weights > 4) < max(
            15, 0.015 * radius**2
        ):
            misses += 1
            if misses >= 4:
                break
            continue
        center = np.array([(weights * xx).sum(), (weights * yy).sum()]) / weights.sum()
        locations[i] = center
        misses = 0
    return locations
''',
}
PATCH['vision/strokelab/motion.py'] = {
    'old': '6f4805dfd98b42530b050517278e96daffdd9bd127f8e5da5e61c67f29f5d660',
    'new': '9608dac95a054f7b1bda48053821f128f4b0d41638b1a417432cf2428c2ed7a5',
    'source': r'''"""Estimate apparent planar displacement. Camera model = translation only."""

import numpy as np


def increments(tracks, visible):
    # Same matched points on both frames prevents centroid shifts from visibility changes.
    steps = [np.zeros(2)]
    counts = [int(visible[0].sum())]
    for i in range(1, len(visible)):
        delta = (tracks[i] - tracks[i - 1])[visible[i] & visible[i - 1]]
        if len(delta):
            residual = np.linalg.norm(delta - np.median(delta, axis=0), axis=1)
            delta = delta[residual <= max(2.0, 2.5 * np.median(residual))]
        counts.append(len(delta))
        steps.append(
            np.median(delta, axis=0)
            if len(delta) >= max(4, 0.15 * tracks.shape[1])
            else [np.nan] * 2
        )
    return np.array(steps), np.array(counts)


def calculate(t, tracks, visible, n, window=0.45):
    body, bc = increments(tracks[:, :n], visible[:, :n])
    cam, cc = (
        increments(tracks[:, n:], visible[:, n:])
        if n < tracks.shape[1]
        else (np.zeros_like(body), np.zeros(len(t), int))
    )
    return from_steps(t, body, bc, cam, cc, window)


def from_steps(t, body, bc, cam, cc, window=0.45):
    """Project accepted body and reference increments onto the travel axis."""
    delta = body - cam
    total = np.nansum(delta, axis=0)
    distance = np.linalg.norm(total)
    axis = total / max(distance, 1e-6)
    projected = delta @ axis
    ok = np.isfinite(projected)
    # A missing increment breaks the position series. Never fit across a gap.
    group = np.cumsum(~ok)
    pos = np.nancumsum(projected)
    speed = np.full(len(t), np.nan)
    for i, x in enumerate(t):
        sel = (np.abs(t - x) <= window / 2 + 1e-8) & (group == group[i]) & ok
        if ok[i] and sel.sum() >= 3 and distance >= 10:
            dt = t[sel] - t[sel].mean()
            speed[i] = dt @ pos[sel] / (dt @ dt)
    rel = np.full_like(speed, np.nan)
    if ok.all() and distance >= 10:
        rel = 100 * speed / (distance / (t[-1] - t[0]))
    return {
        "seconds": t,
        "body_dx": body[:, 0],
        "body_dy": body[:, 1],
        "reference_dx": cam[:, 0],
        "reference_dy": cam[:, 1],
        "body_points": bc,
        "reference_points": cc,
        "forward_step_px": projected,
        "speed_px_s": speed,
        "relative_percent": rel,
    }
''',
}
PATCH['vision/velocity.py'] = {
    'old': '1c15dc2202e99c811722b59a64884cae0dfa63ecf42b99594ae693338b022179',
    'new': 'b7cfd0678f2fa6acb245ecc6fae1d1c2f3fed5f1410672741b1f9cfce30f953b',
    'source': r'''"""Bounded OpenCV analysis for a single camera view, with normalized selections."""

from types import SimpleNamespace

import cv2
import numpy as np

from .strokelab.background import refreshed_pool
from .strokelab.motion import calculate, from_steps
from .suit import suit_centres
from .strokelab.tracking import lk, seed
from .strokelab.video import read


def frame_jpeg(path, seconds):
    cap = cv2.VideoCapture(str(path))
    try:
        index = round(seconds * cap.get(cv2.CAP_PROP_FPS))
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError("Cannot seek to this frame.")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("No frame here. Try an earlier start.")
        h, w = frame.shape[:2]
        scale = min(1, 960 / max(w, h))
        frame = cv2.resize(
            frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
        ok, data = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Could not render frame.")
        return data.tobytes()
    finally:
        cap.release()


def rect(box, w, h):
    x, y, bw, bh = box
    if x + bw > 1.000001 or y + bh > 1.000001:
        raise ValueError("Keep the selection inside the image.")
    x0, y0 = round(x * w), round(y * h)
    width, height = round((x + bw) * w) - x0, round((y + bh) * h) - y0
    if min(width, height) < 8:
        raise ValueError("Draw a larger box, at least 8 pixels on each side.")
    return x0, y0, width, height


def analyze(path, settings):
    args = SimpleNamespace(start=settings["start"], seconds=settings["seconds"], fps=15)
    frames, t = read(path, args)
    h, w = frames.shape[1:3]
    waist = rect(settings["torso"], w, h)
    p = seed(frames[0], waist)
    tracks, visible = lk(frames, p)
    n = len(p)
    moving = settings["camera"] == "moving"
    if moving:
        band = rect(settings["band"], w, h)
        pool, valid = refreshed_pool(frames, band)
        tracks = np.concatenate([tracks, pool], axis=1)
        visible = np.concatenate([visible, valid], axis=1)
    x, y = tracks[:, :, 0], tracks[:, :, 1]
    visible &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    data = calculate(t, tracks, visible, n)
    good = int(np.isfinite(data["speed_px_s"]).sum())
    # Retry only when optical flow lost most of the matched waist steps.
    method = "optical flow"
    waist_hits = int(np.isfinite(data["body_dx"][1:]).sum())
    pool_hits = int(np.isfinite(data["reference_dx"][1:]).sum())
    pairs = len(t) - 1
    if moving and pool_hits == 0:
        raise ValueError(
            "No matching pool details. Draw a wide horizontal strip around a visible lane divider or textured pool wall. Avoid the graph and text."
        )
    if waist_hits < 0.65 * pairs:
        centres = suit_centres(frames, waist)
        accepted = np.isfinite(centres).all(axis=1)
        if accepted[0] and accepted.sum() >= max(6, 0.6 * len(t)):
            steps = np.vstack([np.zeros(2), np.diff(centres, axis=0)])
            cam = np.column_stack([data["reference_dx"], data["reference_dy"]])
            trial = from_steps(
                t,
                steps,
                np.isfinite(steps[:, 0]).astype(int),
                cam,
                data["reference_points"],
                window=0.60,
            )
            count = int(np.isfinite(trial["speed_px_s"]).sum())
            if count > good:
                data, good = trial, count
                tracks = centres[:, None, :]
                visible = accepted[:, None]
                n = 1
                method = "dark suit centre"
    if not good:
        if waist_hits < 0.65 * pairs and n != 1:
            raise ValueError(
                f"Lost the waist. Only {waist_hits}/{pairs} frame pairs matched. Use a tight box around a dark swimsuit and try 2 seconds."
            )
        if moving and pool_hits < 0.65 * pairs:
            raise ValueError(
                f"Only {pool_hits}/{pairs} pool matches. Draw a wide strip along the lane divider."
            )
        raise ValueError(
            "No sustained travel direction. Check the camera mode and choose a section with forward travel."
        )
    if good < len(t):
        data["relative_percent"][:] = np.nan
    samples = []
    for i in range(len(t)):
        row = {
            key: round(float(values[i]), 6) if np.isfinite(values[i]) else None
            for key, values in data.items()
        }
        row["points"] = np.round(tracks[i, :n][visible[i, :n]] / [w, h], 5).tolist()
        samples.append(row)
    return dict(
        settings=settings,
        width=w,
        height=h,
        usable=good,
        method=method,
        samples=samples,
    )
''',
}

if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError) as exc:
        sys.exit("Update stopped. " + str(exc))
