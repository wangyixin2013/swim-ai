"""Bounded OpenCV analysis for a single camera view, with normalized selections."""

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
