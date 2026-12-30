"""Automatic image motion for a short, single-swimmer shot. Optional per-frame ViTPose waist mode."""

from pathlib import Path

import cv2
import numpy as np

from .speed_gaps import fill_waist_speeds
from .strokelab.motion import from_steps


def subject(gray, last):
    """Look for a compact patch of contrast, favouring continuity near the last match."""
    h, w = gray.shape
    r = max(5, round(0.036 * max(h, w)))
    field = cv2.blur(gray, (5, 5)).astype(np.float32)
    # Horizontal and vertical markings should not win over a compact feature.
    wide = cv2.blur(field, (4 * r + 1, 4 * r + 1))
    dark = np.maximum(0, wide - field - 12)
    # Flat regions beside a straight edge can look dark when averaged.
    # Reject them and allow local texture on a lighter suit or cap.
    contrast = cv2.absdiff(gray, cv2.blur(gray, (7, 7))).astype(np.float32)
    texture = cv2.blur(contrast, (9, 9))
    dark *= np.minimum(1, texture / 5)
    dark += np.minimum(36, texture) * 0.6
    dark[gray < 10] = 0
    dark[np.mean(dark > 17, axis=1) > 0.32] = 0
    dark[np.mean(texture > 14, axis=1) > 0.6] = 0
    dark[:, np.mean(dark > 17, axis=0) > 0.42] = 0
    score = cv2.blur(dark, (r + 1, r + 1))
    if last is None:
        yy, xx = np.ogrid[:h, :w]
        score *= np.exp(-4 * ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2))
        score[: int(0.1 * h)] = 0
        score[int(0.85 * h) :] = 0
    else:
        xx, yy = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32), sparse=True
        )
        score *= np.maximum(
            0, 1 - ((xx - last[0]) ** 2 + (yy - last[1]) ** 2) / (2.4 * r) ** 2
        )
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    if peak < 4.5:
        return None
    a, b = max(0, x - r), max(0, y - r)
    patch = dark[b : y + r + 1, a : x + r + 1]
    m = cv2.moments(patch)
    if not m["m00"]:
        return None
    return np.array([a + m["m10"] / m["m00"], b + m["m01"] / m["m00"]])


def background(gray):
    """Prefer a textured horizontal lane divider. Otherwise sample the outer scene."""
    h, w = gray.shape
    gradients = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    scores = (gradients > 75).mean(axis=1)
    scores = np.convolve(scores, np.ones(5) / 5, mode="same")
    scores[: max(4, int(0.06 * h))] = 0
    scores[int(0.4 * h) :] = 0
    y = int(np.argmax(scores))
    mask = np.zeros_like(gray)
    if scores[y] > 0.32:
        d = max(10, h // 22)
        mask[max(0, y - d) : y + d, :] = 255
    else:
        mask[: h // 4, :] = 255
        mask[3 * h // 4 :, :] = 255
        mask[:, : w // 10] = 255
        mask[:, 9 * w // 10 :] = 255
    return mask


def camera_step(prev, gray, mask):
    p = cv2.goodFeaturesToTrack(prev, 100, 0.012, 6, mask=mask)
    if p is None or len(p) < 8:
        return [np.nan, np.nan]
    p = p[:, 0]
    q, ok, e = cv2.calcOpticalFlowPyrLK(
        prev, gray, p, None, winSize=(21, 21), maxLevel=3
    )
    good = (ok.ravel() > 0) & (e.ravel() < 24)
    delta = (q - p)[good]
    if len(delta) < 7:
        return [np.nan, np.nan]
    agree = np.linalg.norm(delta[:, None] - delta[None, :], axis=2) < 2.7
    keep = agree[np.argmax(agree.sum(axis=1))]
    if keep.sum() < max(6, 0.50 * len(delta)):
        return [np.nan, np.nan]
    span = np.ptp(p[good][keep], axis=0)
    if max(span / gray.shape[::-1]) < 0.25:
        return [np.nan, np.nan]
    return np.median(delta[keep], axis=0)


def interpolate_hip_jumps(points, times, threshold):
    """Replace short out-and-back spikes. Never use a repaired point as an anchor."""
    corrected = points.copy()
    replaced = np.zeros(len(points), dtype=bool)
    good = np.isfinite(points).all(axis=1)
    jumps = np.linalg.norm(np.diff(points, axis=0), axis=1) > threshold
    skip_until = 0
    for left in np.flatnonzero(jumps):
        if left < skip_until:
            continue
        # Require a jump away and a jump back to a nearby, valid detection.
        # The first returning frame is the right endpoint, not part of the spike.
        for right in range(left + 2, min(left + 5, len(points))):
            if not good[right]:
                break
            if np.linalg.norm(points[right] - points[left]) > 0.75 * threshold:
                continue
            if not jumps[right - 1]:
                break
            inside = slice(left + 1, right)
            fraction = (times[inside] - times[left]) / (times[right] - times[left])
            line = points[left] + fraction[:, None] * (points[right] - points[left])
            if np.any(np.linalg.norm(points[inside] - line, axis=1) < 0.75 * threshold):
                break
            corrected[inside] = line
            replaced[inside] = True
            skip_until = right
            break
    return corrected, replaced


def scan(path: Path, clip, start, end, progress=lambda _: None, target="contrast"):
    if clip["mode"] == "flume":
        raise ValueError(
            "This clip is tagged as an infinite pool. Video alone cannot tell me the current speed. I can still answer questions about the recording."
        )
    if target not in ("contrast", "waist"):
        raise ValueError("Unknown motion target.")
    waist = None
    if target == "waist":
        from .waist import HipTracker

        waist = HipTracker()
    rate = clip["fps"]
    first = int(np.ceil(start * rate - 1e-6))
    stop = min(int(clip["frames"]), int(np.ceil(end * rate + 1e-6)))
    step = 1 if waist else max(1, round(rate / 15), int(np.ceil((stop - first) / 3600)))
    cap = cv2.VideoCapture(str(path))
    prev = mask = last = None
    misses = 0
    ts = []
    points = []
    offsets = []
    try:
        if not cap.isOpened() or (
            first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        ):
            raise ValueError("Could not open this part of the video.")
        for index in range(first, stop):
            if not cap.grab():
                break
            if (index - first) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            scale = min(1, 720 / max(frame.shape[:2]))
            small = cv2.resize(
                frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            if min(w, h) < 48:
                raise ValueError("This frame is too small to track.")
            if prev is not None and gray.shape != prev.shape:
                raise ValueError("The video changes resolution during the shot.")
            if mask is None or len(ts) % 45 == 0:
                mask = background(gray)
            offsets.append(
                [0.0, 0.0]
                if prev is None or clip["mode"] == "fixed"
                else camera_step(prev, gray, mask)
            )
            if waist:
                p = waist.update(small)
            else:
                p = subject(gray, last)
            if p is not None:
                last = p
                misses = 0
            else:
                misses += 1
                if misses >= 4:
                    last = None
            points.append(p if p is not None else [np.nan, np.nan])
            ts.append(index / rate)
            prev = gray
            if len(ts) % 5 == 1:
                progress(int(95 * (index - first) / max(1, stop - first)))
    finally:
        cap.release()
        if waist:
            waist.close()
    if len(ts) < 6:
        raise ValueError("I need at least six readable frames in this interval.")
    times = np.array(ts)
    points = np.array(points)
    jump_limit = max(w, h) * 0.091
    if waist:
        raw_points = points
        points, repaired = interpolate_hip_jumps(raw_points, times, jump_limit)
        for k in np.flatnonzero(repaired):
            waist.samples[k].update(
                point_source="interpolated",
                pose_rejection="position jump (interpolated)",
                raw_point=(raw_points[k] / [w, h]).round(5).tolist(),
            )
    body = np.vstack([[0.0, 0.0], np.diff(points, axis=0)])
    body[np.linalg.norm(body, axis=1) > jump_limit] = np.nan
    if waist and (waist.detections < 2 or np.isfinite(body[1:, 0]).mean() < 0.35):
        raise ValueError(
            "ViTPose lost the hips too often. Try a shorter side view with one swimmer and the waist visible."
        )
    if np.isfinite(body[1:, 0]).mean() < 0.35:
        raise ValueError(
            "I lost the swimmer too often to estimate speed. I can try a shorter interval in this chat."
        )
    camera = np.array(offsets)
    known = np.isfinite(camera[:, 0])
    observed = known[1:].mean()
    mode = "screen"
    if clip["mode"] == "fixed":
        mode = "fixed"
    elif observed >= 0.45:
        # The original threshold assumed about 15 samples per second.
        cutoff = 0.85 * 15 * step / rate if waist else 0.85
        if np.median(np.linalg.norm(camera[known], axis=1)) > cutoff:
            mode = "moving"
        elif clip["mode"] != "moving":
            mode = "fixed"
    if mode != "moving":
        camera[:] = 0
    data = from_steps(
        times, body, np.isfinite(body[:, 0]).astype(int), camera, known.astype(int), 0.6
    )
    good = int(np.isfinite(data["speed_px_s"]).sum())
    if good < max(3, len(ts) * 0.12):
        raise ValueError(
            "I couldn't establish sustained travel. A stationary swimmer, a camera following the swimmer or a change of view can cause this. I can try a shorter interval."
        )
    rows = []
    for i, t in enumerate(times):

        def num(field, i=i):
            v = data[field][i]
            return round(float(v), 4) if np.isfinite(v) else None

        rows.append(
            {
                "seconds": round(t, 5),
                "speed_px_s": num("speed_px_s"),
                "relative_percent": num("relative_percent")
                if good == len(ts)
                else None,
                "point": (points[i] / [w, h]).round(5).tolist()
                if np.isfinite(points[i]).all()
                else None,
            }
        )
        if waist:
            rows[-1].update(waist.samples[i], frame_index=first + i)
            if not np.isfinite(data["speed_px_s"][i]):
                if not np.isfinite(points[i]).all():
                    reason = "pose rejected"
                elif i > 0 and not np.isfinite(points[i - 1]).all():
                    reason = "previous pose rejected"
                elif not np.isfinite(body[i]).all():
                    reason = "position jump"
                elif mode == "moving" and not known[i]:
                    reason = "camera motion"
                else:
                    reason = "insufficient contiguous samples"
                rows[-1]["speed_gap"] = reason
    run = dict(
        settings={"start": start, "end": end, "camera": mode, "target": target},
        width=w,
        height=h,
        method="ViTPose-L hip midpoint on every frame with short jump interpolation"
        if waist
        else "automatic contrast tracking",
        **(
            {
                "pose_detections": waist.detections - int(repaired.sum()),
                "interpolated_frames": int(repaired.sum()),
                "pose_calls": waist.calls,
                "pose_device": waist.provider,
            }
            if waist
            else {}
        ),
        usable=good,
        samples=rows,
    )
    return fill_waist_speeds(run) if waist else run
