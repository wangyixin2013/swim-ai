"""Estimate apparent planar displacement. Camera model = translation only."""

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
