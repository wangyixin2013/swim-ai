"""Reacquire a compact, contrasting dark swimsuit when feature tracks disappear."""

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
