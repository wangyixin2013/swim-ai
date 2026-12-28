"""Estimate translation from refreshed pool features."""

import cv2
import numpy as np


def refreshed_pool(frames, box):
    """Find a new consensus of pool points for every frame pair in a fixed screen region."""
    x, y, w, h = box
    H, W = frames.shape[1:3]
    mask = np.zeros((H, W), np.uint8)
    mask[y : y + h, x : x + w] = 255
    # Three banks let each point live for two frames followed by a gap.
    # Only the shared bank contributes to each pair in motion.increments.
    k = 16
    xy = np.zeros((len(frames), 3 * k, 2), np.float32)
    ok = np.zeros(xy.shape[:2], bool)
    gray = lambda frame: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    last = gray(frames[0])
    for i in range(len(frames) - 1):
        a, b = last, gray(frames[i + 1])
        last = b
        p = cv2.goodFeaturesToTrack(a, 180, 0.012, 6, mask=mask, blockSize=5)
        if p is None or len(p) < 9:
            continue
        p = p[:, 0, :]
        kwargs = {"winSize": (21, 21), "maxLevel": 3}
        q, s, e = cv2.calcOpticalFlowPyrLK(a, b, p, None, **kwargs)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kwargs)
        use = (
            (s.ravel() > 0)
            & (s2.ravel() > 0)
            & (e.ravel() < 24)
            & (np.linalg.norm(back - p, axis=1) < 1.5)
        )
        use &= (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        p, q = p[use], q[use]
        if len(p) < 9:
            continue
        d = q - p
        # Translation-only consensus with a 2.5 pixel agreement radius.
        votes = np.linalg.norm(d[:, None, :] - d[None, :, :], axis=2) < 2.5
        good = votes[np.argmax(votes.sum(axis=1))]
        if good.sum() < max(9, 0.60 * len(p)):
            continue
        p, q = p[good], q[good]
        if max(np.ptp(p[:, 0]) / w, np.ptp(p[:, 1]) / h) < 0.28:
            continue
        axis = np.argmax(np.ptp(p, axis=0))
        keep = np.argsort(p[:, axis])[
            np.linspace(0, len(p) - 1, min(k, len(p)), dtype=int)
        ]
        start = k * (i % 3)
        slots = slice(start, start + len(keep))
        xy[i, slots] = p[keep]
        xy[i + 1, slots] = q[keep]
        ok[i : i + 2, slots] = True
    return xy, ok
