"""Fourier phase estimation. Grid calibration and color masks are specific to 054134."""

import cv2
import numpy as np

TAU = 2 * np.pi


def grid(x, y):
    # Low-order perspective map calibrated by maximizing the strength of the
    # repeating grout pattern across this shot. Units are approximate rows.
    x = (x - 140) / 120
    y = (y - 310) / 300
    return (
        6.509 * y
        + 1.194 * x * y
        - 0.039 * x
        - 0.877 * y * y
        - 0.054 * x * x
        - 0.076 * y**3
        + 0.188 * x * x * y
        - 0.336 * x * y * y
    )


def grout(im):
    b, g, r = im.astype("float32").transpose(2, 0, 1)
    mask = (b - r > 39) & (g > 74) & (b - g < 70) & (g < 195)
    m = cv2.erode(mask.astype("uint8"), np.ones((7, 7), np.uint8))

    def blur(a, x, y):
        return cv2.GaussianBlur(a, (0, 0), x, sigmaY=y)

    a = (g + b) / 2
    return blur(np.clip(blur(a, 1, 4) - blur(a, 1, 0.8), 0, 30) * m, 3, 0.9)


def phase_steps(u):
    # Compare the Fourier component at the tile spacing inside each block.
    # Weighted circular mean handles offsets between different regions.
    c = u[1:] * u[:-1].conj()
    s = c.sum((1, 2))
    return np.angle(s) / TAU, abs(s) / np.maximum(abs(c).sum((1, 2)), 1.0e-9)


def floor_motion(frames):
    yy, xx = np.mgrid[:634, :282]
    basis = np.exp(1j * TAU * grid(xx, yy)).astype("complex64")
    edges = np.array([grout(im) for im in frames])
    u = (edges * basis)[:, 17:-17, 6:-6].reshape(len(frames), 4, 150, 9, 30).sum((2, 4))
    step, agreement = phase_steps(u)
    left, _ = phase_steps(u[:, :, :4])
    right, _ = phase_steps(u[:, :, 5:])
    # At 30 fps a shift over half a row can alias. These checks can flag
    # ambiguity, but cannot rule out a shared error on both sides.
    ok = (agreement >= 0.65) & (abs(step) < 0.42) & (abs(left - right) < 0.18)
    print(
        f"Floor checks: {ok.sum()}/{len(ok)} source intervals, {ok.reshape(-1, 2).all(1).sum()}/{len(ok) // 2} sample intervals"
    )
    if not ok.all():
        raise ValueError(
            f"Floor motion uncertain at source intervals {np.where(~ok)[0]}. No curve exported."
        )
    print(
        f"Apparent floor travel in rows: left {left.sum():.2f}, right {right.sum():.2f}"
    )

    def cumulative(a):
        return np.r_[0.0, np.cumsum(a, dtype=float)][::2]

    floor = cumulative(step)
    return (
        floor,
        cumulative(left),
        cumulative(right),
        agreement.reshape(-1, 2).min(1),
        edges[::2],
    )


def markers(frames, old):
    yy, xx = np.mgrid[:634, :282]
    # The seed center is estimated from the user's original preview.
    hip = [164.0, 340.0] + np.cumsum(
        np.column_stack((old["body_dx"], old["body_dy"])), axis=0
    )
    head = []
    for im, (_, y) in zip(frames[::2], hip):
        b, g, r = im.astype("float32").transpose(2, 0, 1)
        mask = (r - g > 60) & (r - b > 24) & (yy < y - 70) & (xx < 215)
        if mask.sum() < 80:
            raise ValueError("Red cap lost.")
        head.append([np.median(xx[mask]), np.median(yy[mask])])
    head = np.array(head)
    if np.max(np.linalg.norm(np.diff(head, axis=0), axis=1)) > 28:
        raise ValueError("Cap jumped.")
    return hip, head


def relative_speed(t, pos):
    if pos[-1] < 1:
        raise ValueError("Insufficient travel.")
    speed = []
    for s in t:
        use = abs(t - s) <= 0.20001
        dt = t[use] - t[use].mean()
        speed.append(dt @ pos[use] / (dt @ dt))
    return np.array(speed) * 100 * (t[-1] - t[0]) / pos[-1]


def estimate(frames, old):
    floor, left, right, agreement, edges = floor_motion(frames)
    hip, head = markers(frames, old)
    t = np.arange(len(hip)) / 15
    data = {
        "seconds": t,
        "floor_rows": floor,
        "left_rows": left,
        "right_rows": right,
        "min_phase_agreement": np.r_[np.nan, agreement],
    }
    for name, points in [("hip", hip), ("cap", head)]:
        x, y = points.T
        pos = floor - grid(x, y)
        pos -= pos[0]
        rel = relative_speed(t, pos)
        data.update(
            {name + "_x": x, name + "_y": y, name + "_rows": pos, name + "_pct": rel}
        )
        print(
            f"{name}: {len(rel)} samples, low {rel.min():.1f}% at {t[rel.argmin()]:.2f}s"
        )
    return data, edges
