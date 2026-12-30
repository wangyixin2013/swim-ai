"""Direct IK directions to SWUM. Use phase-matched sample motion for unobserved degrees of freedom."""

import numpy as np
from .swim3d import fill, JOINTS
from .ik import unit, norm
import csv


def smooth(x, r):
    a = np.pad(x, (r, r), mode="edge")
    return np.convolve(a, np.ones(2 * r + 1) / (2 * r + 1), "valid")


def cycle(p, data, clip, start, end):
    # Estimate periodicity using repeated motion, independent of SWUM's example.
    rate = clip["fps"]
    lo = max(0, int(np.ceil(start * rate - 1e-6)))
    hi = min(len(p), round(end * rate))
    low = max(12, round(0.85 * rate))
    high = round(3.6 * rate)
    if hi - lo < low:
        raise ValueError("Choose a longer interval containing a full stroke.")
    visible = data["visible"] | data["interpolated"]
    cues = []

    def add(x, m):
        m = m[lo:hi]
        if m.mean() < 0.6:
            return
        y = smooth(fill(x[lo:hi].astype(float), m), max(1, round(0.09 * rate)))
        if np.std(y) > 1e-3:
            cues.append(y)

    add(p[:, 11:13, 1].mean(1) - p[:, 0, 1], visible[:, [0, 11, 12]].all(1))
    add(
        np.linalg.norm(p[:, 9:11, :2].mean(1) - p[:, 5:7, :2].mean(1), axis=-1),
        visible[:, [5, 6, 9, 10]].all(1),
    )
    for j in (0, 2):
        add(data["angles"][:, j : j + 2].mean(1), data["valid"][:, j : j + 2].all(1))
    lags = range(low, min(high, (hi - lo) // 2) + 1)

    def score(k):
        vals = []
        for y in cues:
            a = y[k:] - y[k:].mean()
            b = y[:-k] - y[:-k].mean()
            vals.append(np.dot(a, b) / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))
        return float(np.mean(vals)) if vals else -1

    scores = {k: score(k) for k in lags}
    best = max(scores.values(), default=-1)
    if best >= 0.35:
        peaks = [
            k
            for k in scores
            if scores[k] >= best - 0.05
            and scores[k] >= scores.get(k - 1, -1)
            and scores[k] >= scores.get(k + 1, -1)
        ]
        length = min(peaks)
        source = "multi-signal autocorrelation"
    elif hi - lo <= high:
        length = hi - lo
        source = "supplied interval assumed to be one cycle"
    else:
        raise ValueError(
            "No clear repetition. Select one stroke with Run SWUM from X to Y seconds."
        )
    # Prefer a consistent boundary and a supported interval. Use full-frame indices.
    valid = ~data["review"]
    candidates = np.arange(lo, hi - length + 1)

    def quality(i):
        j = min(hi - 1, i + length)
        seam = (
            np.mean([abs(y[i - lo] - y[j - lo]) / (np.std(y) + 1e-6) for y in cues])
            if cues
            else 0.0
        )
        boundary = np.mean(norm(data["xyz"][i, 5:] - data["xyz"][j, 5:]))
        return (
            valid[i : i + length].mean()
            - 0.12 * seam
            - 0.25 * boundary
            - 0.05 * data["flip"][i : i + length].sum()
        )

    first = int(max(candidates, key=quality))
    idx = np.arange(first, first + length)
    if valid[idx].mean() < 0.55:
        raise ValueError(
            "Too little reliable 3D motion to simulate this cycle. Inspect the 3D replay."
        )
    return idx, source


# COCO proximal and distal endpoints for each SWUM segment, paired left then right.
LIMBS = {
    11: (11, 13),
    13: (13, 15),
    10: (12, 14),
    12: (14, 16),
    17: (5, 7),
    19: (7, 9),
    16: (6, 8),
    18: (8, 10),
}
END = {13: 15, 12: 14, 19: 21, 18: 20}
PAIRS = [(11, 13), (10, 12), (17, 19), (16, 18)]


def parse(path):
    tokens = path.read_text("ascii").split()
    n = int(tokens[0])
    if tokens[-2:] != ["0", "0"] or n < 3:
        raise ValueError("Invalid SWUM motion file.")
    rows = np.array(tokens[1:-2], float).reshape(-1, n + 2)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite rotations.")
    return rows[:, :2].astype(int), rows[:, 2:]


def rotate(x, axis, degrees):
    # Right-handed extrinsic rotations as used in vecrot in the engine.
    u, v = axis % 3, (axis + 1) % 3
    r = np.deg2rad(degrees)
    c, s = np.cos(r), np.sin(r)
    y = x.copy()
    y[:, u] = c * x[:, u] - s * x[:, v]
    y[:, v] = s * x[:, u] + c * x[:, v]
    return y


def decode(axes, values):
    # Rebuild segment centre lines independently from the rotation file.
    vectors = np.zeros((22, values.shape[1], 3))
    vectors[:, :, 2] = 1
    vectors[8:16, :, 2] = -1
    for (seg, axis), row in zip(axes, values, strict=True):
        if axis in (1, 2, 3):
            vectors[seg] = rotate(vectors[seg], axis, row)
    return vectors


def separation(u, v):
    return np.degrees(np.arctan2(norm(np.cross(u, v)), (u * v).sum(-1)))


def flexion(v):
    return np.stack([separation(v[a], v[b]) for a, b in PAIRS], axis=1)


def sample(phase):
    from .swum import asset

    axes, base = parse(asset("joint_motion.dat"))
    # Periodic cubic interpolation of the 18 sample phases.
    t = phase * base.shape[1]
    i = np.floor(t).astype(int)
    s = t - i
    a, b, c, d = [base[:, (i + k) % base.shape[1]] for k in (-1, 0, 1, 2)]
    return axes, b + 0.5 * s * (
        c - a + s * (2 * a - 5 * b + 4 * c - d + s * (3 * (b - c) + d - a))
    )


def swing(u, v):
    # Two identical half swings keep XYZ Euler coordinates away from their
    # singularities. They act on the whole reference segment including its twist.
    dot = np.clip((u * v).sum(-1), -1, 1)
    if dot.min() < -0.995:
        raise ValueError(
            "An IK limb is opposite the reference. Choose a different breaststroke cycle."
        )
    h = np.cross(u, v) / np.sqrt(2 * (1 + dot[:, None]))
    w = np.sqrt((1 + dot) / 2)
    x, y, z = (h / np.sqrt(2 * (1 + w[:, None]))).T
    w = np.sqrt((1 + w) / 2)
    a = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    b = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    c = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.rad2deg(np.stack([a, b, c]))


def swing_rows(u, v):
    # Near antiparallel directions the shortest twist is undefined. Use a
    # single common waypoint for the entire cycle to avoid a framewise flip.
    if np.min((u * v).sum(-1)) > -0.995:
        return np.tile(swing(u, v), (2, 1))
    k = np.arange(128)
    z = 1 - (k + 0.5) / 64
    a = k * 2.399963229728653
    r = np.sqrt(1 - z * z)
    choices = np.stack([r * np.cos(a), r * np.sin(a), z], 1)
    score = np.min(np.concatenate([u, v]) @ choices.T, axis=0)
    mid = np.broadcast_to(choices[score.argmax()], u.shape)
    return np.vstack([np.tile(swing(u, mid), (2, 1)), np.tile(swing(mid, v), (2, 1))])


def targets(data, idx):
    # Body frame. +Y points left, +Z from pelvis to shoulders, +X ventral.
    p = data["xyz"][idx]
    y = unit(p[:, 11] - p[:, 12])
    z = unit(p[:, 5:7].mean(1) - p[:, 11:13].mean(1))
    x = unit(np.cross(y, z))
    y = unit(np.cross(z, x))
    basis = np.stack([x, y, z], -1)
    n = len(idx)
    delta = np.arange(n)
    distance = np.minimum(delta, n - delta)
    kernel = np.exp(-0.5 * (distance / max(1.0, 0.035 * n)) ** 2)
    mat = kernel[(delta[:, None] - delta) % n]
    v = np.zeros((22, n, 3))
    for seg, (a, b) in LIMBS.items():
        ok = ~data["review"][idx]
        direct = data["visible"][idx, a] & data["visible"][idx, b]
        weights = mat * (ok * np.where(direct, 1.0, 0.30))[None, :]
        raw = unit(np.einsum("ni,nij->nj", p[:, b] - p[:, a], basis))
        avg = weights @ raw / np.maximum(1e-10, weights.sum(1, keepdims=True))
        if np.any(norm(avg) < 0.25) or np.min(weights.sum(1)) < 0.05:
            raise ValueError(
                "Unstable or missing limb directions. Choose a clearer cycle."
            )
        v[seg] = unit(avg)
    return v


def fit(p, data, clip, start, end):
    idx, source = cycle(p, data, clip, start, end)
    fps = clip["fps"]
    n = len(idx)
    v = targets(data, idx)
    t = np.arange(n) / n
    axes, ref = sample(t)
    refbend = flexion(decode(axes, ref))
    # Phase-match using both knees and elbows. Choose the reference phase
    # before simulation. No speed or force data are used for the fit.
    bends = flexion(v)

    def z(a):
        return (a - a.mean(0)) / np.maximum(a.std(0), 5)

    match = np.array(
        [np.mean(z(bends) * np.roll(z(refbend), -j, axis=0)) for j in range(n)]
    )
    shift = int(match.argmax())
    ref = np.roll(ref, -shift, axis=1)
    base = decode(axes, ref)
    # Map torso-relative directions to the moving sample trunk. The
    # mean of the sample spine directions defines its sagittal inclination.
    trunk = np.mean(base[1:5], axis=0)
    pitch = np.degrees(np.arctan2(trunk[:, 0], trunk[:, 2]))
    channels = list(axes)
    vals = list(ref)
    for seg in LIMBS:
        v[seg] = rotate(v[seg], 2, pitch)
        extra = swing_rows(base[seg], v[seg])
        for target in [seg, END[seg]] if seg in END else [seg]:
            for k, row in enumerate(extra):
                channels.append((target, k % 3 + 1))
                vals.append(row)
    axes, values = np.asarray(channels), np.asarray(vals)
    step = float(abs(np.roll(values, -1, axis=1) - values).max())
    if step > 85:
        raise ValueError(
            "Discontinuous rotations in this cycle. Choose a steadier interval."
        )
    return (
        axes,
        values,
        dict(
            start=int(idx[0]) / fps,
            end=int(idx[-1] + 1) / fps,
            period=n / fps,
            keyframes=idx.tolist(),
            period_method=source,
            reference_offset=shift,
            review_count=int(data["review"][idx].sum()),
            max_channel_step_deg=round(step, 3),
            assumptions="Direct IK, breaststroke. Smoothed limb directions from video. Sample torso, twist, relative hand and foot motion, body size (1.705 m, 64.9 kg) and still water. Depth is uncertain.",
            check=(v, data["angles"][idx], data["review"][idx]),
        ),
    )


def verify(out, info, check):
    # Read actual text back, including its decimal rounding.
    v, raw, review = check
    actual = decode(*parse(out / "joint_motion.dat"))
    target = flexion(v)
    got = flexion(actual)
    error = max(float(separation(v[s], actual[s]).max()) for s in LIMBS)
    if not np.isfinite(error) or error > 0.001 or np.max(abs(got - target)) > 0.001:
        raise ValueError("Rotation verification failed. Simulation skipped.")
    info["max_direction_error_deg"] = round(error, 8)
    info["peak_flexion_deg"] = {
        name: dict(
            ik=round(float(raw[:, j].max()), 2),
            exported=round(float(got[:, j].max()), 2),
        )
        for j, name in enumerate(JOINTS)
    }
    with (out / "rotation_check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "review",
                "joint",
                "ik_deg",
                "smoothed_target_deg",
                "exported_deg",
                "roundtrip_error_deg",
            ]
        )
        for k, i in enumerate(info["keyframes"]):
            for j, name in enumerate(JOINTS):
                w.writerow(
                    [
                        i,
                        bool(review[k]),
                        name,
                        round(raw[k, j], 5),
                        round(target[k, j], 5),
                        round(got[k, j], 5),
                        round(abs(got[k, j] - target[k, j]), 8),
                    ]
                )
