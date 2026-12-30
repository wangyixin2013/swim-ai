"""Robust joint tracks and projected-gradient inverse kinematics. NumPy only."""

import numpy as np

# Each row is a directed bone, or a body axis. The forward map uses unit
# vectors, so a bad frame cannot change the fitted person's dimensions.
# Approximate adult proportions in metres. One scale per continuous clip.
LENGTHS = np.array(
    [
        0.505,
        0.095,
        0.20,
        0.04,
        0.04,
        0.088,
        0.088,
        0.295,
        0.295,
        0.405,
        0.405,
        0.255,
        0.255,
        0.40,
        0.40,
    ]
)
PARENT = np.array([-1, 0, 0, 1, 2, -1, -1, 5, 6, 7, 8, -1, -1, 11, 12, 13, 14])
JOINTS = np.array([7, 8, 13, 14, 9, 10, 15, 16])


def forward_map():
    f = np.zeros((17, 15))
    f[5:7, 0] = 1
    f[5:7, 1] = [0.18 / 0.095, -0.18 / 0.095]
    f[11:13, 1] = [1, -1]
    f[0, [0, 2]] = 1
    for j, k in zip([1, 2, 3, 4, *JOINTS], range(3, 15)):
        f[j] = f[PARENT[j]]
        f[j, k] = 1
    return f * LENGTHS


F = forward_map()


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    d = norm(x)[..., None]
    return np.where(d > 1e-9, x / np.maximum(d, 1e-9), [1.0, 0.0, 0.0])


def bridge(x, good, limit):
    """Fill short bounded gaps. Other holes receive a zero-weight numerical seed only."""
    out = np.zeros_like(x, dtype=float)
    short = np.zeros(good.shape, bool)
    t = np.arange(len(x))
    for j in range(x.shape[1]):
        idx = t[good[:, j]]
        if not len(idx):
            continue
        for k in range(x.shape[-1]):
            out[:, j, k] = np.interp(t, idx, x[idx, j, k])
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= limit + 1:
                short[a + 1 : b, j] = True
    return out, short


def spikes(x, good, floor, fps):
    """Robust leave-one-out residuals plus short jump-and-return tests per joint."""
    mask = np.zeros_like(good)
    valid = good[:-2] & good[1:-1] & good[2:]
    r = norm(x[1:-1] - 0.5 * (x[:-2] + x[2:]))
    thresholds = np.broadcast_to(floor, (x.shape[1],)).astype(float).copy()
    for j in range(x.shape[1]):
        a = r[valid[:, j], j]
        if len(a) > 6:
            center = np.median(a)
            thresholds[j] = max(
                thresholds[j], center + 5 * 1.4826 * np.median(abs(a - center))
            )
    # Detect a jump only when the path also returns. A sustained turn or a
    # fast continuous pull alone does not satisfy this test.
    for n in range(1, min(6, max(2, round(0.14 * fps))) + 1):
        if n + 2 > len(x):
            break
        first, last = x[: -n - 1], x[n + 1 :]
        incoming = x[1:-n] - first
        outgoing = x[n:-1] - last
        valid = good[: -n - 1] & good[n + 1 :] & good[1:-n] & good[n:-1]
        a = norm(incoming)
        b = norm(outgoing)
        hit = (
            valid
            & (a > thresholds * 0.85)
            & (b > thresholds * 0.85)
            & ((incoming * outgoing).sum(-1) > 0.5 * a * b)
        )
        hit &= (norm(last - first) < 0.85 * np.minimum(a, b)) & (
            norm((incoming + outgoing) * 0.5) > thresholds
        )
        for i in range(1, n + 1):
            mask[i : i + len(hit)] |= hit
    # In a bad-good-bad sequence the middle point can also appear to be
    # a spike. Keep it if the wider neighbourhood supports the observation.
    width = max(3, min(7, round(0.14 * fps)))
    baseline = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((width, width), (0, 0), (0, 0)), mode="edge"),
            2 * width + 1,
            axis=0,
        ),
        axis=-1,
    )
    return mask & good & (norm(x - baseline) > 0.50 * thresholds)


# Engineering limits for swimmer-relative motion, in assumed metres/second.
# These are deliberately loose screening values, not calibrated human maxima.
SPEED_LIMITS = np.array(
    [5.0] * 5 + [4.5] * 2 + [6.0] * 2 + [8.0] * 2 + [4.0] * 2 + [6.0] * 2 + [9.0] * 2
)


def speed_outliers(points, valid, confidence, scale, fps):
    """Choose a continuous track per landmark with a hard speed constraint.
    Missing frames contribute elapsed time but never evidence. A gap or a
    permanent step does not require a jump back to the original location.
    """
    if not (np.isfinite(fps) and fps > 0 and np.isfinite(scale) and scale > 0):
        raise ValueError("Invalid video frame rate or skeleton scale.")
    bad = np.zeros_like(valid)
    for j, limit in enumerate(SPEED_LIMITS):
        ids = np.flatnonzero(valid[:, j])
        if len(ids) < 2:
            continue
        x = points[ids, j]
        step = scale * limit / fps
        if (norm(np.diff(x, axis=0)) <= step * np.diff(ids)).all():
            continue
        # Dynamic programming. A point earns credit based on confidence.
        # A penalty discourages paths skirting the cap for several frames.
        score = np.zeros(len(ids))
        prefix = np.empty(len(ids))
        prev = np.full(len(ids), -1, int)
        quality = np.clip(confidence[ids, j], 0, 1) ** 2 + 0.15
        for k in range(len(ids)):
            score[k] = quality[k]
            # Scan backwards. Previous scores cannot beat the current
            # predecessor once the prefix maximum is lower than its utility.
            stop = k
            best = 0.0
            while stop:
                start = max(0, stop - 16)
                dt = ids[k] - ids[start:stop]
                dx = x[k] - x[start:stop]
                ratio2 = (dx * dx).sum(1) / (step * dt) ** 2
                utility = np.where(
                    ratio2 <= 1.0,
                    score[start:stop] - 0.4 * np.minimum(dt, 8) * ratio2,
                    -np.inf,
                )
                at = int(utility.argmax())
                if utility[at] > best:
                    best = float(utility[at])
                    prev[k] = start + at
                if start == 0 or prefix[start - 1] <= best:
                    break
                stop = start
            score[k] += best
            prefix[k] = max(score[k], prefix[k - 1] if k else 0.0)
        bad[ids, j] = True
        k = int(score.argmax())
        while k >= 0:
            bad[ids[k], j] = False
            k = prev[k]
    return bad


def clean_image(p, w, h, fps, diagnostics=None):
    x = p[:, :, :2].astype(float)
    ok = (
        np.isfinite(p).all(-1)
        & (p[:, :, 2] >= 0.30)
        & (x >= 0).all(-1)
        & (x < [w, h]).all(-1)
    )
    if len(p) < 27:
        raise ValueError("3D analysis needs at least 27 video frames.")
    if np.sum(ok[:, 5:].sum(1) >= 8) < 14:
        raise ValueError("Too few visible body joints for 3D analysis.")
    seed, _ = bridge(x, ok, 0)

    # Scale estimates from long projected segments. A percentile limits the
    # influence of extreme detections and of bones pointing into the camera.
    def scale_of(y, valid):
        scales = []
        for a, b, length in [
            (5, 11, 0.51),
            (6, 12, 0.51),
            (11, 13, 0.405),
            (12, 14, 0.405),
            (13, 15, 0.4),
            (14, 16, 0.4),
            (5, 7, 0.295),
            (6, 8, 0.295),
        ]:
            m = valid[:, a] & valid[:, b]
            if m.sum() >= 12:
                scales.append(np.percentile(norm(y[m, a] - y[m, b]), 85) / length)
        if not scales or np.median(scales) < 10:
            raise ValueError(
                "The swimmer is too small or too often hidden for 3D fitting."
            )
        return float(np.median(scales))

    scale = scale_of(seed, ok)
    # Subtract camera translation so one pan does not reject every joint.
    motion = np.diff(seed, axis=0)
    # Use all visible landmarks for a robust common translation. A single
    # misplaced hip must not turn the other 16 tracks into outliers.
    delta = np.array(
        [
            np.median(row[mask], axis=0) if mask.sum() >= 6 else [0.0, 0.0]
            for row, mask in zip(motion, ok[1:] & ok[:-1])
        ]
    )
    origin = np.vstack([np.zeros(2), np.cumsum(delta, axis=0)])
    # Mask impossible motion BEFORE calculating the residual distribution.
    relative = seed - origin[:, None]
    fast = speed_outliers(relative, ok, p[:, :, 2], scale, fps)
    accepted = ok & ~fast
    scale = scale_of(seed, accepted)
    cleaned, _ = bridge(relative, accepted, 0)
    stable = cleaned + origin[:, None]
    floor = scale * np.array(
        [0.10] * 5
        + [0.125] * 2
        + [0.18] * 2
        + [0.22] * 2
        + [0.125] * 2
        + [0.16] * 2
        + [0.20] * 2
    )
    bad = spikes(cleaned, accepted, floor, fps)
    bad &= spikes(stable, accepted, 0.65 * floor, fps) | (
        norm(stable - np.median(stable, axis=0)) > floor * 0.70
    )
    bad |= fast
    for j, typical in zip(JOINTS, LENGTHS[7:]):
        a = PARENT[j]
        too_long = norm(seed[:, j] - seed[:, a]) > 1.55 * typical * scale
        bad[:, j] |= ok[:, j] & ok[:, a] & ~bad[:, a] & too_long
    good = ok & ~bad
    if not (good[:, 11] & good[:, 12]).any():
        raise ValueError("Both hips must be visible together.")
    scale = scale_of(seed, good)
    # Recheck with the final scale. Points skipped by the statistical or
    # length tests can no longer participate in interpolation.
    more = speed_outliers(relative, good, p[:, :, 2], scale, fps)
    fast |= more
    bad |= more
    good &= ~more
    if diagnostics is not None:
        diagnostics.update(
            speed_outlier=fast,
            common_origin=origin,
            speed_limit_px_per_frame=SPEED_LIMITS * scale / fps,
        )
    from .stroke_repair import refine

    xy, short, audit = refine(
        relative, origin, good, bad, p[:, :, 2], fps, scale, SPEED_LIMITS, bridge, (w, h)
    )
    if diagnostics is not None:
        diagnostics.update(audit)
    xy += origin[:, None]

    for j in range(17):
        if good[:, j].any():
            continue
        if j < 5:
            xy[:, j] = xy[:, 0] if good[:, 0].any() else xy[:, 5:7].mean(1)
        else:
            raise ValueError(
                f"Joint {j} was missing throughout the clip. Try a clearer view."
            )
    return xy, good, bad, short, scale


def depth_prior(xyz, target, observed, fps):
    # Register the lifted pose against the image using one orthographic
    # rotation per frame. Only the unobserved coordinate needs this prior.
    m = observed.copy()
    m[:, :5] = False
    u, _, v = np.linalg.svd(
        xyz.transpose(0, 2, 1) @ (target * m[..., None]), full_matrices=False
    )
    plane = u @ v
    depth = np.einsum("nij,nj->ni", xyz, np.cross(plane[:, :, 0], plane[:, :, 1]))
    # Single side view: select a consistent reflection across the clip.
    side = (depth[:, 11] - depth[:, 12]) + (depth[:, 5] - depth[:, 6])
    sign = 1 if np.median((target[:, 5, 0] + target[:, 6, 0])) >= 0 else -1
    depth *= np.where(side * sign < 0, -1.0, 1.0)[:, None]
    projected = xyz @ plane
    err = norm(projected - target)
    valid = (err < 0.32) & (m.sum(1)[:, None] >= 7)
    for j in range(17):
        if PARENT[j] < 0:
            length = norm(xyz[:, j])
        else:
            length = norm(xyz[:, j] - xyz[:, PARENT[j]])
        ref = max(0.01, np.median(length))
        valid[:, j] &= (length > 0.48 * ref) & (length < 1.8 * ref)
    trunk = norm(xyz[:, 5:7].mean(1))
    direction = unit(xyz[:, 5:7].mean(1))
    flip = np.r_[False, (direction[1:] * direction[:-1]).sum(1) < 0]
    collapse = (trunk < 0.5 * np.median(trunk)) | (trunk < 0.14) | flip
    valid[collapse] = False
    valid &= observed
    # The raw 3D joint may teleport even when the 2D detection looks fine.
    aligned = np.concatenate([projected, depth[..., None]], axis=-1)
    fast = speed_outliers(aligned, valid, np.ones_like(valid, float), 1.0, fps)
    valid &= ~fast
    stable, _ = bridge(aligned, valid, 0)
    prior_spike = fast | spikes(stable, valid, 0.16, fps)
    valid &= ~prior_spike
    filled, short = bridge(aligned, valid, max(1, round(0.25 * fps)))
    # Bounded priors only. Unknown regions receive no depth weight.
    depth_weight = valid.astype(float) + short * 0.25
    z = filled[:, :, 2] * ((valid | short).astype(float))
    return z, depth_weight, valid, short, flip, collapse, prior_spike


def cone(parent, child, angle):
    cos = np.sum(parent * child, axis=-1, keepdims=True)
    threshold = np.cos(np.radians(angle))
    ortho = child - parent * cos
    fallback = np.cross(parent, np.eye(3)[np.argmin(abs(parent), axis=-1)])
    tangent = unit(np.where(norm(ortho)[..., None] < 1.0e-7, fallback, ortho))
    return np.where(
        cos < threshold, parent * threshold + tangent * np.sin(np.radians(angle)), child
    )


def project(q):
    q = unit(q)
    # Keep the trunk and lateral axis orthogonal. The shared lateral
    # axis assumes limited shoulder roll relative to the hips.
    lat = q[:, 1] - q[:, 0] * (q[:, 1] * q[:, 0]).sum(1, keepdims=True)
    alt = np.cross(q[:, 0], np.eye(3)[np.argmin(abs(q[:, 0]), axis=-1)])
    q[:, 1] = unit(np.where(norm(lat)[:, None] < 1.0e-7, alt, lat))
    q[:, 2] = cone(q[:, 0], q[:, 2], 65.0)
    q[:, 9:11] = cone(-q[:, 0:1], q[:, 9:11], 130.0)
    q[:, 11:15] = cone(q[:, 7:11], q[:, 11:15], np.array([160, 160, 155, 155])[:, None])
    return q


def solve(xy, score, obs, short, scale, lift, fps):
    # Fit the whole clip jointly. Positions are pelvis-relative metres, with
    # x right and y down. The camera is weak perspective, with one pixel scale.
    target = (xy - xy[:, 11:13].mean(1, keepdims=True)) / scale
    z, dw, prior_ok, prior_short, flip, collapse, prior_spike = depth_prior(
        lift, target, obs, fps
    )
    goal = np.dstack([target, z])
    b = np.zeros((len(xy), 15, 3))
    b[:, 0] = goal[:, 5:7].mean(1)
    b[:, 1] = goal[:, 11] - goal[:, 12] + goal[:, 5] - goal[:, 6]
    sign = 1 if np.median(b[:, 0, 0]) >= 0 else -1
    b[:, 1, 2] = sign * np.maximum(abs(b[:, 1, 2]), 0.16)
    b[:, 2] = goal[:, 0] - b[:, 0]
    for k, j in enumerate([1, 2, 3, 4, *JOINTS], 3):
        b[:, k] = goal[:, j] - goal[:, PARENT[j]]
    # Weak signed depth seed for partially foreshortened limbs. Avoid the
    # flat stationary point when the monocular prior is unavailable.
    for k in range(7, 15):
        flat = abs(b[:, k, 2]) < 0.025
        b[flat, k, 2] = sign * (1 if k % 2 else -1) * 0.025
    # Smooth the initial directions, particularly ambiguous depth signs.
    for _ in range(3):
        b[1:-1] = 0.25 * b[:-2] + 0.5 * b[1:-1] + 0.25 * b[2:]
    q = project(b)
    weights = np.where(obs, np.clip(score, 0.3, 1.0) ** 2, np.where(short, 0.12, 0.0))
    weights[:, :5] *= 0.25
    w = np.stack([weights, weights, 0.085 * dw], axis=-1)
    reliability = np.where(obs[:, 11:13].all(1), 1.0, 0.35)
    w[:, :, :2] *= reliability[:, None, None]
    # Minimize a robust reprojection error, soft lifted-depth error, velocity
    # and acceleration penalties. Project each update onto the exact constraints.
    v = 0.0
    s = 0.0
    smooth = np.clip(fps / 30.0, 0.55, 2.0)
    for it in range(95):
        pos = F @ q
        delta = pos - goal
        grad = w * delta / np.sqrt(1 + (delta / 0.09) ** 2)
        vel = np.diff(pos, axis=0) * (0.105 * smooth**2)
        grad[1:] += vel
        grad[:-1] -= vel
        acc = np.diff(pos, n=2, axis=0) * (0.85 * smooth**4)
        grad[:-2] += acc
        grad[1:-1] -= 2 * acc
        grad[2:] += acc
        # A soft separation prior reduces left/right swaps. Avoid forcing
        # bilateral symmetry. Prefer less flexion if depth is poorly observed.
        for j in (13, 15):
            gap = ((pos[:, j] - pos[:, j + 1]) * q[:, 1]).sum(-1, keepdims=True)
            push = 0.30 * np.minimum(gap - 0.045, 0) * q[:, 1]
            grad[:, j] += push
            grad[:, j + 1] -= push
        g = F.T @ grad
        bend = (q[:, 9:11] - q[:, 13:15]) * 0.0025
        g[:, 9:11] += bend
        g[:, 13:15] -= bend
        g -= q * (g * q).sum(-1, keepdims=True)
        v = 0.9 * v + 0.1 * g
        s = 0.98 * s + 0.02 * g * g
        q = project(q - (0.025 * (1 - it / 100) + 0.0005) * v / (np.sqrt(s) + 1.0e-7))
    fitted = F @ q
    residual = norm(fitted[:, :, :2] - target)
    m = obs.copy()
    m[:, :5] = False
    ratio = np.sqrt(
        np.sum(m * residual**2, axis=1)
        / np.maximum(1e-8, np.sum(m * norm(target) ** 2, axis=1))
    )
    return dict(
        xyz=fitted,
        raw_xyz=lift,
        prior_spike=prior_spike,
        prior_valid=prior_ok,
        prior_short=prior_short,
        flip=flip,
        collapse=collapse,
        residual=ratio,
        error_px=residual * scale,
        scale=scale,
    )
