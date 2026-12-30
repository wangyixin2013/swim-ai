"""Automatic elbow and wrist repair before 3D lifting. NumPy only.

All coordinates used to learn the residual from a straight bridge are scaled
to a common swimmer size. Phase comes from the torso, never the target arm.
A missing reference contributes zero. No predictions become training labels.
"""

import itertools

import numpy as np

ARMS = (7, 8, 9, 10)
WINDOWS = (1, 3, 5, 7)


def warp(current, previous):
    """Map equal phase grids with anchored, band-limited dynamic time warping.

    Steps (1,1), (1,2), (2,1) keep the local rate between 1/2 and 2.
    Require a useful reduction in mismatch before replacing linear phase.
    """
    n = len(current)
    grid = np.arange(n, dtype=float)
    diff = current[:, None, :] - previous[None, :, :]
    cost = np.mean(diff**2, axis=-1)
    linear = np.diag(cost).mean()
    total = np.full((n, n), np.inf)
    move = np.zeros((n, n), np.int8)
    total[0, 0] = cost[0, 0]
    radius = max(1, round(0.15 * (n - 1)))
    for i in range(1, n):
        for j in range(max(1, i - radius), min(n, i + radius + 1)):
            options = (
                total[i - 1, j - 1],
                total[i - 1, j - 2] + 0.06 + 0.5 * cost[i, j - 1] if j > 1 else np.inf,
                total[i - 2, j - 1] + 0.06 + 0.5 * cost[i - 1, j] if i > 1 else np.inf,
            )
            k = options.index(min(options))
            total[i, j] = options[k] + cost[i, j]
            move[i, j] = k
    i = j = n - 1
    path = []
    while i and j:
        path.append((i, j))
        k = move[i, j]
        i -= 1 + int(k == 2)
        j -= 1 + int(k == 1)
    path.append((0, 0))
    a, b = zip(*reversed(path))
    matched = np.interp(grid, a, b)
    shifted = np.column_stack([np.interp(matched, grid, y) for y in previous.T])
    error = np.mean((current - shifted) ** 2)
    if error >= 0.9 * linear or np.allclose(matched, grid):
        return grid, False, linear
    return matched, True, error


def alignment(x, good, fps, scale, use_dtw=True):
    """Return fractional phase, two earlier frame references and the DTW mask."""
    n = len(x)
    phase = np.full(n, np.nan)
    prior = np.full((n, 2), -1.0)
    warped = np.zeros((n, 2), bool)
    out = phase, prior, warped
    if n < max(48, 1.8 * fps):
        return out
    reliable = good[:, [5, 6, 11, 12]].all(1)
    if reliable.mean() < 0.65:
        return out
    t = np.arange(n)
    torso = x[:, 5:7].mean(1) - x[:, 11:13].mean(1)
    width = max(2, round(0.10 * fps))
    kernel = np.hanning(2 * width + 3)[1:-1]
    kernel /= kernel.sum()

    def smooth(y):
        q = np.interp(t, t[reliable], y[reliable])
        q = np.clip(q, *np.percentile(q, [2, 98]))
        return np.convolve(np.pad(q, width, mode="edge"), kernel, mode="valid")

    z = np.column_stack([smooth(v) for v in torso.T])
    # Either image axis can carry the breathing signal in a diagonal view.
    candidates = []
    for v in z.T:
        if v.std() < 0.025 * scale:
            continue
        a = (v - v.mean()) / v.std()
        for lag in range(
            max(10, round(0.72 * fps)), min(round(3.5 * fps), int(n / 2.25)) + 1
        ):
            left, right = a[:-lag], a[lag:]
            corr = 2 * (left @ right) / max(1e-9, left @ left + right @ right)
            candidates.append((corr, lag, a, v.std()))
    if not candidates:
        return out
    best = max(row[0] for row in candidates)
    if best < 0.47:
        return out
    # Prefer the first strong autocorrelation peak over a multiple.
    strong = [r for r in candidates if r[0] >= best - 0.035]
    first = min(r[1] for r in strong)
    _, period, signal, _ = max(
        (r for r in strong if r[1] <= first * 1.15), key=lambda r: (r[3], r[0])
    )
    if np.percentile(signal, 95) < -0.9 * np.percentile(signal, 5):
        signal = -signal
    possible = (
        np.flatnonzero(
            (signal[1:-1] > signal[:-2])
            & (signal[1:-1] >= signal[2:])
            & (signal[1:-1] > 0.45)
        )
        + 1
    )
    peaks = []
    for i in possible[np.argsort(-signal[possible])]:
        if all(abs(i - other) > 0.60 * period for other in peaks):
            peaks.append(int(i))
    peaks.sort()
    grid = np.linspace(0, 1, 41)
    z = (z - z.mean(0)) / np.maximum(z.std(0), 0.05 * scale)
    cycles = []
    for a, b in itertools.pairwise(peaks):
        if (
            not 0.65 * period <= b - a <= 1.47 * period
            or reliable[a:b].mean() < 0.75
            or signal[a:b].min() > -0.4
        ):
            cycles.clear()
            continue
        frames = np.arange(a, b)
        f = (frames - a) / (b - a)
        phase[frames] = f
        trace = np.column_stack([np.interp(a + grid * (b - a), t, y) for y in z.T])
        for k, (lo, hi, prev) in enumerate(reversed(cycles[-2:])):
            if use_dtw:
                mapping, used, error = warp(trace, prev)
            else:
                mapping, used, error = grid * 40, False, np.mean((trace - prev) ** 2)
            if error > 0.95:
                continue
            prior[frames, k] = lo + (hi - lo) * np.interp(f, grid, mapping / 40)
            warped[frames, k] = used
        cycles.append((a, b, trace))
    return out


def features(x, valid, align, t, j, g, paired=False):
    """Predict residuals for [t,t+g). Do not read the target inside the gap."""
    phase, prior, _ = align
    m = t[:, None] + np.arange(g)
    s = t - 1
    e = t + g
    u = (np.arange(g) + 1) / (g + 1)
    A = x[s, j]
    B = x[e, j]
    d = B - A
    base = A[:, None] + u[None, :, None] * d[:, None]

    def expand(v):
        return np.broadcast_to(v, base.shape)

    def rpt(v):
        return expand(v[:, None])

    l = np.maximum(s - 1, 0)
    r = np.minimum(e + 1, len(x) - 1)
    v0 = np.where(((s > 0) & valid[l, j])[:, None], A - x[l, j], d / (g + 1))
    v1 = np.where(((e + 1 < len(x)) & valid[r, j])[:, None], x[r, j] - B, d / (g + 1))
    shoulder = 5 + (j % 2 == 0).astype(int)
    companion = np.where(j < 9, j + 2, j - 2)
    wrist = j[:, None, None] >= 9
    cols = [
        expand(1.0),
        expand(g / 7),
        expand(wrist),
        rpt(v0 / 20),
        rpt(v1 / 20),
        rpt(d / 80),
        rpt((v0 + v1) * (g + 1) / 100),
        rpt((v1 - v0) * (g + 1) / 100),
    ]
    adjacent = []
    for other in (shoulder, companion):
        loc = x[m, other[:, None]]
        start = x[s, other][:, None]
        stop = x[e, other][:, None]
        ok = valid[m, other[:, None]] & (valid[s, other] & valid[e, other])[:, None]
        if paired and other is companion:
            ok[:] = False
        adjacent.extend(
            [
                np.where(
                    ok[:, :, None],
                    (loc - start - u[None, :, None] * (stop - start)) / 20,
                    0,
                ),
                np.where(ok[:, :, None], (loc - base) / 100, 0),
            ]
        )
    cols.extend(adjacent)
    cols.extend([c * (2 * u - 1)[None, :, None] for c in list(cols)])
    angle = 2 * np.pi * phase[m, None]
    for h in (1, 2, 3):
        for trig in (np.sin, np.cos):
            z = np.nan_to_num(trig(h * angle))
            for kind in (wrist, ~wrist):
                for axis in np.eye(2):
                    cols.append(z * kind * axis)
            cols.extend(c * z for c in adjacent)
    for ref in prior.T:

        def sample(index, ref=ref):
            frame = ref[index]
            lo = np.maximum(np.floor(frame).astype(int), 0)
            hi = np.maximum(np.ceil(frame).astype(int), 0)
            jj = j[:, None]
            sh = shoulder[:, None]
            ok = (
                (frame >= 0)
                & (hi < s[:, None])
                & valid[lo, jj]
                & valid[hi, jj]
                & valid[lo, sh]
                & valid[hi, sh]
            )
            first = x[lo, jj] - x[lo, sh]
            last = x[hi, jj] - x[hi, sh]
            return first + (frame - lo)[:, :, None] * (last - first), ok

        cur, ok = sample(m)
        aa, oa = sample(s[:, None])
        bb, ob = sample(e[:, None])
        prev = cur - aa - (bb - aa) * u[None, :, None]
        off = cur + x[m, shoulder[:, None]] - base
        cols.extend(
            [
                np.where((ok & oa & ob)[:, :, None], prev / 20, 0),
                np.where((ok & valid[m, shoulder[:, None]])[:, :, None], off / 50, 0),
            ]
        )
    X = np.stack(cols, axis=-1).reshape(-1, len(cols))
    return base, X


def target_windows(mask, g):
    """Indices with both anchors and all intermediate observations."""
    ok = np.lib.stride_tricks.sliding_window_view(mask[:, 7:11], g + 2, axis=0).all(-1)
    t, j = np.nonzero(ok)
    return t + 1, j + 7


def train(x, valid, confidence, align, paired=False):
    mask = valid & (confidence >= 0.55)
    if mask[:, 7:11].sum() < 100:
        return None
    gram = rhs = None
    rows = 0
    for g in range(1, 8):
        t, j = target_windows(mask, g)
        if not len(t):
            continue
        # Limit peak memory and workload on long clips.
        ix = np.linspace(0, len(t) - 1, min(720, len(t)), dtype=int)
        t, j = t[ix], j[ix]
        base, X = features(x, valid, align, t, j, g, paired)
        Y = (x[t[:, None] + np.arange(g), j[:, None]] - base).ravel()
        if gram is None:
            gram = np.zeros((X.shape[1], X.shape[1]))
            rhs = np.zeros(X.shape[1])
        gram += X.T @ X
        rhs += X.T @ Y
        rows += len(X)
    if rows < 400:
        return None
    return np.linalg.solve(gram + np.eye(len(rhs)) * (0.05 * rows), rhs)


def choose(x, valid, confidence, candidates, paired=False):
    """Test fixed alternatives on three disjoint temporal blocks of this upload.

    Gaps do not overlap within a joint at a given length. The three blocks
    are for local model selection only, not an estimate for unseen swimmers.
    Column 0 is a straight bridge. Require repeatable gains for complexity.
    """
    scores = []
    for block in np.array_split(np.arange(len(x)), 3):
        training = valid.copy()
        training[block, 7:11] = False
        check = np.zeros_like(valid)
        check[block] = valid[block] & (confidence[block] >= 0.55)
        coefs = [train(x, training, confidence, align, paired) for align in candidates]
        if any(b is None for b in coefs):
            continue
        errors = []
        for g in (1, 3, 5, 7):
            t, j = target_windows(check, g)
            keep = []
            edges = np.zeros(17, int)
            for i, (start, joint) in enumerate(zip(t, j)):
                if start >= edges[joint]:
                    keep.append(i)
                    edges[joint] = start + g + 1
            if len(keep) < 8:
                continue
            ix = np.asarray(keep)[
                np.linspace(0, len(keep) - 1, min(len(keep), 160), dtype=int)
            ]
            t, j = t[ix], j[ix]
            target = x[t[:, None] + np.arange(g), j[:, None]]
            row = []
            for align, coef in zip(candidates, coefs):
                base, X = features(x, valid, align, t, j, g, paired)
                if not row:
                    row.append(np.mean((target - base) ** 2))
                pred = base + (X @ coef).reshape(base.shape)
                row.append(np.mean((target - pred) ** 2))
            errors.append(row)
        if len(errors) >= 2:
            scores.append(np.mean(errors, axis=0))
    if len(scores) < 2:
        return -1
    losses = np.array(scores)
    best = 0
    for i in range(1, losses.shape[1]):
        better = losses[:, i] < losses[:, best]
        if (
            better.sum() > len(losses) / 2
            and losses[:, i].mean() < 0.99**2 * losses[:, best].mean()
        ):
            best = i
    return best - 1


def detect(x, valid, confidence, align):
    """Cross-fit predictions in contiguous blocks, keeping withheld labels out of training."""
    score = np.zeros(valid.shape)
    n = len(x)
    for block in np.array_split(np.arange(n), 3):
        training = valid.copy()
        training[block, 7:11] = False
        beta = train(x, training, confidence, align)
        if beta is None:
            continue
        for g in WINDOWS:
            half = g // 2
            t, j = target_windows(valid, g)
            inside = (t + half >= block[0]) & (t + half <= block[-1])
            t, j = t[inside], j[inside]
            if len(t) < 20:
                continue
            base, X = features(x, valid, align, t, j, g)
            pred = base + (X @ beta).reshape(base.shape)
            errors = np.linalg.norm(x[t + half, j] - pred[:, half], axis=1)
            # Conservative, per-window cutoff to protect genuine rapid pulls.
            ref = errors[confidence[t + half, j] >= 0.55]
            if len(ref) < 20:
                continue
            med = np.median(ref)
            cutoff = max(22.0, med + 5 * 1.4826 * np.median(abs(ref - med)))
            score[t + half, j] = np.maximum(score[t + half, j], errors / cutoff)
    return score > 1


def refine(relative, origin, good, bad, confidence, fps, scale, limits, bridge, shape):
    """Return repaired coordinates and audit data, retaining long gaps as unsupported."""
    align = alignment(relative, good, fps, scale, False)
    phase, prior, warped = align
    factor = 250 / scale
    x = relative * factor
    flagged = np.zeros_like(good)
    used = np.zeros_like(good)
    have_cycles = (prior[:, 0] >= 0).sum() >= 12
    choice = -1
    if have_cycles:
        dtw = alignment(relative, good, fps, scale, True)
        candidates = [align, dtw] if dtw[2].any() else [align]
        choice = choose(x, good, confidence, candidates)
        if choice >= 0:
            align = candidates[choice]
            phase, prior, warped = align
    if choice >= 0:
        flagged = detect(x, good, confidence, align)
        good[flagged] = False
        bad[flagged] = True
    xy, short = bridge(relative, good, max(1, round(0.25 * fps)))
    if choice >= 0 and short[:, 7:11].any():
        beta = train(x, good, confidence, align)
        paired_beta = None
        checked_pair = False
        if beta is not None:
            for g in range(1, 8):
                holes = np.lib.stride_tricks.sliding_window_view(
                    short[:, 7:11], g, axis=0
                ).all(-1)
                t, j = np.nonzero(holes)
                j += 7
                keep = (t > 0) & (t + g < len(x))
                t, j = t[keep], j[keep]
                keep = good[t - 1, j] & good[t + g, j]
                t, j = t[keep], j[keep]
                if not len(t):
                    continue
                m = t[:, None] + np.arange(g)
                paired = ~good[m, np.where(j < 9, j + 2, j - 2)[:, None]].any(1)
                for group in (False, True):
                    select = paired == group
                    if not select.any():
                        continue
                    coef = beta
                    if group:
                        if not checked_pair:
                            checked_pair = True
                            if choose(x, good, confidence, [align], True) >= 0:
                                paired_beta = train(x, good, confidence, align, True)
                        coef = paired_beta
                    if coef is None:
                        continue
                    a, k = t[select], j[select]
                    base, X = features(x, good, align, a, k, g, group)
                    delta = (X @ coef).reshape(base.shape) / factor
                    mid = m[select]
                    # Back off toward the bridge to keep every filled step within the cap.
                    pending = np.ones(len(a), bool)
                    for weight in (1.0, 0.5, 0.25, 0.125):
                        cand = base / factor + weight * delta
                        path = np.concatenate(
                            [
                                relative[a - 1, k][:, None],
                                cand,
                                relative[a + g, k][:, None],
                            ],
                            axis=1,
                        )
                        speed = np.linalg.norm(np.diff(path, axis=1), axis=2).max(1)
                        screen = cand + origin[mid]
                        safe = (
                            (speed <= limits[k] * scale / fps + 1e-8)
                            & (screen >= 0).all((1, 2))
                            & (screen < shape).all((1, 2))
                        )
                        use = safe & pending
                        xy[mid[use], k[use, None]] = cand[use]
                        used[mid[use], k[use, None]] = True
                        pending &= ~use
                        if not pending.any():
                            break
    audit = {
        "stroke_phase": phase,
        "stroke_model": np.asarray(choice),
        "prior_frames": prior,
        "dtw_used": warped,
        "ridge_used": used,
        "regression_outlier": flagged,
    }
    return xy, short, audit
