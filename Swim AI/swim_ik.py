r"""SwimAI 0.11 | Per-joint cleanup and constrained IK for version 0.10.
Stop SwimAI and save beside start.bat. Run python swim_ik.py and then .\start.bat.
Open the saved video and click Analyze 3D. No package or model downloads.
The previous source files are backed up under .ik-backup-*.
See physics/SWUM.md for angle conventions, estimates and limitations.
"""
from pathlib import Path
from base64 import b64decode
from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil
import sys
import zlib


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
    if not (root / "backend" / "chat.py").is_file():
        raise ValueError("Use the Swim AI app folder with the working LangChain integration.")
    if not (root / "backend" / "conversations.py").is_file():
        raise ValueError("This update requires the SwimAI video chat version.")
    if not (root / "vision" / "waist.py").is_file():
        raise ValueError("This update requires the SwimAI per-frame waist tracker with jump repair.")
    for name in ("physics/swim3d.py","physics/retarget.py","models/swim3d/lifter-swimxyz-realistic.onnx","models/swim3d/smpl-regressor-coco.onnx"):
        if not (root / name).is_file():
            raise ValueError("Missing " + name + ". Run the previous swim_3d.py updater first.")
    changes = {}
    for name, item in PATCH.items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("Unexpected path: " + name)
        old = path.read_bytes() if path.is_file() else None
        if old is not None:
            if digest(old) == item["new"] or digest(old.replace(b"\r\n",b"\n"))==item["new"]:
                continue
            if digest(old.replace(b"\r\n", b"\n")) not in item["old"]:
                raise ValueError("Local changes detected in " + name + ". No files changed.")
        if "source" in item:
            new = item["source"].encode("utf-8")
        else:
            new = zlib.decompress(b64decode(item["asset"]))
        if digest(new) != item["new"]:
            raise ValueError("Incompatible app files. No files changed: " + name)
        changes[name] = (old, new)

    if not changes:
        print("SwimAI IK is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".ik-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".ik-backup-", dir=root))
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
    print("SwimAI IK installed. Run .\\start.bat and click Analyze 3D on your saved clip.")


PATCH = {}
PATCH['physics/ik.py'] = {
    'old': [],
    'new': 'ddd627d07002b7d301203902506803880d3b993c301546f4dc3cf992c38f69d4',
    'source': r'''"""Robust joint tracks and projected-gradient inverse kinematics. NumPy only."""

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


def clean_image(p, w, h, fps):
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
    floor = scale * np.array(
        [0.10] * 5
        + [0.125] * 2
        + [0.18] * 2
        + [0.22] * 2
        + [0.125] * 2
        + [0.16] * 2
        + [0.20] * 2
    )
    bad = spikes(seed - origin[:, None], ok, floor, fps)
    # Limit false positives from transient errors in the motion estimate.
    bad &= spikes(seed, ok, 0.65 * floor, fps) | (
        norm(seed - np.median(seed, axis=0)) > floor * 0.70
    )
    for j, typical in zip(JOINTS, LENGTHS[7:]):
        a = PARENT[j]
        too_long = norm(seed[:, j] - seed[:, a]) > 1.55 * typical * scale
        bad[:, j] |= ok[:, j] & ok[:, a] & ~bad[:, a] & too_long
    good = ok & ~bad
    if not (good[:, 11] & good[:, 12]).any():
        raise ValueError("Both hips must be visible together.")
    scale = scale_of(seed, good)
    xy, short = bridge(seed, good, max(1, round(0.25 * fps)))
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
    prior_spike = spikes(aligned, valid, 0.16, fps)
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
''',
}
PATCH['physics/retarget.py'] = {
    'old': ['caafcc2b7778219d6b1e63de07fa5a43de497d069462bc5a299348419dc06d8e'],
    'new': '66c6d5ddedbc700dfca401e9e05ce65280f5d4e17668939ecfdea1bc2583e4c3',
    'source': r'''"""Map the local SMPL body rotations to the Swumsuit 8.4 joint convention."""

import numpy as np
from .swim3d import rotation6d, fill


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
        boundary = np.mean(abs(data["pose6d"][i] - data["pose6d"][j]))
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


def euler(r):
    # Extrinsic XYZ in degrees (Rz Ry Rx). Only the continuous branch is used.
    x = np.arctan2(r[..., 2, 1], r[..., 2, 2])
    y = np.arctan2(-r[..., 2, 0], np.hypot(r[..., 0, 0], r[..., 1, 0]))
    z = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    return np.rad2deg(np.unwrap(np.stack((x, y, z), -1), axis=0))


def channels(e):
    # Swumsuit's SMPL importer uses a T pose. Child transformations precede parents.
    axes = []
    vectors = []

    def block(seg, axis, values):
        axes.append((seg, axis))
        vectors.append(np.broadcast_to(values, (len(e),)))

    for seg in [16, 18, 20, 17, 19, 21]:
        block(seg, 2, 90.0)
    for seg in [16, 18, 20, 17, 19, 21]:
        block(seg, 3, 90.0 if seg % 2 else -90.0)
    for seg in [14, 15]:
        block(seg, 2, -80.0)
    block(4, 4, -5.0)
    block(4, 7, 5.0)

    def joint(seg, j, offset=0):
        for k, axis in enumerate((2, 3, 1)):
            block(seg, axis + offset, e[:, j, k] * (0.3 if offset else 1.0))

    for limb in ("arm", "leg"):
        for side in range(2):
            root, first = (
                (16 + side, 17 - side) if limb == "arm" else (1 + side, 11 - side)
            )
            stride = 2 if limb == "arm" else 3
            for i in range(3):
                for k in range(i, -1, -1):
                    joint(first + 2 * i, root + k * stride)
    for side in range(2):
        joint(4, 13 + side, 6 if not side else 3)
        for seg in [17 - side, 19 - side, 21 - side]:
            joint(seg, 13 + side)
    joint(7, 15)
    for seg in [6, 7]:
        joint(seg, 12)
    for j, first in [(9, 3), (6, 2), (3, 1)]:
        for seg in [*range(first, 8), *range(16, 22)]:
            joint(seg, j)
    for seg in range(1, 22):
        for k, axis in enumerate([2, 3, 1]):
            block(seg, axis, e[:, 0, k] - (90.0 if k == 0 else 0.0))
    return np.asarray(axes), np.array(vectors)


def fit(p, data, clip, start, end):
    idx, source = cycle(p, data, clip, start, end)
    fps = clip["fps"]
    period = len(idx) / fps
    raw = data["pose6d"][idx, :21]
    # Periodic smoothing before converting rotations, including across the join.
    d = np.arange(len(idx))
    w = np.minimum(d, len(d) - d)
    weights = np.exp(-0.5 * (w / max(1.0, len(d) * 0.045)) ** 2)
    mat = weights[(d[:, None] - d) % len(d)] * (~data["review"][idx])[None, :]
    mat /= mat.sum(axis=1, keepdims=True)
    local = rotation6d((mat @ raw.reshape(len(idx), -1)).reshape(raw.shape))
    e = np.zeros((len(idx), 22, 3))
    e[:, 0, 0] = 90.0
    e[:, 1:] = euler(local)
    step = float(abs(np.roll(e, -1, axis=0) - e).max())
    if step > 90:
        raise ValueError(
            "SMPL rotations jump at the cycle boundary or between frames. Choose a steadier cycle."
        )
    axes, values = channels(e)
    return (
        axes,
        values,
        dict(
            start=idx[0].item() / fps,
            end=(idx[-1].item() + 1) / fps,
            period=period,
            keyframes=idx.tolist(),
            period_method=source,
            review_count=int(data["review"][idx].sum()),
            max_euler_step=round(step, 2),
            assumptions="Experimental 3D simulation with approximate segment lengths. SMPL after IK supplies 21 local rotations. Pelvis orientation is fixed relative to the model. SWUM supplies body size (1.705 m, 64.9 kg) and still-water settings.",
            euler=e,
        ),
    )
''',
}
PATCH['physics/swum.py'] = {
    'old': ['9b0a171a49445226767c7f97487fe9282133a45238ebc30c98c57196e4121bf3'],
    'new': '8608b1031ba1524f86033077b9e7935e86435b0d2efbf320a246562ff2aa7346',
    'source': r'''"""SWUM 8.4.0 breaststroke pilot. Drive Swumsuit with reconstructed 3D rotations."""

from pathlib import Path
import csv
import hashlib
import json
import os
import re
import subprocess
import zipfile
import numpy as np
from . import swim3d, retarget

ASSETS = Path(__file__).resolve().parents[1] / "models" / "swum-8.4"
ENGINE = "SWUM_ENGINE_WINDOWS.EXE"
HASHES = {
    ENGINE: "5dbf969aa2f5bf0e3611f76ccc4faa3da437807c7e98a0e68f8cf7dc57ff8429",
    "joint_motion.dat": "cff5291a4a6469f23b0e87bbbe0610c599c77e3633649861e136872097f04449",
    "analysis_settings.dat": "e3a822149ea12b19c038992b9c1ae23f98076e6b377a31fb7dfd05484915dcb8",
    "body_geometry.dat": "4526c4bb9405f6c936280e20c164c6fde214cac62066afa7003dc9ba46cb3d53",
}
NAMES = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()


def asset(name):
    p = ASSETS / name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(
            f"Missing or unexpected {name}. Run python swim_swum.py in the app folder."
        )
    return p


def extract(path, clip, folder, progress):
    """COCO order, original image pixels, including raw low-score detections."""
    import cv2
    from vision.waist import HipTracker

    cache = folder / "pose17-v1.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            return f["poses"], str(f["provider"])
    cap = cv2.VideoCapture(str(path))
    tracker = HipTracker()
    poses = []
    try:
        for i in range(clip["frames"]):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if (w, h) != (clip["width"], clip["height"]):
                raise ValueError(
                    "Resolution changed in this shot. Use one continuous view."
                )
            scale = min(1, 720 / max(w, h))
            small = cv2.resize(
                frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            pts = tracker.predict(small)
            tracker.calls += 1
            pts[:, :2] *= [w / small.shape[1], h / small.shape[0]]
            poses.append(pts.astype(np.float32))
            if i % 3 == 0:
                progress(int(78 * (i + 1) / clip["frames"]))
    finally:
        cap.release()
        tracker.close()
    if len(poses) < 2 or len(poses) < clip["frames"] - 1:
        raise ValueError(
            "Could not decode all frames. Export one continuous MP4 and try again."
        )
    poses = np.array(poses)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, poses=poses, provider=tracker.provider)
    tmp.replace(cache)
    return poses, tracker.provider


def project(out, axes, values, info):
    e = info.pop("euler")
    np.savetxt(out / "smpl_euler.txt", e.reshape(len(e), 66), fmt="%.9f")
    lines = [str(values.shape[1])]
    for pair, seq in zip(axes, values, strict=True):
        lines.append(f"{pair[0]} {pair[1]}")
        lines.extend(f"{x:.7f}" for x in seq)
    lines.append("0 0")
    (out / "joint_motion.dat").write_text("\n".join(lines) + "\n", encoding="ascii")
    (out / "body_geometry.dat").write_bytes(asset("body_geometry.dat").read_bytes())
    settings = asset("analysis_settings.dat").read_text("ascii")
    settings, n = re.subn(
        r"(?m)^cycle=\n[^\n]+", f"cycle=\n {info['period']:.9f}", settings
    )
    if n != 1:
        raise ValueError("Unexpected analysis settings.")
    (out / "analysis_settings.dat").write_text(settings, encoding="ascii")
    (out / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out / "Output_data").mkdir()


def read_series(path):
    # Swumsuit stores dimensionless series. Header lines 6 and 7 are multipliers.
    lines = path.read_text("ascii").replace("D+", "E+").replace("D-", "E-").splitlines()
    multiplier = float(lines[6].strip("# "))
    values = np.array(
        [[float(x) for x in row.split()[:2]] for row in lines[9:] if row.strip()]
    )
    if len(values) < 2 or not np.isfinite(values).all() or not np.isfinite(multiplier):
        raise ValueError("SWUM did not produce a finite time series.")
    return values[:, 0], values[:, 1] * multiplier


def results(out):
    time, v = read_series(out / "velocity_x.dat")
    ft, force = read_series(out / "force_x_000whole_body.dat")
    # The supplied swimmer faces negative world X. Select the last complete cycle.
    if abs(time[-1] - 10) > 0.001 or ft[-1] < 9.95:
        raise ValueError("Simulation ended early.")
    vs = (time > 9.00001) & (time <= 10.00001)
    fs = (ft >= 8.99999) & (ft < 9.99999)
    if vs.sum() != 72 or fs.sum() != 72:
        raise ValueError("Incomplete final cycle.")
    velocity = -v[vs]
    return {
        "mean": round(float(velocity.mean()), 4),
        "velocity": velocity.round(5).tolist(),
        "net_force": (-force[fs]).round(4).tolist(),
        "velocity_phase": (time[vs] - 9).round(6).tolist(),
        "force_phase": (ft[fs] - 9).round(6).tolist(),
    }


def simulate(out):
    if os.name != "nt":
        raise ValueError(
            "The bundled integration uses the Windows SWUM engine. The project is ready to open in Swumsuit."
        )
    with (out / "engine.log").open("wb") as log:
        proc = subprocess.run(
            [str(asset(ENGINE).resolve())],
            cwd=out,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    if proc.returncode or not (out / "end_flag.dat").exists():
        raise ValueError(
            "SWUM did not finish. Check engine.log inside the project ZIP."
        )
    return results(out / "Output_data")


def run(folder, source, clip, start, end, progress):
    cache = folder / "pose17-v1.npz"
    cached = cache.exists()
    poses, device = extract(source, clip, folder, progress)
    progress(79)
    obj = {
        "pipeline": "swimxyz-ik-v2",
        "device": device,
        "cached": cached,
        "frames": len(poses),
        "names": NAMES,
    }
    # Each run is isolated so a failed solve can never display another run's numbers.
    from uuid import uuid4

    key = uuid4().hex
    out = folder / ("swum-" + key)
    out.mkdir()
    obj["key"] = key
    with (out / "pose17.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["frame", "seconds"]
            + [name + "_" + s for name in NAMES for s in ("x_px", "y_px", "score")]
        )
        for i, row in enumerate(poses):
            writer.writerow([i, round(i / clip["fps"], 6), *row.flatten().tolist()])
    normalized = poses.astype(np.float64)
    normalized[:, :, :2] /= [clip["width"], clip["height"]]
    normalized[~np.isfinite(normalized).all(axis=2)] = 0
    (out / "skeleton.json").write_text(
        json.dumps(
            normalized.round(5).tolist(), allow_nan=False, separators=(",", ":")
        ),
        encoding="utf-8",
    )
    try:
        data = swim3d.reconstruct(poses, clip, progress)
        obj["pose3d"] = swim3d.export(out, data, clip, NAMES)
        progress(86)
        if clip.get("mode") == "flume":
            raise ValueError(
                "3D pose only. The still-water SWUM settings do not represent an infinite pool."
            )
        axes, values, info = retarget.fit(data["clean_xy"], data, clip, start, end)
        project(out, axes, values, info)
        obj["fit"] = info
        progress(89)
        obj["result"] = simulate(out)
    except (ValueError, OSError, subprocess.TimeoutExpired, IndexError) as exc:
        obj["warning"] = (
            str(exc)
            if isinstance(exc, ValueError)
            else "The Windows solver failed or timed out. Check the local log and project files."
        )
    (out / "run.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8"
    )
    progress(98)
    with zipfile.ZipFile(out / "project.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for file in out.rglob("*"):
            if file.is_file() and file.name != "project.zip":
                z.write(file, file.relative_to(out))
    return obj
''',
}
PATCH['physics/swim3d.py'] = {
    'old': ['bc6444ac275d04625baa7acf6076518fb00754e14c927f6c3b188e6d60f58b01'],
    'new': 'c51b4c48821790b907740ebc304726665355a48de1bf3b46b76ccf464cf376bc',
    'source': r'''"""Pelvis-relative SwimXYZ poses. No GPU, torch, SMPL mesh or SciPy required."""

from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np
from . import ik

MODELS = Path(__file__).resolve().parents[1] / "models" / "swim3d"
WEIGHTS = {
    "lifter-swimxyz-realistic.onnx": "e7d71fc8cde7a3cb634020dae1ffa9366b2b6d364b9da525b1809d7c5b4b32b0",
    "smpl-regressor-coco.onnx": "3557e31cb494dae0e7857eededcf1dcf5b383ea26f94ed6133989ba73a555598",
}
JOINTS = ["left_knee", "right_knee", "left_elbow", "right_elbow"]
TRIPLETS = [[11, 13, 15], [12, 14, 16], [5, 7, 9], [6, 8, 10]]
SMPL_NAMES = "left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hand right_hand".split()


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-8)


def windows(x):
    # Same-length inference. Each prediction belongs to the centre of its window.
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((13, 13), (0, 0), (0, 0)), mode="edge"), 27, axis=0
    ).transpose(0, 3, 1, 2)


def infer(name, x, outputs):
    path = MODELS / name
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != WEIGHTS[name]:
        raise ValueError(
            "Missing or changed " + name + ". Run python swim_3d.py beside start.bat."
        )
    try:
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(path), sess_options=opt, providers=["CPUExecutionProvider"]
        )
        inp = session.get_inputs()[0]
        w = windows(x)
        if tuple(inp.shape[1:]) != w.shape[1:]:
            raise ValueError("Unexpected input shape")
        batches = []
        for i in range(0, len(w), 64):
            batches.append(
                session.run(
                    list(outputs),
                    {inp.name: np.ascontiguousarray(w[i : i + 64], dtype=np.float32)},
                )
            )
        result = [
            np.concatenate(parts).astype(float) for parts in zip(*batches, strict=True)
        ]
        for a, shape in zip(result, outputs.values(), strict=True):
            if a.shape != (len(x), *shape) or not np.isfinite(a).all():
                raise ValueError("Invalid output")
        return result
    except Exception as e:
        raise ValueError(f"{name} inference failed. {str(e)[:240]}") from e


def fill(x, good):
    # For model input only. Retain original confidence masks in exports.
    t = np.arange(len(x))
    y = x.reshape(len(x), -1).copy()
    if not good.any():
        raise ValueError("No usable observations for this pose.")
    for v in y.T:
        v[:] = np.interp(t, t[good], v[good])
    return y.reshape(x.shape)


def canonical(xyz):
    # Body axes: +X to the swimmer's left, +Y along torso, +Z by right-hand rule.
    p = xyz - xyz[:, 11:13].mean(1, keepdims=True)
    lateral = p[:, 11] - p[:, 12]
    axis = unit(lateral)
    torso = p[:, 5:7].mean(1)
    front = np.cross(axis, torso)
    valid = (norm(lateral) > 0.035) & (norm(front) > 0.10)
    basis = np.stack([axis, np.cross(unit(front), axis), unit(front)], axis=-1)
    return fill(p[:, 5:] @ basis, valid), valid


def rotation6d(x):
    # Continuous 6D representation, two rows. Right-handed Gram-Schmidt.
    a = unit(x[..., :3])
    c = np.cross(a, x[..., 3:])
    if np.any(norm(c) < 1e-6):
        raise ValueError("Degenerate SMPL rotation. Check the joint export.")
    c = unit(c)
    return np.stack([a, np.cross(c, a), c], axis=-2)


def bends(xyz):
    a, b, c = xyz[:, np.asarray(TRIPLETS)].transpose(2, 0, 1, 3)
    return np.degrees(
        np.arctan2(norm(np.cross(b - a, c - b)), ((b - a) * (c - b)).sum(-1))
    )


def reconstruct(p, clip, step):
    w, h = clip["width"], clip["height"]
    xy, visible, bad, short, scale = ik.clean_image(p, w, h, clip["fps"])
    screen = xy * (2.0 / w) - [1, h / w]
    (xyz,) = infer("lifter-swimxyz-realistic.onnx", screen, {"keypoints3d": (17, 3)})
    step(81)
    xyz -= xyz[:, 11:13].mean(1, keepdims=True)
    data = ik.solve(xy, p[:, :, 2], visible, short, scale, xyz, clip["fps"])
    xyz = data["xyz"]
    body, good = canonical(xyz)
    raw, betas = infer(
        "smpl-regressor-coco.onnx", body, {"body_pose6d": (23, 6), "betas": (10,)}
    )
    step(84)
    unsupported = ~(visible | short)
    review = (
        (~good)
        | (data["residual"] > 0.24)
        | data["collapse"]
        | unsupported[:, 5:].any(1)
        | (visible[:, 5:].sum(1) < 8)
    )
    return dict(
        **data,
        score=p[:, :, 2],
        input_pose=p,
        pose6d=raw,
        betas=betas,
        angles=bends(xyz),
        valid=visible[:, TRIPLETS].all(-1) & good[:, None],
        review=review,
        visible=visible,
        clean_xy=xy,
        outlier=bad,
        interpolated=short,
    )


def export(out, data, clip, names):
    fps = clip["fps"]
    n = len(data["xyz"])

    def indices(m):
        return [row.nonzero()[0].tolist() for row in m]

    ok = data["visible"]
    short = data["interpolated"]
    bad = data["outlier"]
    missing = ~ok & ~short
    prior = data["prior_valid"]
    depth = data["prior_short"]
    cleaned = data["clean_xy"].copy()
    cleaned[missing] = np.nan
    details = dict(
        names=names,
        outliers=indices(bad),
        interpolated=indices(short),
        unsupported=indices(missing),
        depth_interpolated=indices(depth),
        depth_missing=indices(~prior & ~depth),
        collapse=data["collapse"].tolist(),
    )
    (out / "repairs.json").write_text(
        json.dumps(details, separators=(",", ":")), encoding="utf-8"
    )
    overlay = np.dstack(
        [
            data["clean_xy"] / [clip["width"], clip["height"]],
            np.where(ok, data["score"], np.where(short, 1.0, 0.0)),
            short.astype(float),
        ]
    )
    overlay[missing] = 0
    (out / "skeleton.json").write_text(
        json.dumps(overlay.round(6).tolist(), allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    np.savez_compressed(out / "reconstruction.npz", **data)

    def save(name, fields, rows):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "seconds", *fields])
            for i, row in enumerate(rows):
                writer.writerow([i, round(i / fps, 6), *row])

    def repairs():
        for i in range(n):
            for j, name in enumerate(names):
                low = not ok[i, j] and not bad[i, j]
                reason = (
                    "outlier"
                    if bad[i, j]
                    else "invalid_or_low_score"
                    if low
                    else "observed"
                )
                mode = (
                    "interpolated"
                    if short[i, j]
                    else "unsupported"
                    if missing[i, j]
                    else "observed"
                )
                state = (
                    "used"
                    if prior[i, j]
                    else "interpolated"
                    if depth[i, j]
                    else "no_prior"
                )
                why = (
                    "pose_flip_or_collapse"
                    if data["collapse"][i]
                    else "missing_2d"
                    if not ok[i, j]
                    else "spike"
                    if data["prior_spike"][i, j]
                    else "geometry_or_projection"
                    if not prior[i, j]
                    else ""
                )
                yield [
                    i,
                    round(i / fps, 6),
                    name,
                    *[
                        round(float(v), 4) if np.isfinite(v) else ""
                        for v in data["input_pose"][i, j]
                    ],
                    reason,
                    mode,
                    *[round(v, 3) if np.isfinite(v) else "" for v in cleaned[i, j]],
                    state,
                    why,
                    round(data["error_px"][i, j], 3) if ok[i, j] else "",
                    bool(data["review"][i]),
                ]

    with (out / "repairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            "frame seconds joint raw_x_px raw_y_px score detection input_source clean_x_px clean_y_px depth_source depth_flag fit_error_px review_frame".split()
        )
        writer.writerows(repairs())
    save(
        "raw_lifter.csv",
        [f"{nm}_{axis}_m" for nm in names for axis in "xyz"],
        data["raw_xyz"].reshape(n, -1).round(6),
    )
    save(
        "joints3d.csv",
        [f"{nm}_{axis}_m" for nm in names for axis in "xyz"],
        data["xyz"].reshape(n, -1).round(6),
    )
    save(
        "smpl.csv",
        [f"{nm}_r{k}" for nm in SMPL_NAMES for k in range(6)]
        + [f"beta{k}" for k in range(10)],
        np.hstack([data["pose6d"].reshape(n, -1), data["betas"]]).round(6),
    )
    save(
        "angles3d.csv",
        [j + "_deg" for j in JOINTS]
        + [j + "_visible" for j in JOINTS]
        + ["review", "torso_flip", "projection_error_ratio"],
        (
            [
                *data["angles"][i].round(3),
                *data["valid"][i],
                data["review"][i],
                data["flip"][i],
                round(data["residual"][i], 4),
            ]
            for i in range(n)
        ),
    )
    view = dict(
        repairs=details,
        xyz=data["xyz"].round(5).tolist(),
        angles=data["angles"].round(2).tolist(),
        review=data["review"].tolist(),
        visible=data["valid"].tolist(),
    )
    (out / "pose3d.json").write_text(
        json.dumps(view, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    summary = {
        "repairs": {
            "outliers": int(bad.sum()),
            "interpolated": int(short.sum()),
            "unsupported": int(missing.sum()),
            "depth_interpolated": int(depth.sum()),
            "depth_missing": int((~prior & ~depth).sum()),
            "by_joint": {
                name: [int(a[:, j].sum()) for a in (bad, short, missing)]
                for j, name in enumerate(names)
            },
        },
        "ik": {
            "lengths_m": ik.LENGTHS.tolist(),
            "pixels_per_metre_assumed": float(data["scale"]),
            "median_reprojection_px": float(np.median(data["error_px"][ok])),
        },
        "review": int(data["review"].sum()),
        "flips": int(data["flip"].sum()),
        "frames": n,
        "joints": {},
    }
    for i, name in enumerate(JOINTS):
        valid = data["valid"][:, i] & ~data["review"]
        if valid.any():
            vals = data["angles"][:, i]
            peak = int(np.argmax(np.where(valid, vals, -1)))
            summary["joints"][name] = dict(
                count=int(valid.sum()),
                median=round(float(np.median(vals[valid])), 2),
                peak=round(float(vals[peak]), 2),
                frame=peak,
            )
    (out / "summary3d.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
''',
}
PATCH['physics/SWUM.md'] = {
    'old': ['b12d78395ffe150c709d4e96ad3ceaed9d6f900931e126afcafba66779803828'],
    'new': 'eef2791c560d688603228d8a7caf1f264cf682932791aee42e83e942da757d67',
    'source': r'''# SwimAI 3D

Stop the app, run `python swim_ik.py` beside start.bat and restart. New clips start in 3D. Reopening a clip restores its chat. Click **Analyze 3D** to rerun a saved clip. The worker reuses pose17-v1.npz when available. The old symmetric 2D template fit is no longer used.

For the first trial use a short side view with a single swimmer and at least two similar breaststroke cycles. The app does not identify the stroke, distinguish swimmers or detect a flume. Choose the flume label for infinite pools. That mode produces poses without a still-water simulation.

## Interpreting the results

- The overlay shows retained observations in white and interpolated 2D points in amber. Unsupported positions are hidden. The rotatable view shows the fitted 3D pose relative to the hips. Left and right refer to the swimmer. Frame numbers begin at 0.
- 3D flexion is the angle between successive limb vectors, with a straight limb at 0 degrees. Compare left and right independently. The panel and chat report the constrained angles before SMPL fitting. They can differ from the rotations used by SWUM.
- Review flags identify poor visibility or a degenerate body basis, a sudden change in torso direction exceeding 90 degrees, a collapsed torso, an unsupported body joint, or an orthographic projection residual above 24% of the image skeleton's RMS radius. This flexible camera check can miss incorrect depth. Asterisks identify repaired or incomplete inputs. Neither a good fit nor a high score establishes accuracy.
- The model sometimes reverses the depth direction. The cycle fit gives flagged frames zero direct weight. These frames may still influence nearby frames through the temporal models. Inspect the 3D motion before using a result.
- Type **Knee angles at frame 303**, **Knee angles at 10.19 seconds**, **3D pose summary**, **Stroke rate** or **Simulation summary** to query saved results without Ollama. For a specific cycle, type **Run SWUM from 9.01 to 11.06 seconds**. A range limits cycle selection. Both networks still use the complete clip for context.
- **Track waist** and **Track contrast** are separate image-speed tools in px/s. Root-relative 3D coordinates cannot provide pool-relative speed. Simulated net fluid force includes drag and is not a measurement of propulsion.

## Joint repairs and constrained inverse kinematics

Ask **Which joints did you repair at frame 102?** or **Left knee outliers**. The agent reads the saved run. The LLM never edits coordinates. The direct answers also work without Ollama.

- A joint sample means one landmark on one video frame. The robust detector measures each track separately after subtracting estimated common motion. It looks for a jump and return, compares the deviation against a median absolute deviation threshold, and checks projected limb lengths. Sudden genuine changes can trigger a false rejection.
- Bounded gaps up to approximately 0.25 s are interpolated linearly. Unbounded or longer gaps remain blank in cleaned exports. Temporal networks require dense arrays, so numerical placeholders still enter their windows. Unsupported observations have zero direct IK data weight. The solver can still estimate these positions from nearby frames and constraints.
- The depth check fits a per-frame orthographic orientation and checks the lifter's local segment lengths, projection residuals, sudden jumps, and torso collapse. Short gaps in the depth prior receive reduced weight. Missing depth priors provide no direct depth constraint. One continuous side view is assumed, with one approximate image scale and a consistent depth reflection.
- The NumPy solver minimizes robust reprojection and depth errors over the clip, with velocity and acceleration penalties and weak leg separation and extension preferences. Each update projects the directions onto a fixed skeleton. The IK model assumes 40.5 cm thighs, 40 cm shins, 29.5 cm upper arms and 25.5 cm forearms. It caps flexion at 155 degrees for knees and 160 degrees for elbows. These are adjustable heuristics in physics/ik.py. A shared lateral axis limits trunk twist. IK dimensions are separate from the downstream solver's sample geometry.
- This is an estimate from a single view. A fixed segment length, smooth trajectory or low projection error does not establish correct depth. The output can still contain incorrect limb orientation or identity swaps. The regression step can introduce further errors.

## Implementation

1. The lifter consumes 27 COCO-17 observations at the clip's original frame rate. Screen coordinates use (2x/w − 1, 2y/w − h/w). The model inputs use interpolation for keypoints with score below 0.30 or outside the image. Missing facial landmarks can use the nose. End frames are replicated. At least 27 frames are required.
2. The 3D results are centred on the midpoint of the hips. The SMPL regressor consumes 27 frames of the 12 body joints in an estimated body basis. This implementation assumes X toward the swimmer's left, Y up the torso and Z by the right-hand rule. It treats the two vectors per joint as the first two rotation rows. The exact training convention could not be independently verified. These choices and the model's transfer from synthetic training to real breaststroke need validation.
3. Cycle timing uses autocorrelation of available nose elevation, wrist reach, and 3D knee and elbow bends. Candidates span 0.85–3.6 seconds with at least two periods of data. Short intervals without a clear repeat are assumed to contain one stroke if they fall in that duration range. A complete, well-supported cycle is selected. No template motion is substituted when fitting fails.
4. The fit smooths the 6D values around the loop, orthonormalizes them and writes extrinsic XYZ angles. The first 21 local joints feed the Swumsuit 8.4 SMPL importer convention. The two terminal hand joints are unused. The regressor has no global pelvis orientation. The importer receives a constant (90,0,0) pelvis offset, cancelling its default X correction. Relative root motion is unobserved. Rotation jumps above 90 degrees stop the simulation.
5. Swumsuit uses the sample swimmer (1.705 m, 64.9 kg), initial direction, still water and fluid coefficients. Shape coefficients can vary unrealistically and are exported only. No mesh is generated. The engine repeats a single reconstructed cycle ten times. Plots show the final simulated cycle along negative world X. Treat simulated speed and force as experimental.

## Export

The project ZIP includes repairs.csv (one row per joint per frame with input flags, cleaned coordinates, depth use and fit residual), raw_lifter.csv (lifted joints before IK), pose17.csv (raw image joints), joints3d.csv (estimated pelvis-relative metres), angles3d.csv (degrees and flags), smpl.csv (raw 23 × 6 rotation components plus 10 shape coefficients), reconstruction.npz (arrays), run.json, skeleton previews and, when fitting succeeds, smpl_euler.txt (66 values per frame), fit.json, body_geometry.dat, analysis_settings.dat and joint_motion.dat. A successful Windows solve adds native outputs. If the solver fails, check engine.log.

Models and upstream terms are at https://huggingface.co/willalexm/vitpose-l-swimxyz . The updater reuses the two installed ONNX files. Inference verifies both model hashes. The project uses ONNX Runtime in SwimAI's environment with the CPU provider for the two small temporal models. The existing ViTPose GPU configuration is unchanged. Swumsuit and the reference importer are at https://www.swum.org/swumsuit/ .
''',
}
PATCH['agent/pose.py'] = {
    'old': ['78cc4bb1f9ac891e91a27f02e11b096ed44f75f29b2763324f24057ae4bd050d'],
    'new': '00716771f0bbab3dd246133eeb9d0aa0ec23b02c7efbc18f772328909bdfafa5',
    'source': r'''"""Read the latest run for this clip only, without giving the LLM filesystem access."""

import json
import re
from math import isfinite


def latest(folder):
    journal = folder / "conversation.json"
    if not journal.exists():
        return None
    messages = json.loads(journal.read_text(encoding="utf-8"))
    for message in reversed(messages):
        if message.get("target") == "swum" or message.get("kind") == "swum":
            obj = message.get("swum") or {}
            if obj.get("pipeline") not in ("swimxyz-3d-v1", "swimxyz-ik-v2"):
                return None
            return obj
    return None


def overview(obj):
    if not obj or "pose3d" not in obj:
        return "No 3D results available. Click Analyze 3D."
    a = obj["pose3d"]
    text = f"ViTPose → SwimXYZ lifter → SMPL. {a['review']}/{a['frames']} frames flagged for review, including {a['flips']} sudden torso flips. Estimated 3D flexion, 0° straight. "
    if "repairs" in a:
        text = text.replace("lifter → SMPL", "lifter → IK → SMPL").replace(
            "sudden torso flips", "raw lifter flips"
        )
    for name, s in a["joints"].items():
        text += f"{name.replace('_', ' ')} median {s['median']:.1f}°, peak {s['peak']:.1f}° at frame {s['frame']} ({s['count']} usable). "
    return text + "Flagged or low-visibility samples excluded. Depth is uncertain."


def simulation(obj):
    if not obj or "fit" not in obj:
        return "No fitted 3D cycle. " + (
            (obj or {}).get("warning") or "Click Analyze 3D."
        )
    f = obj["fit"]
    text = f"Selected {f['start']:.3f}–{f['end']:.3f} s, {f['period']:.3f} s per cycle ({60 / f['period']:.1f} cycles/min, {f['period_method']}). {f['review_count']} frames flagged. "
    if not obj.get("result"):
        return text + "No completed SWUM simulation. " + obj.get("warning", "")
    r = obj["result"]
    return (
        text
        + f"Experimental SWUM final cycle. Mean simulated forward velocity {r['mean']:.3f} m/s, range {min(r['velocity']):.3f} to {max(r['velocity']):.3f} m/s. Simulated net forward fluid force {min(r['net_force']):.1f} to {max(r['net_force']):.1f} N. Net force includes drag. No measured speed or thrust. "
        + f["assumptions"]
    )


def frame_report(folder, obj, fps, frame):
    if not obj or "pose3d" not in obj:
        return "No 3D results available. Click Analyze 3D."
    if not isinstance(frame, int) or not 0 <= frame < obj["frames"]:
        return f"Use frame 0 through {obj['frames'] - 1}."
    key = obj["key"]
    if not re.fullmatch("[a-f0-9]{32}", key):
        return "Invalid pose run."
    path = folder / ("swum-" + key) / "pose3d.json"
    if not path.is_file():
        return "Pose data missing. Click Analyze 3D."
    view = json.loads(path.read_text(encoding="utf-8"))
    angles = view["angles"][frame]
    values = [
        f"{name} {a:.1f}°"
        + ("" if ok else " (estimated from incomplete or repaired inputs)")
        for name, a, ok in zip(
            ("left knee", "right knee", "left elbow", "right elbow"),
            angles,
            view["visible"][frame],
            strict=True,
        )
    ]
    note = (
        " Flagged for review. The pose may be wrong." if view["review"][frame] else ""
    )
    return (
        f"Frame {frame} at {frame / fps:.3f} s. Estimated 3D flexion (0° straight) — "
        + ", ".join(values)
        + f". Knee difference {abs(angles[0] - angles[1]):.1f}°."
        + note
    )


def repair_report(folder, obj, frame=-1, joint=""):
    summary = (obj or {}).get("pose3d", {}).get("repairs")
    if not summary:
        return "No joint repair log for this run. Click Analyze 3D."
    if frame == -1:
        if joint:
            name = joint.lower().strip().replace(" ", "_")
            counts = summary["by_joint"].get(name)
            if not counts:
                return "Specify a single joint, for example left knee."
            a, b, c = counts
            return f"{joint} across the clip. {a} suspect 2D samples, {b} linear fills including low scores, {c} unsupported."
        return (
            f"All 17 joints. {summary['outliers']} likely 2D outliers. {summary['interpolated']} interpolated 2D samples including low scores. {summary['unsupported']} unsupported. "
            f"Depth priors interpolated for {summary['depth_interpolated']} samples and omitted for {summary['depth_missing']}. IK uses assumed lengths."
        )
    if not 0 <= frame < obj["frames"]:
        return f"Use frame 0 through {obj['frames'] - 1}."
    key = obj["key"]
    if not re.fullmatch("[a-f0-9]{32}", key):
        return "Invalid run."
    path = folder / ("swum-" + key) / "repairs.json"
    if not path.is_file():
        return "Repair log unavailable."
    data = json.loads(path.read_text(encoding="utf-8"))

    def names(field):
        return (
            ", ".join(data["names"][j].replace("_", " ") for j in data[field][frame])
            or "none"
        )

    issue = " The raw lifter flipped or collapsed." if data["collapse"][frame] else ""
    return (
        f"Frame {frame}. Suspect 2D detections — {names('outliers')}. Linear fills — {names('interpolated')}. Unsupported — {names('unsupported')}."
        f"{issue} Depth priors interpolated for {len(data['depth_interpolated'][frame])}/17 joints. No usable depth prior for {names('depth_missing')}."
    )


def direct(question, folder, fps):
    match = re.search(r"\bframe\s*#?\s*(\d{1,9})\b", question, re.I)
    at = re.search(
        r"\bat\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", question, re.I
    )
    if re.search(
        r"\b(?:repair(?:ed|s)?|interpolat(?:e|ed|ion)|outliers?|removed|flagged|cleaned|rejected)\b",
        question,
        re.I,
    ) and not re.search(r"\b(?:speed|gaps?|velocity)\b", question, re.I):
        joint = re.search(
            r"\b(?:nose|(?:left|right)[ _](?:knee|elbow|shoulder|hip|ankle|wrist|eye|ear))\b",
            question,
            re.I,
        )
        when = (
            int(match[1])
            if match
            else round(float(at[1]) * fps)
            if at and isfinite(float(at[1]) * fps)
            else -1
        )
        return "joint_repairs", repair_report(
            folder, latest(folder), when, joint[0] if joint else ""
        )
    pose = re.search(r"\b(?:knees?|elbows?|flexion|angles?|pose|3d)\b", question, re.I)
    if (match and (pose or question.lower().startswith("frame"))) or (at and pose):
        frame = (
            int(match[1])
            if match
            else round(float(at[1]) * fps)
            if isfinite(float(at[1]) * fps)
            else -1
        )
        return "pose_at_frame", frame_report(folder, latest(folder), fps, frame)
    if re.fullmatch(
        r"(?:what(?:'s| is) (?:my |the )?)?(?:stroke rate|cycle time|simulation summary|swum summary|simulated speed)[?!. ]*",
        question,
        re.I,
    ):
        return "simulation_summary", simulation(latest(folder))
    if re.fullmatch(
        r"(?:3D pose summary|knee angles|3D tracking quality)[?!. ]*", question, re.I
    ):
        return "pose_summary", overview(latest(folder))
    return None
''',
}
PATCH['agent/tools.py'] = {
    'old': ['2aa0388e9d0e31b2a629b147856f1f3d6fdaa938d6385040f0f12f60069e34b9'],
    'new': '3361d536ac25af0abe7c97595901d540d524805da84b98996df8cc26f8070158',
    'source': r'''"""Compute facts in Python. Each tool is bound to one video by FastAPI."""

from math import isfinite
from statistics import mean, pstdev

from langchain.tools import tool


def make_tools(clip, run, folder=None):
    rows = run["samples"] if run else []
    valid = [
        s
        for s in rows
        if isinstance(s.get("speed_px_s"), (float, int)) and isfinite(s["speed_px_s"])
    ]
    missing = "No usable speed measurements. Motion analysis has no result. Try a different interval in chat."

    cleanup = (run or {}).get("speed_cleanup")
    quality = (
        f"Includes {cleanup['filled']} linearly interpolated speeds. "
        if cleanup
        else ""
    )

    @tool
    def clip_info() -> str:
        """Read this video's dimensions, frame rate, length and camera label."""
        return (
            f"{clip['width']} x {clip['height']} pixels, {clip['fps']} fps, "
            f"{clip['duration']} seconds. Recording setup: {clip['mode']}."
        )

    @tool
    def tracking_quality() -> str:
        """Check coverage, reliability limits, image resolution and tracking interval."""
        if not rows:
            return missing
        return (
            f"{len(valid)}/{len(rows)} usable speed samples in {rows[0]['seconds']:.2f}–{rows[-1]['seconds']:.2f} s. "
            f"Camera setting: {run['settings']['camera']}. Method: {run.get('method', 'optical flow')}. "
            f"Working image: {run['width']} x {run['height']}. "
            f"{quality}Coverage does not measure accuracy. Check the tracking dots for drift."
        )

    @tool
    def speed_summary() -> str:
        """Find lowest and highest signed projected image speeds, timestamps and variation."""
        if not valid:
            return missing

        def describe(row):
            pct = row.get("relative_percent")
            rel = (
                f" ({pct:.1f}% of interval mean)"
                if pct is not None and len(valid) == len(rows)
                else ""
            )
            return f"{row['speed_px_s']:.2f} px/s{rel} at {row['seconds']:.2f} s"

        speeds = [r["speed_px_s"] for r in valid]
        return (
            (
                "Waist estimate from the hip midpoint. "
                if run["settings"].get("target") == "waist"
                else ""
            )
            + f"Lowest {describe(min(valid, key=lambda r: r['speed_px_s']))}. "
            f"Highest {describe(max(valid, key=lambda r: r['speed_px_s']))}. "
            f"Sample mean {mean(speeds):.2f} px/s. Standard deviation {pstdev(speeds):.2f} px/s. "
            f"{len(valid)}/{len(rows)} samples usable. Gaps excluded. "
            f"{quality}Signed motion in the image only. Physical swimming speed and force are unknown."
        )

    tools = [clip_info, tracking_quality, speed_summary]
    if folder is not None:
        from .pose import latest, overview, simulation, frame_report, repair_report

        obj = latest(folder)
        if obj:

            @tool
            def pose_summary() -> str:
                """Get 3D knee and elbow angle statistics and tracking warnings."""
                return overview(obj)

            @tool
            def pose_at_frame(frame: int = 0) -> str:
                """Read estimated left/right knee and elbow flexion in degrees at a zero-based video frame."""
                return frame_report(folder, obj, clip["fps"], frame)

            @tool
            def simulation_summary() -> str:
                """Read 3D cycle timing, SWUM simulated velocity and net fluid force."""
                return simulation(obj)

            tools.extend([pose_summary, pose_at_frame, simulation_summary])
            if "repairs" in obj.get("pose3d", {}):

                @tool
                def joint_repairs(frame: int = -1, joint: str = "") -> str:
                    """Look up outliers, interpolation and unsupported joints. Use -1 for clip counts, or a zero-based frame. Optional joint e.g. left knee."""
                    return repair_report(folder, obj, frame, joint)

                tools.append(joint_repairs)
    return tools
''',
}
PATCH['agent/prompts.py'] = {
    'old': ['52d7ce05c2024b354b32d460d76d48280188d9ba549c3cd1a3adf7ef92263205'],
    'new': 'ca53a30fe1331d340b1643504e0184a1dd5d842f2f7364d0bdb111cc88c66913',
    'source': r'''SYSTEM = """You are SwimAI. Only the current clip is available. Always call a relevant tool before answering, even for earlier results. Treat conversation history as context only. Answer in 1–3 sentences using tool evidence.
Use joint_repairs for interpolation and outliers. Treat 3D fits as estimates with assumed segment lengths. Use pose_summary for 3D quality or joint angles, pose_at_frame for individual frames (zero-based), and simulation_summary for stroke timing, SWUM, speed in m/s and net force in N. Explicitly label these as estimates or simulations. Flag uncertain depth and poor tracking. Never turn net force into propulsive force, assume body size, or diagnose technique. Only use speed_summary and tracking_quality for separate image tracking in px/s. Use clip_info for video details. No tool means no such result yet. Suggest Analyze 3D if needed. You cannot see the video or run jobs yourself."""

EVIDENCE_REMINDER = """Your previous reply did not include a successful tool call.
Before answering the user's original message, make a valid call to a relevant
available tool. For a greeting or a general request for help, call clip_info.
After reading the tool result, answer the original message briefly. Do not merely
say you will use a tool: invoke it. Do not invent observations or measurements."""
''',
}
PATCH['backend/conversations.py'] = {
    'old': ['aea36d0baf4857da97a619525736b4d05286130b46be4041f374927ff0f255ef'],
    'new': '57f17aff45d4c869deab3fce68e7ecdff7d520983f37af0b6e389cf33001f179',
    'source': r'''"""Per-clip history and automatic tracking. One worker keeps CPU use bounded."""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import FileResponse
from physics import swum
from agent.pose import direct

from vision.automatic import scan
from vision.speed_gaps import fill_waist_speeds

from .chat import Ask

log = logging.getLogger("swimai.conversations")
PAIR = re.compile(
    r"(?<![\d.\-])(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\s*(?:to|through|until|and|[-–—])\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?(?![\d.])",
    re.IGNORECASE,
)
AT = re.compile(r"\bat\s+(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", re.IGNORECASE)


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


def target_request(text, current):
    """Resolve explicit tracker requests before invoking the language model."""
    if re.search(r"\b(?:don't|do not|stop|never|without)\b", text, re.IGNORECASE):
        return None
    if re.search(r"\b(?:waist|hips?|pelvis|vitpose)\b", text, re.IGNORECASE):
        target = "waist"
    elif re.search(r"\bcontrast\b", text, re.IGNORECASE):
        target = "contrast"
    else:
        return None
    command = re.search(
        r"\b(?:re-?)?(?:track|analy[sz]e|run|scan|switch|use|try|measure|calculate)\b",
        text,
        re.IGNORECASE,
    )
    if command or (
        current != target
        and re.search(
            r"\b(?:speed|fast|velocity|motion|tracking)\b", text, re.IGNORECASE
        )
    ):
        return target
    return None


def last_result(messages):
    return next(
        (m for m in reversed(messages) if m.get("kind") in ("analysis", "notice")),
        {},
    )


def at_time(run, time):
    rows = run["samples"] if run else []
    if not rows or not rows[0]["seconds"] <= time <= run["settings"]["end"]:
        return "That time is outside my latest results. Ask me to analyze an interval containing it."
    row = min(rows, key=lambda s: abs(s["seconds"] - time))
    if row["speed_px_s"] is None:
        return "Tracking was unavailable at that point. I left a gap."
    if row.get("speed_source") == "linear":
        return f"At {row['seconds']:.2f} s, the interpolated waist speed was {row['speed_px_s']:.2f} px/s."
    point = (
        "hip midpoint" if run["settings"].get("target") == "waist" else "contrast point"
    )
    return f"At {row['seconds']:.2f} s, the estimated {point} speed was {row['speed_px_s']:.2f} px/s."


def report(run):
    valid = [r for r in run["samples"] if r["speed_px_s"] is not None]
    low = min(valid, key=lambda s: s["speed_px_s"])
    high = max(valid, key=lambda s: s["speed_px_s"])
    mode = run["settings"]["camera"]
    note = {
        "screen": "I could not verify camera movement. This shows screen motion only.",
        "moving": "I estimated camera movement from background features.",
        "fixed": "I treated the camera as stationary.",
    }[mode]
    waist = run["settings"].get("target") == "waist"
    label = (
        "Waist speed (estimated from the midpoint of both hips)"
        if waist
        else "The contrast point's speed"
    )
    detail = ""
    if waist and "pose_device" in run:
        detail = (
            f"ViTPose ({run['pose_device']}) processed {run['pose_calls']} frames. "
            f"{run['pose_detections']} hip positions passed the checks. "
            f"Frames interpolated after sudden jumps: {run.get('interpolated_frames', 0)}. "
            f"{run['usable']} frames had usable speed estimates. "
        )
    if info := run.get("speed_cleanup"):
        detail += (
            f"Linear interpolation filled {info['filled']} missing speed samples. "
            f"{info['unfilled']} remain missing. "
        )
    return (
        f"{detail}{label} ranged from {low['speed_px_s']:.1f} px/s at {low['seconds']:.2f} s "
        f"to {high['speed_px_s']:.1f} px/s at {high['seconds']:.2f} s. {note} "
        "Check that the marker stays on the swimmer."
    )


def request_range(text, duration):
    pair = PAIR.search(text)
    if pair and re.search(
        r"\b(?:analy[sz]e|scan|check|track|rerun|from|between|during|show|speed|seconds?)\b|\d\s*s\b",
        text,
        re.IGNORECASE,
    ):
        return tuple(float(s) for s in pair.groups())
    relative = re.search(r"\b(first|last)\s+(\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE)
    if relative:
        n = float(relative[2])
        return (0, n) if relative[1].lower() == "first" else (duration - n, duration)
    if re.fullmatch(
        r"(?i)(?:please )?(?:re-?)?(?:analy[sz]e|scan|track|run)(?: the)?(?: whole| full)?(?: video| clip)?(?: again)?[.!? ]*",
        text.strip(),
    ):
        return (0, duration)


def install_conversations(app, require, directory, ask):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swim")
    mutex = RLock()
    pending = {}
    chatting = set()

    @contextmanager
    def safe_delete(key):
        with mutex:
            if key in pending or key in chatting:
                raise HTTPException(
                    409,
                    "Wait for the current analysis or reply before deleting this clip.",
                )
            yield

    def history(folder):
        return load(folder / "conversation.json", [])

    def append(folder, *messages):
        write(folder / "conversation.json", history(folder) + list(messages))

    def run_swum(key, clip, folder, start, end):
        def progress(n):
            with mutex:
                pending[key] = {"state": "running", "progress": n, "target": "swum"}

        try:
            progress(0)
            source = folder / ("source" + Path(clip["name"]).suffix.lower())
            obj = swum.run(folder, source, clip, start, end, progress)
            msg = f"{obj['frames']} frames · ViTPose {obj['device']}. "
            if obj["cached"]:
                msg += "Reused saved joints. "
            if pose := obj.get("pose3d"):
                cleaned = pose["repairs"]
                msg += f"3D IK + SMPL. Flagged {cleaned['outliers']} suspect 2D detections. Interpolated {cleaned['interpolated']} joint samples including low-confidence gaps. {cleaned['unsupported']} remain unsupported. Review {pose['review']}/{pose['frames']} frames. "
            if "fit" in obj:
                fit = obj["fit"]
                msg += f"Selected {fit['start']:.2f}–{fit['end']:.2f} s. {60 / fit['period']:.1f} cycles/min. "
            if "result" in obj:
                msg += f"Simulated mean forward speed in the final cycle was {obj['result']['mean']:.2f} m/s. "
            msg += obj.get("warning", "")
            entry = {
                "role": "assistant",
                "kind": "swum",
                "swum": obj,
                "text": msg.strip(),
            }
        except ValueError as exc:
            entry = {"role": "assistant", "text": str(exc)}
        except Exception:
            log.exception("SWUM job failed")
            entry = {
                "role": "assistant",
                "text": "SWUM analysis failed. Check the SwimAI terminal for details.",
            }
        entry["target"] = "swum"
        with mutex:
            try:
                append(folder, entry)
            finally:
                pending.pop(key, None)

    @app.get("/api/videos/{key}/swum/{job_id}/{filename}")
    def swum_file(key: str, job_id: str, filename: str):
        folder = directory / require(key)["id"]
        if not re.fullmatch("[0-9a-f]{32}", job_id) or filename not in (
            "project.zip",
            "pose3d.json",
            "joints3d.csv",
            "angles3d.csv",
            "repairs.csv",
            "raw_lifter.csv",
            "smpl.csv",
            "smpl_euler.txt",
            "pose17.csv",
            "skeleton.json",
        ):
            raise HTTPException(404, "No such file.")
        if not any(m.get("swum", {}).get("key") == job_id for m in history(folder)):
            raise HTTPException(404, "No such project.")
        path = folder / ("swum-" + job_id) / filename
        if not path.is_file():
            raise HTTPException(404, "File unavailable.")
        if filename in ("skeleton.json", "pose3d.json"):
            return FileResponse(path, media_type="application/json")
        return FileResponse(path, filename="swum-" + job_id[:8] + "-" + filename)

    def run_job(key, clip, folder, start, end, target, question):
        def progress(n):
            with mutex:
                pending[key] = {"progress": n, "state": "running", "target": target}

        try:
            progress(0)
            source = folder / ("source" + Path(clip["name"]).suffix.lower())
            run = scan(source, clip, start, end, progress, target)
            name = uuid4().hex
            write(folder / (name + ".json"), run)
            summary = report(run)
            at = AT.search(question or "")
            if at and re.search(r"speed|fast|velocity", question, re.IGNORECASE):
                summary += " " + at_time(run, float(at[1]))
            entry = {
                "role": "assistant",
                "kind": "analysis",
                "run": name,
                "text": summary,
            }
        except ValueError as exc:
            entry = {"role": "assistant", "kind": "notice", "text": str(exc)}
        except Exception:
            log.exception("Analysis failed")
            entry = {
                "role": "assistant",
                "kind": "notice",
                "text": "I couldn't process this recording. You can still ask about its details or retry a shorter interval.",
            }
        entry["target"] = target
        with mutex:
            try:
                append(folder, entry)
            finally:
                pending.pop(key, None)

    def start_job(key, clip, folder, start, end, question=None, target="contrast"):
        if not 0 <= start < end <= clip["duration"] + 0.0001:
            raise HTTPException(
                422,
                f"Use a start and end between 0 and {clip['duration']:.2f} seconds.",
            )
        if question:
            append(folder, {"role": "user", "text": question})
        pending[key] = {"state": "queued", "progress": 0, "target": target}
        pool.submit(run_job, key, clip, folder, start, end, target, question)

    def view(key, folder):
        return {
            "messages": history(folder),
            "job": pending.get(key),
            "replying": key in chatting,
        }

    @app.get("/api/videos/{key}/thread")
    def thread(key: str):
        with mutex:
            folder = directory / require(key)["id"]
            return view(key, folder)

    @app.post("/api/videos/{key}/open")
    def open_chat(key: str, again: bool = False, motion: bool = False):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if (
                key not in pending
                and key not in chatting
                and (again or not history(folder))
            ):
                if motion:
                    start_job(
                        key,
                        clip,
                        folder,
                        0,
                        clip["duration"],
                        target=last_result(history(folder)).get("target", "contrast"),
                    )
                else:
                    pending[key] = {"state": "queued", "progress": 0, "target": "swum"}
                    pool.submit(run_swum, key, clip, folder, 0, clip["duration"])
            return view(key, folder)

    @app.get("/api/videos/{key}/runs/{run_id}")
    def playback(key: str, run_id: str):
        folder = directory / require(key)["id"]
        if not any(item.get("run") == run_id for item in history(folder)):
            raise HTTPException(404, "No such analysis.")
        data = load(folder / (run_id + ".json"))
        if not data:
            raise HTTPException(404, "Result unavailable.")
        return data

    @app.post("/api/videos/{key}/message")
    def message(key: str, body: Ask):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if key in pending or key in chatting:
                raise HTTPException(409, "Please wait for the current reply.")
            text = body.question
            messages = history(folder)
            fact = direct(text, folder, clip["fps"])
            if fact:
                name, answer = fact
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "text": answer,
                        "source": "3D analysis",
                        "evidence": [{"name": name, "result": answer}],
                    },
                )
                return view(key, folder)
            command = re.match(
                r"^(?:please )?(?:(?:run|analy[sz]e|rerun) (?:swum|3d|smpl|breaststroke)\b|swum(?: breaststroke)?(?:$| from )|(?:re-?)?analy[sz]e\b(?!.*\b(?:waist|hips?|contrast|motion|speed|vitpose)\b))",
                text,
                re.I,
            )
            if command and not re.search(
                r"\b(?:don't|do not|never|without)\b", text, re.I
            ):
                interval = request_range(text, clip["duration"]) or (
                    0,
                    clip["duration"],
                )
                start, end = interval
                if not 0 <= start < end <= clip["duration"] + 0.0001:
                    raise HTTPException(422, "Choose an interval inside this video.")
                append(folder, {"role": "user", "text": text})
                pending[key] = {"state": "queued", "progress": 0, "target": "swum"}
                pool.submit(run_swum, key, clip, folder, start, end)
                return view(key, folder)
            latest = last_result(messages)
            if re.fullmatch(
                r"interpolate(?: (?:waist )?speed(?:s)?| gaps)?[.!]?",
                text.strip(),
                re.IGNORECASE,
            ):
                previous = next(
                    (
                        m
                        for m in reversed(messages)
                        if m.get("target") == "waist" and m.get("run")
                    ),
                    None,
                )
                if not previous:
                    raise HTTPException(
                        422, "Use Track waist first. No saved waist analysis was found."
                    )
                run = load(folder / (previous["run"] + ".json"))
                if not run:
                    raise HTTPException(404, "The saved waist analysis is missing.")
                if "speed_cleanup" in run:
                    raise HTTPException(
                        422,
                        "The latest waist analysis already includes linear interpolation.",
                    )
                try:
                    fill_waist_speeds(run)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                name = uuid4().hex
                write(folder / (name + ".json"), run)
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "kind": "analysis",
                        "target": "waist",
                        "run": name,
                        "text": "Updated the last saved waist analysis without rerunning ViTPose. "
                        + report(run),
                    },
                )
                return view(key, folder)
            current = latest.get("target", "contrast")
            requested = target_request(text, current if latest.get("run") else None)
            interval = request_range(text, clip["duration"])
            if interval or requested:
                interval = interval or (0, clip["duration"])
                start_job(
                    key,
                    clip,
                    folder,
                    *interval,
                    question=text,
                    target=requested or current,
                )
                return view(key, folder)
            chatting.add(key)
        try:
            run = (
                load(folder / (latest["run"] + ".json"))
                if latest and latest.get("run")
                else None
            )
            at = AT.search(text)
            evidence = []
            if (
                at
                and not re.search(r"swum|simulat|3d", text, re.I)
                and re.search(
                    r"speed|fast|slow|velocity|moving|motion", text, re.IGNORECASE
                )
            ):
                reply = at_time(run, float(at[1]))
                source = "measurements"
            else:
                previous = [
                    {"role": m["role"], "content": m["text"][:350]}
                    for m in messages[-6:]
                ]
                if previous and previous[0]["role"] == "assistant":
                    previous.insert(
                        0,
                        {
                            "role": "user",
                            "content": "Review the analysis of this clip.",
                        },
                    )
                try:
                    result = ask(key, body, previous, run)
                except HTTPException as exc:
                    if exc.status_code != 503:
                        raise
                    try:
                        from agent.agent import check_tools
                        from agent.tools import make_tools
                    except ImportError:
                        result = {
                            "source": "tools",
                            "answer": str(exc.detail),
                            "evidence": [],
                        }
                    else:
                        values = check_tools(make_tools(clip, run, folder))
                        result = {
                            "source": "tools",
                            "answer": str(exc.detail)
                            + " Direct results are available below.",
                            "evidence": values,
                        }
                reply = result["answer"]
                evidence = result["evidence"]
                source = result["source"]
            with mutex:
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "text": reply,
                        "evidence": evidence,
                        "source": source,
                    },
                )
        finally:
            with mutex:
                chatting.discard(key)
        with mutex:
            return view(key, folder)

    return safe_delete
''',
}
PATCH['frontend/src/Thread.tsx'] = {
    'old': ['2fdeb6df91c93c74cb3a06deb25e9e344db274dd033f45bcd6d4cd46ff2e4738'],
    'new': 'e155bdd3c9bc25deaf1eddfe9c0f9ee4d640c879f5875f0ae40747e4d4ac1511',
    'source': r'''import { useEffect, useState, useRef } from "react";
import {
  ArrowLeft,
  ArrowUp,
  RefreshCw,
  Waves,
  LoaderCircle,
  ChevronDown,
} from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
import { SwumPanel, type SwumData } from "./SwumPanel";
import { Replay } from "./Replay";
type Message = {
  role: "user" | "assistant";
  kind?: string;
  text: string;
  run?: string;
  target?: string;
  swum?: SwumData;
  source?: string;
  evidence?: { name: string; result: string }[];
};
type State = {
  job: null | { state: string; progress: number; target?: string };
  replying: boolean;
  messages: Message[];
};

export function Thread({ clip }: { clip: Clip }) {
  const path = "videos/" + clip.id;
  const [state, setState] = useState<State | null>(null),
    [question, setQuestion] = useState(""),
    [error, setError] = useState(""),
    [pending, setPending] = useState(""),
    [retry, setRetry] = useState(0);

  const job = state?.job;
  const busy = !!job || !!pending || !!state?.replying || !state;
  const messages = state?.messages || [];
  const latest = messages.map((m) => !!m.run).lastIndexOf(true);
  const hipMode =
    [...messages]
      .reverse()
      .find((m) => m.kind === "analysis" || m.kind === "notice")?.target ===
    "waist";
  const showEnd = useRef(false);
  useEffect(() => {
    let active = true;
    async function open() {
      try {
        const res = await api<State>(path + "/open", { method: "POST" });
        if (active) {
          setState(res);
          if (res.messages.length > 1) showEnd.current = true;
        }
      } catch (e) {
        if (active) setError((e as Error).message);
      }
    }
    open();
    return () => {
      active = false;
    };
  }, [path, retry]);
  useEffect(() => {
    if (!job && !state?.replying) return;
    let active = true;
    const id = window.setTimeout(async () => {
      try {
        const res = await api<State>(path + "/thread");
        if (active) setState(res);
      } catch (e) {
        if (active)
          setError("Connection interrupted. Reconnect to see the result.");
      }
    }, 650);
    return () => {
      active = false;
      window.clearTimeout(id);
    };
  }, [state, retry]);
  useEffect(() => {
    if (showEnd.current || messages.length > 1 || pending)
      window.scrollTo(0, document.documentElement.scrollHeight);
  }, [messages.length, pending, !!job]);
  async function send(text: string, again = false) {
    if (busy || (!again && !text.trim())) return;
    setError("");
    setPending(again ? "rerun" : text.trim());
    setQuestion("");
    try {
      const res = await api<State>(
        path + (again ? "/open?again=true" : "/message"),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: again ? undefined : JSON.stringify({ question: text.trim() }),
        },
      );
      setState(res);
    } catch (e) {
      setError((e as Error).message);
      if (!again) setQuestion(text);
    } finally {
      setPending("");
    }
  }
  return (
    <div className="thread">
      <header>
        <nav>
          <a className="back" href="#">
            <ArrowLeft size={18} />
            Library
          </a>
          <div className="clipTitle">
            {clip.name}
            <small>
              {clip.duration.toFixed(2)} s · {clip.fps.toFixed(2)} fps
            </small>
          </div>
          <button
            className="again"
            disabled={busy}
            onClick={() => send("", true)}
          >
            <RefreshCw size={15} />
            Analyze 3D
          </button>
        </nav>
      </header>
      <main className="transcript">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div className="bubble" key={i}>
              {m.text}
            </div>
          ) : (
            <div className="assistant" key={i}>
              <div className="assistantLabel">
                <span>
                  <Waves size={17} />
                </span>
                SwimAI{" "}
                <small>
                  {m.swum
                    ? m.swum.pipeline
                      ? m.swum.pipeline === "swimxyz-ik-v2"
                        ? "3D · IK + SMPL"
                        : "Previous 3D · SwimXYZ + SMPL"
                      : "Previous SWUM · 2D fit"
                    : m.run
                      ? m.target === "waist"
                        ? "Waist · ViTPose"
                        : "Motion · Contrast"
                      : m.source === "tools"
                        ? "Tool output"
                        : m.source === "measurements"
                          ? "Tracking data"
                          : m.source || ""}
                </small>
              </div>
              {m.run &&
                (i === latest ? (
                  <Replay run={m.run} clip={clip} />
                ) : (
                  <details>
                    <summary>
                      Previous analysis <ChevronDown size={14} />
                    </summary>
                    <Previous run={m.run} clip={clip} />
                  </details>
                ))}
              {m.kind === "notice" && (
                <video
                  className="raw"
                  controls
                  playsInline
                  preload="metadata"
                  poster={"/api/" + path + "/preview"}
                  src={"/api/" + path + "/media"}
                />
              )}
              {m.swum && <SwumPanel data={m.swum} clip={clip} />}
              <p>{m.text}</p>
              {!!m.evidence?.length && (
                <details open={m.source === "tools"}>
                  <summary>Tools used · {m.evidence.length}</summary>
                  {m.evidence.map((e, j) => (
                    <div className="fact" key={j}>
                      <b>{e.name}</b> {e.result}
                    </div>
                  ))}
                </details>
              )}
            </div>
          ),
        )}
        {pending && pending !== "rerun" && (
          <div className="bubble">{pending}</div>
        )}
        {busy && !error && (
          <div role="status" className="working">
            <LoaderCircle className="spin" size={18} />
            {job
              ? job.state === "queued"
                ? "Queued for analysis…"
                : (job.target === "swum"
                    ? job.progress >= 89
                      ? "Running SWUM · "
                      : job.progress >= 79
                        ? job.progress < 81
                          ? "Lifting poses into 3D · "
                          : job.progress < 84
                            ? "Estimating SMPL rotations · "
                            : "Fitting cycle · "
                        : "Tracking 17 joints · "
                    : job.target === "waist"
                      ? "Tracking hips with ViTPose · "
                      : "Tracking motion · ") +
                  job.progress +
                  "%"
              : pending === "rerun"
                ? "Starting analysis…"
                : !state
                  ? "Opening chat…"
                  : "Working on your question…"}
          </div>
        )}
        {error && (
          <p role="alert">
            {error}{" "}
            {(!state || job || state.replying) && (
              <button
                onClick={() => {
                  setError("");
                  setRetry((v) => v + 1);
                }}
              >
                Reconnect
              </button>
            )}
          </p>
        )}
      </main>
      <div className="dock">
        <div className="composer">
          {!busy && messages.length > 0 && (
            <div className="ideas">
              <button onClick={() => send("Run SWUM breaststroke")}>
                Run 3D + SWUM
              </button>
              {clip.mode !== "flume" && (
                <button
                  onClick={() =>
                    send(hipMode ? "Track contrast" : "Track waist")
                  }
                >
                  {hipMode ? "Track contrast" : "Track waist"}
                </button>
              )}
              {[
                "Joint repairs",
                "Knee angles",
                "Stroke rate",
                "Simulation summary",
                "Analyze the first " +
                  Math.min(3, Math.floor(clip.duration) || clip.duration) +
                  " seconds",
              ].map((q) => (
                <button key={q} onClick={() => send(q)}>
                  {q}
                </button>
              ))}
            </div>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(question);
            }}
          >
            <input
              aria-label="Message SwimAI"
              maxLength={600}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask “Knee angles at frame 120” or “Run SWUM from 2 to 8 seconds”"
            />
            <button aria-label="Send" disabled={busy || !question.trim()}>
              <ArrowUp size={20} />
            </button>
          </form>
          <small>
            Chat saved with this clip · Estimates are in image pixels per second
          </small>
        </div>
      </div>
    </div>
  );
}
function Previous(props: { run: string; clip: Clip }) {
  const ref = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const d = ref.current!.closest("details")!;
    const update = () => setVisible(d.open);
    d.addEventListener("toggle", update);
    return () => d.removeEventListener("toggle", update);
  }, []);
  return <div ref={ref}>{visible && <Replay {...props} />}</div>;
}
''',
}
PATCH['frontend/src/SwumPanel.tsx'] = {
    'old': ['2216ff0772cfaa4a5552ba0d6432ff9b9634f6601b7573ea1049fec994ae39f0'],
    'new': '04d852aba7dc5554320757d20a618034b685478da1736c376a45df4ea938b878',
    'source': r'''import { useEffect, useState, useRef } from "react";
import { api } from "./api";
import type { Clip } from "./main";
type Point = [number, number, number, number?];
export type SwumData = {
  key: string;
  pipeline?: string;
  pose3d?: { review: number; flips: number };
  frames: number;
  fit?: { start: number; end: number; period: number; assumptions: string };
  result?: {
    mean: number;
    velocity: number[];
    net_force: number[];
    velocity_phase: number[];
    force_phase: number[];
  };
};
const links = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
function Chart({
  values,
  phase,
  label,
  unit,
  color,
}: {
  values: number[];
  phase: number[];
  label: string;
  unit: string;
  color: string;
}) {
  const low = Math.min(0, ...values),
    high = Math.max(0, ...values);
  const y = (v: number) => 80 - (72 * (v - low)) / (high - low || 1);
  return (
    <div style={{ marginTop: 12 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 13,
          gap: 8,
        }}
      >
        <strong>{label}</strong>
        <span>
          {Math.min(...values).toFixed(2)} to {Math.max(...values).toFixed(2)}{" "}
          {unit}
        </span>
      </div>
      <svg
        viewBox="0 0 600 88"
        style={{ width: "100%", display: "block" }}
        aria-label={label}
        role="img"
      >
        <path d={"M0 " + y(0) + " H600"} stroke="#b3c9d9" />
        <polyline
          points={values
            .map((v, i) => [phase[i] * 600, y(v)].join(","))
            .join(" ")}
          fill="none"
          stroke={color}
          strokeWidth="2.4"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </div>
  );
}
type View = {
  xyz: Point[][];
  angles: number[][];
  review: boolean[];
  visible: boolean[][];
  repairs?: {
    names: string[];
    interpolated: number[][];
    outliers: number[][];
    unsupported: number[][];
    depth_interpolated: number[][];
    depth_missing: number[][];
    collapse: boolean[];
  };
};
function ThreeView({
  route,
  i,
  seek,
}: {
  route: string;
  i: number;
  seek: (i: number) => void;
}) {
  const [view, setView] = useState<View>(),
    [yaw, rotate] = useState(30),
    [err, setErr] = useState(false);
  useEffect(() => {
    const ctrl = new AbortController();
    api<View>(route + "pose3d.json", { signal: ctrl.signal })
      .then(setView)
      .catch(() => {
        if (!ctrl.signal.aborted) setErr(true);
      });
    return () => ctrl.abort();
  }, [route]);
  if (err) return <p>3D preview unavailable. Check the project ZIP.</p>;
  if (!view || !view.xyz[i]) return <p>Loading 3D joints…</p>;
  const fixes = view.repairs;
  const labels = (ids: number[]) =>
    ids.map((k) => fixes?.names[k].replace("_", " ")).join(", ") || "none";
  const rad = (yaw * Math.PI) / 180,
    cs = Math.cos(rad),
    sn = Math.sin(rad);
  const pts = view.xyz[i].map(([x, y, z]) => [
    160 + 106 * (cs * x + sn * z),
    134 + 106 * y,
    cs * z - sn * x,
  ]);
  const colors = ["#ffbb66", "#41dfcc"];
  const next = view.review.findIndex((v, j) => v && j > i),
    first = view.review.indexOf(true);
  return (
    <section
      style={{
        background: "#102944",
        color: "#e4f4ff",
        borderRadius: 12,
        padding: 14,
        fontSize: 13,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "baseline",
          justifyContent: "space-between",
          gap: 8,
        }}
      >
        <strong>
          {fixes ? "3D IK" : "3D pose"} · Frame {i}
        </strong>
        <span style={{ color: view.review[i] ? "#ffc678" : "#afccdf" }}>
          {view.review[i] ? "Review this pose" : "Estimated depth"}
        </span>
      </div>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: 10,
        }}
      >
        <svg
          role="img"
          aria-label="Estimated 3D skeleton, centred on the hips"
          viewBox="0 0 320 268"
          style={{ flex: "1 1 210px", height: 205, maxWidth: "100%" }}
        >
          {[50, 80, 110, 140, 170, 200, 230].map((v) => (
            <path key={v} d={"M12 " + v + "h296"} stroke="#204361" />
          ))}
          {[...links, [0, 5], [0, 6]]
            .sort(([a], [b]) => pts[b][2] - pts[a][2])
            .map(([a, b]) => (
              <line
                key={a + "_" + b}
                x1={pts[a][0]}
                y1={pts[a][1]}
                x2={pts[b][0]}
                y2={pts[b][1]}
                stroke={a % 2 === b % 2 ? colors[b % 2] : "#bad7ee"}
                strokeWidth={3.8}
                strokeLinecap="round"
              />
            ))}
          {pts.map(([x, y], j) => (
            <circle
              key={j}
              cx={x}
              cy={y}
              r={j < 5 ? 2 : 4}
              fill={j === 0 ? "white" : colors[j % 2]}
              stroke="#102944"
            />
          ))}
        </svg>
        <div style={{ flex: "1 1 185px" }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr 1fr",
              gap: 10,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            <span>Flexion</span>
            <b style={{ color: colors[1] }}>Left</b>
            <b style={{ color: colors[0] }}>Right</b>
            {["Knee", "Elbow"].map((name, j) => (
              <div style={{ display: "contents" }} key={name}>
                <b>{name}</b>
                {[2 * j, 2 * j + 1].map((k) => (
                  <span key={k}>
                    {view.angles[i][k].toFixed(1)}°
                    {view.visible[i][k] ? "" : "*"}
                  </span>
                ))}
              </div>
            ))}
          </div>
          <p style={{ fontSize: 12, color: "#c6d9e8" }}>
            0° is straight. *{" "}
            {fixes ? "Repaired or incomplete input." : "Low visibility."}
          </p>
          <label>
            Rotate view · {yaw}°
            <input
              style={{ width: "100%", accentColor: "#41dfcc" }}
              type="range"
              min="-180"
              max="180"
              value={yaw}
              onChange={(e) => rotate(Number(e.target.value))}
            />
          </label>
        </div>
      </div>
      <div
        style={{
          display: "flex",
          gap: 10,
          alignItems: "center",
          flexWrap: "wrap",
        }}
      >
        <label style={{ flex: "1 1 140px" }}>
          Frame{" "}
          <input
            style={{ width: "100%", accentColor: "#41dfcc" }}
            type="range"
            min="0"
            max={view.xyz.length - 1}
            value={i}
            onChange={(e) => seek(Number(e.target.value))}
          />
        </label>
        {first >= 0 && (
          <button
            style={{
              color: "#ffcb88",
              background: "transparent",
              border: "1px solid #658098",
              borderRadius: 9,
              padding: 7,
            }}
            onClick={() => seek(next >= 0 ? next : first)}
          >
            Next flagged frame
          </button>
        )}
      </div>
      {fixes && (
        <div
          style={{
            borderTop: "1px solid #38546f",
            paddingTop: 8,
            lineHeight: 1.55,
            marginTop: 8,
            fontSize: 12,
          }}
        >
          <div>
            <b style={{ color: "#fdc876" }}>2D interpolation</b> ·{" "}
            {labels(fixes.interpolated[i])}
          </div>
          {fixes.unsupported[i].length > 0 && (
            <div>Unsupported · {labels(fixes.unsupported[i])}</div>
          )}
          <div>
            {fixes.collapse[i] ? "Raw 3D pose unstable. " : ""}Depth priors ·{" "}
            {fixes.depth_interpolated[i].length} interpolated ·{" "}
            {fixes.depth_missing[i].length} missing
          </div>
        </div>
      )}
    </section>
  );
}
export function SwumPanel({ clip, data }: { clip: Clip; data: SwumData }) {
  const route = "videos/" + clip.id + "/swum/" + data.key + "/";
  const [frames, setFrames] = useState<Point[][]>([]),
    [time, setTime] = useState(0),
    [error, setError] = useState("");
  const player = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    let active = true;
    api<Point[][]>(route + "skeleton.json")
      .then((r) => {
        if (active) setFrames(r);
      })
      .catch(() => {
        if (active) setError("Skeleton unavailable. Check the CSV.");
      });
    return () => {
      active = false;
    };
  }, [route]);
  useEffect(() => {
    let id = 0;
    const el = player.current;
    if (!el) return;
    function tick() {
      if (el && !el.paused) {
        setTime(el.currentTime);
        id = requestAnimationFrame(tick);
      }
    }
    el.addEventListener("play", tick);
    return () => {
      el.removeEventListener("play", tick);
      cancelAnimationFrame(id);
    };
  }, []);
  const i = Math.min(data.frames - 1, Math.floor(time * clip.fps + 1e-5)),
    p = frames[i] || [];
  const ok = (j: number) =>
    p[j] &&
    p[j][2] >= 0.3 &&
    p[j][0] >= 0 &&
    p[j][0] <= 1 &&
    p[j][1] >= 0 &&
    p[j][1] <= 1;
  const { fit, result } = data;
  return (
    <div
      style={{
        padding: "10px",
        border: "1px solid #d8e6ef",
        borderRadius: 16,
        marginTop: 10,
      }}
    >
      <div
        style={{
          position: "relative",
          margin: "auto",
          width: "100%",
          maxWidth: (clip.width / clip.height) * 410,
        }}
      >
        <video
          ref={player}
          controls
          muted
          playsInline
          preload="metadata"
          style={{
            width: "100%",
            display: "block",
            borderRadius: 10,
            aspectRatio: clip.width / clip.height,
          }}
          src={"/api/videos/" + clip.id + "/media"}
          onLoadedMetadata={(e) => {
            e.currentTarget.currentTime = fit?.start || 0;
          }}
          onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          onSeeked={(e) => setTime(e.currentTarget.currentTime)}
        />
        <svg
          viewBox="0 0 1000 1000"
          preserveAspectRatio="none"
          style={{
            pointerEvents: "none",
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
          }}
        >
          {links.map(
            ([a, b]) =>
              ok(a) &&
              ok(b) && (
                <line
                  key={a + "-" + b}
                  x1={p[a][0] * 1000}
                  y1={p[a][1] * 1000}
                  x2={p[b][0] * 1000}
                  y2={p[b][1] * 1000}
                  vectorEffect="non-scaling-stroke"
                  strokeWidth="2.6"
                  stroke={a % 2 ? "#42ffce" : "#ffe17e"}
                />
              ),
          )}
          {p.map(
            (v, j) =>
              ok(j) && (
                <ellipse
                  key={j}
                  cx={v[0] * 1000}
                  cy={v[1] * 1000}
                  rx="5"
                  ry={(5 * clip.width) / clip.height}
                  stroke="#132d42"
                  strokeWidth="1.3"
                  vectorEffect="non-scaling-stroke"
                  fill={v[3] ? "#ffad28" : "white"}
                />
              ),
          )}
        </svg>
      </div>
      <div
        style={{
          fontSize: 13,
          display: "flex",
          flexWrap: "wrap",
          gap: 12,
          paddingTop: 10,
          alignItems: "center",
        }}
      >
        <span>{error || "Frame " + i + " / " + (data.frames - 1)}</span>
        {fit && (
          <button
            style={{ color: "#15569c" }}
            onClick={() => {
              if (player.current) player.current.currentTime = fit.start;
            }}
          >
            Go to fitted cycle
          </button>
        )}
        <a href={"/api/" + route + "pose17.csv"} download>
          2D joints
        </a>
        {data.pipeline === "swimxyz-ik-v2" && (
          <>
            <a href={"/api/" + route + "repairs.csv"} download>
              Repairs CSV
            </a>
            <a href={"/api/" + route + "raw_lifter.csv"} download>
              Before IK CSV
            </a>
          </>
        )}
        {data.pose3d && (
          <>
            {[
              ["joints3d.csv", "3D joints"],
              ["angles3d.csv", "3D angles"],
              ["smpl.csv", "SMPL rotations"],
            ].map(([file, name]) => (
              <a key={file} href={"/api/" + route + file} download>
                {name} CSV
              </a>
            ))}
          </>
        )}
        <a href={"/api/" + route + "project.zip"} download>
          {fit ? "SWUM project" : "Pose files"} ZIP
        </a>
      </div>
      {data.pose3d && (
        <div style={{ marginTop: 12 }}>
          <ThreeView
            route={route}
            i={i}
            seek={(index) => {
              const el = player.current;
              if (el) {
                el.pause();
                el.currentTime = (index + 0.1) / clip.fps;
                setTime(el.currentTime);
              }
            }}
          />
          <div style={{ fontSize: 12, marginTop: 6, color: "#536a7c" }}>
            {data.pipeline === "swimxyz-ik-v2"
              ? "Amber dots show interpolated 2D positions. The IK skeleton uses assumed segment lengths. Depth remains uncertain."
              : "The overlay shows 2D detections. The 3D view shows the lifter estimate before SMPL fitting."}
          </div>
        </div>
      )}
      {result && (
        <>
          <Chart
            values={result.velocity}
            phase={result.velocity_phase}
            unit="m/s"
            color="#078980"
            label="Simulated forward velocity"
          />
          <Chart
            values={result.net_force}
            phase={result.force_phase}
            unit="N"
            color="#276bc6"
            label="Simulated net fluid force · forward axis"
          />
          <div style={{ fontSize: 12, color: "#49617b" }}>
            Final simulated cycle · 0–100% · {fit?.period.toFixed(2)} s
          </div>
        </>
      )}
      {fit && (
        <p style={{ fontSize: 13, color: "#445c75", marginBottom: 2 }}>
          {fit.assumptions} Simulation estimates only.
        </p>
      )}
    </div>
  );
}
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': ['bebe1d5fdb029ac095633ab580ff0f3dda5a9004208114f4f25a5f2377a55eb1'],
    'new': '14e401217c3855d3219ac4719cd92b19aec758c75d71d8de1539c8d6a4779f6a',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-BPbGwZ2b.js"></script>
    <link rel="stylesheet" crossorigin href="/assets/index-hu65rL3c.css">
  </head>
  <body style="margin: 0">
    <div id="root"></div>
  </body>
</html>
''',
}
PATCH['tests/test_swum.py'] = {
    'old': ['17487ec07934745a414e0c612417c84922ccd5b9d3dda30e2b89ab14b2dbaf70'],
    'new': '346e99f55b7c960ac1525d775fefd3fb996107fed3a1b5eb8c63bde139cf79e7',
    'source': r'''"""Small synthetic tests. No video, trained model or native executable is run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from fastapi import FastAPI
from physics import swum
from backend.conversations import install_conversations

CLIP = {
    "id": "a" * 32,
    "name": "pool.mp4",
    "fps": 30,
    "width": 640,
    "height": 360,
    "frames": 180,
    "duration": 6.0,
    "mode": "fixed",
}


from physics import swim3d, retarget
from agent.pose import direct
from agent.tools import make_tools


def sample():
    t = np.arange(180) / 30 * np.pi
    points = np.array(
        [
            [0, -75],
            [2, -76],
            [-2, -76],
            [5, -70],
            [-5, -70],
            [18, -52],
            [-18, -52],
            [34, -35],
            [-34, -35],
            [42, -15],
            [-42, -15],
            [10, 0],
            [-10, 0],
            [12, 38],
            [-12, 38],
            [15, 78],
            [-15, 78],
        ]
    )
    poses = np.empty((180, 17, 3))
    poses[:, :, :2] = points + [300, 160]
    poses[:, :, 2] = 0.9
    poses[:, 0, 1] += 20 * np.sin(t)
    poses[:, 9:11, 1] += 15 * np.sin(t)[:, None]
    return poses


def fake(name, x, outputs):
    if name.startswith("lifter"):
        return [np.dstack([x, np.zeros(x.shape[:2])]) * 3]
    raw = np.tile([1.0, 0, 0, 0, 1, 0], (len(x), 23, 1))
    raw[:, 3, 5] = np.sin(np.arange(len(x)) / 30 * np.pi) * 0.5
    return raw, np.zeros((len(x), 10))


@patch.object(swim3d, "infer", new=fake)
class Integration(TestCase):
    def test_project(self):
        p = sample()
        data = swim3d.reconstruct(p, CLIP, lambda n: None)
        axes, a, info = retarget.fit(p, data, CLIP, 0, 6)
        self.assertAlmostEqual(info["period"], 2, places=1)
        self.assertEqual(a.shape, (292, len(info["keyframes"])))
        self.assertGreater(np.ptp(a[(axes == [13, 2]).all(1)][0]), 10)
        self.assertEqual(np.ptp(a[(axes == [12, 2]).all(1)][0]), 0)
        with TemporaryDirectory() as tmp:
            swum.project(Path(tmp), axes, a, info)
            text = (Path(tmp) / "joint_motion.dat").read_text().split()
            self.assertEqual(text[-2:], ["0", "0"])
            self.assertEqual(len(text), 3 + 292 * (a.shape[1] + 2))

    def test_window_and_rotation(self):
        x = np.arange(36).reshape(6, 3, 2)
        w = swim3d.windows(x)
        np.testing.assert_array_equal(w[:, 13], x)
        np.testing.assert_array_equal(w[0, 0], x[0])
        np.testing.assert_array_equal(w[-1, -1], x[-1])
        r = swim3d.rotation6d(np.array([[0.0, -1, 0, 1, 0, 0]]))
        np.testing.assert_allclose(retarget.euler(r), [[0, 0, 90]], atol=1e-5)

    def test_no_template_only_result(self):
        with self.assertRaises(ValueError):
            swim3d.reconstruct(np.zeros((180, 17, 3)), CLIP, lambda n: None)

    def test_api(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / CLIP["id"]
            folder.mkdir()
            np.savez(folder / "pose17-v1.npz", poses=sample(), provider="test")
            app = FastAPI()
            install_conversations(app, lambda key: CLIP, base, None)
            url = "/api/videos/" + CLIP["id"]
            with (
                TestClient(app) as client,
                patch.object(
                    swum,
                    "simulate",
                    return_value={"mean": 1.0, "velocity": [1.0], "net_force": [0.0]},
                ),
            ):
                res = client.post(url + "/open")
                self.assertEqual(res.status_code, 200)
                for _ in range(150):
                    state = client.get(url + "/thread").json()
                    if not state["job"]:
                        break
                    sleep(0.02)
                obj = state["messages"][-1]["swum"]
                self.assertTrue(obj["cached"])
                self.assertEqual(obj["result"]["mean"], 1)
                path = url + "/swum/" + obj["key"] + "/"
                self.assertEqual(client.get(path + "project.zip").content[:2], b"PK")
                self.assertEqual(len(client.get(path + "skeleton.json").json()[0]), 17)
                self.assertEqual(
                    len(client.get(path + "pose17.csv").text.splitlines()), 181
                )
                self.assertEqual(client.get(path + "engine.log").status_code, 404)

                first = client.get(path + "pose3d.json").json()["xyz"][0]
                np.testing.assert_allclose(np.mean(first[11:13], axis=0), 0, atol=1e-5)
                repairs = client.get(path + "repairs.csv")
                self.assertEqual(len(repairs.text.splitlines()), 17 * 180 + 1)
                self.assertIn(
                    "Frame 102",
                    direct("Which joints did you repair at frame 102?", folder, 30)[1],
                )
                for file in ("smpl.csv", "joints3d.csv", "angles3d.csv"):
                    self.assertEqual(
                        len(client.get(path + file).text.splitlines()), 181
                    )
                report = client.post(
                    url + "/message", json={"question": "Knee angles at frame 25"}
                ).json()
                self.assertIn("Frame 25", report["messages"][-1]["text"])
                self.assertIn("cycles/min", direct("Stroke rate", folder, 30)[1])
                tools = {t.name: t for t in make_tools(CLIP, None, folder)}
                self.assertIn("Frame 12", tools["joint_repairs"].invoke({"frame": 12}))
                self.assertIn("Frame 12", tools["pose_at_frame"].invoke({"frame": 12}))
                self.assertIn("simulated", tools["simulation_summary"].invoke({}))
                self.assertIn(
                    "Use frame", tools["pose_at_frame"].invoke({"frame": 180})
                )
                self.assertIsNone(client.post(url + "/open").json()["job"])

    def test_inference_failure(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "pose17-v1.npz", poses=sample(), provider="test")
            with (
                patch.object(
                    swim3d, "infer", side_effect=ValueError("missing weights")
                ),
                patch.object(swum, "simulate") as solver,
            ):
                obj = swum.run(folder, None, CLIP, 0, 6, lambda n: None)
                self.assertIn("missing weights", obj["warning"])
                self.assertNotIn("fit", obj)
                solver.assert_not_called()

    def test_output_scaling(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "velocity_x.dat"
            path.write_text(
                "# header\n" * 5 + "# 2.0\n# 0.75\n# s\n# m/s\n 0 2\n 1 4\n"
            )
            np.testing.assert_allclose(swum.read_series(path)[1], [1.5, 3.0])

    def test_all_heatmaps_and_original_waist_order(self):
        from types import SimpleNamespace
        from vision.waist import detect, HipTracker

        heat = np.zeros((1, 17, 64, 48), np.float32)
        for joint in range(17):
            heat[0, joint, 27, 12 + joint] = 0.8
        net = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="pixels")],
            run=lambda *args: [heat],
        )
        image = np.zeros((256, 192, 3), np.uint8)
        pts = detect(image, net)
        self.assertEqual(pts.shape, (17, 3))
        np.testing.assert_allclose(pts[:, 0], np.arange(12, 29) * 4)
        with patch.object(HipTracker, "predict", return_value=pts):
            np.testing.assert_allclose(HipTracker().update(image), [94, 108])
''',
}
PATCH['tests/test_ik.py'] = {
    'old': [],
    'new': '813f62c27f01e8ce42d32b6296a037a3f66ef72d8aa075a3ae56b6ee628348ad',
    'source': r'''import unittest
import numpy as np
from unittest.mock import patch
from physics import ik, swim3d
from tests.test_swum import sample, CLIP, fake


class TestIK(unittest.TestCase):
    def test_each_joint_can_be_removed_in_isolation(self):
        for j in range(17):
            p = sample()
            original = p.copy()
            p[72, j, 0] += 180
            xy, good, bad, short, _ = ik.clean_image(p, 640, 360, 30)
            self.assertTrue(bad[72, j] and short[72, j], j)
            self.assertEqual(bad.sum(), 1, j)
            self.assertTrue(np.isfinite(xy).all())
            np.testing.assert_allclose(xy[72, j], original[72, j, :2], atol=0.2)

    def test_multi_frame_spike(self):
        p = sample()
        p[41:44, 16, 0] += 190
        xy, ok, bad, short, _ = ik.clean_image(p, 640, 360, 30)
        self.assertTrue(bad[41:44, 16].all())
        self.assertTrue(short[41:44, 16].all())
        self.assertFalse(short[:, 15].any())

    def test_bounded_gaps(self):
        p = sample()
        p[:4, 11, 2] = 0
        p[-3:, 14, 2] = 0
        p[60:81, 10, 2] = 0.12
        p[40:42, 6, :2] = np.nan
        xy, ok, bad, short, _ = ik.clean_image(p, 640, 360, 30)
        self.assertEqual(short.sum(), 2)
        self.assertTrue(short[40:42, 6].all())
        self.assertFalse(ok[60:81, 10].any())
        self.assertTrue(np.isfinite(xy).all())

    def test_pan_is_not_a_spike(self):
        p = sample()
        p[70:73, :, 0] += 80
        self.assertFalse(ik.clean_image(p, 640, 360, 30)[2].any())

    def test_temporal_3d_outlier(self):
        x = np.zeros((60, 17, 3))
        x[20, 16, 2] = 3
        mask = ik.spikes(x, np.ones((60, 17), bool), 0.16, 30)
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[20, 16])

    def test_full_collapse(self):
        def network(name, x, outputs):
            y = fake(name, x, outputs)
            if name.startswith("lifter"):
                y[0][62] *= 0.001
            return y

        with patch.object(swim3d, "infer", side_effect=network):
            data = swim3d.reconstruct(sample(), CLIP, lambda n: None)
        xyz = data["xyz"]
        self.assertTrue(data["collapse"][62] and data["review"][62])
        self.assertTrue(np.isfinite(xyz).all())
        self.assertFalse(data["prior_valid"][62].any())
        for j, length in zip(ik.JOINTS, ik.LENGTHS[7:]):
            np.testing.assert_allclose(
                ik.norm(xyz[:, j] - xyz[:, ik.PARENT[j]]), length, atol=1e-6
            )
        self.assertTrue((data["angles"] <= [155.001, 155.001, 160.001, 160.001]).all())
        np.testing.assert_allclose(xyz[:, 11:13].mean(1), 0, atol=1e-8)

    def test_impossible_input(self):
        p = sample()
        p[:, 16, 2] = 0
        with self.assertRaises(ValueError):
            ik.clean_image(p, 640, 360, 30)
''',
}
PATCH['frontend/dist/assets/index-BPbGwZ2b.js'] = {
    'old': [],
    'new': 'ccb68bf96f471f41542e76fe31ee062c727f6325fbb553e0f7ba89a2c96c4a36',
    'asset': '''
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
''',
}
if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError) as exc:
        sys.exit("Update stopped. " + str(exc))
