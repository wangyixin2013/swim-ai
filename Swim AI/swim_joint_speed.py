r"""SwimAI joint speed filter for the IK, direct IK and camera builds.
Stop SwimAI. Save beside start.bat, run python swim_joint_speed.py and restart.
Click Analyze 3D to reprocess cached detections. Old runs remain unchanged.
The updater checks file hashes and backs up the current files before replacing.
No new packages or model downloads.
"""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil
import sys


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
    # Pick the patch matching the installed 3D backend. No other pipeline is installed.
    version_file=root / "physics" / "swim3d.py"
    if not version_file.exists():
        raise ValueError("This update needs the 3D IK version of SwimAI.")
    current=digest(version_file.read_bytes().replace(b"\r\n", b"\n"))
    matches=[bundle for bundle in BUNDLES if current in bundle["physics/swim3d.py"]["old"]+[bundle["physics/swim3d.py"]["new"]]]
    if len(matches)!=1:
        raise ValueError("Unknown or edited 3D backend. Nothing changed.")
    PATCH=matches[0]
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
        elif item["old"]:
            raise ValueError("Missing project file: " + name)
        new=item["source"].encode("utf-8")
        compile(new, name, "exec")
        if digest(new) != item["new"]:
            raise ValueError("Incompatible app files. No files changed: " + name)
        changes[name] = (old, new)

    if not changes:
        print("Joint speed filter is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".joint-speed-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".joint-speed-backup-", dir=root))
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
    print("Joint speed filter installed. Run .\\start.bat and click Analyze 3D on your clip.")



BUNDLES=[]
bundle={}
source_0 = r'''"""Robust joint tracks and projected-gradient inverse kinematics. NumPy only."""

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
    xy, short = bridge(relative, good, max(1, round(0.25 * fps)))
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
'''
bundle['physics/ik.py']=dict(old=['ddd627d07002b7d301203902506803880d3b993c301546f4dc3cf992c38f69d4'],new='b543665e509a7d7c977185aafd7d57b7ee3e667fe37bac0aa19f90dd903b9dca',source=source_0)
source_1 = r'''"""Pelvis-relative SwimXYZ poses. No GPU, torch, SMPL mesh or SciPy required."""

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
    diagnostics = {}
    xy, visible, bad, short, scale = ik.clean_image(p, w, h, clip["fps"], diagnostics)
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
        **diagnostics,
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
                    "speed_limit"
                    if data["speed_outlier"][i, j]
                    else "outlier"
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
'''
bundle['physics/swim3d.py']=dict(old=['c51b4c48821790b907740ebc304726665355a48de1bf3b46b76ccf464cf376bc'],new='dd2e030382dc609673e45495aa3f1d7e1f52fd0827f3d9926d6a0e9f04ceed71',source=source_1)
source_2 = r'''import unittest
from unittest.mock import patch
import numpy as np
from physics import ik
from tests.test_swum import sample


class JointSpeedTests(unittest.TestCase):
    def test_held_wrong_position_before_stats(self):
        p = sample()
        p[60:65, 10, 0] -= 170
        p[60:65, 8, 0] -= 170
        log = {}
        with patch.object(ik, "spikes", wraps=ik.spikes) as detect:
            x, obs, bad, short, _ = ik.clean_image(p, 640, 360, 30, log)
        self.assertTrue(log["speed_outlier"][60:65, 10].all())
        self.assertFalse(detect.call_args_list[0].args[1][60:65, 10].any())
        self.assertTrue(short[60:65, 10].all())
        np.testing.assert_allclose(x[60:65, 10, 0], sample()[60:65, 10, 0], atol=0.01)

    def test_permanent_step_with_no_return(self):
        x = np.zeros((60, 17, 2))
        x[25:, 9, 0] = 300
        ok = np.ones(x.shape[:2], bool)
        dropped = ik.speed_outliers(x, ok, np.ones_like(ok, float), 250, 30)
        self.assertTrue(dropped[24, 9] or dropped[25, 9])
        self.assertFalse(dropped[:, :9].any())
        t = np.flatnonzero(~dropped[:, 9])
        self.assertTrue(
            (np.abs(np.diff(x[t, 9, 0])) <= np.diff(t) * 250 * 8 / 30).all()
        )

    def test_fast_realistic_motion_and_gaps(self):
        t = np.arange(95)
        x = np.zeros((len(t), 17, 2))
        x[:, 9, 0] = 60 * np.sin(t * 0.6)
        ok = np.ones(x.shape[:2], bool)
        ok[35:42, 9] = False
        self.assertFalse(
            ik.speed_outliers(x, ok, np.ones_like(ok, float), 250, 30).any()
        )

    def test_frame_rate_and_scale(self):
        x = np.zeros((30, 17, 3))
        x[5, 10, 2] = 50
        good = np.ones(x.shape[:2], bool)
        mask = lambda s, f: ik.speed_outliers(x, good, good.astype(float), s, f)[5, 10]
        self.assertFalse(mask(250, 30))
        self.assertTrue(mask(250, 60))
        self.assertFalse(mask(500, 60))

    def test_all_retained_pairs_respect_cap(self):
        rng = np.random.default_rng(513)
        x = rng.normal(0, 15, (140, 17, 2))
        x[::13] += rng.normal(0, 150, x[::13].shape)
        ok = rng.random(x.shape[:2]) > 0.08
        bad = ik.speed_outliers(x, ok, rng.uniform(0.3, 1, size=ok.shape), 241, 30)
        self.assertFalse((bad & ~ok).any())
        for j, v in enumerate(ik.SPEED_LIMITS):
            idx = np.flatnonzero(ok[:, j] & ~bad[:, j])
            step = ik.norm(np.diff(x[idx, j], axis=0))
            self.assertTrue((step <= v * 241 / 30 * np.diff(idx) + 1e-8).all())
'''
bundle['tests/test_joint_speed.py']=dict(old=[],new='69fe6002f4fccb0217c9b29dcfe839dee350bfffcfce900b5c466de16516592c',source=source_2)
BUNDLES.append(bundle)
bundle={}
bundle['physics/ik.py']=dict(old=['ddd627d07002b7d301203902506803880d3b993c301546f4dc3cf992c38f69d4'],new='b543665e509a7d7c977185aafd7d57b7ee3e667fe37bac0aa19f90dd903b9dca',source=source_0)
source_3 = r'''"""Pelvis-relative SwimXYZ poses followed by constrained inverse kinematics."""

from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np
from . import ik

MODELS = Path(__file__).resolve().parents[1] / "models" / "swim3d"
WEIGHTS = {
    "lifter-swimxyz-realistic.onnx": "e7d71fc8cde7a3cb634020dae1ffa9366b2b6d364b9da525b1809d7c5b4b32b0",
}
JOINTS = ["left_knee", "right_knee", "left_elbow", "right_elbow"]
TRIPLETS = [[11, 13, 15], [12, 14, 16], [5, 7, 9], [6, 8, 10]]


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


def bends(xyz):
    a, b, c = xyz[:, np.asarray(TRIPLETS)].transpose(2, 0, 1, 3)
    return np.degrees(
        np.arctan2(norm(np.cross(b - a, c - b)), ((b - a) * (c - b)).sum(-1))
    )


def reconstruct(p, clip, step):
    w, h = clip["width"], clip["height"]
    diagnostics = {}
    xy, visible, bad, short, scale = ik.clean_image(p, w, h, clip["fps"], diagnostics)
    screen = xy * (2.0 / w) - [1, h / w]
    (xyz,) = infer("lifter-swimxyz-realistic.onnx", screen, {"keypoints3d": (17, 3)})
    step(81)
    xyz -= xyz[:, 11:13].mean(1, keepdims=True)
    data = ik.solve(xy, p[:, :, 2], visible, short, scale, xyz, clip["fps"])
    xyz = data["xyz"]
    good = np.isfinite(xyz).all((1, 2))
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
        angles=bends(xyz),
        valid=visible[:, TRIPLETS].all(-1) & good[:, None],
        review=review,
        visible=visible,
        clean_xy=xy,
        outlier=bad,
        **diagnostics,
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
                    "speed_limit"
                    if data["speed_outlier"][i, j]
                    else "outlier"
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
'''
bundle['physics/swim3d.py']=dict(old=['19b5237d8295661557414e2ac58d21d8ae0bc439fd6c77f70792570393caaca8'],new='86a62025c714fec4ac587bb9cefb5cadfa581d843ad0e0de93d265748c741d55',source=source_3)
bundle['tests/test_joint_speed.py']=dict(old=[],new='69fe6002f4fccb0217c9b29dcfe839dee350bfffcfce900b5c466de16516592c',source=source_2)
BUNDLES.append(bundle)
bundle={}
source_4 = r'''"""Robust joint tracks and projected-gradient inverse kinematics. NumPy only."""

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
    xy, short = bridge(relative, good, max(1, round(0.25 * fps)))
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


def solve(xy, score, obs, short, scale, lift, fps, camera=None):
    # Fit the whole clip jointly. Positions are pelvis-relative metres, with
    # x right and y down. The camera is weak perspective, with one pixel scale.
    target = (xy - xy[:, 11:13].mean(1, keepdims=True)) / scale
    z, dw, prior_ok, prior_short, flip, collapse, prior_spike = depth_prior(
        lift, target, obs, fps
    )
    axis = None
    if camera and camera.get("applied"):
        axis = np.array(camera["transverse_axis"])
        # A camera rotation on its own cannot change a free 3D pose.
        # Anchor transverse orientation in the image and use the corresponding
        # sagittal plane to seed occluded depth. Keep the measured x,y.
        zs = -(target @ axis[:2]) / axis[2]
        for j, width in ((5, 0.36), (11, 0.19)):
            mid = zs[:, j : j + 2].mean(1, keepdims=True)
            z[:, j : j + 2] = mid + axis[2] * width * np.array([0.5, -0.5])
        dw[:, 5:7] *= 0.4
        dw[:, 11:13] *= 0.4
    goal = np.dstack([target, z])
    b = np.zeros((len(xy), 15, 3))
    b[:, 0] = goal[:, 5:7].mean(1)
    b[:, 1] = goal[:, 11] - goal[:, 12] + goal[:, 5] - goal[:, 6]
    sign = 1 if np.median(b[:, 0, 0]) >= 0 else -1
    b[:, 1, 2] = sign * np.maximum(abs(b[:, 1, 2]), 0.16)
    if axis is not None:
        b[:, 1] = axis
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
        if axis is not None:
            # Allow small variations in roll, even for a locked-off shot.
            strength = 0.095
            g[:, 1] += strength * (q[:, 1] - axis)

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
'''
bundle['physics/ik.py']=dict(old=['3fb740ee9e4b5c9fb4826f3d5c494e8c74d21bfee3c8c080450fa728fcb0e04a'],new='34c4551302306c285d4a5e415117d685e6581fd500b3b6966bf9d5004620090a',source=source_4)
source_5 = r'''"""Pelvis-relative SwimXYZ poses followed by constrained inverse kinematics."""

from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np
from . import ik, camera

MODELS = Path(__file__).resolve().parents[1] / "models" / "swim3d"
WEIGHTS = {
    "lifter-swimxyz-realistic.onnx": "e7d71fc8cde7a3cb634020dae1ffa9366b2b6d364b9da525b1809d7c5b4b32b0",
}
JOINTS = ["left_knee", "right_knee", "left_elbow", "right_elbow"]
TRIPLETS = [[11, 13, 15], [12, 14, 16], [5, 7, 9], [6, 8, 10]]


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


def bends(xyz):
    a, b, c = xyz[:, np.asarray(TRIPLETS)].transpose(2, 0, 1, 3)
    return np.degrees(
        np.arctan2(norm(np.cross(b - a, c - b)), ((b - a) * (c - b)).sum(-1))
    )


def reconstruct(p, clip, step, lane=None):
    w, h = clip["width"], clip["height"]
    diagnostics = {}
    xy, visible, bad, short, scale = ik.clean_image(p, w, h, clip["fps"], diagnostics)
    screen = xy * (2.0 / w) - [1, h / w]
    (xyz,) = infer("lifter-swimxyz-realistic.onnx", screen, {"keypoints3d": (17, 3)})
    step(81)
    xyz -= xyz[:, 11:13].mean(1, keepdims=True)
    view = camera.estimate(xy, visible, scale, clip["fps"], lane)
    data = ik.solve(xy, p[:, :, 2], visible, short, scale, xyz, clip["fps"], view)
    data["camera_json"] = np.array(json.dumps(view, allow_nan=False))
    xyz = data["xyz"]
    good = np.isfinite(xyz).all((1, 2))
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
        angles=bends(xyz),
        valid=visible[:, TRIPLETS].all(-1) & good[:, None],
        review=review,
        visible=visible,
        clean_xy=xy,
        outlier=bad,
        **diagnostics,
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
                    "speed_limit"
                    if data["speed_outlier"][i, j]
                    else "outlier"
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
    camera_info = json.loads(str(data["camera_json"]))
    (out / "camera.json").write_text(
        json.dumps(camera_info, indent=2), encoding="utf-8"
    )
    summary = {
        "camera": camera_info,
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
'''
bundle['physics/swim3d.py']=dict(old=['d9656fc2a88e923af9c24250b3aeca4789f37ac2a3663dc0c3068596c4f8b9d5'],new='2495de5e4d00630a60bc2e2784dadc8d769b2645e8bedc0e7af73a052259cb1b',source=source_5)
bundle['tests/test_joint_speed.py']=dict(old=[],new='69fe6002f4fccb0217c9b29dcfe839dee350bfffcfce900b5c466de16516592c',source=source_2)
BUNDLES.append(bundle)
if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError) as exc:
        sys.exit("Update stopped. " + str(exc))
