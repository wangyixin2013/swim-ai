"""Run beside start.bat in the current SwimAI project. Python 3.10+.
Print the path of one new ZIP with measurements. No uploads or installs.
Usage: python run_view_test.py [optional clip ID or path to reconstruction.npz]
"""

import sys, os, io, csv, json, zipfile
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
if not (ROOT / "physics/ik.py").is_file():
    ROOT = Path.cwd()
if not (ROOT / "physics/ik.py").is_file():
    raise SystemExit("Save this script in the SwimAI folder beside start.bat.")
local_python = ROOT / ".venv/Scripts/python.exe"
if local_python.exists() and local_python.resolve() != Path(sys.executable).resolve():
    import subprocess

    raise SystemExit(
        subprocess.call(
            [str(local_python), str(Path(__file__).resolve()), *sys.argv[1:]]
        )
    )
sys.path.insert(0, str(ROOT))
import numpy as np
from physics.ik import F, JOINTS, PARENT, depth_prior, project, norm
from physics.swim3d import bends

TARGET = "65e8bcbae7ef4fe28b3dac603ba6d077"
NAMES = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()
NEED = "xyz raw_xyz scale score visible interpolated clean_xy".split()


def locate():
    root = Path(os.environ.get("SWIMAI_DATA") or ROOT / "data")
    if not root.is_absolute():
        root = ROOT / root
    key = sys.argv[1] if len(sys.argv) > 1 else TARGET
    if Path(key).is_file():
        return Path(key).resolve()
    base = root / key
    if not base.exists() and key == TARGET:
        # A re-upload receives a different ID. Match the known clip by
        # dimensions of the saved motion stream and frame rate.
        base = root
    pattern = (
        "*/swum-*/reconstruction.npz" if base == root else "swum-*/reconstruction.npz"
    )
    matches = {}
    for f in sorted(base.glob(pattern), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            with np.load(f, allow_pickle=False) as data:
                if not set(NEED).issubset(data.files):
                    continue
                if base == root and (
                    len(data["xyz"]) != 453 or abs(framerate(f, 453) - 29.7374) > 0.01
                ):
                    continue
            matches.setdefault(f.parents[1].name, f)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):
            continue
    if len(matches) > 1:
        print("Several matching clips. Choose the saved clip ID:")
        for i, k in enumerate(matches, 1):
            print(i, k)
        return list(matches.values())[int(input("Clip number: ")) - 1]
    if not matches:
        raise ValueError(
            "No matching saved 3D run. Open the earlier clip, click Analyze 3D, then run this script again. You can also pass the path of reconstruction.npz."
        )
    return next(iter(matches.values()))


def framerate(f, n):
    for name in ["angles3d.csv", "pose17.csv", "joints3d.csv"]:
        path = f.with_name(name)
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.reader(stream))[1:]
        if len(rows) == n and float(rows[-1][1]) > 0:
            return round((n - 1) / float(rows[-1][1]), 4)
    raise ValueError("Use a saved run with its original angle or pose CSV.")


# Use the same camera-regularized solver in this standalone experiment.
# It calls the current project's IK primitives and never patches installed modules.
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


def _estimate(xy, ok, scale, glide=None):
    # Use the median trunk to define the longitudinal image axis.
    trunk = xy[:, 5:7].mean(1) - xy[:, 11:13].mean(1)
    m = ok[:, [5, 6, 11, 12]].all(1)
    if m.sum() < max(12, 0.35 * len(ok)):
        return None
    along = np.median(trunk[m], axis=0)
    if norm(along) < 0.31 * scale:
        return None
    along = along / norm(along)
    if glide is not None:
        theta = np.radians(glide["line_deg"])
        direction = np.array([np.cos(theta), np.sin(theta)])
        if abs(direction @ along) < 0.85:
            return None
        along = direction * np.sign(direction @ along)
    normal = np.array([along[1], -along[0]])

    # Average across the two widths in the skeleton. Reject degenerate or
    # implausible estimates instead of clamping to an overhead camera.
    def diff(j):
        return (xy[:, j] - xy[:, j + 1]) / scale

    a, b = diff(5) / 0.36, diff(11) / 0.19
    axis = np.median(0.5 * (a[m] + b[m]), axis=0)
    if norm(axis) > 0.94 or abs(axis @ along) > 0.5:
        return None
    sign = 1 if axis @ normal >= 0 else -1
    across = normal * sign
    # Simultaneous outsweep: elbow spread along the transverse direction
    # cannot exceed the shoulder width plus both upper arms. This bound
    # is conditional on similar left/right arm heights, not a calibration.
    sep = diff(7)
    paired = ok[:, [7, 8]].all(1) & (abs(sep @ along) < 0.20)
    span = (sep @ across)[paired]
    side = float(axis @ across)
    bound = 0.0
    if len(span) >= max(12, 0.25 * len(ok)) and side > 0.10:
        bound = float(np.clip(np.percentile(span, 92) / (0.36 + 2 * 0.295), 0, 1))
    if bound > side + 0.45 or bound > 0.90:
        return None
    projected = axis + max(0, bound - side) * across
    if norm(projected) > 0.94:
        return None
    return projected, axis, bound, along


def view(x, m, scale):
    seen = m[:, [5, 6, 11, 12, 15, 16]].all(1)
    f = (x[:, 5:7].mean(1) - x[:, 15:17].mean(1))[seen]
    if len(f) < 12:
        return None
    reach = norm(f)
    u = np.median(f[reach >= np.percentile(reach, 65)], axis=0)
    if norm(u) < 0.65 * scale:
        return None
    line = float(np.degrees(np.arctan2(u[1], u[0])))
    fit = _estimate(x, m, scale, dict(line_deg=line))
    if fit is None:
        return None
    a, torso, spread, forward = fit
    if abs(forward[0]) < 0.65 or spread <= 0:
        return None
    axis = np.r_[a, np.copysign(np.sqrt(1 - a @ a), forward[0])]
    degree = lambda v: round(float(np.degrees(np.arcsin(v))), 3)
    return dict(
        off_side_deg=degree(norm(a)),
        torso_deg=degree(norm(torso)),
        elbow_bound_deg=degree(spread),
        glide_line_deg=round(line, 3),
        transverse_axis=axis.tolist(),
    )


def run():
    source = locate()
    with np.load(source, allow_pickle=False) as saved:
        data = {k: saved[k] for k in NEED}
        for key in ("input_pose", "outlier", "review", "prior_valid"):
            if key in saved.files:
                data[key] = saved[key]
    x = data["clean_xy"]
    m = data["visible"]
    s = float(data["scale"].item())
    n = len(x)
    fps = framerate(source, n)
    if x.shape != (n, 17, 2) or n < 27 or not np.isfinite(x).all() or not s > 0:
        raise ValueError("Invalid saved poses.")
    print(
        f"Using saved clip {source.parents[1].name}, {n} frames at {fps} fps.",
        flush=True,
    )
    c = view(x, m, s)
    result = {
        "method": "Glide direction and elbow spread",
        "frames": n,
        "fps": fps,
        "joint_order": NAMES,
        "units": "Hip-centred metres. X right, Y down, Z estimated depth.",
        "camera": c,
        "angle_definition": "Obliquity from side-on, relative to the swimmer. Camera elevation is unknown.",
    }
    prev = data["xyz"]
    poses = {"saved": prev}
    if c:
        sections = np.array_split(np.arange(n), max(1, int(n / max(25, 2 * fps))))
        windows = [view(x[i], m[i], s) for i in sections]
        result["windows"] = windows
        estimates = [v["off_side_deg"] for v in windows if v]
        weak = (
            len(estimates) < max(2, 0.7 * len(windows))
            or np.ptp(estimates) > 12
            or abs(c["torso_deg"] - c["off_side_deg"]) > 10
        )
        result["confidence_warning"] = bool(weak)
        result["experiment"] = (
            "Camera constraint enabled for comparison even when confidence is low. No arm mirroring or extra repairs."
        )
        print(
            f"Testing {c['off_side_deg']:.1f} degrees off side-on. Low confidence: {weak}",
            flush=True,
        )
        trial = solve(
            x,
            data["score"],
            m,
            data["interpolated"],
            s,
            data["raw_xyz"],
            fps,
            dict(c, applied=True),
        )
        poses["test"] = trial["xyz"]
    else:
        result["experiment"] = (
            "Insufficient evidence for an angle. Saved baseline and diagnostics only."
        )
        print(result["experiment"])
    rows = io.StringIO(newline="")
    writer = csv.writer(rows)
    writer.writerow(
        [
            "version",
            "frame",
            "time_s",
            "left_knee_deg",
            "right_knee_deg",
            "left_elbow_deg",
            "right_elbow_deg",
            "left_elbow_fit_px",
            "right_elbow_fit_px",
            "left_wrist_fit_px",
            "right_wrist_fit_px",
        ]
    )
    arrays = {k: v for k, v in data.items() if k != "xyz"}
    result["fit_definition"] = (
        "Median distance to accepted 2D detections in pixels. Smaller does not guarantee better 3D accuracy."
    )
    result["fit_px"] = {}
    for label, xyz in poses.items():
        if xyz.shape != (n, 17, 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid joint coordinates.")
        angles = bends(xyz)
        projected = xyz[:, :, :2] * s + x[:, 11:13].mean(1, keepdims=True)
        e = norm(projected - x)
        arrays[label + "_xyz"] = xyz
        arrays[label + "_error_px"] = e
        arrays[label + "_angles_deg"] = angles
        fit = {
            name: round(float(np.median(e[m[:, j], j])), 3) if m[:, j].any() else None
            for j, name in enumerate(NAMES)
        }
        fit["body"] = round(float(np.median(e[:, 5:][m[:, 5:]])), 3)
        result["fit_px"][label] = fit
        for i in range(n):
            writer.writerow(
                [
                    label,
                    i,
                    round(i / fps, 6),
                    *angles[i].round(4),
                    *[round(e[i, j], 3) if m[i, j] else "" for j in [7, 8, 9, 10]],
                ]
            )
    binary = io.BytesIO()
    np.savez_compressed(binary, **arrays)
    dest = ROOT / datetime.now().strftime("SwimAI_3D_test_%Y%m%d_%H%M%S_%f.zip")
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as pack:
        pack.writestr("summary.json", json.dumps(result, allow_nan=False, indent=2))
        pack.writestr("comparison.csv", rows.getvalue())
        pack.writestr("joints.npz", binary.getvalue())
    print("Done. Attach this ZIP in chat:")
    print(dest)


if __name__ == "__main__":
    try:
        run()
    except (ValueError, OSError, KeyError, IndexError, zipfile.BadZipFile) as exc:
        sys.exit("Test stopped. " + str(exc))
