r"""SwimAI 0.12 | Direct IK to SWUM for version 0.11.
Stop SwimAI and save beside start.bat. Run python swim_direct.py and then .\start.bat.
Open the saved video and click Analyze 3D. No package or model downloads.
The previous source files are backed up under .direct-backup-*.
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
    for name in ("physics/swim3d.py","physics/retarget.py","models/swim3d/lifter-swimxyz-realistic.onnx","physics/ik.py","models/swum-8.4/joint_motion.dat"):
        if not (root / name).is_file():
            raise ValueError("Missing " + name + ". Run the previous swim_ik.py updater first.")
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
        print("SwimAI direct IK is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".direct-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".direct-backup-", dir=root))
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
    print("SwimAI direct IK installed. Run .\\start.bat and click Analyze 3D on your saved clip.")


PATCH = {}
PATCH['physics/retarget.py'] = {
    'old': ['66c6d5ddedbc700dfca401e9e05ce65280f5d4e17668939ecfdea1bc2583e4c3'],
    'new': 'e15000db4d4a4c3d06f5030110c5b8bd2560d5dde5a44be171f466dae53402c5',
    'source': r'''"""Direct IK directions to SWUM. Use phase-matched sample motion for unobserved degrees of freedom."""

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
''',
}
PATCH['physics/swum.py'] = {
    'old': ['8608b1031ba1524f86033077b9e7935e86435b0d2efbf320a246562ff2aa7346'],
    'new': '1c7554f9e7d5fcaf94fccc5d4155f13ed687b082fa07043e6373b6d07bfec680',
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
    check = info.pop("check")
    lines = [str(values.shape[1])]
    for pair, seq in zip(axes, values, strict=True):
        lines.append(f"{pair[0]} {pair[1]}")
        lines.extend(f"{x:.7f}" for x in seq)
    lines.append("0 0")
    (out / "joint_motion.dat").write_text("\n".join(lines) + "\n", encoding="ascii")
    retarget.verify(out, info, check)
    (out / "body_geometry.dat").write_bytes(asset("body_geometry.dat").read_bytes())
    settings = asset("analysis_settings.dat").read_text("ascii")
    settings, n = re.subn(
        r"(?m)^cycle=\n[^\n]+", f"cycle=\n {info['period']:.9f}", settings
    )
    settings, force_flags = re.subn(
        r"(?m)^flagoutf=\n[^\n]+", "flagoutf=\n 2", settings
    )
    if n != 1 or force_flags != 1:
        raise ValueError("Unexpected analysis settings.")
    (out / "analysis_settings.dat").write_text(settings, encoding="ascii")
    (out / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out / "Output_data").mkdir(exist_ok=True)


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
    # Sample X points backward. Force and velocity use opposite ends of a step.
    step = np.arange(720)
    if (
        len(time) != 720
        or len(ft) != 720
        or not np.allclose(time, (step + 1) / 72, atol=1e-5, rtol=0)
        or not np.allclose(ft, step / 72, atol=1e-5, rtol=0)
    ):
        raise ValueError("Expected 10 complete cycles of 72 steps each.")
    period = float(
        (out / "velocity_x.dat")
        .read_text("ascii")
        .splitlines()[5]
        .strip("# ")
        .replace("D", "E")
    )
    if not np.isfinite(period) or period <= 0:
        raise ValueError("Invalid SWUM cycle length.")
    v, force = -v, -force
    with (out.parent / "cycles.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "cycle",
                "step",
                "velocity_time_s",
                "forward_velocity_m_s",
                "force_time_s",
                "net_forward_fluid_force_N",
            ]
        )
        for i in step:
            writer.writerow(
                [
                    i // 72 + 1,
                    i % 72 + 1,
                    round(time[i] * period, 9),
                    round(v[i], 9),
                    round(ft[i] * period, 9),
                    round(force[i], 9),
                ]
            )
    cycles = []
    for j in range(10):
        sl = slice(j * 72, (j + 1) * 72)
        cycles.append(
            dict(
                mean=round(float(v[sl].mean()), 4),
                velocity=v[sl].round(5).tolist(),
                net_force=force[sl].round(4).tolist(),
            )
        )
    result = {
        **cycles[-1],
        "cycles": cycles,
        "velocity_phase": (time[-72:] - 9).round(6).tolist(),
        "force_phase": (ft[-72:] - 9).round(6).tolist(),
    }
    # Diagnostic only. Never rotate the axis to make the result look faster.
    path = out / "direction.dat"
    if path.exists():
        _, heading = read_series(path)
        off_axis = np.abs(heading % 360 - 180)
        result["deviation_deg"] = off_axis.round(1).tolist()
        if np.max(off_axis[-3:]) > 30:
            result["caution"] = (
                "The simulation veers more than 30° off course in the last three cycles. Forward velocity and force are unreliable."
            )
    if v[-72:].mean() <= 0 and "caution" not in result:
        result["caution"] = (
            "The model makes no net forward progress in cycle 10. Check the reconstructed stroke."
        )
    return result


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
        "pipeline": "direct-ik-v3",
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
    'old': ['c51b4c48821790b907740ebc304726665355a48de1bf3b46b76ccf464cf376bc'],
    'new': '19b5237d8295661557414e2ac58d21d8ae0bc439fd6c77f70792570393caaca8',
    'source': r'''"""Pelvis-relative SwimXYZ poses followed by constrained inverse kinematics."""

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
    xy, visible, bad, short, scale = ik.clean_image(p, w, h, clip["fps"])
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
    'old': ['eef2791c560d688603228d8a7caf1f264cf682932791aee42e83e942da757d67'],
    'new': '88782083ae1ca12f19d7165d6d535cdb0fa0873119ad5eedea2676c40f29a0ed',
    'source': r'''# SwimAI 3D

Stop the app, run `python swim_direct.py` beside start.bat and restart. New clips start in 3D. Reopening a clip restores its chat. Click **Analyze 3D** to rerun a saved clip. The worker reuses pose17-v1.npz when available. The new pipeline bypasses SMPL. Existing results retain their original labels and files.

For the first trial use a short side view with a single swimmer and at least two similar breaststroke cycles. The app does not identify the stroke, distinguish swimmers or detect a flume. Choose the flume label for infinite pools. That mode produces poses without a still-water simulation.

## Interpreting the results

- The overlay shows retained observations in white and interpolated 2D points in amber. Unsupported positions are hidden. The rotatable view shows the fitted 3D pose relative to the hips. Left and right refer to the swimmer. Frame numbers begin at 0.
- 3D flexion is the angle between successive limb vectors, with a straight limb at 0 degrees. Compare left and right independently. The panel and chat report the constrained angles before temporal smoothing. Expand Peak flexion to see how smoothing changes them.
- Review flags identify poor visibility or a degenerate body basis, a sudden change in torso direction exceeding 90 degrees, a collapsed torso, an unsupported body joint, or an orthographic projection residual above 24% of the image skeleton's RMS radius. This flexible camera check can miss incorrect depth. Asterisks identify repaired or incomplete inputs. Neither a good fit nor a high score establishes accuracy.
- The model sometimes reverses the depth direction. The cycle fit gives flagged frames zero direct weight. These frames may still influence nearby frames through the temporal models. Inspect the 3D motion before using a result.
- Type **Knee angles at frame 303**, **Knee angles at 10.19 seconds**, **3D pose summary**, **Stroke rate** or **Simulation summary** to query saved results without Ollama. For a specific cycle, type **Run SWUM from 9.01 to 11.06 seconds**. A range limits cycle selection. The lifter and IK solver still process the complete clip.
- **Track waist** and **Track contrast** are separate image-speed tools in px/s. Root-relative 3D coordinates cannot provide pool-relative speed. Simulated net fluid force includes drag and is not a measurement of propulsion.

## Joint repairs and constrained inverse kinematics

Ask **Which joints did you repair at frame 102?** or **Left knee outliers**. The agent reads the saved run. The LLM never edits coordinates. The direct answers also work without Ollama.

- A joint sample means one landmark on one video frame. The robust detector measures each track separately after subtracting estimated common motion. It looks for a jump and return, compares the deviation against a median absolute deviation threshold, and checks projected limb lengths. Sudden genuine changes can trigger a false rejection.
- Bounded gaps up to approximately 0.25 s are interpolated linearly. Unbounded or longer gaps remain blank in cleaned exports. The temporal network requires dense arrays, so numerical placeholders still enter their windows. Unsupported observations have zero direct IK data weight. The solver can still estimate these positions from nearby frames and constraints.
- The depth check fits a per-frame orthographic orientation and checks the lifter's local segment lengths, projection residuals, sudden jumps, and torso collapse. Short gaps in the depth prior receive reduced weight. Missing depth priors provide no direct depth constraint. One continuous side view is assumed, with one approximate image scale and a consistent depth reflection.
- The NumPy solver minimizes robust reprojection and depth errors over the clip, with velocity and acceleration penalties and weak leg separation and extension preferences. Each update projects the directions onto a fixed skeleton. The IK model assumes 40.5 cm thighs, 40 cm shins, 29.5 cm upper arms and 25.5 cm forearms. It caps flexion at 155 degrees for knees and 160 degrees for elbows. These are adjustable heuristics in physics/ik.py. A shared lateral axis limits trunk twist. IK dimensions are separate from the downstream solver's sample geometry.
- This is an estimate from a single view. A fixed segment length, smooth trajectory or low projection error does not establish correct depth. The output can still contain incorrect limb orientation or identity swaps.

## Implementation

1. The lifter consumes 27 COCO-17 observations at the clip's original frame rate. Screen coordinates use (2x/w − 1, 2y/w − h/w). The model inputs use interpolation for keypoints with score below 0.30 or outside the image. Missing facial landmarks can use the nose. End frames are replicated. At least 27 frames are required.
2. The 3D results are centred on the hips. Constrained IK estimates joint positions. No SMPL weights or pose parameters are loaded for new runs.
3. Cycle timing uses autocorrelation of available nose elevation, wrist reach, and 3D knee and elbow bends. Candidates span 0.85–3.6 seconds with at least two periods of data. Short intervals without a clear repeat are assumed to contain one stroke if they fall in that duration range. A complete, well-supported cycle is selected. No template motion is substituted when fitting fails.
4. The body axes are left, toward the shoulders, and their cross product. Each of eight limb directions gets a periodic Gaussian filter with standard deviation 3.5% of a cycle or one frame, whichever is longer. Reviewed frames have zero direct weight and repaired endpoints receive 30% weight. Four flexion curves align the original breaststroke motion to the selected stroke. No speed or force is used to choose a phase.
5. SWUM receives separate left and right upper arm, forearm, thigh and shank directions. The reference provides torso inclination, twist and hand and foot motion relative to their parent segments. The exporter swings each reference direction to its smoothed IK target with two half rotations. Nearly opposite directions use an intermediate waypoint. The file is read back to check limb directions and flexion at every keyframe within 0.001 degrees. This checks the conversion only. The simulator can interpolate between these poses. Discontinuities above 85 degrees in a rotation channel stop the export.
6. Swumsuit uses the sample body (1.705 m, 64.9 kg), initial direction, still water and fluid coefficients. It repeats one reconstructed stroke ten times. The chart defaults to cycle 10. Choose any cycle to see the simulated centre of mass velocity and net fluid force along the fixed forward axis (negative world X). The app warns about a simulated travel direction over 30 degrees off course in any of the last three cycles. This is a diagnostic threshold. Even a straight trajectory can be inaccurate.

## Export

- Use rotation_check.csv to compare original IK flexion with the smoothed target and the exported file in degrees. Frame numbers correspond to the input clip.
- cycles.csv includes 720 simulation steps. Force is sampled at the start and velocity at the end of each step. Use the corresponding time column. Simulation time starts from zero and is separate from video time.
- The project ZIP also contains pose17.csv, repairs.csv, raw_lifter.csv, joints3d.csv, angles3d.csv, reconstruction.npz, run.json and skeleton previews. A completed fit adds fit.json, body_geometry.dat, analysis_settings.dat and joint_motion.dat. A successful Windows solve adds native outputs. Check engine.log for solver failures.

The existing SwimXYZ lifter runs with ONNX Runtime on CPU. ViTPose configuration is unchanged. See https://huggingface.co/willalexm/vitpose-l-swimxyz for the models and https://www.swum.org/swumsuit/ for the simulation software.
''',
}
PATCH['agent/pose.py'] = {
    'old': ['00716771f0bbab3dd246133eeb9d0aa0ec23b02c7efbc18f772328909bdfafa5'],
    'new': '9865b3177358bb1d401faa5bd05f4a6ee397d7e1206c1c04bec5e8792c2c2669',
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
            if obj.get("pipeline") not in (
                "swimxyz-3d-v1",
                "swimxyz-ik-v2",
                "direct-ik-v3",
            ):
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
    if obj.get("pipeline") == "direct-ik-v3":
        text = text.replace("IK → SMPL", "constrained IK")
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
        + " "
        + r.get("caution", "")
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
PATCH['backend/conversations.py'] = {
    'old': ['57f17aff45d4c869deab3fce68e7ecdff7d520983f37af0b6e389cf33001f179'],
    'new': 'a362029aa59b6f28ec92461935f314ae8e6fb71bea0f9ec69822f0fca3639eed',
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
                msg += f"3D direct IK. Flagged {cleaned['outliers']} suspect 2D detections. Interpolated {cleaned['interpolated']} joint samples including low-confidence gaps. {cleaned['unsupported']} remain unsupported. Review {pose['review']}/{pose['frames']} frames. "
            if "fit" in obj:
                fit = obj["fit"]
                msg += f"Selected {fit['start']:.2f}–{fit['end']:.2f} s. {60 / fit['period']:.1f} cycles/min. "
            if "result" in obj:
                msg += f"Simulated mean forward speed in the final cycle was {obj['result']['mean']:.2f} m/s. "
            msg += obj.get("result", {}).get("caution", "")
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
            "cycles.csv",
            "rotation_check.csv",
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
                r"^(?:please )?(?:(?:run|analy[sz]e|rerun) (?:swum|3d|breaststroke)\b|swum(?: breaststroke)?(?:$| from )|(?:re-?)?analy[sz]e\b(?!.*\b(?:waist|hips?|contrast|motion|speed|vitpose)\b))",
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
    'old': ['e155bdd3c9bc25deaf1eddfe9c0f9ee4d640c879f5875f0ae40747e4d4ac1511'],
    'new': '02c937326d4781792faf32eb7295d0f0992171eae5b9976bee1ac268e4d9341b',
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
                      ? m.swum.pipeline === "direct-ik-v3"
                        ? "3D · Direct IK → SWUM"
                        : m.swum.pipeline === "swimxyz-ik-v2"
                          ? "Previous 3D · IK + SMPL"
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
                            ? "Fitting constrained skeleton · "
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
    'old': ['04d852aba7dc5554320757d20a618034b685478da1736c376a45df4ea938b878'],
    'new': 'fa2c0a87e2cff38e489fb261fa6311846a8aabffb81f37d0a3d305f6787d9908',
    'source': r'''import { useEffect, useState, useRef } from "react";
import { api } from "./api";
import type { Clip } from "./main";
type Point = [number, number, number, number?];
export type SwumData = {
  key: string;
  pipeline?: string;
  pose3d?: { review: number; flips: number };
  frames: number;
  fit?: {
    start: number;
    end: number;
    period: number;
    assumptions: string;
    peak_flexion_deg?: Record<string, { ik: number; exported: number }>;
  };
  result?: {
    mean: number;
    cycles?: { mean: number; velocity: number[]; net_force: number[] }[];
    deviation_deg?: number[];
    caution?: string;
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
  const direct = data.pipeline === "direct-ik-v3";
  const [cycle, setCycle] = useState(9);
  const selected = result?.cycles?.[cycle] ?? result;
  const deviation = result?.deviation_deg?.[cycle];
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
        {(direct || data.pipeline === "swimxyz-ik-v2") && (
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
              ...(!direct ? [["smpl.csv", "SMPL rotations"]] : []),
              ...(fit?.peak_flexion_deg
                ? [["rotation_check.csv", "Rotation check"]]
                : []),
              ...(result?.cycles ? [["cycles.csv", "10 cycles"]] : []),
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
            {direct || data.pipeline === "swimxyz-ik-v2"
              ? "Amber dots show interpolated 2D positions. The IK skeleton uses assumed segment lengths. Depth remains uncertain."
              : "The overlay shows 2D detections. The 3D view shows the lifter estimate before SMPL fitting."}
          </div>
        </div>
      )}
      {fit?.peak_flexion_deg && (
        <details style={{ marginTop: 12, fontSize: 13 }}>
          <summary style={{ cursor: "pointer" }}>
            Peak flexion · IK and SWUM input
          </summary>
          <table
            style={{
              width: "100%",
              textAlign: "right",
              marginTop: 8,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            <thead>
              <tr>
                <th style={{ textAlign: "left" }}>Joint</th>
                <th>IK</th>
                <th>SWUM input</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(fit.peak_flexion_deg).map(([name, v]) => (
                <tr key={name}>
                  <td
                    style={{ textAlign: "left", textTransform: "capitalize" }}
                  >
                    {name.replace("_", " ")}
                  </td>
                  <td>{v.ik.toFixed(1)}°</td>
                  <td>{v.exported.toFixed(1)}°</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            The export uses smoothed segment directions. The rotation check CSV
            compares every input frame.
          </p>
        </details>
      )}
      {result && selected && (
        <>
          {result.caution && (
            <div
              style={{
                marginTop: 12,
                padding: 10,
                borderRadius: 6,
                background: "#fff1d6",
                color: "#7a4203",
                fontSize: 13,
              }}
            >
              {result.caution}
            </div>
          )}
          {result.cycles && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 10,
                marginTop: 16,
                fontSize: 13,
              }}
            >
              <label>
                Simulated cycle{" "}
                <select
                  value={cycle}
                  onChange={(e) => setCycle(Number(e.target.value))}
                >
                  {result.cycles.map((_, j) => (
                    <option key={j} value={j}>
                      {j + 1} of {result.cycles!.length}
                    </option>
                  ))}
                </select>
              </label>
              <span>Mean {selected.mean.toFixed(3)} m/s</span>
              {deviation != null && (
                <span>{deviation.toFixed(1)}° off course</span>
              )}
            </div>
          )}
          <Chart
            values={selected.velocity}
            phase={result.velocity_phase}
            unit="m/s"
            color="#078980"
            label="Simulated forward velocity"
          />
          <Chart
            values={selected.net_force}
            phase={result.force_phase}
            unit="N"
            color="#276bc6"
            label="Simulated net fluid force · forward axis"
          />
          <div style={{ fontSize: 12, color: "#49617b" }}>
            {result.cycles ? "One repeated stroke" : "Final simulated cycle"} ·
            0–100% · {fit?.period.toFixed(2)} s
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
    'old': ['14e401217c3855d3219ac4719cd92b19aec758c75d71d8de1539c8d6a4779f6a'],
    'new': '7c23b6fe3fb2320610afd1fa1083608949f759f285a7b929345749b4e64f48fb',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-BXC5o8SX.js"></script>
    <link rel="stylesheet" crossorigin href="/assets/index-hu65rL3c.css">
  </head>
  <body style="margin: 0">
    <div id="root"></div>
  </body>
</html>
''',
}
PATCH['tests/test_swum.py'] = {
    'old': ['346e99f55b7c960ac1525d775fefd3fb996107fed3a1b5eb8c63bde139cf79e7'],
    'new': '0b56f22f0e9be4107d93e6586984cbe05035b5ca00315eefad64f8c0a13f2ab1',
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
    raise AssertionError("Unexpected network: " + name)


@patch.object(swim3d, "infer", new=fake)
class Integration(TestCase):
    def test_project(self):
        p = sample()
        data = swim3d.reconstruct(p, CLIP, lambda n: None)
        axes, a, info = retarget.fit(p, data, CLIP, 0, 6)
        self.assertAlmostEqual(info["period"], 2, places=1)
        self.assertEqual(a.shape, (len(axes), len(info["keyframes"])))
        check = info["check"]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            swum.project(out, axes, a, info)
            self.assertLess(info["max_direction_error_deg"], 0.001)
            self.assertIn("flagoutf=\n 2", (out / "analysis_settings.dat").read_text())
            actual = retarget.decode(*retarget.parse(out / "joint_motion.dat"))
            for seg in retarget.LIMBS:
                np.testing.assert_allclose(actual[seg], check[0][seg], atol=1e-6)
            path = out / "joint_motion.dat"
            rows = path.read_text().splitlines()
            k = np.flatnonzero((axes == [18, 1]).all(1))[-1]
            pos = 2 + k * (a.shape[1]+1)
            rows[pos] = str(float(rows[pos])+65)
            path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                retarget.verify(out, info, check)

    def test_window_and_rotation(self):
        x = np.arange(36).reshape(6, 3, 2)
        w = swim3d.windows(x)
        np.testing.assert_array_equal(w[:, 13], x)
        np.testing.assert_array_equal(w[0, 0], x[0])
        np.testing.assert_array_equal(w[-1, -1], x[-1])
        x = np.array([[1.0, 0.0, 0.0]])
        np.testing.assert_allclose(retarget.rotate(x, 3, 90), [[0, 1, 0]], atol=1e-8)
        for goal in [np.array([[0.0, 0.0, 1.0]]), -x]:
            y = x.copy()
            for k, row in enumerate(retarget.swing_rows(x, goal)):
                y = retarget.rotate(y, k % 3 + 1, row)
            np.testing.assert_allclose(y, goal, atol=1e-8)

    def test_ten_cycles(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "Output_data"
            out.mkdir()
            header = "# header\n" * 5 + "# 2.0\n# 0.75\n# s\n# unit\n"
            for name, offset in (("velocity_x", 1), ("force_x_000whole_body", 0)):
                path = out / (name + ".dat")
                path.write_text(
                    header + "".join(f"{(i + offset) / 72} -2\n" for i in range(720))
                )
            (out / "direction.dat").write_text(header + "1 240\n2 180\n")
            result = swum.results(out)
            self.assertIn("caution", result)
            self.assertEqual(result["mean"], 1.5)
            self.assertEqual(len(result["cycles"]), 10)
            rows = (out.parent / "cycles.csv").read_text().splitlines()
            self.assertEqual(len(rows), 721)
            self.assertEqual(float(rows[1].split(",")[4]), 0.0)
            self.assertAlmostEqual(float(rows[1].split(",")[2]), 2 / 72)
            path.write_text(header + "0 1\n0.1 2\n")
            with self.assertRaises(ValueError):
                swum.results(out)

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
                self.assertEqual(obj["pipeline"], "direct-ik-v3")
                self.assertEqual(client.get(path + "smpl.csv").status_code, 404)
                self.assertEqual(
                    client.get(path + "rotation_check.csv").status_code, 200
                )
                for file in ("joints3d.csv", "angles3d.csv"):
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
PATCH['frontend/dist/assets/index-BXC5o8SX.js'] = {
    'old': [],
    'new': '57054bb459c15afa99b5089c34a98769333eedec78ee8e905cdec38ca47746ab',
    'asset': '''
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
KHn/4LIUKQxw==
''',
}
if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError) as exc:
        sys.exit("Update stopped. " + str(exc))
