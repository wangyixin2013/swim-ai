r"""SwimAI 0.10 | Local 3D agent update for the 0.9 SWUM installation.
Stop SwimAI. Put this file beside start.bat and run python swim_3d.py
then .\start.bat. Click Analyze 3D on the saved clip.
Downloads about 69 MB from willalexm/vitpose-l-swimxyz on Hugging Face.
For offline setup, place lifter-swimxyz-realistic.onnx and smpl-regressor-coco.onnx
beside start.bat. No uploads, package installation or GPU changes.
See physics/SWUM.md for model assumptions. Original code is backed up locally.
"""
from pathlib import Path
from base64 import b64decode
from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil
import sys
import zlib


from urllib.request import urlopen
from urllib.error import URLError
from time import sleep

HASHES = {'lifter-swimxyz-realistic.onnx': 'e7d71fc8cde7a3cb634020dae1ffa9366b2b6d364b9da525b1809d7c5b4b32b0', 'smpl-regressor-coco.onnx': '3557e31cb494dae0e7857eededcf1dcf5b383ea26f94ed6133989ba73a555598'}

def weights(root):
    added={}
    for name, expected in HASHES.items():
        relative = "models/swim3d/" + name
        target = root / relative
        if target.resolve() != target:
            raise ValueError("Unexpected model path " + relative)
        if target.is_file():
            if digest(target.read_bytes()) != expected:
                raise ValueError("Unexpected model at " + relative + ". Move it aside and retry.")
            print("Verified", name)
            continue
        supplied = root / name
        if supplied.is_file():
            data = supplied.read_bytes()
        else:
            base = "https://huggingface.co/willalexm/vitpose-l-swimxyz/resolve/main/"
            print("Downloading",name,"from Hugging Face (about 34 MB)...",flush=True)
            for attempt in range(3):
                try:
                    with urlopen(base + name + ("?download=true" if attempt == 1 else ""),timeout=75) as response:
                        data = response.read(36_000_001)
                    if digest(data) != expected:
                        raise ValueError("Unexpected download. Check " + name)
                    break
                except (OSError, URLError, ValueError) as exc:
                    if attempt==2:
                        raise ValueError("Could not verify " + name + ". Download it from " + base + name + " and put it beside start.bat. Then retry.") from exc
                    sleep(1+attempt)
        if digest(data) != expected:
            raise ValueError("Wrong file or incomplete download: " + name)
        added[relative]=(None,data)
    return added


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
    if not (root / "physics/swum.py").is_file() or not (root / "models/swum-8.4/SWUM_ENGINE_WINDOWS.EXE").is_file():
        raise ValueError("This updater needs the previous SWUM installation beside start.bat.")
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

    changes.update(weights(root))
    if not changes:
        print("SwimAI 3D is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".swim3d-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".swim3d-backup-", dir=root))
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
    print("SwimAI 3D installed. Run .\\start.bat and click Analyze 3D inside your clip.")


PATCH = {}
PATCH['physics/swim3d.py'] = {
    'old': [],
    'new': 'bc6444ac275d04625baa7acf6076518fb00754e14c927f6c3b188e6d60f58b01',
    'source': r'''"""Pelvis-relative SwimXYZ poses. No GPU, torch, SMPL mesh or SciPy required."""

from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np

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
    xy = p[:, :, :2].astype(float)
    visible = (
        np.isfinite(p).all(-1)
        & (p[:, :, 2] >= 0.30)
        & (xy >= 0).all(-1)
        & (xy < [w, h]).all(-1)
    )
    if len(p) < 27:
        raise ValueError("3D analysis needs at least 27 video frames.")
    if np.sum(visible[:, 5:].sum(1) >= 8) < 14:
        raise ValueError("Too few visible body joints for 3D analysis.")
    for j in range(17):
        if visible[:, j].any():
            xy[:, j] = fill(xy[:, j], visible[:, j])
        elif j < 5 and visible[:, 0].any():
            xy[:, j] = xy[:, 0]
        else:
            raise ValueError(
                f"Joint {j} is missing for the whole clip. Try a clearer view."
            )
    screen = xy * (2.0 / w) - [1, h / w]
    (xyz,) = infer("lifter-swimxyz-realistic.onnx", screen, {"keypoints3d": (17, 3)})
    step(81)
    xyz -= xyz[:, 11:13].mean(1, keepdims=True)
    body, good = canonical(xyz)
    raw, betas = infer(
        "smpl-regressor-coco.onnx", body, {"body_pose6d": (23, 6), "betas": (10,)}
    )
    step(84)
    # Detect disagreements between the projected skeleton and the actual image.
    # Per-frame orthographic fit checks shape only. Flag view flips separately.
    pix = xy[:, 5:] - xy[:, 11:13].mean(1, keepdims=True)
    X = xyz[:, 5:]
    m = visible[:, 5:] & visible[:, 11:13].all(1)[:, None]
    if m.sum() < 12:
        raise ValueError("Need both hips visible to check the 3D projection.")
    u, _, v = np.linalg.svd(
        X.transpose(0, 2, 1) @ (pix * m[..., None]), full_matrices=False
    )
    proj = X @ (u @ v)
    scale = (proj * pix * m[..., None]).sum((1, 2)) / np.maximum(
        1e-8, (proj**2 * m[..., None]).sum((1, 2))
    )
    err = norm(scale[:, None, None] * proj - pix)
    ratio = np.sqrt(
        np.sum(err**2 * m, axis=1) / np.maximum(1, (norm(pix) ** 2 * m).sum(1))
    )
    good &= m.sum(1) >= 8
    direction = unit(xyz[:, 5:7].mean(1))
    flips = np.r_[False, (direction[1:] * direction[:-1]).sum(1) < 0]
    flags = (~good) | (ratio > 0.50) | flips
    return dict(
        xyz=xyz,
        pose6d=raw,
        betas=betas,
        angles=bends(xyz),
        valid=visible[:, TRIPLETS].all(-1) & good[:, None],
        review=flags,
        flip=flips,
        residual=ratio,
        visible=visible,
    )


def export(out, data, clip, names):
    fps = clip["fps"]
    n = len(data["xyz"])
    np.savez_compressed(out / "reconstruction.npz", **data)

    def save(name, fields, rows):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "seconds", *fields])
            for i, row in enumerate(rows):
                writer.writerow([i, round(i / fps, 6), *row])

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
        xyz=data["xyz"].round(5).tolist(),
        angles=data["angles"].round(2).tolist(),
        review=data["review"].tolist(),
        visible=data["valid"].tolist(),
    )
    (out / "pose3d.json").write_text(
        json.dumps(view, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    summary = {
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
PATCH['physics/retarget.py'] = {
    'old': [],
    'new': 'caafcc2b7778219d6b1e63de07fa5a43de497d069462bc5a299348419dc06d8e',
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
    visible = data["visible"]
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
            assumptions="Experimental 3D simulation. SMPL supplies 21 local rotations. Pelvis orientation is fixed relative to the model. SWUM supplies body size (1.705 m, 64.9 kg) and still-water settings.",
            euler=e,
        ),
    )
''',
}
PATCH['physics/swum.py'] = {
    'old': ['f8eed8a38201368d3c660d90ac5c10df80f284dbbc9736f5ecb56fe97f074a4f'],
    'new': '9b0a171a49445226767c7f97487fe9282133a45238ebc30c98c57196e4121bf3',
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
        "pipeline": "swimxyz-3d-v1",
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
        axes, values, info = retarget.fit(poses, data, clip, start, end)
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
PATCH['physics/SWUM.md'] = {
    'old': ['778b60c0d41dfcc79ebd442907e89c5c37f7177c15d4ee38bdada83a337f97ff'],
    'new': 'b12d78395ffe150c709d4e96ad3ceaed9d6f900931e126afcafba66779803828',
    'source': r'''# SwimAI 3D

Stop the app, run `python swim_3d.py` beside start.bat and restart. New clips start in 3D. Reopening a clip restores its chat. Click **Analyze 3D** to rerun a saved clip. The worker reuses pose17-v1.npz when available. The old symmetric 2D template fit is no longer used.

For the first trial use a short side view with a single swimmer and at least two similar breaststroke cycles. The app does not identify the stroke, distinguish swimmers or detect a flume. Choose the flume label for infinite pools. That mode produces poses without a still-water simulation.

## Interpreting the results

- The video overlay shows ViTPose's original 2D keypoints. The rotatable view shows the lifter's estimate relative to the hips. Left and right refer to the swimmer. Frame numbers begin at 0.
- 3D flexion is the angle between successive limb vectors, with a straight limb at 0 degrees. Compare left and right independently. The panel and chat report the lifter angles before SMPL fitting. They can differ from the rotations used by SWUM.
- Review flags identify poor visibility or a degenerate body basis, a sudden change in torso direction exceeding 90 degrees, or a per-frame orthographic projection residual above 50% of the image skeleton's RMS radius. This flexible camera check can miss incorrect depth. Asterisks identify weak observations. Neither a good fit nor a high score establishes accuracy.
- The model sometimes reverses the depth direction. The cycle fit gives flagged frames zero direct weight. These frames may still influence nearby frames through the temporal models. Inspect the 3D motion before using a result.
- Type **Knee angles at frame 303**, **Knee angles at 10.19 seconds**, **3D pose summary**, **Stroke rate** or **Simulation summary** to query saved results without Ollama. For a specific cycle, type **Run SWUM from 9.01 to 11.06 seconds**. A range limits cycle selection. Both networks still use the complete clip for context.
- **Track waist** and **Track contrast** are separate image-speed tools in px/s. Root-relative 3D coordinates cannot provide pool-relative speed. Simulated net fluid force includes drag and is not a measurement of propulsion.

## Implementation

1. The lifter consumes 27 COCO-17 observations at the clip's original frame rate. Screen coordinates use (2x/w − 1, 2y/w − h/w). The model inputs use interpolation for keypoints with score below 0.30 or outside the image. Missing facial landmarks can use the nose. End frames are replicated. At least 27 frames are required.
2. The 3D results are centred on the midpoint of the hips. The SMPL regressor consumes 27 frames of the 12 body joints in an estimated body basis. This implementation assumes X toward the swimmer's left, Y up the torso and Z by the right-hand rule. It treats the two vectors per joint as the first two rotation rows. The exact training convention could not be independently verified. These choices and the model's transfer from synthetic training to real breaststroke need validation.
3. Cycle timing uses autocorrelation of available nose elevation, wrist reach, and 3D knee and elbow bends. Candidates span 0.85–3.6 seconds with at least two periods of data. Short intervals without a clear repeat are assumed to contain one stroke if they fall in that duration range. A complete, well-supported cycle is selected. No template motion is substituted when fitting fails.
4. The fit smooths the 6D values around the loop, orthonormalizes them and writes extrinsic XYZ angles. The first 21 local joints feed the Swumsuit 8.4 SMPL importer convention. The two terminal hand joints are unused. The regressor has no global pelvis orientation. The importer receives a constant (90,0,0) pelvis offset, cancelling its default X correction. Relative root motion is unobserved. Rotation jumps above 90 degrees stop the simulation.
5. Swumsuit uses the sample swimmer (1.705 m, 64.9 kg), initial direction, still water and fluid coefficients. Shape coefficients can vary unrealistically and are exported only. No mesh is generated. The engine repeats a single reconstructed cycle ten times. Plots show the final simulated cycle along negative world X. Treat simulated speed and force as experimental.

## Export

The project ZIP includes pose17.csv (raw image joints), joints3d.csv (estimated pelvis-relative metres), angles3d.csv (degrees and flags), smpl.csv (raw 23 × 6 rotation components plus 10 shape coefficients), reconstruction.npz (arrays), run.json, skeleton previews and, when fitting succeeds, smpl_euler.txt (66 values per frame), fit.json, body_geometry.dat, analysis_settings.dat and joint_motion.dat. A successful Windows solve adds native outputs. If the solver fails, check engine.log.

Models and upstream terms are at https://huggingface.co/willalexm/vitpose-l-swimxyz . The installer verifies both ONNX downloads by SHA-256. The project uses ONNX Runtime in SwimAI's environment with the CPU provider for the two small temporal models. The existing ViTPose GPU configuration is unchanged. Swumsuit and the reference importer are at https://www.swum.org/swumsuit/ .
''',
}
PATCH['agent/tools.py'] = {
    'old': ['56651e51b4283d251dabee9f11c67c14a0cc1745300e0a7d85cd2f5fa124bfa0'],
    'new': '2aa0388e9d0e31b2a629b147856f1f3d6fdaa938d6385040f0f12f60069e34b9',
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
        from .pose import latest, overview, simulation, frame_report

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
    return tools
''',
}
PATCH['agent/prompts.py'] = {
    'old': ['441338fbfe17811abea48f4219f0468a1bd154b45797eb174f73d521ebbc1c9e'],
    'new': '52d7ce05c2024b354b32d460d76d48280188d9ba549c3cd1a3adf7ef92263205',
    'source': r'''SYSTEM = """You are SwimAI. Only the current clip is available. Always call a relevant tool before answering, even for earlier results. Treat conversation history as context only. Answer in 1–3 sentences using tool evidence.
Use pose_summary for 3D quality or joint angles, pose_at_frame for individual frames (zero-based), and simulation_summary for stroke timing, SWUM, speed in m/s and net force in N. Explicitly label these as estimates or simulations. Flag uncertain depth and poor tracking. Never turn net force into propulsive force, assume body size, or diagnose technique. Only use speed_summary and tracking_quality for separate image tracking in px/s. Use clip_info for video details. No tool means no such result yet. Suggest Analyze 3D if needed. You cannot see the video or run jobs yourself."""

EVIDENCE_REMINDER = """Your previous reply did not include a successful tool call.
Before answering the user's original message, make a valid call to a relevant
available tool. For a greeting or a general request for help, call clip_info.
After reading the tool result, answer the original message briefly. Do not merely
say you will use a tool: invoke it. Do not invent observations or measurements."""
''',
}
PATCH['agent/pose.py'] = {
    'old': [],
    'new': '78cc4bb1f9ac891e91a27f02e11b096ed44f75f29b2763324f24057ae4bd050d',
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
            if obj.get("pipeline") != "swimxyz-3d-v1":
                return None
            return obj
    return None


def overview(obj):
    if not obj or "pose3d" not in obj:
        return "No 3D results available. Click Analyze 3D."
    a = obj["pose3d"]
    text = f"ViTPose → SwimXYZ lifter → SMPL. {a['review']}/{a['frames']} frames flagged for review, including {a['flips']} sudden torso flips. Estimated 3D flexion, 0° straight. "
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
        f"{name} {a:.1f}°" + ("" if ok else " (low visibility)")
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


def direct(question, folder, fps):
    match = re.search(r"\bframe\s*#?\s*(\d{1,9})\b", question, re.I)
    at = re.search(
        r"\bat\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", question, re.I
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
PATCH['backend/chat.py'] = {
    'old': ['a23bd29e1ce78200a9abbe773bbbafbf3711bfc4a1e1ff198739d6ea26f32d50'],
    'new': 'ecf904770dcbb17f9af1df6ac0cf6ae94ba6ac563639748bb0ce75aeb8c74345',
    'source': r'''"""Selected-clip API. The model cannot choose a file, a URL or another video."""

import json
from threading import Lock
from typing import Annotated
from fastapi import HTTPException
from pydantic import BaseModel, StringConstraints


class Ask(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)
    ]


def install_chat(app, require, directory):
    lock = Lock()

    def load(key, active=...):
        clip = require(key)
        try:
            from agent.tools import make_tools
            from agent import agent
        except ImportError as exc:
            raise HTTPException(
                503,
                "Install the agent packages with .\\.venv\\Scripts\\python.exe -m pip install -r agent/requirements.txt",
            ) from exc
        if active is ...:
            folder = directory / clip["id"]
            path = folder / "velocity.json"
            journal = folder / "conversation.json"
            if journal.exists():
                previous = json.loads(journal.read_text(encoding="utf-8"))
                last = next((m for m in reversed(previous) if m.get("run")), None)
                if last:
                    path = folder / (last["run"] + ".json")
            active = (
                json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            )
        return agent, make_tools(clip, active, directory / clip["id"])

    @app.get("/api/videos/{key}/tools")
    def test_tools(key: str):
        agent, tools = load(key)
        return {
            "source": "tools",
            "answer": "Direct results from LangChain tools. No model call.",
            "evidence": agent.check_tools(tools),
        }

    @app.post("/api/videos/{key}/ask")
    def ask(key: str, body: Ask):
        return respond(key, body)

    def respond(key, body, history=None, active=...):
        agent, tools = load(key, active)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Wait for the previous answer and try again.")
        try:
            from langgraph.errors import GraphRecursionError
            from httpx import HTTPError
            from ollama import ResponseError

            try:
                return agent.answer(body.question, tools, history=history)
            except GraphRecursionError:
                return {
                    "source": "tools",
                    "answer": "Model reached its step limit. Showing direct measurements.",
                    "evidence": agent.check_tools(tools),
                }
            except ResponseError as exc:
                if exc.status_code == 404:
                    raise HTTPException(
                        503, "Model missing. Run ollama pull qwen3:4b in PowerShell."
                    ) from exc
                raise HTTPException(
                    503,
                    "Ollama could not run Qwen3. Check Ollama or try a time range such as 'Analyze 0 to 2 seconds'.",
                ) from exc
            except (ConnectionError, HTTPError, TimeoutError) as exc:
                raise HTTPException(
                    503,
                    "Ollama did not respond. Open Ollama on this PC or try a time range such as 'Analyze 0 to 2 seconds'.",
                ) from exc
        finally:
            lock.release()

    return respond
''',
}
PATCH['backend/conversations.py'] = {
    'old': ['65e535a8457d04d6055c2ae3b5d463118a79c77d5d7d42b4bdf0aae3d782814a'],
    'new': 'aea36d0baf4857da97a619525736b4d05286130b46be4041f374927ff0f255ef',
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
                msg += f"SwimXYZ 3D + SMPL. Review {pose['review']}/{pose['frames']} frames, including {pose['flips']} torso flips. "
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
PATCH['frontend/src/SwumPanel.tsx'] = {
    'old': ['a7cd2f84733e03dad9a26f0616e86d795b59e89219c6f12863befc7c23fdb6f8'],
    'new': '2216ff0772cfaa4a5552ba0d6432ff9b9634f6601b7573ea1049fec994ae39f0',
    'source': r'''import { useEffect, useState, useRef } from "react";
import { api } from "./api";
import type { Clip } from "./main";
type Point = [number, number, number];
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
        <strong>3D pose · Frame {i}</strong>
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
            0° is straight. * Low visibility.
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
                  fill="white"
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
            The overlay shows 2D detections. The 3D view shows the lifter
            estimate before SMPL fitting. Review flags mark possible tracking
            errors.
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
PATCH['frontend/src/Thread.tsx'] = {
    'old': ['8f99ad95820ef9258871935037fe1478b34ded964b096a26e2e5066309ca6a36'],
    'new': '2fdeb6df91c93c74cb3a06deb25e9e344db274dd033f45bcd6d4cd46ff2e4738',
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
                      ? "3D · SwimXYZ + SMPL"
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
PATCH['frontend/src/main.tsx'] = {
    'old': ['2e86e5a194ed6f5f6d8bb5652caf98d879c813b3e5df9a20f023878d6efa6b0e'],
    'new': '4a63d816944c67febec26ee15e911e9dca1d056a78cf8b4888b0d1041849de66',
    'source': r'''import { Thread } from "./Thread";
import { api } from "./api";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Waves,
  Upload,
  ArrowUpRight,
  Trash2,
  Film,
  Search,
  Play,
  Plus,
  BookOpen,
  LoaderCircle,
  ChevronRight,
} from "lucide-react";
import "./style.css";
import "./conversation.css";
export type Clip = {
  id: string;
  name: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  size: number;
  mode: string;
};
const bytes = (n: number) =>
  n < 1048576 ? Math.ceil(n / 1024) + " KB" : (n / 1048576).toFixed(1) + " MB";
const duration = (n: number) =>
  Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
function Pool() {
  return (
    <svg
      className="pool"
      aria-hidden
      viewBox="0 0 700 300"
      preserveAspectRatio="xMidYMid slice"
    >
      <defs>
        <linearGradient id="deep" x1="0" x2="1" y1=".8" y2=".05">
          <stop stopColor="#05306c" />
          <stop offset=".52" stopColor="#055dc0" />
          <stop offset="1" stopColor="#13cacc" />
        </linearGradient>
        <pattern
          id="grid"
          width="26"
          height="26"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(-41)"
        >
          <path
            d="M26 0H0V26"
            stroke="white"
            fill="none"
            opacity=".14"
            strokeWidth="1.5"
          />
        </pattern>
        <linearGradient id="shade">
          <stop stopColor="#052759" stopOpacity=".86" />
          <stop offset=".52" stopColor="#043480" stopOpacity=".46" />
          <stop offset="1" stopColor="#043480" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path fill="url(#deep)" d="M0 0H700V300H0Z" />
      <path fill="url(#grid)" d="M0 0H700V300H0Z" />
      <g transform="rotate(-41 520 152)">
        {[-198, -66, 66, 198].map((y) => (
          <g key={y}>
            <path
              d={"M100 " + (154 + y) + "h900"}
              stroke="#001f55"
              strokeWidth="12"
              opacity=".3"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#003679"
              strokeWidth="7"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#e0fbff"
              strokeWidth="7"
              strokeDasharray="6 2"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#ff8a45"
              strokeWidth="7"
              strokeDasharray="6 2 6 2 6 2 6 2 6 2 6 138"
            />
          </g>
        ))}
        {[-132, 0, 132].map((y) => (
          <path
            key={y}
            d={"M55 " + (150 + y) + "H646m0 -24v48"}
            stroke="#023c86"
            strokeWidth="11"
            opacity=".6"
          />
        ))}
      </g>
      <path fill="url(#shade)" d="M0 0H700V300H0Z" />
    </svg>
  );
}
function App() {
  const [clips, setClips] = useState<Clip[]>([]),
    [filter, setFilter] = useState(""),
    [db, setDb] = useState(""),
    [error, setError] = useState("");
  const [drag, setDrag] = useState(false),
    [busy, setBusy] = useState("");
  const [opened, setOpened] = useState<string[]>([]);
  const [selected, setSelected] = useState(location.hash.slice(1));
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    function route() {
      setSelected(location.hash.slice(1));
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", route);
    Promise.all([api<Clip[]>("videos"), api<{ database: string }>("health")])
      .then(([v, h]) => {
        setClips(v);
        setDb(h.database);
      })
      .catch(() =>
        setError("Could not reach SwimAI. Restart the local server."),
      );
    return () => window.removeEventListener("hashchange", route);
  }, []);
  async function add(files: File[]) {
    if (!files.length || busy) return;
    setError("");
    setFilter("");
    const errors: string[] = [];
    for (const [i, f] of files.entries()) {
      setBusy("Saving " + (i + 1) + " of " + files.length);
      try {
        if (!f.size || f.size > 250 * 1048576)
          throw new Error("Choose a nonempty clip up to 250 MiB.");
        const body = new FormData();
        body.append("file", f);
        const clip = await api<Clip>("videos", { method: "POST", body });
        setClips((prev) => [clip, ...prev]);
      } catch (e) {
        errors.push(f.name + " · " + (e as Error).message);
      }
    }
    setBusy("");
    setError(errors.join("\n"));
  }
  async function remove(c: Clip) {
    if (
      !confirm(
        "Delete the saved copy of " +
          c.name +
          " and its analysis and chat history? The original file stays on your computer.",
      )
    )
      return;
    try {
      await api("videos/" + c.id, { method: "DELETE" });
      setClips((prev) => prev.filter((x) => x.id !== c.id));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }
  useEffect(() => {
    if (!selected)
      api<string[]>("threads")
        .then(setOpened)
        .catch(() => {});
  }, [selected]);
  const clip = clips.find((c) => c.id === selected);
  if (clip) return <Thread key={clip.id} clip={clip} />;
  const visible = clips.filter((c) =>
    c.name.toLowerCase().includes(filter.trim().toLowerCase()),
  );
  return (
    <>
      <header>
        <nav>
          <div className="brand">
            <span>
              <Waves size={25} />
            </span>
            SwimAI
          </div>
          <span className="status">
            <i className={db ? "on" : ""} />
            {db ? "Local server" : "Connecting"}
          </span>
          <a href="/docs" target="_blank" rel="noreferrer">
            <BookOpen size={16} /> API docs <ArrowUpRight size={15} />
          </a>
        </nav>
      </header>
      <main>
        <h1>Video library</h1>
        <p className="intro">Analyze a clip in 3D and ask about your stroke.</p>
        <section
          className={"drop upload-area " + (drag ? "drag" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            add(Array.from(e.dataTransfer.files));
          }}
        >
          <Pool />
          <input
            hidden
            ref={input}
            type="file"
            multiple
            accept=".mp4,.m4v,.mov,.webm,.avi"
            onChange={(e) => {
              add(Array.from(e.target.files || []));
              e.target.value = "";
            }}
          />
          <div className="stage">
            <div className="eyebrow">
              <Upload size={16} /> VIDEO IMPORT
            </div>
            <h2>Drop swim videos here</h2>
            <p>MP4, MOV, M4V, WebM or AVI · 250 MiB per clip</p>
            <div className="actions">
              <button
                className="primary"
                disabled={!!busy || !db}
                onClick={() => input.current?.click()}
              >
                {busy ? (
                  <LoaderCircle className="spin" size={17} />
                ) : (
                  <Plus size={18} />
                )}
                {busy || "Choose videos"}
              </button>
            </div>
          </div>
        </section>
        {error && <p role="alert">{error}</p>}
        <div className="bar">
          <h2>
            Saved clips <em>{clips.length}</em>
          </h2>
          <label className="search">
            <Search size={17} />
            <input
              aria-label="Search clips"
              placeholder="Search clips"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </label>
        </div>
        <section className="list">
          {!visible.length ? (
            <div className="empty">
              <Film size={28} />
              <strong>
                {clips.length ? "No matching videos" : "No clips yet"}
              </strong>
              <span>
                {clips.length
                  ? "Try another filename."
                  : "Each video gets its own saved chat."}
              </span>
            </div>
          ) : (
            visible.map((c) => (
              <article key={c.id}>
                <button
                  className="row"
                  onClick={() => {
                    location.hash = c.id;
                  }}
                >
                  <span className="thumb">
                    <img alt="" src={"/api/videos/" + c.id + "/preview"} />
                    <Play size={17} fill="white" />
                  </span>
                  <span className="name">
                    {c.name}
                    <small>
                      {c.width} × {c.height} · {c.fps.toFixed(2)} fps ·{" "}
                      {bytes(c.size)}
                    </small>
                  </span>
                  <span>{duration(c.duration)}</span>
                  <span className="openclip">
                    {opened.includes(c.id) ? "Open chat" : "Analyze 3D"}{" "}
                    <ChevronRight size={16} />
                  </span>
                </button>
                <button
                  className="del"
                  aria-label={"Delete " + c.name}
                  onClick={() => remove(c)}
                >
                  <Trash2 size={17} />
                </button>
              </article>
            ))
          )}
        </section>
        <footer>Videos and conversations are stored on this computer.</footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
''',
}
PATCH['tests/test_swum.py'] = {
    'old': ['9c59444d2d5ea46ef3ff4986f764f2de74819812c60e38aef79c60433d4227cb'],
    'new': '17487ec07934745a414e0c612417c84922ccd5b9d3dda30e2b89ab14b2dbaf70',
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

                self.assertEqual(
                    client.get(path + "pose3d.json").json()["xyz"][0][11][2], 0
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
PATCH['tests/test_conversations.py'] = {
    'old': ['2005af9ff02a7b679d33c8c1131b0e858486f14b3ae8e9db84bb197e6464fcdd'],
    'new': '6059396ef95de5140b2791c8dcd2d43c642e827532287594ab694c43e5aa548d',
    'source': r'''from pathlib import Path
from tempfile import TemporaryDirectory
import time
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.main import create_app
from backend.conversations import request_range
from tests.test_velocity import fixture
from tests.test_agent import stub


class ConversationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        file = self.root / "source.avi"
        fixture(file, True)
        self.raw = file.read_bytes()

    def upload(self, c, mode="unknown"):
        r = c.post(
            "/api/videos",
            files={"file": ("session.avi", self.raw)},
            data={"mode": mode},
        )
        self.assertEqual(r.status_code, 201)
        return "/api/videos/" + r.json()["id"]

    def wait(self, c, url):
        for _ in range(300):
            info = c.get(url + "/thread").json()
            if not info["job"]:
                return info["messages"]
            time.sleep(0.05)
        self.fail("Worker timed out")

    def test_full_workflow(self):
        with TestClient(create_app(self.root)) as c:
            first = self.upload(c)
            other = self.upload(c)
            self.assertFalse(c.get(first + "/thread").json()["messages"])
            self.assertFalse(c.get(first + "/thread").json()["job"])
            c.post(first + "/open?motion=true")
            c.post(first + "/open?motion=true")
            messages = self.wait(c, first)
            self.assertEqual(len(messages), 1)
            self.assertEqual(messages[0]["kind"], "analysis", messages)
            path = "/runs/" + messages[0]["run"]
            run = c.get(first + path).json()
            self.assertGreater(run["usable"], 30)
            self.assertEqual(run["settings"]["camera"], "moving")
            self.assertEqual(c.get(other + path).status_code, 404)
            self.assertEqual(c.get(other + "/thread").json()["messages"], [])
            response = c.post(
                first + "/message", json={"question": "What was my speed at 1 second?"}
            )
            self.assertIn("px/s", response.json()["messages"][-1]["text"])
            with stub(tool_name="clip_info", reply="15 fps.") as calls:
                response = c.post(
                    first + "/message", json={"question": "What's the frame rate?"}
                )
                self.assertEqual(response.json()["messages"][-1]["text"], "15 fps.")
                self.assertIn("speed at 1 second", str(calls[0]["messages"]))
            self.assertEqual(
                c.post(
                    first + "/message", json={"question": "Analyze motion 1 to 3 seconds"}
                ).status_code,
                200,
            )
            messages = self.wait(c, first)
            newer = c.get(first + "/runs/" + messages[-1]["run"]).json()
            self.assertEqual(newer["settings"]["start"], 1)
            self.assertEqual(newer["settings"]["end"], 3)
            self.assertEqual(c.get(first + path).json(), run)
            self.assertEqual(
                c.post(
                    first + "/message", json={"question": "Analyze 3 to 25 seconds"}
                ).status_code,
                422,
            )
        with TestClient(create_app(self.root)) as c:
            state = c.post(first + "/open?motion=true").json()
            self.assertEqual(state["messages"], messages)
            self.assertIsNone(state["job"])
            self.assertEqual(c.delete(first).status_code, 204)
            self.assertEqual(c.get(first + "/thread").status_code, 404)
            self.assertFalse((self.root / first.split("/")[-1]).exists())

    def test_busy_delete_and_retry(self):
        gate = Event()

        def blocked(*args):
            gate.wait(4)
            raise ValueError("Tracking impossible")

        with TestClient(create_app(self.root)) as c:
            url = self.upload(c)
            with patch("backend.conversations.scan", side_effect=blocked) as fn:
                c.post(url + "/open?motion=true")
                c.post(url + "/open?again=true&motion=true")
                self.assertEqual(c.delete(url).status_code, 409)
                gate.set()
                self.assertEqual(self.wait(c, url)[0]["kind"], "notice")
                self.assertEqual(fn.call_count, 1)
            c.post(url + "/open?again=true&motion=true")
            self.assertEqual(self.wait(c, url)[-1]["kind"], "analysis")

    def test_flume(self):
        with TestClient(create_app(self.root)) as c:
            url = self.upload(c, "flume")
            c.post(url + "/open?motion=true")
            message = self.wait(c, url)[0]
            self.assertIn("infinite pool", message["text"])
            self.assertNotIn("run", message)

    def test_interval_syntax(self):
        for s, expected in [
            ("Analyze the last 3 seconds", (5, 8)),
            ("analyze 2–4 s", (2, 4)),
            ("from 0.25s to 2.5s", (0.25, 2.5)),
            ("between 2 and 4 seconds", (2, 4)),
            ("when was I slowest?", None),
        ]:
            self.assertEqual(request_range(s, 8), expected)
''',
}
PATCH['tests/test_waist.py'] = {
    'old': ['bccecd10d622cd93129477eb83d322efca2584a13c467f6ef25329d0ab6f70a7'],
    'new': 'f7672ba1839460c61053f11943a773d79654bb314a23e19ca9956d6c1984c39c',
    'source': r'''from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.conversations import target_request
from backend.main import create_app
from tests import test_conversations
from tests.test_velocity import fixture
from vision.automatic import interpolate_hip_jumps, scan
from vision.waist import HipTracker, midpoint


class WaistTests(TestCase):
    def test_position(self):
        pts = np.array(
            [
                [120.0, 80.0, 0.7],
                [140.0, 80.0, 0.9],
                [140.0, 30.0, 0.7],
                [125.0, 30.0, 0.8],
            ]
        )
        np.testing.assert_allclose(midpoint(pts, 200, 150)[0], [130, 80])
        pts[1, 2] = 0.1
        self.assertIsNone(midpoint(pts, 200, 150))
        pts[1] = [-10, 80, 0.9]
        self.assertIsNone(midpoint(pts, 200, 150))

    @staticmethod
    def pose(k):
        x = 115 + 2 * k
        return np.array(
            [
                [x - 8, 77, 0.83],
                [x + 8, 77, 0.91],
                [x + 72, 62, 0.89],
                [x + 75, 65, 0.78],
            ]
        )

    def test_jump_corrected_before_velocity(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            predictions = [self.pose(k) for k in range(60)]
            predictions[24][:, 0] += 180
            with patch.object(HipTracker, "predict", side_effect=predictions):
                data = scan(
                    src,
                    {"fps": 30, "frames": 60, "mode": "fixed"},
                    0,
                    2,
                    target="waist",
                )
            self.assertEqual(data["interpolated_frames"], 1)
            row = data["samples"][24]
            self.assertEqual(row["point_source"], "interpolated")
            self.assertAlmostEqual(row["point"][0], 163 / 640, places=4)
            self.assertAlmostEqual(row["raw_point"][0], 343 / 640, places=4)
            self.assertAlmostEqual(row["speed_px_s"], 60, places=2)

    def test_out_and_back_only(self):
        for count in (1, 2, 3):
            times = np.arange(9, dtype=float) / 30
            expected = np.column_stack((300 + 120 * times, 80 + 30 * times))
            original = expected.copy()
            original[3 : 3 + count] += [150, -50]
            corrected, mask = interpolate_hip_jumps(original, times, 65.52)
            np.testing.assert_allclose(corrected, expected)
            self.assertEqual(mask.sum(), count)
        for x in (
            [0, 3, 102, 105, 108],
            [0, 3, 102, np.nan, 8],
            [0, 120, 120, 120, 120, 0],
        ):
            xy = np.column_stack((x, np.zeros(len(x))))
            corrected, mask = interpolate_hip_jumps(xy, np.arange(len(x)), 65.52)
            self.assertFalse(mask.any())
            np.testing.assert_allclose(corrected, xy, equal_nan=True)

    def test_full_rate_and_rejection(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            predictions = [self.pose(k) for k in range(60)]
            predictions[16][0, 2] = 0.22
            with (
                patch.object(HipTracker, "predict", side_effect=predictions) as predict,
                patch("vision.automatic.camera_step") as camera,
                patch("cv2.calcOpticalFlowPyrLK") as flow,
            ):
                data = scan(
                    src,
                    {"fps": 30, "frames": 60, "mode": "fixed"},
                    0,
                    2,
                    target="waist",
                )
            self.assertEqual(predict.call_count, 60)
            self.assertEqual(data["pose_calls"], 60)
            camera.assert_not_called()
            flow.assert_not_called()
            self.assertEqual(data["pose_detections"], 59)
            rows = data["samples"]
            self.assertEqual([r["frame_index"] for r in rows], list(range(60)))
            self.assertIsNone(rows[16]["point"])
            self.assertEqual(rows[16]["pose_rejection"], "hip score")
            self.assertEqual(rows[16]["left_hip_score"], 0.22)
            self.assertIsNone(rows[16]["raw_speed_px_s"])
            self.assertEqual(rows[16]["speed_source"], "linear")
            self.assertAlmostEqual(rows[16]["speed_px_s"], 60, delta=0.1)
            self.assertEqual(rows[17]["speed_gap"], "previous pose rejected")
            self.assertEqual(rows[-1]["point_source"], "pose")

    def test_bounded_interval(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            with patch.object(
                HipTracker, "predict", side_effect=[self.pose(k) for k in range(15, 46)]
            ) as predict:
                data = scan(
                    src,
                    {"fps": 60, "frames": 60, "mode": "fixed"},
                    0.25,
                    0.75,
                    target="waist",
                )
            # SwimAI includes both endpoints when a sample falls exactly on them.
            self.assertEqual(predict.call_count, 31)
            self.assertEqual(data["samples"][0]["frame_index"], 15)
            self.assertEqual(data["samples"][-1]["frame_index"], 45)

    def test_worker_fallback_retries_same_frame(self):
        subject = HipTracker()
        with (
            patch("vision.waist.model_path", return_value="swim.onnx"),
            patch("vision.waist.gpu_python", return_value="python"),
            patch("vision.waist.GPUWorker") as worker,
            patch("vision.waist.session") as session,
            patch("vision.waist.detect", return_value=self.pose(1)) as detect,
        ):
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            worker.return_value.pose.side_effect = [self.pose(0), BrokenPipeError()]
            img = np.zeros((300, 640, 3), np.uint8)
            self.assertEqual(subject.update(img)[0], 115)
            with self.assertLogs("vision.waist", level="WARNING"):
                self.assertEqual(subject.update(img)[0], 117)
            self.assertEqual(subject.calls, 2)
            worker.return_value.close.assert_called_once()
            detect.assert_called_once()
            self.assertEqual(subject.provider, "CUDA then CPU")

    def test_commands(self):
        self.assertEqual(
            target_request("can you analyze but track the speed of waist", "contrast"),
            "waist",
        )
        self.assertEqual(
            target_request("track my hips from 1 to 3", "contrast"), "waist"
        )
        self.assertEqual(target_request("Track contrast", "waist"), "contrast")
        self.assertIsNone(target_request("what was my hip speed at 1 second?", "waist"))
        self.assertIsNone(target_request("don't track hips", "contrast"))

    def test_panning_with_pose(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            with patch.object(
                HipTracker, "predict", side_effect=[self.pose(k) for k in range(60)]
            ):
                data = scan(
                    src,
                    {"fps": 15, "frames": 60, "mode": "unknown"},
                    0,
                    4,
                    target="waist",
                )
            self.assertEqual(data["settings"]["camera"], "moving")
            self.assertEqual(data["pose_calls"], 60)
            self.assertEqual({"pose"}, {r["point_source"] for r in data["samples"]})
            valid = [
                s["speed_px_s"] for s in data["samples"] if s["speed_px_s"] is not None
            ]
            self.assertGreater(len(valid), 52)
            self.assertAlmostEqual(np.mean(valid), 60, delta=1)

    def test_failed_pose_does_not_relabel_head(self):
        case = test_conversations.ConversationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        with TestClient(create_app(case.root)) as client:
            url = case.upload(client)
            client.post(url + "/open?motion=true")
            original = case.wait(client, url)[0]
            with patch.object(HipTracker, "predict", return_value=np.zeros((4, 3))):
                client.post(url + "/message", json={"question": "Track waist"})
                last = case.wait(client, url)[-1]
                self.assertEqual(last["kind"], "notice")
                self.assertIn("lost the hips", last["text"])
            self.assertEqual(
                client.get(url + "/runs/" + original["run"]).status_code, 200
            )
            with patch(
                "backend.conversations.scan", side_effect=ValueError("test")
            ) as fn:
                client.post(
                    url + "/message", json={"question": "Analyze motion from 1 to 3 seconds"}
                )
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "waist")
                client.post(url + "/message", json={"question": "Track contrast"})
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "contrast")
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': ['825716ef94de5cb593a8fad040b3ae4bcc795c7d5929c9bec1a582fd182b4d9f'],
    'new': 'bebe1d5fdb029ac095633ab580ff0f3dda5a9004208114f4f25a5f2377a55eb1',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-ie2Dnbdc.js"></script>
    <link rel="stylesheet" crossorigin href="/assets/index-hu65rL3c.css">
  </head>
  <body style="margin: 0">
    <div id="root"></div>
  </body>
</html>
''',
}
PATCH['frontend/dist/assets/index-ie2Dnbdc.js'] = {
    'old': [],
    'new': '4fb79d4f40bc466ba19f097356af52de713e2e88a3e9009d35d9dd7049bed639',
    'asset': '''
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
y7qjtoI1PewosxOU+WseWuAFWX6BxtFIBdlY56koQ6M6klVQpv0o1uZoyyVrNyU2o2aVzbQGwObFWjWvA2XeqSOYE205MCafMLgT+iQ/IGSsZ/
qXvJcpyL0kdX9Cbbz7+cLjW+gcUqpr7xzWFrt2AkItjx+g1YPhx2icwt2HuSb9o3QAnX307tHn/2QAQn0sO7feVmj+wEny2lx/2cH1r7gt4GaD
UacCg4WJtpyETkuaBre3b+8M72xxnG1MWATnYHd4d3uAyoFBqEVHV5JWVkIgI74M+KhrSXRJkujS29B7bQHBazQbqaNxHresFjFLA42eYlC/5p
xXTuSJmRlp+Ls0zGtORsuxWxOg2GMrpiBP47O5FEswzn+0eTqC/xOdNPrOv6txFd/Rok3kkzPkkzPDm7pw7wGfnKly0ieKE/fLMs2TpIFhnRDH
DBAiZPn9TE0Ai4UU2qSDM520qbYL9hv4PO1PYIFH79kTYl+d1iS6I0pNv0zNS6bsDqML/aEdPtJKUBwjp+Umh0tsJXKgTGsmQuZnITtvRAuZZO
dlDPr7Uw9D/CISMhDnySGSboX4/PZuZCjPb3h/aPUA7W2D080dfXN/KqenofYhWaYR2yPj43kSx5XH35pOAvYIDD5SaeKR5t1mNf9RCV6aL6WJ
DqO2i6W77Vhr6Q9TjvL/xCC9MbbObn1VJvWgqGft9VDsF+3dSE9XUMOi4UD5ovgIUA3NvlxYCLcm0S5yNxpsTBrpUnhNYvfBNcu9nwZ2xu384B
c2NKfzVtnaMemNePNxBqMy+Zz3c8OqPMg5F0AkjT3Oaq2XUA8a/YQ8DzSKNj4Yshy3SksUbSD5pTDPFRawU1+ARGPIteo1/b6yPA90rIBChVo1
sENTJEkevyJujfQZ+w5vqNybYa5IWPBkjrcUktRi/97MOwb9vunI1S1eai7ivzOzkRWT0+SayBHXVej9aNw/+JZ0dtWVex+xSW6XUtRmXYks81
8EJZnlzRLKw8Kmq77mG+/hRmi84f6DSz5ThSWKvjH31Si47q3WbH39GTIVa0OtoFmS1lFvYSO30EbMau+jWht05JKg69fdH6nepi25TRStvWun
0r8Pg0zUt26nu5FNX7Wv6R+1FakrVUy/VN3uIyKedI4Wbo5WoDdC36KJ29/T5CslYzGOOkaUm6/0KPY5fRI6W49iIWKRUqjQ9/eHXX+x3ssque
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
o8ue4W2oF8qG0iaBE0o///A/gpGt+A==
''',
}
if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError) as exc:
        sys.exit("Update stopped. " + str(exc))
