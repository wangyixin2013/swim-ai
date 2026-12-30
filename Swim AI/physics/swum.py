"""SWUM 8.4.0 breaststroke pilot. Drive Swumsuit with reconstructed 3D rotations."""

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
            timeout=600,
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
