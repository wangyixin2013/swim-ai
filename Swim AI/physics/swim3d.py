"""Pelvis-relative SwimXYZ poses followed by constrained inverse kinematics."""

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
                    else "regression_outlier"
                    if data["regression_outlier"][i, j]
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
                    "ridge" if data["ridge_used"][i, j] else "linear" if short[i,j] else "",
                    round(100 * data["stroke_phase"][i], 3)
                    if np.isfinite(data["stroke_phase"][i]) else "",
                    *[round(v, 3) if v >= 0 else "" for v in data["prior_frames"][i]],
                    *["dtw" if warped else "phase" if frame >= 0 else ""
                      for frame, warped in zip(data["prior_frames"][i], data["dtw_used"][i])],
                ]

    with (out / "repairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            "frame seconds joint raw_x_px raw_y_px score detection input_source clean_x_px clean_y_px depth_source depth_flag fit_error_px review_frame repair_method stroke_phase_pct previous_frame two_cycles_back_frame alignment_1 alignment_2".split()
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
