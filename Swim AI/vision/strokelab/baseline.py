"""Reproduce the 054134 reference result using the original video and saved CoTracker steps."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .paths import INPUT, ROOT, new_run
from .replay import render
from .rows import estimate

NAME = "Screen Recording 2026-12-25 054134.mp4"
ORIGINAL = "e9c75f10645e66cb0ee9bc4428d0c5991073bb3d0c628a5f20c624ccc51b5432"
VIDEO = ROOT.parent / "vit_test" / "input" / NAME
CSV = ROOT.parent / "results" / "20261226_024421_428497" / "cotracker" / "velocity.csv"


def load_inputs(video, tracks):
    if not video.is_file() or not tracks.is_file():
        raise ValueError(
            f"Expected {video} and {tracks}. See README.md for --video and --csv."
        )
    if (
        video.stat().st_size != 900003
        or hashlib.sha256(video.read_bytes()).hexdigest() != ORIGINAL
    ):
        raise ValueError(
            "This calibration is for the original 054134 recording only. Use analyze for other videos."
        )
    old = np.genfromtxt(tracks, delimiter=",", names=True)
    if (
        not {"seconds", "body_dx", "body_dy"}.issubset(old.dtype.names or ())
        or old.shape != (60,)
        or not np.allclose(old["seconds"], np.arange(60) / 15, atol=1e-5)
        or not all(np.isfinite(old[k]).all() for k in ["body_dx", "body_dy"])
    ):
        raise ValueError(
            "Use the original CoTracker velocity.csv with 60 complete hip samples."
        )
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        for _ in range(119):
            success, im = cap.read()
            if not success or im.shape[:2] != (634, 282):
                raise ValueError("Video decode failed.")
            frames.append(im)
    finally:
        cap.release()
    return frames, old


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", type=Path, default=INPUT / NAME if (INPUT / NAME).exists() else VIDEO
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=INPUT / "velocity.csv" if (INPUT / "velocity.csv").exists() else CSV,
    )
    parser.add_argument("--out", type=Path, default=new_run("baseline"))
    a = parser.parse_args(argv)
    print("Reading", a.video, "and", a.csv, flush=True)
    frames, old = load_inputs(a.video, a.csv)
    data, edges = estimate(frames, old)
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "row_velocity.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(data)
        for row in zip(*data.values()):
            writer.writerow([round(float(v), 6) if np.isfinite(v) else "" for v in row])
    render(a.out, frames[::2], data, edges)
    print("Results:", a.out)
