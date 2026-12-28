"""Download and verify swimming model weights."""

import hashlib
import os
import shutil
from pathlib import Path
from urllib.request import urlopen, Request

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(env, "3")

models = {
    "vit": (
        "swim.onnx",
        "https://huggingface.co/Nobut1/nobut-swimmer-pose/resolve/main/vitpose-l-swimxyz-fp16.onnx",
        "d0439a65a0d994381795b4a356793c35432d1d3afb1eb825487531f76bc470ab",
    ),
    "mp": (
        "full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
    ),
    "yolo": (
        "swim.pt",
        "https://huggingface.co/KadyT/Swimmer/resolve/main/YOLO11-pose_trained_swimmer/weights/best.pt",
        "6989c727c5b03996b0880e1566374ccfa847258f4e4dc224897380475eb2d33a",
    ),
}


def verify(path, digest):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"{path} differs from the tested model. Check the source before using it."
            )


def fetch(name, url, digest):
    if not Path(name).exists():
        print("Downloading", name, flush=True)
        tmp = Path(name + ".part")
        with (
            urlopen(
                Request(url, headers={"User-Agent": "SwimPoseTest/1.0"}), timeout=120
            ) as src,
            tmp.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst, 1024 * 1024)
        verify(tmp, digest)
        tmp.replace(name)
    else:
        verify(name, digest)
