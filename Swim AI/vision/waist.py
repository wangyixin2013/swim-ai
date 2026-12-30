"""One swimmer per shot. One independent SwimXYZ ViTPose-L prediction per decoded frame."""

import json
import logging
import os
import subprocess
import sys
from contextlib import redirect_stdout, suppress
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "d0439a65a0d994381795b4a356793c35432d1d3afb1eb825487531f76bc470ab"


def model_path():
    override = os.getenv("SWIMAI_VITPOSE")
    candidates = (
        [Path(override)]
        if override
        else [
            ROOT / "models" / "swim.onnx",
            ROOT.parent / "vit_test" / "swim.onnx",
            ROOT / "vit_test" / "swim.onnx",
            ROOT / "swim.onnx",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError(
        "Waist tracking needs swim.onnx. Run python swim_jump_fix.py in the app folder and restart SwimAI."
    )


@lru_cache(maxsize=1)
def session(path, require_cuda=False):
    if require_cuda:
        # Reuse CUDA libraries from an existing GPU environment, if installed.
        with suppress(ImportError, OSError):
            import torch  # noqa: F401
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError(
            "ONNX Runtime is missing. Run python swim_jump_fix.py and restart SwimAI."
        ) from exc
    providers = ["CPUExecutionProvider"]
    if (
        "CUDAExecutionProvider" in ort.get_available_providers()
        and os.getenv("SWIMAI_POSE_DEVICE", "auto").lower() != "cpu"
    ):
        if hasattr(ort, "preload_dlls"):
            with suppress(Exception):
                ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    if require_cuda and len(providers) == 1:
        raise ValueError("CUDA provider unavailable.")
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != DIGEST:
        raise ValueError(
            "The selected swim.onnx does not match the SwimXYZ ViTPose-L model."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    try:
        net = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        if require_cuda and "CUDAExecutionProvider" not in net.get_providers():
            raise ValueError("CUDA provider failed to start.")
        return net
    except Exception as exc:
        raise ValueError(
            "ViTPose failed to load. Check available memory and the ONNX Runtime installation."
        ) from exc


def detect(image, net):
    h, w = image.shape[:2]
    scale = min(192 / w, 256 / h)
    offset = np.array([96 - w * scale / 2, 128 - h * scale / 2])
    mat = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
    crop = cv2.warpAffine(image, mat, (192, 256))
    rgb = crop[:, :, ::-1].astype(np.float32) / 255
    norm = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = norm.transpose(2, 0, 1)[None].astype(np.float32)
    heat = net.run(None, {net.get_inputs()[0].name: tensor})[0][0]
    pts = []
    for i in range(17):
        a = heat[i]
        y, x = np.unravel_index(a.argmax(), a.shape)
        xy = np.float64([x, y])
        if 0 < x < a.shape[1] - 1 and 0 < y < a.shape[0] - 1:
            xy += 0.25 * np.sign([a[y, x + 1] - a[y, x - 1], a[y + 1, x] - a[y - 1, x]])
        pts.append([*((4 * xy - offset) / scale), a[y, x]])
    return np.array(pts)


def midpoint(pts, w, h):
    """Both hips and at least one shoulder must support a plausible torso."""
    hips = pts[:2, :2]
    shoulders = pts[2:][pts[2:, 2] >= 0.30, :2]
    if not np.isfinite(pts).all() or min(pts[:2, 2]) < 0.40 or not len(shoulders):
        return None
    if (hips < 0).any() or (hips >= [w, h]).any():
        return None
    center = hips.mean(axis=0)
    length = np.linalg.norm(shoulders.mean(axis=0) - center)
    if (
        not 0.035 * max(w, h) <= length <= 0.60 * max(w, h)
        or np.linalg.norm(hips[0] - hips[1]) > 1.2 * length
    ):
        return None
    return center, float(length)


def gpu_python():
    if os.getenv("SWIMAI_POSE_DEVICE", "auto").lower() == "cpu":
        return None
    override = os.getenv("SWIMAI_GPU_PYTHON")
    if override:
        return Path(override)
    choice = ROOT / ".venv" / "swimai-gpu-python.txt"
    if choice.is_file():
        exe = Path(choice.read_text(encoding="utf-8").strip())
        if exe.is_absolute() and exe.is_file():
            return exe
    # The earlier SwimAI three-model test created this environment on Windows.
    for base in (ROOT.parent, ROOT):
        exe = base / "vit_test" / ".gpuenv" / "Scripts" / "python.exe"
        if exe.is_file():
            return exe
    return None


class GPUWorker:
    """Keep the existing GPU runtime isolated from the FastAPI environment."""

    def __init__(self, python, path):
        self.proc = subprocess.Popen(
            [str(python), "-I", str(Path(__file__).resolve()), str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            if self.proc.stdout.readline().strip() != b"CUDA":
                raise OSError("Could not initialize CUDA")
        except BaseException:
            self.close()
            raise

    def pose(self, image):
        pipe = self.proc.stdin
        h, w = image.shape[:2]
        pipe.write(f"{h} {w}\n".encode("ascii"))
        pipe.write(image.tobytes())
        pipe.flush()
        pts = np.array(json.loads(self.proc.stdout.readline()), dtype=np.float64)
        if pts.shape != (17, 3):
            raise ValueError("Unexpected GPU result")
        return pts

    def close(self):
        with suppress(OSError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def serve(path):
    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        net = session(path, True)
        output.write(b"CUDA\n")
        output.flush()
        source = sys.stdin.buffer
        while header := source.readline():
            h, w = map(int, header.split())
            frame = np.frombuffer(source.read(h * w * 3), dtype=np.uint8).reshape(
                h, w, 3
            )
            pts = detect(frame, net)
            output.write(json.dumps(pts.tolist()).encode("ascii") + b"\n")
            output.flush()


class HipTracker:
    def __init__(self):
        self.calls = 0
        self.detections = 0
        self.worker = None
        self.net = None
        self.provider = "CPU"
        self.samples = []

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def predict(self, image):
        if self.calls == 0:
            python = gpu_python()
            if python:
                try:
                    self.worker = GPUWorker(python, model_path())
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning(
                        "ViTPose GPU worker unavailable. Using the app runtime."
                    )
        if self.worker is not None:
            try:
                pts = self.worker.pose(image)
                self.provider = "CUDA"
                return pts
            except (OSError, ValueError):
                self.close()
                logging.getLogger(__name__).warning(
                    "GPU worker failed. Retrying this frame in the app runtime."
                )
        if self.net is None:
            self.net = session(model_path())
            local = (
                "CUDA" if "CUDAExecutionProvider" in self.net.get_providers() else "CPU"
            )
            self.provider = (
                local if not self.calls or self.provider == local else "CUDA then CPU"
            )
        return detect(image, self.net)

    def update(self, image):
        pts = self.predict(image)
        if len(pts) == 17:
            pts = pts[[11, 12, 5, 6]]
        self.calls += 1
        h, w = image.shape[:2]
        info = {"point_source": None}
        self.samples.append(info)
        for name, pt in zip(
            ("left_hip", "right_hip", "left_shoulder", "right_shoulder"),
            pts,
            strict=True,
        ):
            info[name + "_score"] = (
                round(float(pt[2]), 5) if np.isfinite(pt[2]) else None
            )
        result = midpoint(pts, w, h)
        if result is None:
            if not np.isfinite(pts).all():
                info["pose_rejection"] = "invalid output"
            elif min(pts[:2, 2]) < 0.4:
                info["pose_rejection"] = "hip score"
            elif max(pts[2:, 2]) < 0.3:
                info["pose_rejection"] = "shoulder scores"
            else:
                info["pose_rejection"] = "geometry"
            return None
        self.detections += 1
        info["point_source"] = "pose"
        return result[0]


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
