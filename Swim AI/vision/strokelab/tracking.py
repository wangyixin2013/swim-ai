"""Point initialization and two interchangeable motion estimators."""

import hashlib
import sys
import urllib.request

import cv2
import numpy as np

from .paths import ROOT

CACHE = ROOT / "models"
REV = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
ASSETS = {
    "source.zip": (
        "https://codeload.github.com/facebookresearch/co-tracker/zip/" + REV,
        "2706dfa5e6b800d56aee87b952f93c9855da0fa59c3cd06ef8ac9c03b3b083f9",
    ),
    "co.pth": (
        "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth",
        "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834",
    ),
    "sam2.1_t.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt",
        "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3",
    ),
}


def asset(name):
    # Read verified assets from the earlier Windows installation when available.
    previous = ROOT.parent / "models" / name
    if (
        previous.is_file()
        and not (CACHE / name).exists()
        and hashlib.sha256(previous.read_bytes()).hexdigest() == ASSETS[name][1]
    ):
        return previous
    CACHE.mkdir(exist_ok=True)
    url, digest = ASSETS[name]
    target = CACHE / name
    path = target if target.exists() else target.with_suffix(".part")
    if path != target:
        print("Downloading", name, flush=True)
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(
            f"Unexpected file contents for {name}. Check the model source or remove {path} and retry."
        )
    if path != target:
        path.replace(target)
    return target


def seed(frame, rect, mask=None):
    x, y, w, h = map(int, rect)
    canvas = np.zeros(frame.shape[:2], np.uint8)
    canvas[y : y + h, x : x + w] = 255
    if mask is not None:
        canvas[~mask] = 0
    if canvas.sum() < 255 * 30:
        raise ValueError("Mask missed torso. Reselect swimmer or use --no-sam.")
    corners = cv2.goodFeaturesToTrack(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
        24,
        0.01,
        max(3, min(w, h) / 7),
        mask=canvas,
    )
    pts = [] if corners is None else list(corners[:, 0])
    for j in np.linspace(y + 0.15 * h, y + 0.85 * h, 4).astype(int):
        for i in np.linspace(x + 0.15 * w, x + 0.85 * w, 5).astype(int):
            if canvas[j, i] and all(np.linalg.norm(p - [i, j]) > 3 for p in pts):
                pts.append(np.array([i, j]))
    if len(pts) < 4:
        raise ValueError("Select a larger textured region.")
    return np.float32(pts[:30])


def sam(frame, box, device):
    from ultralytics import SAM

    x, y, w, h = box
    model = SAM(str(asset("sam2.1_t.pt")))
    pred = model(
        frame, bboxes=[[x, y, x + w, y + h]], imgsz=640, device=device, verbose=False
    )[0]
    if pred.masks is None or not len(pred.masks.data):
        raise ValueError("No segmentation. Retry with --no-sam.")
    return (
        cv2.resize(
            pred.masks.data[0].cpu().numpy().astype("uint8"),
            frame.shape[1::-1],
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def co(frames, pts, device):
    import torch

    path = asset("source.zip")
    # Load verified Meta Python sources from the archive, without a Git install.
    sys.path.insert(0, str(path / ("co-tracker-" + REV)))
    from cotracker.predictor import CoTrackerPredictor

    with torch.inference_mode():
        net = CoTrackerPredictor(checkpoint=str(asset("co.pth"))).to(device).eval()
        video = (
            torch.from_numpy(frames[:, :, :, ::-1].copy())
            .permute(0, 3, 1, 2)[None]
            .to(device)
            .float()
        )
        query = torch.tensor(
            np.column_stack((np.zeros(len(pts)), pts)),
            device=device,
            dtype=torch.float32,
        )
        xy, visible = net(video, queries=query[None])
        return xy[0].cpu().numpy(), visible[0].cpu().numpy().reshape(
            len(frames), -1
        ) > 0.5


def lk(frames, pts):
    gray = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    a = gray(frames[0])
    tracks = [pts]
    valid = [np.ones(len(pts), bool)]
    for frame in frames[1:]:
        b = gray(frame)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(
            a, b, pts, None, winSize=(21, 21), maxLevel=3
        )
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(
            b, a, q, None, winSize=(21, 21), maxLevel=3
        )
        good = (
            valid[-1]
            & ok.ravel().astype(bool)
            & ok2.ravel().astype(bool)
            & (np.linalg.norm(back - pts, axis=1) < 1.8)
        )
        tracks.append(q)
        valid.append(good)
        a, pts = b, q
    return np.array(tracks), np.array(valid)
