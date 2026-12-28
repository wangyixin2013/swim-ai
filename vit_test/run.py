import argparse
import csv
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from weights import models, fetch
import cv2
import numpy as np
import imageio_ffmpeg
from engines import create, COCO, SIDE

ROOT = Path(__file__).resolve().parent
NAMES = {"vit": "ViTPose-L SwimXYZ", "mp": "MediaPipe Full", "yolo": "YOLO11 Swimmer"}


def layer(img, p):
    im = img.copy()
    a = (205, 255, 78)
    b = (72, 205, 255)
    ink = (41, 31, 3)
    pairs = (
        [(0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (5, 6)]
        if len(p) == 7
        else [
            (0, 6),
            (6, 8),
            (8, 10),
            (6, 12),
            (12, 14),
            (14, 16),
            (5, 6),
            (11, 12),
            (0, 5),
            (5, 7),
            (7, 9),
            (5, 11),
            (11, 13),
            (13, 15),
        ]
    )
    if not p[:, 2].any():
        return im
    pts = np.int32(np.round(p[:, :2]))
    for thickness in [6, 3]:
        for u, v in pairs:
            c = a if len(p) == 7 or v % 2 else b
            if v - u == 1 and len(p) > 7:
                c = (230, 235, 240)
            cv2.line(
                im,
                tuple(pts[u]),
                tuple(pts[v]),
                ink if thickness == 6 else c,
                thickness,
                cv2.LINE_AA,
            )
    for k, pt in enumerate(pts):
        if len(p) > 7 and 0 < k < 5:
            continue
        cv2.circle(im, tuple(pt), 6, ink, -1, cv2.LINE_AA)
        cv2.circle(im, tuple(pt), 4, (255, 255, 255), -1, cv2.LINE_AA)
    return im


def process(path, folder, key, detect, args):
    cap = cv2.VideoCapture(str(path))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < 1000:
            raise ValueError(f"Cannot decode {path}. Try an H.264 MP4.")
        step = max(1, round(fps / args.fps)) if args.fps else 1
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        names = SIDE if key == "yolo" else COCO
        folder.mkdir(exist_ok=True, parents=True)
        print(f"{path.name}  {key}  {fps / step:.2f} fps", flush=True)
        with (folder / (key + ".csv")).open("w", newline="") as f:
            table = csv.writer(f)
            table.writerow(
                [
                    "source_frame",
                    "seconds",
                    "width",
                    "height",
                    "joint",
                    "x_px",
                    "y_px",
                    "score",
                ]
            )
            n = count = 0
            while cap.grab():
                i = n
                n += 1
                if i % step:
                    continue
                ok, im = cap.retrieve()
                if not ok:
                    raise ValueError(f"Decoding failed on frame {i}")
                h, w = im.shape[:2]
                if writer is None:
                    x, y, cw, ch = args.crop or (0, 0, w, h)
                    if min(x, y) < 0 or min(cw, ch) < 1 or x + cw > w or y + ch > h:
                        raise ValueError(f"Crop outside {w} x {h} frame")
                    scale = min(1280 / max(w, h), 2)
                    ow, oh = [max(2, 2 * round(v * scale / 2)) for v in (w, h)]
                    writer = imageio_ffmpeg.write_frames(
                        str(folder / (key + ".mp4")),
                        (ow, oh),
                        fps=fps / step,
                        codec="libx264",
                        pix_fmt_in="bgr24",
                        macro_block_size=1,
                        output_params=["-preset", "veryfast", "-threads", "3"],
                    )
                    writer.send(None)
                p = detect(im[y : y + ch, x : x + cw])
                canvas = cv2.resize(im, (ow, oh))
                if p is not None:
                    p[:, :2] += (x, y)
                    canvas = layer(canvas, p * [ow / w, oh / h, 1])
                for j, name in enumerate(names):
                    table.writerow(
                        [i, round(i / fps, 6), w, h, name]
                        + (["", "", ""] if p is None else list(p[j].round(5)))
                    )
                label = f"{NAMES[key]}   {i / fps:.2f}s" + (
                    "   No pose" if p is None else ""
                )
                for color, th in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
                    cv2.putText(
                        canvas,
                        label,
                        (10, 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        min(0.65, ow / 800),
                        color,
                        th,
                        cv2.LINE_AA,
                    )
                writer.send(canvas.tobytes())
                count += 1
                if count % 25 == 1:
                    print(f"  Frame {i + 1} / {total}", flush=True)
            if not count:
                raise ValueError("No readable frames")
    finally:
        cap.release()
        if writer is not None:
            writer.close()
    if not (folder / (key + ".mp4")).stat().st_size:
        raise RuntimeError("Video export failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", type=Path, nargs="*")
    parser.add_argument("--model", choices=["all", *models], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--fps",
        type=float,
        default=12.5,
        help="approximate sampling rate, 0 for all frames",
    )
    parser.add_argument(
        "--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT")
    )
    args = parser.parse_args()
    paths = [p.resolve() for p in args.videos]
    os.chdir(ROOT)
    Path("input").mkdir(exist_ok=True)
    paths = paths or sorted(
        p
        for p in Path("input").iterdir()
        if p.suffix.lower()
        in (
            ".mov",
            ".mp4",
            ".mkv",
            ".avi",
            ".webm",
            ".m4v",
            ".mts",
            ".ts",
            ".mpg",
            ".mpeg",
        )
    )
    if not paths:
        parser.error("Place a video in input and run again.")
    out = ROOT / "output" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    failed = False
    for key, (name, url, digest) in models.items():
        if args.model not in ("all", key):
            continue
        try:
            fetch(name, url, digest)
            detect, close = create(key, args.device)
            try:
                for idx, path in enumerate(paths, 1):
                    try:
                        process(path, out / f"{idx:02d}_{path.stem}", key, detect, args)
                    except Exception:
                        failed = True
                        traceback.print_exc()
            finally:
                close()
                del detect, close
        except Exception:
            failed = True
            traceback.print_exc()
    if args.model == "all":
        from compare import compare

        for folder in out.glob("*"):
            if all((folder / (key + ".mp4")).is_file() for key in models):
                try:
                    compare(folder)
                except Exception:
                    failed = True
                    traceback.print_exc()
    print("Check errors above." if failed else "Done.", "Output folder:", out)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
