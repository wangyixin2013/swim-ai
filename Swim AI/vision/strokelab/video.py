"""Short clip decoder and interactive selection."""

import cv2
import numpy as np


def read(path, args):
    cap = cv2.VideoCapture(str(path))
    rate = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not 0 < rate < 1000:
        cap.release()
        raise ValueError("Cannot open video. Try an H.264 MP4.")
    step = max(1, round(rate / args.fps))
    first = round(args.start * rate)
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames = []
    for i in range(round(args.seconds * rate)):
        if not cap.grab():
            break
        if i % step:
            continue
        ok, im = cap.retrieve()
        if not ok:
            cap.release()
            raise ValueError("Video decoding failed.")
        h, w = im.shape[:2]
        scale = min(1, 960 / max(w, h))
        frames.append(
            cv2.resize(
                im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
        )
        if len(frames) >= 120:
            break
    cap.release()
    if len(frames) < 6:
        raise ValueError("Need at least six frames. Check start time and video length.")
    return np.stack(frames), (first + np.arange(len(frames)) * step) / rate


def pick(im, title):
    print(title, "- drag a rectangle and press Enter.", flush=True)
    box = tuple(
        map(int, cv2.selectROI(title, im, showCrosshair=True, fromCenter=False))
    )
    cv2.destroyAllWindows()
    if min(box[2:]) < 5:
        raise ValueError("Selection cancelled or too small.")
    return box
