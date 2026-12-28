"""Probe the video once and choose a non-black preview frame when possible."""

from pathlib import Path
import cv2
import math


def probe(path: Path, poster: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if (
            not cap.isOpened()
            or not 0 < rate <= 1000
            or not math.isfinite(total)
            or not 2 <= total < 2**31
        ):
            raise ValueError("Choose a readable video. Try an H.264 MP4.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Unable to decode the first frame.")
        h, w = frame.shape[:2]
        for _ in range(min(int(rate), 30)):
            if frame[::12, ::12].mean() > 12:
                break
            ok, other = cap.read()
            if not ok:
                break
            frame = other
        ratio = min(1, 800 / max(h, w))
        preview = cv2.resize(
            frame,
            (max(1, round(w * ratio)), max(1, round(h * ratio))),
            interpolation=cv2.INTER_AREA,
        )
        ok, jpg = cv2.imencode(".jpg", preview)
        if not ok:
            raise ValueError("Could not generate preview.")
        poster.write_bytes(jpg.tobytes())
        return dict(
            width=w,
            height=h,
            frames=int(total),
            fps=round(rate, 4),
            duration=round(total / rate, 4),
        )
    except cv2.error as exc:
        raise ValueError("OpenCV could not decode the video. Try H.264 MP4.") from exc
    finally:
        cap.release()
