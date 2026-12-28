import csv
from pathlib import Path
import cv2
import numpy as np
import imageio_ffmpeg


def save(folder, frames, tracks, vis, n, data, engine):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "velocity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(data)
        for row in zip(*data.values()):
            w.writerow([round(float(x), 5) if np.isfinite(x) else "" for x in row])
    np.savez_compressed(folder / "points.npz", xy=tracks, visible=vis, torso_count=n)
    t = data["seconds"]
    normalized = np.isfinite(data["relative_percent"]).any()
    y = data["relative_percent"] if normalized else data["speed_px_s"]
    unit = "%" if normalized else " px/s"
    if not np.isfinite(y).any():
        raise ValueError(
            "Insufficient tracking or displacement. See points.npz and velocity.csv. Try a shorter interval and a high-contrast feature."
        )
    W = 960
    H = round(480 * frames.shape[1] / frames.shape[2]) * 2
    H = min(H, 880)
    scale = min(W / frames.shape[2], H / frames.shape[1])
    ww, hh = round(frames.shape[2] * scale), round(frames.shape[1] * scale)
    bg = (41, 29, 8)
    white = (250, 249, 238)
    mint = (188, 237, 79)
    gold = (60, 201, 255)
    light = (200, 180, 153)
    board = np.full((H + 284, W, 3), bg, np.uint8)

    def text(im, s, x, y, size=0.58, color=white):
        cv2.putText(
            im,
            s,
            (int(x), int(y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            1,
            cv2.LINE_AA,
        )

    mode = "Reference" if n < tracks.shape[1] else "Fixed camera"
    text(board, "STROKE LAB     /     " + engine, 23, 34, 0.66)
    text(board, "Torso", 674, 34, 0.57, mint)
    text(board, mode, 770, 34, 0.57, gold)
    text(
        board,
        "Relative speed" if normalized else "Projected speed   /   incomplete track",
        25,
        H + 92,
        0.72,
    )
    text(
        board,
        "Image-plane estimate   /   "
        + ("100% = clip mean" if normalized else "no normalization"),
        25,
        H + 270,
        0.52,
        light,
    )
    low = min(0, np.nanmin(y))
    high = max(1, np.nanmax(y), 100 if normalized else 0)
    xs = np.rint(88 + 832 * (t - t[0]) / (t[-1] - t[0])).astype(int)

    def Y(v):
        return int(H + 226 - 109 * (v - low) / (high - low))

    for v in sorted(set([low, high] + ([100] if normalized and high > 125 else []))):
        cv2.line(board, (85, Y(v)), (925, Y(v)), (80, 64, 37), 1)
        text(board, f"{v:.0f}" + ("%" if normalized else ""), 13, Y(v) + 5, 0.48, light)
    for i in range(1, len(t)):
        if np.isfinite(y[i - 1 : i + 1]).all():
            cv2.line(
                board, (xs[i - 1], Y(y[i - 1])), (xs[i], Y(y[i])), mint, 3, cv2.LINE_AA
            )
    writer = imageio_ffmpeg.write_frames(
        str(folder / "tracking.mp4"),
        (W, H + 284),
        fps=float(1 / (t[1] - t[0])),
        codec="libx264",
        pix_fmt_in="bgr24",
        macro_block_size=1,
        output_params=["-threads", "3", "-preset", "fast", "-crf", "18"],
    )
    writer.send(None)
    try:
        for i, frame in enumerate(frames):
            out = board.copy()
            img = cv2.resize(frame, (ww, hh))
            for k, p in enumerate(tracks[i]):
                if not vis[i, k]:
                    continue
                pt = tuple(np.rint(p * scale).astype(int))
                cv2.circle(img, pt, 4, bg, -1, cv2.LINE_AA)
                cv2.circle(img, pt, 2, mint if k < n else gold, -1, cv2.LINE_AA)
            left = (W - ww) // 2
            out[54 : 54 + hh, left : left + ww] = img
            value = f"{y[i]:.1f}{unit}" if np.isfinite(y[i]) else "Track lost"
            text(out, value, 806, H + 92, 0.7, mint)
            text(out, f"{t[i]:.2f} s  /  {t[-1]:.2f} s", 730, H + 270, 0.53, light)
            cv2.line(out, (xs[i], H + 108), (xs[i], H + 232), white, 1)
            if np.isfinite(y[i]):
                cv2.circle(out, (xs[i], Y(y[i])), 6, white, -1, cv2.LINE_AA)
            writer.send(out.tobytes())
            if i == len(t) // 2:
                cv2.imwrite(str(folder / "summary.png"), out)
    finally:
        writer.close()
    if not (folder / "tracking.mp4").stat().st_size:
        raise RuntimeError("MP4 export failed.")
