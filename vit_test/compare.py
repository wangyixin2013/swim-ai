"""Make a synchronized comparison of the three outputs."""

import subprocess
import cv2
import imageio_ffmpeg


def compare(folder):
    paths = [folder / (key + ".mp4") for key in ("vit", "mp", "yolo")]
    cap = cv2.VideoCapture(str(paths[0]))
    wide = cap.get(cv2.CAP_PROP_FRAME_WIDTH) >= cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    transform = "scale=800:-2" if wide else "scale=-2:800"
    filters = "".join(f"[{i}:v]{transform}[v{i}];" for i in range(3))
    filters += (
        "[v0][v1][v2]" + ("vstack" if wide else "hstack") + "=inputs=3:shortest=1"
    )
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y"]
    for path in paths:
        cmd.extend(["-i", str(path)])
    subprocess.run(
        cmd
        + [
            "-filter_complex",
            filters,
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-threads",
            "3",
            str(folder / "comparison.mp4"),
        ],
        check=True,
    )
