"""Half-speed replay for the 054134 reference clip."""

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    for path in (
        ("arialbd.ttf" if bold else "arial.ttf"),
        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render(folder, frames, data, edges):
    bg = "#0b1b2a"
    white = "#f4faf9"
    grey = "#b0c4d4"
    mint = "#53ebbd"
    gold = "#ffbf61"
    colors = {"hip": mint, "cap": gold}
    t = data["seconds"]
    base = Image.new("RGB", (1120, 720), bg)
    draw = ImageDraw.Draw(base)

    def text(x, y, s, size=18, color=white, bold=False, anchor="lt"):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    text(364, 39, "STROKE LAB    /    POOL FLOOR TRACKING", 16, mint, True)
    text(364, 81, "Relative forward speed", 38, white, True)
    text(364, 139, "100% = each marker’s average over the clip", 20, grey)
    for j, (name, color) in enumerate(colors.items()):
        x = 364 + j * 235
        draw.ellipse((x, 199, x + 12, 211), fill=color)
        text(x + 24, 196, name.title(), 20, color, True)
    X = lambda v: round(438 + 627 * v / 4)
    Y = lambda v: round(536 - v * 1.30)
    for value in (0, 50, 100, 150, 200):
        y = Y(value)
        draw.line(
            (438, y, 1065, y), fill=("#597389" if value == 100 else "#263e53"), width=2
        )
        text(424, y, str(value) + "%", 15, grey, False, "rm")
    for j in range(5):
        text(X(j), 583, str(j) + " s", 16, grey, False, "mm")
    for name, color in colors.items():
        draw.line(
            [(X(s), Y(v)) for s, v in zip(t, data[name + "_pct"])],
            fill=color,
            width=4,
            joint="curve",
        )
    draw.line((365, 613, 1065, 613), fill="#324b60")
    text(365, 634, "Blue highlights show tile edges. Replay at half speed.", 17, grey)
    text(
        365,
        665,
        "Marker motion only. A negative value can reflect body movement or tracking error.",
        16,
        grey,
    )
    writer = imageio_ffmpeg.write_frames(
        str(folder / "row_replay.mp4"),
        base.size,
        fps=7.5,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-crf", "17", "-movflags", "+faststart", "-threads", "3"],
    )
    writer.send(None)
    try:
        for i, (im, s, e) in enumerate(zip(frames, t, edges)):
            panel = base.copy()
            draw = ImageDraw.Draw(panel)
            alpha = np.clip((e - 3) / 10, 0, 0.75)[..., None]
            rgb = (
                im[:, :, ::-1] * (1 - alpha) + np.array([58, 195, 255]) * alpha
            ).astype("uint8")
            panel.paste(Image.fromarray(rgb).resize((320, 720)), (0, 0))
            text(1064, 49, f"{s:.2f} s", 21, white, True, "rm")
            draw.line((X(s), 257, X(s), 562), fill=white, width=2)
            for j, (name, color) in enumerate(colors.items()):
                a = data[name + "_x"][i] * 320 / 282
                b = data[name + "_y"][i] * 720 / 634
                v = data[name + "_pct"][i]
                text(449 + j * 235, 206, f"{v:.0f}%", 32, color, True, "lm")
                for x, y, r in [(a, b, 10), (X(s), Y(v), 7)]:
                    draw.ellipse(
                        (x - r - 2, y - r - 2, x + r + 2, y + r + 2),
                        outline=bg,
                        width=3,
                    )
                    draw.ellipse(
                        (x - r, y - r, x + r, y + r),
                        outline=color,
                        width=4,
                        fill=bg if r == 7 else None,
                    )
            writer.send(np.asarray(panel).tobytes())
    finally:
        writer.close()
