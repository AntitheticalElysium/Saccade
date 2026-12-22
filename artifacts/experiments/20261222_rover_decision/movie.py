"""Juxtapose unmodified chase views and evaluator trajectories of the three control baselines."""

from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from functools import lru_cache
import numpy as np, json, math, subprocess

D = Path("run")
W = 1536
H = 864
shots = np.load(D / "shots.npz")
rows = json.load(open("inset.json"))
base = rows["rows"]["1000"]
arms = ["wheels", "heading", "periodic"]
paths = [shots[arm] for arm in arms]
frames = [
    np.memmap(D / (arm + ".rgb"), mode="r", dtype="uint8", shape=(len(shots[arm]), 318, 480, 3))
    for arm in arms
]
colors = ["#FF907B", "#EBC469", "#66E0C6"]
titles = ["Wheel encoders", "Wheels + heading", "Wheels + heading + fixes"]


@lru_cache(None)
def face(size, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/noto/NotoSans-" + ("Bold" if bold else "Regular") + ".ttf", size
    )


def draw(t):
    im = Image.new("RGB", (W, H), "#0B1421")
    g = ImageDraw.Draw(im)
    fg = "#F0F5FC"
    grey = "#A8B8CF"

    def label(x, y, s, px=19, c=grey, b=False, an="lm"):
        g.text((x, y), s, font=face(px, b), fill=c, anchor=an)

    label(
        32,
        32,
        "SACCADE    /    ROVER FEASIBILITY                                         01     •     LOCALIZATION",
        16,
        "#7FDFD2",
        True,
    )
    label(32, 82, "Can the rover find its way home?", 40, fg, True)
    label(1504, 34, "SCRIPTED CONTROLLERS    /    PHYSICS SIMULATION", 17, grey, True, "rm")
    label(1504, 84, "Visit the blue pad 4 m away, then return within 0.55 m of home.", 22, fg, False, "rm")
    for i, (path, arm, tint) in enumerate(zip(paths, arms, colors)):
        x = 32 + i * 496
        g.rounded_rectangle((x, 133, x + 480, 766), radius=13, fill="#152437")
        label(x + 17, 166, titles[i], 23, fg, True)
        label(x + 462, 166, f"{min(t, len(path) - 1) / 20:.1f} s", 18, grey, False, "rm")
        j = min(t, len(path) - 1)
        im.paste(Image.fromarray(frames[i][j]), (x, 198))
        a = base[arm]

        def xy(p):
            u, v = p[:2]
            return (x + 84 + 39 * u, 594 - 39 * v)

        for xx in range(9):
            for yy in range(-3, 2):
                u, v = xy((xx, yy))
                g.ellipse((u - 1, v - 1, u + 1, v + 1), fill="#455C73")
        for pos, name, fill in [(0, "HOME", "#436356"), (4, "PAD", "#275D9D")]:
            u, v = xy((pos, 0))
            g.ellipse((u - 21.45, v - 21.45, u + 21.45, v + 21.45), fill=fill, outline="#B8CFE2", width=1)
            label(u, 546, name, 15, "#CCD4DB", True, "mm")
        label(x + 456, 546, "TRUE TRACK", 14, grey, True, "rm")
        pts = [xy(p) for p in path[: j + 1]]
        if j:
            g.line(pts, fill=tint, width=4, joint="curve")
        u, v = pts[-1]
        yaw = path[j, 2]
        g.ellipse((u - 9, v - 9, u + 9, v + 9), fill="#0B1421", outline=tint, width=2)
        g.polygon(
            [
                (u + r * math.cos(yaw + b), v - r * math.sin(yaw + b))
                for r, b in [(13, 0), (7, 2.25), (7, -2.25)]
            ],
            fill=tint,
        )
        dist = np.linalg.norm(path[j, :2])
        status = "OUTBOUND" if j < 2 * a["real"][0] else "RETURN LEG"
        if j == len(path) - 1:
            status = "HOME" if len(a["real"]) == 2 else "MISSED HOME"
        label(x + 19, 733, status, 17, tint, True)
        label(x + 462, 733, f"{dist:.2f} m from home", 19, fg, True, "rm")
    if t >= max(len(p) for p in paths) - 1:
        for i, arm in enumerate(arms):
            label(
                272 + 496 * i,
                805,
                f"{rows['summary'][arm]['success']} of 48 routes completed",
                23,
                colors[i],
                True,
                "mm",
            )
    else:
        label(
            32,
            805,
            "Terrain 1000   /   Same steering rule and targets. The third rover also receives a noisy position fix once a second.",
            20,
            fg,
        )
    label(
        32,
        840,
        "Environment test only. No learned Saccade policy. Simulated heading is ideal. All three controllers aim inside the scoring boundary.",
        16,
        grey,
    )
    return im


if __name__ == "__main__":
    end = max(len(p) for p in paths) - 1
    draw(end).save("home.png")
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "home.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    for k in range(-20, end + 61):
        enc.stdin.write(draw(max(k, 0)).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
