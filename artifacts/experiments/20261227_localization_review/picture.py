"""The proposed timing is separate from measurements on the existing agents."""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

H = Path(__file__).resolve().parent
NAVY = "#152F4A"
MUTED = "#50657C"
CYAN = "#006F68"
BLUE = "#395B91"
RUST = "#A05A1A"
GRID = "#D0DCE1"
BG = "#F6F9FA"


def load(k):
    return json.loads((H / (k + ".json")).read_text())


def draw():
    rates = load("frequency")
    points = load("directions")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "ytick.major.size": 0,
            "xtick.major.size": 0,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.axisbelow": True,
        }
    )
    f = plt.figure(figsize=(13.5, 8.8), dpi=154, facecolor=BG)

    def txt(x, y, s, sz=10, col=NAVY, bold=False, align="left"):
        return f.text(
            x, y, s, fontsize=sz, color=col, weight="bold" if bold else "normal", va="center", ha=align
        )

    def rule(y):
        f.add_artist(plt.Line2D([0.05, 0.95], [y, y], transform=f.transFigure, lw=0.7, color=GRID))

    def flow(left, w, title, subtitle, tint, ink):
        f.add_artist(
            FancyBboxPatch(
                (left, 0.704),
                w,
                0.083,
                boxstyle="round,pad=.003,rounding_size=.007",
                linewidth=0,
                facecolor=tint,
                transform=f.transFigure,
            )
        )
        txt(left + w / 2, 0.762, title, 11, ink, True, "center")
        txt(left + w / 2, 0.725, subtitle, 8.8, ink, False, "center")

    txt(
        0.05,
        0.958,
        "SACCADE     /     SPATIAL BELIEF        •        REVIEW OF THE PROPOSED LEARNING SIGNAL",
        10.6,
        CYAN,
        True,
    )
    txt(0.05, 0.894, "Can a better prediction tell us where we are?", 22, NAVY, True)
    txt(
        0.05,
        0.844,
        "Proposed timing. The prior predicts the current view. A correction made after seeing it can only earn credit on later images.",
        10.9,
        MUTED,
    )
    boxes = [
        (0.05, 0.143, "Integrate", "Sensed motion"),
        (0.224, 0.149, "Predict", "Prior location"),
        (0.407, 0.152, "Observe", "Image and depth"),
        (0.593, 0.159, "Retrieve", "Mamba compares"),
        (0.785, 0.165, "Update and file", "Pose with uncertainty"),
    ]
    for i, (p, w, k, v) in enumerate(boxes):
        flow(p, w, k, v, ("#E1EBF7" if i < 2 else "#DBF1EC"), BLUE if i < 2 else CYAN)
        if i > 0:
            anchor = boxes[i - 1][0] + boxes[i - 1][1]
            f.add_artist(
                FancyArrowPatch(
                    (anchor + 0.004, 0.747),
                    (p - 0.004, 0.747),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    lw=1.15,
                    color=MUTED,
                    transform=f.transFigure,
                )
            )
    txt(
        0.05,
        0.65,
        "AP1.6 still receives exact geometry. The tests below are on the earlier pilot and frozen diagnostic readers.",
        10.5,
        MUTED,
    )
    rule(0.62)
    txt(0.05, 0.573, "01    Which way is home?", 14, NAVY, True)
    txt(0.05, 0.537, "Corrections pointing within 45° of the known direction", 10.2, MUTED)
    txt(0.54, 0.573, "02    How often should it ask?", 14, NAVY, True)
    txt(0.54, 0.537, "Old surfaces aligned within 25 cm, by trust setting", 10.2, MUTED)
    a = f.add_axes([0.081, 0.248, 0.38, 0.25], facecolor=BG)
    x = np.arange(3)
    for n, col, delta, word in [(2, CYAN, -0.18, "Shift only"), (3, BLUE, 0.18, "Shift + turn")]:
        vals = np.array(list(points[f"{n}d_flow"]["10"]["sixteen"]["by_distance"].values()))
        a.bar(x + delta, vals * 100, width=0.32, color=col, label=word, zorder=3)
        for j, p in enumerate(vals):
            a.text(
                j + delta,
                p * 100 + 1.6,
                f"{round(p * 24)}/24",
                ha="center",
                color=col,
                fontsize=9,
                weight="bold",
            )
    a.grid(axis="y", color=GRID, linewidth=0.75)
    a.axhline(80, lw=1.2, ls="--", color=RUST)
    a.set_ylim((0, 110))
    a.set_yticks([0, 20, 40, 60, 80, 100], ["0%", "20%", "40%", "60%", "80%", "100%"])
    a.set_xticks(x, ["25 cm  ·  5°", "50 cm  ·  10°", "1 m  ·  20°"])
    a.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.135), frameon=False, fontsize=9.6)
    b = f.add_axes([0.671, 0.248, 0.268, 0.25], facecolor=BG)
    for j, (lo, hi, caption) in enumerate(
        [("eighth01", "every01", "Cautious"), ("eighth04", "every04", "More aggressive")]
    ):
        eighth, every = [np.array(rates["measured"][n]["all25"]) * 100 for n in (lo, hi)]
        for i, (y, color) in enumerate([(eighth, BLUE), (every, CYAN)]):
            h = j * 2.7 + i
            b.plot(y[1:], [h, h], color=color, lw=2)
            b.plot(y[0], h, "o", ms=7, color=color, mec="white")
            b.text(y[2] + 1, h, f"{y[0]:.1f}%", va="center", fontsize=9.7, color=color, weight="bold")
            if j == 0:
                b.plot([], [], "o-", color=color, label=["Every eighth", "Every step"][i])
    b.set_xlim(0, 46)
    b.set_ylim(4.35, -0.7)
    b.set_yticks([0.5, 3.2], ["Cautious", "More aggressive"])
    b.set_xticks([0, 10, 20, 30, 40], ["0%", "10%", "20%", "30%", "40%"])
    b.grid(axis="x", lw=0.75, color=GRID)
    b.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.43, -0.135), frameon=False, fontsize=9.6)
    txt(0.05, 0.145, "24 mazes  ·  72 stretches of 64 steps per condition", 10, NAVY, True)
    txt(0.05, 0.111, "Dashed line marks the 80% target. Each estimate uses 16 nudges.", 9.6, MUTED)
    txt(0.54, 0.145, "20 different mazes  ·  paired 95% intervals by maze", 10, NAVY, True)
    txt(0.54, 0.111, "Each comparison holds the judge fixed. Scores use older visits.", 9.6, MUTED)
    rule(0.084)
    txt(
        0.05,
        0.042,
        "The teacher can recognize a better alignment more reliably than it can find one. This is a diagnostic of the signal, before training a spatial head.",
        9.9,
        MUTED,
    )
    f.savefig(H / "localization.png")
    plt.close(f)


if __name__ == "__main__":
    draw()
