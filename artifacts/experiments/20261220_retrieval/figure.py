"""Two distinct questions, each scored in its own units. No averaged score across consumers."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
blue = "#106c73"
ink = "#102c3c"
gold = "#c65622"
grey = "#496172"
paper = "#f9f8f5"


def draw():
    cap = json.loads((ROOT / "capability.json").read_text())
    place = json.loads((ROOT / "denoiser.json").read_text())
    fig = plt.figure(figsize=(12.4, 5.95), facecolor=paper)
    fig.text(0.036, 0.92, "Remembering a particular encounter", weight="bold", size=19, color=ink)
    fig.text(
        0.036,
        0.86,
        "Explicit recall measures what can be learned. Predicting real terrain measures what the trained world uses.",
        size=11,
        color=grey,
    )
    a = fig.add_axes([0.216, 0.205, 0.238, 0.425], facecolor="none")
    b = fig.add_axes([0.682, 0.205, 0.276, 0.425], facecolor="none")
    for ax, pos, title, subtitle in [
        (a, 0.036, "01   Explicit recall", "Which side was seen 37 steps ago?"),
        (b, 0.54, "02   Natural prediction", "What is here after the terrain changed?"),
    ]:
        fig.text(pos, 0.754, title, fontsize=13, weight="bold", color=ink)
        fig.text(pos, 0.7, subtitle, fontsize=10.5, color=grey)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe2e3", lw=0.9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelcolor=grey, labelsize=9)
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.set_yticks([])
    a.set(xlim=(48, 108), xticks=[50, 60, 70, 80, 90, 100], ylim=(-0.5, 5.5))
    rows = [
        ("mamba", "base", "Mamba · original"),
        ("mamba", "clock", "+ time"),
        ("mamba", "normclock", "+ time and normalization"),
        ("eye", "base", "Eye · original"),
        ("eye", "clock", "+ time"),
        ("eye", "clockmod", "+ time and modulation"),
    ]
    for j, (part, arm, title) in enumerate(rows):
        y = 5 - j
        color = blue if part == "mamba" else gold
        p = np.array([cap[f"{part}_37_{arm}_{s}"]["37"]["on"] for s in range(9123, 9126)]) * 100
        a.text(
            -0.034, y, title, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=10, color=ink
        )
        a.plot([min(p), max(p)], [y, y], color=color, lw=1.3, alpha=0.6)
        a.scatter(p, [y + 0.11, y, y - 0.11], s=40, c=color, edgecolors=paper, lw=0.6, zorder=4)
    a.axhline(2.5, color="#dfe2e3")
    a.axvline(50, color=ink, ls="--", alpha=0.5, lw=1)
    b.set(ylim=(-0.5, 5.5), xlim=(0, 106), xticks=[0, 25, 50, 75, 100])
    for j, (k, label) in enumerate(
        [
            ("intact", "Intact"),
            ("latest", "Newest only"),
            ("generic", "Shared request"),
            ("mean", "Uniform blend"),
            ("time", "Wrong time"),
            ("space", "Wrong place"),
        ]
    ):
        y = 5 - j
        color = blue if k == "intact" else grey
        m, lo, hi = np.array(place["change"][k + "_hit"]) * 100
        b.text(
            -0.035, y, label, transform=b.get_yaxis_transform(), ha="right", va="center", fontsize=10, color=ink
        )
        b.plot([lo, hi], [y, y], color=color, lw=1.9)
        b.scatter(m, y, color=color, s=42, zorder=5)
        b.text(hi + 2, y, f"{m:.1f}", va="center", color=color, fontsize=10, weight="bold")
    fig.text(0.036, 0.091, "Balanced accuracy   /   3 fits per condition", fontsize=10, color=grey)
    fig.text(
        0.54, 0.091, "Correct terrain   /   286 returns   /   95% world intervals", fontsize=10, color=grey
    )
    fig.savefig(ROOT / "retrieval.png", dpi=145)


if __name__ == "__main__":
    draw()
