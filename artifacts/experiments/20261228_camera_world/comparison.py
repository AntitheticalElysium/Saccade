"""Paired old-view results, same training protocol except where stated."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).parent
INK = "#16314A"
MUTE = "#4C6277"
BG = "#F7F9FA"
TEAL = "#006E62"
BLUE = "#375798"
RED = "#A14F2D"
EDGE = "#CDDBE1"


def draw():
    methods = (
        ("pilot", "Joint learner"),
        ("adapt", "Confidence from Mamba"),
        ("expected", "Optical prediction error"),
        ("instrument", "Plus local calibration loss"),
        ("lagged", "Earlier movement forecasts"),
        ("pilotscaled", "Frozen world, fitted scale"),
    )
    fig, axlist = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=156, facecolor=BG)
    fig.subplots_adjust(left=0.265, right=0.938, top=0.68, bottom=0.235, wspace=0.31)
    fig.text(
        0.054,
        0.925,
        "SACCADE     /     MEMORY MAZE         •         24 DEVELOPMENT WALKS",
        color=TEAL,
        size=10,
        weight="bold",
    )
    fig.text(
        0.054,
        0.82,
        "Can the learner tell when movement needs correcting?",
        color=INK,
        size=21.5,
        weight="bold",
    )
    fig.text(
        0.054,
        0.759,
        "Change in old samples projected into the right cell before seeing the new view, in percentage points",
        color=MUTE,
        size=11,
    )
    for ax, key, title, limits, color in zip(
        axlist,
        ("intact", "clean"),
        ("Drifting movement", "Accurate movement"),
        ((-2, 8), (-25, 5)),
        (TEAL, BLUE),
    ):
        ax.set_facecolor(BG)
        ax.set_xlim(limits)
        ax.set_ylim(-0.6, 5.6)
        ax.invert_yaxis()
        ax.axvline(0, color=MUTE, lw=1.2, zorder=2)
        if key == "clean":
            ax.axvspan(-5, 5, facecolor="#E1F0EB", zorder=0)
        ax.set_title(title, loc="left", fontweight="bold", color=INK, size=12, pad=10)
        ax.grid(axis="x", color=EDGE, linewidth=0.6)
        for i, (tag, label) in enumerate(methods):
            r = json.loads((HERE / (tag + "_scores.json")).read_text())
            assert r["eligible"] == 2455
            data = r["comparison"][key + " vs " + ("count" if key == "intact" else "clean_count")]
            x, lo, hi = np.array(data["latest"]) * 100
            shade = RED if key == "clean" and x < -5 else color
            ax.plot([lo, hi], [i, i], color=shade, lw=2, zorder=3)
            ax.scatter([x], [i], color=shade, s=51, edgecolor=BG, zorder=4)
            ax.text(
                1.022,
                i,
                f"{x:+.1f}",
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
                color=shade,
                fontweight="bold",
                size=10.5,
            )
            if key == "intact":
                ax.text(
                    -0.065,
                    i,
                    label,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    color=INK,
                    size=10.5,
                    weight="bold" if i in (0, 5) else "normal",
                )
        ax.axhline(4.5, color=EDGE, ls="--")
        ax.set_yticks([])
        for line in ax.spines.values():
            line.set_visible(False)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}" if x else "0"))
        ax.tick_params(colors=MUTE, length=0)
    fig.text(
        0.054,
        0.106,
        "Zero means counting movement alone. The shaded area allows at most five points of harm to an accurate instrument.",
        color=MUTE,
        size=10,
    )
    fig.text(
        0.054,
        0.052,
        "Each comparison uses 2,455 eligible returns and resamples whole mazes for its 95% interval. The last row uses an additional fit.",
        color=MUTE,
        size=9.5,
    )
    fig.savefig(HERE / "confidence.png", facecolor=BG)


if __name__ == "__main__":
    draw()
