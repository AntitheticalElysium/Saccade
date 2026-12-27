"""Aggregate paths from the held-out replay, with no hand-picked successful trajectory."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from cross import J, extra

HOME = Path(__file__).resolve().parent
INK = "#112F46"
MUTED = "#4D6578"
LIGHT = "#DAE4EA"
PAPER = "#F6F9FA"
GREEN = "#007366"
BLUE = "#365D9D"
SLATE = "#708391"
OCHRE = "#AF6129"


def draw():
    f = plt.figure(figsize=(13.4, 7.7), dpi=154, facecolor=PAPER)
    f.text(
        0.05,
        0.94,
        "SACCADE    /    AP1.6          •          MEMORY MAZE     /     72 DEVELOPMENT WALKS",
        size=11,
        weight="bold",
        color=GREEN,
    )
    f.text(
        0.05, 0.856, "Sight can correct both a step and a remembered place", size=23, color=INK, weight="bold"
    )
    f.text(
        0.05,
        0.803,
        "The same trained world, movement errors and observations. Only the use of visual evidence changes.",
        size=12,
        color=MUTED,
    )
    a = f.add_axes([0.064, 0.34, 0.415, 0.345], facecolor=PAPER)
    b = f.add_axes([0.707, 0.34, 0.235, 0.345], facecolor=PAPER)
    f.text(0.05, 0.724, "How far does the estimate drift?", weight="bold", size=14.2, color=INK)
    f.text(0.545, 0.724, "Does the old sample land in the right cell?", weight="bold", size=14.2, color=INK)
    with extra():
        real = J.records()["pose"].numpy()
        truth = J.rebase(real, real[:, :1])
    scores = json.loads((HOME / "all_routes72.json").read_text())["results"]
    tables = dict(
        count=("Motion only", SLATE, "pilotcue72", "count"),
        optical=("Travel correction", OCHRE, "pilotprotectedslope72", "count"),
        map=("Landmark correction", BLUE, "pilotprotectedonly72", "intact"),
        both=("Both corrections", GREEN, "pilotprotectedslope72", "intact"),
    )
    for i, (kind, (label, color, file, mode)) in enumerate(tables.items()):
        with np.load(J.ROOT / (file + "-" + mode + ".npz")) as d:
            e = np.linalg.norm(d["post"][:, :, :2] - truth[:, :, :2], axis=-1)
        row = scores["intact"][kind]
        assert abs(e[:, 200:].mean() - row["mae"][0]) < 1.0e-6
        a.plot(e.mean(0), lw=2.35 if kind == "both" else 1.9, label=label, color=color)
        centre, low, high = np.array(row["new"]) * 100
        b.plot([low, high], [i, i], color=color, lw=2.3, zorder=4)
        b.scatter(centre, i, facecolor=color, edgecolor=PAPER, s=64, zorder=5)
        b.text(
            -0.055,
            i,
            label,
            transform=b.get_yaxis_transform(),
            ha="right",
            va="center",
            color=color,
            weight="bold",
            size=10.5,
        )
        b.text(28.3, i, f"{centre:.1f}%", ha="left", va="center", color=INK, weight="bold", size=11)
    b.set_xlim(12, 29)
    b.set_ylim(3.7, -0.65)
    b.set_yticks([])
    b.set_xticks([15, 20, 25])
    b.xaxis.set_major_formatter("{x:.0f}%")
    a.set_xlim(0, 1000)
    a.set_ylim(bottom=0)
    a.yaxis.set_major_formatter("{x:g} m")
    for ax, k in ((a, "y"), (b, "x")):
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, labelsize=9.7, colors=MUTED, pad=6)
        ax.set_axisbelow(True)
        ax.grid(True, axis=k, color=LIGHT, lw=0.85)
    a.set_xlabel("Steps since the start", color=MUTED, labelpad=7)
    b.set_xlabel("Before the new view arrives", color=MUTED, labelpad=7)
    a.legend(
        loc="upper left",
        fontsize=9,
        labelcolor="linecolor",
        frameon=True,
        facecolor=PAPER,
        edgecolor=PAPER,
        framealpha=1.0,
    )
    f.add_artist(
        FancyBboxPatch(
            (0.049, 0.087),
            0.902,
            0.12,
            boxstyle="round,pad=.009,rounding_size=.015",
            edgecolor="none",
            facecolor="#E1F0ED",
            transform=f.transFigure,
        )
    )
    for x, number, unit in [
        (0.072, "1.96 m → 1.17 m", "Mean drift over steps 200–1,000"),
        (0.398, "+8.28 points", "Correct projections under drift"),
        (0.695, "−2.00 points", "Cost with accurate motion"),
    ]:
        f.text(x, 0.147, number, fontsize=16, weight="bold", color=GREEN)
        f.text(x, 0.107, unit, fontsize=10, color=INK)
    f.text(
        0.05,
        0.032,
        "7,489 eligible returns after at least 65 steps out of sight. Intervals resample whole mazes. This measures placement, before action training.",
        color=MUTED,
        size=9.1,
    )
    f.savefig(HOME / "two_updates.png", facecolor=PAPER)


if __name__ == "__main__":
    draw()
