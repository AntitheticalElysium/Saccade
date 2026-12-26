"""Build the paired report from scored files only. No imports from the training code."""

import sys, json
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE = "#00766E"
OLD = "#546B82"
DARK = "#173049"
RED = "#BA5533"
INK = "#233D51"
SUB = "#50657A"
LIGHT = "#D4DEE6"
BACKGROUND = "#F5F7F9"
mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.grid": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "axes.edgecolor": LIGHT,
    }
)


def load(file):
    return json.loads((HERE / file).read_text())


def axes(fig, y):
    rows = []
    for x in [0.055, 0.535]:
        ax = fig.add_axes([x, y, 0.407, 0.225])
        ax.set_facecolor(BACKGROUND)
        rows.append(ax)
    return rows


def head(fig, x, y, title, sub):
    fig.text(x, y, title, fontweight="bold", color=DARK, fontsize=14)
    fig.text(x, y - 0.031, sub, color=SUB, fontsize=9.5)


def result(age, device, n):
    scores = load("training_summary.json") if age == 10 else load("run/interim.json")
    quality = load(f"views_{device}_new_{age}_{device}_old_{age}_{n}.json")
    ev = load(f"outcomes_{age}_old_{age}.json")
    assert ev["checkpoint"] == age and ev["reference"] == "old" and ev["reference_age"] == age
    current = scores["new"][:age]
    assert len(current) == age
    fg = plt.figure(figsize=(13, 8.4), dpi=155, facecolor=BACKGROUND)
    fg.text(
        0.054,
        0.947,
        "SACCADE    /    CRAFTAX CLASSIC                                             WORLD LEARNING    •    AP1",
        color=BLUE,
        fontweight="bold",
        fontsize=10,
    )
    fg.text(0.054, 0.886, "What the new memory changes", fontsize=24, color=DARK, fontweight="bold")
    fg.text(
        0.055,
        0.845,
        f"One training seed per design at {current[-1]['frames'] / 1e6:.2f}M observations. Predictions use recorded actions. The new world received no imitation targets.",
        fontsize=11,
        color=SUB,
    )
    a, b = axes(fg, 0.49)
    head(fg, 0.054, 0.777, "01    Training progress", "Monitor loss per prediction × 1,000. Lower is better.")
    head(
        fg,
        0.535,
        0.777,
        "02    Which eye collected the observations?",
        "Weight on learned fixations during each interval (%)",
    )
    for role, color, name in [("old", OLD, "AP1.5"), ("new", BLUE, "Shared memory")]:
        h = scores[role][:age]
        x = np.array([v["frames"] for v in h]) * 1e-6
        y = [v["monitor"] * 1e3 for v in h]
        style = "--" if role == "old" else "-"
        a.plot(x, y, ls=style, color=color, lw=2.4, marker="o", ms=4, label=name)
        rate = np.array([v["acquisition_mixture"] for v in h]) * 100
        b.stairs(rate, edges=np.r_[0, x], color=color, ls=style, lw=2.8, baseline=None)
    for ax in (a, b):
        ax.grid(True, axis="y", color=LIGHT)
        ax.set_xlim(0, 25.6)
        ax.set_xticks([0, 5.12, 10.24, 15.36, 20.48, 25.6], ["0", "5.1", "10.2", "15.4", "20.5", "25.6M"])
    b.set_ylim(-6, 102)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    a.legend(loc="upper right", frameon=False)
    c, d = axes(fg, 0.118)
    head(
        fg,
        0.054,
        0.409,
        "03    Changing the picture from memory",
        "Color error relative to AP1.5 (%). Negative favors the new world.",
    )
    head(
        fg,
        0.535,
        0.409,
        "04    Does the right past matter?",
        "Late reward loss from swapping history × 1,000. Positive means it helps.",
    )
    labels = ["Visible", "Out of view", "Previous life", "Revised"]
    groups = ["current", "away", "life", "revision"]
    vals = 100 * (np.array([quality["groups"][k]["ratio"] for k in groups]) - 1)
    info = ev["reward"]
    labels2 = ["Overall", "Awake", "Asleep"]
    for ax in [c, d]:
        ax.grid(True, axis="x", color=LIGHT)
        ax.axvline(0, color="#9BADBB", lw=1.3)
    for i, (mu, lo, hi) in enumerate(vals):
        c.plot([lo, hi], [i, i], lw=2, color=BLUE)
        c.scatter(mu, i, s=43, fc=BLUE, ec=BACKGROUND, zorder=3)
    c.set_yticks(np.arange(len(labels)), labels, ha="right")
    c.tick_params(axis="y", pad=9)
    c.set_ylim(len(labels) - 0.5, -0.5)
    c.set_position([0.141, 0.118, 0.32, 0.225])
    d.set_position([0.613, 0.118, 0.33, 0.225])
    for i, k in enumerate(["late", "late_awake", "late_asleep"]):
        for nm, h, col in [("baseline_foreign_cost", -0.115, OLD), ("foreign_cost", 0.115, BLUE)]:
            mu, lo, hi = np.array(info[k][nm]) * 1000
            d.plot([lo, hi], [i + h] * 2, lw=2, color=col)
            d.scatter(mu, i + h, s=43, fc=col, ec=BACKGROUND, zorder=3)
    d.set_yticks(np.arange(len(labels2)), labels2)
    d.tick_params(axis="y", pad=8)
    d.set_ylim(len(labels2) - 0.5, -0.5)
    for ax in (c, d):
        ax.margins(x=0.09)
    fg.text(
        0.055,
        0.037,
        f"95% paired intervals over {n} worlds for color and {len(ev['ids']) // 2} world pairs for reward. The two tests use common random looks. No game reward is inferred from forecast loss.",
        fontsize=9.1,
        color=SUB,
    )
    file = "comparison.png" if age == 10 else f"run/reading_{age}.png"
    fg.savefig(HERE / file, dpi=155)
    plt.close(fg)


if __name__ == "__main__":
    result(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
