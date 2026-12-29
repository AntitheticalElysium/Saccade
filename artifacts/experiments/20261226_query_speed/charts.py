"""Figures only from committed aggregate numbers."""

from pathlib import Path
import numpy as np, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

D = Path(__file__).resolve().parent
NAVY = "#172b44"
MUTED = "#526478"
TEAL = "#006d65"
SLATE = "#435982"
RED = "#b6472c"
GOLD = "#ba761a"
GRID = "#e1e8ed"
BG = "#fafcfd"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": NAVY,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
    }
)


def get(name):
    return json.loads((D / (name + ".json")).read_text())


def plain(ax):
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.8)


def save(fig, name):
    fig.savefig(D / f"{name}.png", dpi=130, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def focus():
    z = get("first_effect")["prior_hit"]
    cov = get("coverage")
    fig = plt.figure(figsize=(13, 5.7))
    fig.text(0.023, 0.954, "Two ways to lose useful evidence", fontsize=21, fontweight="bold")
    fig.text(0.023, 0.899, "Checkpoint 2   /   Frozen 5,000-update agents   /   Two independent tests", fontsize=11, color=MUTED)
    fig.text(0.023, 0.79, "1    Choosing one answer too confidently", fontsize=14, fontweight="bold")
    fig.text(0.023, 0.732, "First wake in a new life, when head 1 ranks an old paid waking first", fontsize=10, color=MUTED)
    ax = fig.add_axes([0.149, 0.274, 0.31, 0.38])
    for h, (key, label) in enumerate(
        [
            ("hard1", "Force head 1"),
            ("hard234", "Force other heads"),
            ("delete1", "Remove its winner"),
            ("neighbors", "Remove neighbors"),
        ]
    ):
        m, l, r = z["loss"][key]
        y = 3 - h
        col = TEAL if r < -0.01 else RED if l > 0.01 else SLATE
        ax.plot([l, r], [y, y], color=col, lw=2.5, solid_capstyle="round")
        ax.scatter(m, y, color=col, zorder=5, s=63)
        ax.text(r + 0.018, y, f"{m:+.3f}" if abs(m) >= 0.0005 else "≈ 0", va="center", fontsize=10, color=col, fontweight="bold")
    ax.set(
        xlim=(-0.19, 0.49),
        ylim=(-0.38, 3.38),
        xticks=[-0.1, 0, 0.1, 0.2, 0.3, 0.4],
        yticks=range(4),
        yticklabels=["Remove neighbors", "Remove its winner", "Force other heads", "Force head 1"],
    )
    ax.axvline(0, lw=1.2, color=MUTED)
    ax.set_xlabel("Change in reward loss (nats)     → worse", labelpad=10)
    plain(ax)
    fig.text(0.023, 0.087, "84 first events in 32 Craftax worlds. Only the decision step changes.", fontsize=9.6, color=MUTED)
    fig.text(0.023, 0.046, "Intervals resample worlds. The original forecast reproduced exactly.", fontsize=9.6, color=MUTED)
    fig.text(0.52, 0.79, "2    Missing the requested object entirely", fontsize=14, fontweight="bold")
    fig.text(0.52, 0.732, "Chance the motor gets at least one qualifying patch of the hidden goal", fontsize=10, color=MUTED)
    ax = fig.add_axes([0.63, 0.274, 0.321, 0.38])
    colors = [RED, TEAL, SLATE]
    for idx, (k, label) in enumerate([("small", "1,280"), ("usual", "5,120"), ("exam", "8,192")]):
        for j, q in enumerate(("sparse", "all")):
            m, l, r = 100 * np.array(cov[q]["coverage"][k])
            y = 1.28 * j + 0.30 * (1 - idx)
            ax.barh(y, m, color=colors[idx], height=0.226)
            ax.text(m + 1.9, y, f"{m:.1f}%", va="center", color=colors[idx], fontsize=10.4, weight="bold")
    for x, c, label in zip([0.525, 0.66, 0.805], colors, ["1,280 draws", "5,120 train", "8,192 exam"]):
        fig.text(x, 0.667, "■  " + label, color=c, weight="bold", fontsize=10)
    ax.set(
        xlim=(0, 116), ylim=(-0.5, 2.1), yticks=[0, 1.28], yticklabels=["1–10 patches", "All cases"], xticks=[0, 25, 50, 75, 100]
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: str(int(x)) + "%"))
    ax.set_xlabel("Inclusion probability under uniform sampling", labelpad=10)
    plain(ax)
    fig.text(0.52, 0.087, "6,899 teacher decisions in 44 mazes. The sparse subset covers 456 choices", fontsize=9.6, color=MUTED)
    fig.text(0.52, 0.046, "in four mazes. The target must cover at least four pixels in a patch.", fontsize=9.6, color=MUTED)
    save(fig, "focus")


if __name__ == "__main__":
    focus()
