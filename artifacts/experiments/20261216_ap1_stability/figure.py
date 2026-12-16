"""Render paired measurements for the lab note."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json

HERE = Path(__file__).parent


def read(k):
    return json.loads((HERE / f"{k}.json").read_text())


INK = "#132d36"
TEAL = "#006D6F"
MUTED = "#4b626b"
ORANGE = "#be4d17"
BG = "#fbfaf6"


def main():
    z = read("matched")
    dg = read("dynamics")
    ag = read("relabel")
    rp = read("multi_plans")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.facecolor": BG,
        }
    )
    fig = plt.figure(figsize=(13.4, 8.7), facecolor=BG)

    def text(x, y, s, sz=11, col=INK, w="normal"):
        fig.text(x, y, s, fontsize=sz, color=col, weight=w, va="center")

    def frame(rect):
        ax = fig.add_axes(rect)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        return ax

    text(0.045, 0.959, "AP1   /   WORLD 1      •      CRAFTAX CLASSIC      /      DEV", 11, TEAL, "bold")
    text(0.044, 0.906, "What survives a change in the world?", 24, INK, "bold")
    text(0.045, 0.852, "01   The teacher changes", 15, INK, "bold")
    text(0.53, 0.852, "02   A visible entity can disappear in one step", 15, INK, "bold")
    text(0.045, 0.809, "Credit variation relative to the original 608 training scenes", 10, MUTED)
    text(0.53, 0.809, "Same reader, same starting views, detection within one step", 10, MUTED)
    ax = frame([0.153, 0.64, 0.289, 0.124])
    r = ag["all_early_vs6"]["ratio"]
    ax.barh([1, 0], r, height=0.51, color=[TEAL, TEAL])
    ax.axvline(1, c=INK, lw=1.5, ls="--")
    for q, val in zip([1, 0], r):
        ax.text(val + 0.18, q, f"{val:.1f}×", va="center", weight="bold")
    ax.set(xlim=(0, 11), yticks=[1, 0], yticklabels=["Outcome", "Visual"], xticks=[])
    text(0.045, 0.597, "Dashed line is the early scale. All 49 looks were rescored.", 10, MUTED)
    ax = frame([0.61, 0.617, 0.334, 0.158])
    for i, k in enumerate(["zombies", "cows", "skeletons", "arrows"]):
        row = z[k]["seen"]["near"]
        a, b = [100 * row[t] for t in ["mean", "reference"]]
        ax.plot([a, b], [3 - i] * 2, c="#bcceca", lw=4, zorder=1)
        ax.scatter([a, b], [3 - i] * 2, c=[ORANGE, TEAL], s=55, zorder=2)
        ax.text(a - 2.9, 3 - i, f"{a:.0f}%", ha="right", va="center", color=ORANGE)
        ax.text(b + 3.0, 3 - i, f"{b:.0f}%", va="center", color=TEAL)
    ax.set(
        xlim=(0, 113),
        ylim=(-0.4, 3.5),
        xticks=[],
        yticks=[3, 2, 1, 0],
        yticklabels=["Zombie", "Cow", "Skeleton", "Arrow"],
    )
    text(0.629, 0.592, "●   Dream", 10, ORANGE, "bold")
    text(0.77, 0.592, "●   Real observation", 10, TEAL, "bold")
    fig.add_artist(mpl.lines.Line2D([0.043, 0.957], [0.554, 0.554], color="#c9d4d0", lw=1))
    text(0.045, 0.512, "03   Over a 15-step dream", 15, INK, "bold")
    text(0.53, 0.512, "04   Choosing between two plans", 15, INK, "bold")
    text(0.045, 0.467, "Zombies per frame, 192 games", 10, MUTED)
    text(0.53, 0.467, "Reward forgone versus the better plan, lower is better", 10, MUTED)
    ax = frame([0.09, 0.197, 0.36, 0.218])
    keys = ["initial", "2-4", "5-8", "9-15"]
    for k, key, col in [
        ("sample", "reference", MUTED),
        ("sensed", "mean", "#987325"),
        ("sample", "mean", ORANGE),
    ]:
        a = [dg["zombies"][k][h]["count"][key] for h in keys]
        ax.plot(range(4), a, c=col, lw=2.3, marker="o", ms=5)
    ax.set(ylim=(0, 0.6), xticks=np.arange(4), xticklabels=["1", "2–4", "5–8", "9–15"])
    ax.grid(axis="y", alpha=0.25)
    text(0.074, 0.121, "●  Engine", 10, MUTED, "bold")
    text(0.183, 0.121, "●  Sensed step", 10, "#987325", "bold")
    text(0.316, 0.121, "●  Sampled step", 10, ORANGE, "bold")
    ax = frame([0.595, 0.197, 0.339, 0.218])
    for j, k in enumerate(("mean", "reference")):
        positions = [rp[f"0.997_{h}"]["ensemble_regret"][k] for h in [1, 4, 8, 15]]
        ax.bar(np.arange(4) + (0.17 if j else -0.17), positions, 0.31, color=MUTED if j else TEAL)
    ax.set(xticks=range(4), xticklabels=["1", "4", "8", "15"])
    ax.grid(axis="y", alpha=0.25)
    text(0.594, 0.121, "●  Intact retrieval", 10, TEAL, "bold")
    text(0.786, 0.121, "●  Prior-only read", 10, MUTED, "bold")
    text(
        0.045,
        0.053,
        "Fixed commands after the first choice. Each plan uses 64 engine draws. Panel 4 averages eight dream draws per plan. No learned actor.",
        10,
        MUTED,
    )
    fig.savefig(HERE / "findings.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    main()
