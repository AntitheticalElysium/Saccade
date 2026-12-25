"""Evidence maps from saved intervention traces and paired episode summaries."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from .core import ROOT, read

ink = "#122e46"
sub = "#435a70"
mint = "#007462"
warm = "#b44922"
pale = "#e7edf3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": sub,
        "xtick.color": sub,
        "ytick.color": sub,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.edgecolor": pale,
    }
)


def panel():
    z = read("example")
    fig = plt.figure(figsize=(12.4, 7.35), facecolor="white")

    def txt(x, y, s, size=10, c=ink, **kw):
        fig.text(x, y, s, fontsize=size, color=c, **kw)

    txt(
        0.04, 0.945, "SACCADE    /    AP1 WORLD 1     •     MEMORY BEFORE ACTION", 10, mint, fontweight="bold"
    )
    txt(0.04, 0.88, "A blocked move shifts the final memory query", 22, fontweight="bold")
    txt(
        0.04,
        0.836,
        "Real history through step 26. The offered plan is left, left, left, down, down, left, then interact.",
        12,
        sub,
    )
    coords = np.array(z["coordinates"])
    for j, (key, title, accent) in enumerate(
        [
            ("forecast", "Predicted movement", mint),
            ("displaced", "Force the final query one cell lower", warm),
        ]
    ):
        start = 0.04 + 0.48 * j
        ax = fig.add_axes([start, 0.34, 0.44, 0.39])
        ax.axis("off")
        ax.set_xlim(-6.6, 1.6)
        ax.set_ylim(3.5, -1.5)
        ax.set_aspect("equal")
        txt(start, 0.765, title, 14, accent, fontweight="bold")
        cm = LinearSegmentedColormap.from_list("f", ["#eef3f5", accent])
        att = np.array(z[key]["attention"])
        for (r, c), p in zip(coords, att):
            if -1 <= r <= 3 and -6 <= c <= 1:
                color = cm(min(p / 0.48, 1))
                ax.add_patch(Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, facecolor=color, edgecolor="none"))
        for txt0, r in [("Tree", 1), ("Grass", 2)]:
            focus = j == r - 1
            ax.text(-6, r, txt0, fontsize=10, ha="center", va="center", fontweight="bold", color=ink)
            p = att[np.flatnonzero((coords == [r, -5]).all(1))[0]]
            ax.text(
                -5,
                r,
                f"{p:.0%}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if focus else ink,
                fontweight="bold",
            )
            ax.add_patch(
                Rectangle(
                    (-5.47, r - 0.47), 0.94, 0.94, fill=False, lw=1.5, edgecolor=accent if focus else ink
                )
            )
        ax.plot([-4.5, -4.5], [-1.45, 3.44], color=sub, ls=(0, (3, 3)), lw=1.1)
        ax.text(-5.53, -1, "Out of view", ha="center", va="center", fontsize=10, color=sub)
        ax.text(-3.28, -1, "Current view", ha="center", va="center", fontsize=10, color=sub)
        path = np.vstack([[0, 0], np.cumsum(z["deltas"], 0)])
        for (r, c), (y, x) in zip(path, path[1:]):
            if r == y and c == x:
                continue
            ax.add_patch(
                FancyArrowPatch(
                    (c, r),
                    (x, y),
                    arrowstyle="-|>",
                    mutation_scale=14,
                    lw=1.8,
                    color=ink,
                    shrinkA=4,
                    shrinkB=4,
                )
            )
        ax.plot([0], [0], "o", c=ink, ms=6)
        ax.text(0.19, 0, "Start", ha="left", va="center", fontsize=10)
        ax.scatter([-3], [2], marker="x", lw=2.4, c=warm, s=80)
        ax.text(-2.63, 2, "Blocked", color=warm, va="center", fontsize=10)
        ax.text(-3, 3, "Fifth move", ha="center", va="center", color=sub, fontsize=9)
        ax.plot([-4], [1], marker="o", color=ink, ms=6)
        ax.annotate(
            "",
            (-4.62, 1 + j),
            (-3.98, 1),
            arrowprops=dict(arrowstyle="-|>", color=accent, lw=2, mutation_scale=15),
        )
        f = np.mean(z["reward"]["raw" if not j else "redirected"])
        txt(start, 0.282, f"Predicted interaction reward   {f:.3f}", 13, accent, fontweight="bold")
    txt(
        0.04,
        0.219,
        "Step 21 was the latest view eligible for the stores. All 16 simulator repeats paid +1 at the tree.",
        11,
        ink,
        fontweight="bold",
    )
    txt(
        0.04,
        0.165,
        "Dark arrows trace movement. Coloured arrows mark the query. Shading shows mean attention at the last read",
        10,
        sub,
    )
    txt(
        0.04,
        0.134,
        "over three heads and three fits. The intervention preserves all earlier reads. The diagram is cropped around the two sites.",
        10,
        sub,
    )
    txt(
        0.04,
        0.071,
        "Selected illustration   /   DEV game 120, offer 2   /   1 of 157 offscreen cases met both high-contrast filters.",
        10,
        sub,
    )
    fig.savefig(ROOT / "query.png", dpi=155)
    plt.close(fig)


def support():
    z = read("lineage")
    a = read("placement")
    fig = plt.figure(figsize=(11, 5.7), facecolor="white")
    fig.text(0.035, 0.91, "A place can be right while its evidence is stale", fontsize=20, fontweight="bold")
    fig.text(
        0.035,
        0.844,
        "Frozen AP1 drawing accuracy on returns to changed terrain. The four stores stay fixed.",
        fontsize=11,
        color=sub,
    )
    ax = fig.add_axes([0.372, 0.23, 0.557, 0.49])
    pairs = [
        ("Original sample  ·  310", a["original"]["latest"]["visible"]),
        ("Separate games  ·  286", a["new"]["latest"]["visible"]),
        ("Never saw the new state  ·  135", z["never_updated"]["accuracy"]),
        ("Had seen it  ·  433", z["last_correct"]["accuracy"]),
    ]
    for j, (txt, row) in enumerate(pairs):
        y = [3.6, 2.6, 1, 0][j]
        f, b = row["reference"], row["mean"]
        ax.plot([f, b], [y, y], c="#acc4c8", lw=4, zorder=2)
        for v, c, d, al in [(f, ink, -0.024, "right"), (b, mint, 0.024, "left")]:
            ax.scatter([v], [y], s=90, c=c, zorder=3)
            ax.text(v + d, y, f"{v:.1%}", ha=al, va="center", fontsize=11, color=c, fontweight="bold")
        ax.text(-0.04, y, txt, ha="right", va="center", fontsize=11)
    ax.axhline(1.8, color=pale, lw=0.9)
    ax.set(xlim=(0, 1), ylim=(-0.47, 4.05))
    ax.set_yticks([])
    ax.set_xticks(np.arange(6) / 5, [f"{i * 20}%" for i in range(6)])
    ax.grid(axis="x", color=pale, zorder=-1)
    ax.tick_params(length=0)
    fig.text(0.038, 0.744, "BY SAMPLE", fontsize=10, color=sub, fontweight="bold")
    fig.text(0.038, 0.495, "BY ORIGINAL VIEWPOINT", fontsize=10, color=sub, fontweight="bold")
    fig.text(0.374, 0.761, "●   Native routing", color=ink, fontweight="bold")
    fig.text(0.60, 0.761, "●   Latest eligible viewpoint", color=mint, fontweight="bold")
    fig.text(
        0.035,
        0.088,
        "The last two rows regroup the same examples. They cover the 568 cells whose earlier view could be replaced.",
        fontsize=10,
        color=sub,
    )
    fig.text(
        0.035,
        0.046,
        "Two matched draws per return. An independent reader grades terrain. Outcomes from real observations up to each query.",
        fontsize=9,
        color=sub,
    )
    fig.savefig(ROOT / "source.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    panel()
    support()
