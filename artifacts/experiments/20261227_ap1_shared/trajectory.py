"""Comparable real-history scores. A single pair of training trajectories, not independent checkpoints."""

import json, sys
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from forecast import D, R

BLUE = "#066e67"
BLUEBG = "#afdcd1"
OLD = "#5b7291"
GREY = "#536677"
INK = "#173454"
LINE = "#cbd7de"
BG = "#f5f7f9"
MARK = "#aa6332"


def series():
    found = {}
    for i in range(1, 11):
        path = D / f"outcomes_{i}_old_{i}.json"
        if not path.is_file():
            continue
        y = json.loads(path.read_text())
        assert y["checkpoint"] == y["reference_age"] == i
        assert y["reference"] == "old" and y["ids"] == list(range(144))
        found[i] = y
    return found


def draw(out, limit):
    assert set(range(1, limit + 1)) <= set(out)

    def vec(g, k, score="reward"):
        return 1000 * np.stack([out[i][score][g][k] for i in range(1, limit + 1)])

    x = np.arange(1, limit + 1) * 2.56
    mpl.rcParams.update(
        {
            "text.color": INK,
            "font.size": 10,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.axisbelow": True,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fg = plt.figure(figsize=(12.5, 8), dpi=145, facecolor=BG)
    fg.text(
        0.068,
        0.948,
        "SACCADE    /    CRAFTAX CLASSIC    •    144 PERSISTENT WORLDS",
        color=BLUE,
        weight="bold",
        size=11,
    )
    fg.text(0.068, 0.878, "When does the right past help?", size=24, weight="bold")
    fg.text(
        0.068,
        0.837,
        "At every checkpoint both models see the same games and the same uniform looks. One training run per model.",
        color=GREY,
        size=11,
    )
    panels = [
        ("Reward prediction", "Late log loss ×1,000. Lower is better."),
        ("Which model predicts better?", "Improvement over AP1.5 ×1,000. Positive favors the new world."),
        ("While awake", "Extra loss with another world’s memories ×1,000."),
        ("During sleep", "Same intervention. Positive means the correct history helps."),
    ]
    for j, (a, b) in enumerate(panels):
        col, row = j % 2, j // 2
        left = 0.066 + 0.468 * col
        base = 0.498 - 0.375 * row
        fg.text(left, base + 0.261, a, size=14, weight="bold")
        fg.text(left, base + 0.23, b, size=9.7, color=GREY)
        ax = fg.add_axes([left + 0.013, base, 0.397, 0.198], facecolor=BG)

        def trace(v, color, style, ci=False):
            ax.plot(x, v[:, 0], style, marker="o", c=color, ms=5, lw=2.0)
            if ci:
                ax.fill_between(x, v[:, 1], v[:, 2], color=color, alpha=0.13, linewidth=0)

        ax.axvline(12.8, color=MARK, lw=1.1, ls=":")
        if j > 0:
            ax.axhline(0, color="#97adba", linewidth=1.1)
        if j == 0:
            trace(vec("late", "reference_nll"), OLD, "--")
            trace(vec("late", "nll"), BLUE, "-")
            ax.legend(
                ax.lines[-2:], ["AP1.5", "New memory"], frameon=False, ncols=2, handlelength=1.6,
                loc="upper right", fontsize=9
            )
        elif j == 1:
            trace(vec("late", "better"), BLUE, "-", True)
        else:
            g = "late_awake" if j == 2 else "late_asleep"
            trace(vec(g, "baseline_foreign_cost"), OLD, "--", True)
            trace(vec(g, "foreign_cost"), BLUE, "-", True)
        ax.set_xlim(0.8, 26.1)
        ax.set_xticks(np.arange(5, 26, 5), ["5M", "10M", "15M", "20M", "25M"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color=LINE)
        ax.tick_params(labelsize=9)
    fg.text(
        0.068,
        0.050,
        "Horizontal axis shows training observations. The dotted line marks the shift to longer chunks. Shading shows paired 95% intervals over world pairs.",
        size=9.4,
        color=GREY,
    )
    fg.text(
        0.068,
        0.020,
        "The comparison tests one-step forecasts late in each recorded world. Exposure to the correct past can improve predictions without improving game control.",
        size=9.4,
        color=GREY,
    )
    dest = D / "trajectory.png" if limit == 10 else R / f"curve{limit}.png"
    fg.savefig(dest, dpi=145)
    plt.close(fg)


if __name__ == "__main__":
    s = series()
    upto = int(sys.argv[1]) if len(sys.argv) > 1 else max(s)
    draw(s, upto)
    for i, q in s.items():
        print(
            i,
            *[
                round(q["reward"][g][key][0] * 1000, 4)
                for g, key in [("late", "better"), ("late_awake", "foreign_cost"), ("late_asleep", "foreign_cost")]
            ],
        )
