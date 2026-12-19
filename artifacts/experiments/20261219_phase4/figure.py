"""Display the descriptive opportunity census, with equal action tapes."""

from fresh import ROOT
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def run():
    names = ["all", "previous", "witnessed", "night", "obstructed"]
    labels = ["All returns", "Across lives", "Previously changed", "In low light", "Creature or arrow"]
    root = ROOT / "canonical"
    d = json.loads((root / "opportunities.json").read_text())
    v = json.loads((root / "visits.json").read_text())
    fig = plt.figure(figsize=(11.7, 5.05), facecolor="#fbfaf6")
    ink = "#132f40"
    muted = "#526777"
    blue = "#006c75"
    gold = "#bd5c22"
    fig.text(
        0.036, 0.92, "Where the eye looked before a cell left view", fontweight="bold", fontsize=19, color=ink
    )
    fig.text(
        0.036,
        0.854,
        "179,638 returns after more than eight frames away    /    96 persistent worlds    /    AP1 context timing",
        fontsize=11,
        color=muted,
    )
    for j, (left, source, tag, lim) in enumerate(
        [(0.255, d, "Last visible frame", (0, 30)), (0.64, v, "Any frame during that visit", (38, 75))]
    ):
        ax = fig.add_axes([left, 0.235, 0.313, 0.505], facecolor="none")
        ax.set_title(tag, loc="left", pad=11, fontsize=12, color=ink, fontweight="bold")
        for k, (key, lbl) in enumerate(zip(names, labels)):
            row = source[key]
            a, b = (row["actual"], row["uniform"]) if j else (row["learned"][0], row["uniform"][0])
            a *= 100
            b *= 100
            ax.plot([a, b], [4 - k, 4 - k], lw=2.5, color="#becbd0", zorder=1)
            for x, color, sign in [(a, blue, 1 if a > b else -1), (b, gold, -1 if a > b else 1)]:
                ax.scatter([x], [4 - k], s=55, color=color, zorder=2, edgecolor="white", linewidths=0.8)
                ax.annotate(
                    f"{x:.1f}",
                    (x, 4 - k),
                    xytext=(8 * sign, 0),
                    textcoords="offset points",
                    ha="left" if sign == 1 else "right",
                    va="center",
                    fontsize=10,
                    color=color,
                )
            if not j:
                ax.text(
                    -0.07,
                    4 - k,
                    lbl,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=11,
                    color=ink,
                )
        ax.set(yticks=[], ylim=(-0.48, 4.48), xlim=lim, xticks=([0, 10, 20, 30] if not j else [40, 50, 60, 70]))
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.tick_params(length=0, labelcolor=muted, labelsize=9)
        ax.grid(axis="x", color="#dde3e4", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.036, 0.112, "●  Learned", color=blue, fontsize=11, fontweight="bold")
    fig.text(0.158, 0.112, "●  Uniform", color=gold, fontsize=11, fontweight="bold")
    fig.text(
        0.036,
        0.045,
        "Coverage of the earlier location by a 3 × 3 look. Uniform uses all 49 possible placements. Categories overlap.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(ROOT / "coverage.png", dpi=155)


if __name__ == "__main__":
    run()
