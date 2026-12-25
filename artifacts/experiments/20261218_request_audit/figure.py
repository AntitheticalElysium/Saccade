"""Paired outcome chart. Regenerate from the two compact local archives."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from summary import combine, Estimates, ROOT
import json


def main():
    d = combine("events", "scored")
    left = json.loads((ROOT / "transfer.json").read_text())["change"]
    mask = d["tag"] == "on"
    world = Estimates(d["world"][mask])
    navy = "#15314B"
    teal = "#047565"
    red = "#AC4325"
    gray = "#5A7082"
    rows = [
        ("empty", "No memory", gray),
        ("refine", "Original Phase 2 reader", gray),
        ("no_belief", "Mixed heads, no stored belief", navy),
        ("request_context", "Mixed heads, stored belief", navy),
        ("identity", "Same reader, default projections", teal),
        ("latest", "Newest observation", gray),
        ("latest_adapter", "Newest + learned projections", red),
    ]

    def estimate(name):
        take = [i for i, k in enumerate(d["arms"]) if k.rstrip("01") == name]
        y = (d["score"][mask][:, take][:, :, :, 1] > 0.5).mean((1, 2))
        val = world.paired(slice(None), y)
        assert np.isclose(
            val["value"], json.loads((ROOT / "events.json").read_text())["on"]["levels"][name]["near_other"]
        )
        return val

    fig = plt.figure(figsize=(12.8, 6.35), facecolor="white")

    def text(x, y, s, size=11, c=navy, b=False):
        fig.text(x, y, s, fontsize=size, color=c, weight="bold" if b else "normal", va="center")

    text(0.035, 0.938, "What the reader fixes, and where it interferes", 21, b=True)
    text(
        0.035,
        0.867,
        "AP1 world 1   /   Frozen decoder   /   Two fit seeds   /   Four matched draws per case",
        11,
        gray,
    )
    fig.add_artist(Line2D([0.035, 0.957], [0.82, 0.82], lw=0.8, color="#BBCCD8", transform=fig.transFigure))
    ybase = 0.191
    h = 0.505
    for i, (key, label, col) in enumerate(rows):
        yp = ybase + h * (len(rows) - 0.5 - i) / len(rows)
        if i == 4:
            fig.add_artist(
                Rectangle(
                    (0.024, yp - h / len(rows) * 0.48),
                    0.94,
                    h / len(rows) * 0.96,
                    color="#EBF6F4",
                    lw=0,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        text(0.035, yp, label, 10.9, col, i in (3, 4, 6))
    for j, x in enumerate([0.342, 0.669]):
        text(x, 0.765, ["Correct after a change  ↑", "Mistakenly looks awake  ↓"][j], 13, navy, True)
        text(x, 0.722, ["576 returns, 96 worlds", "380 sleep onsets, 95 worlds"][j], 10, gray)
        ax = fig.add_axes([x, ybase, 0.227, h])
        ax.set_ylim(-0.5, len(rows) - 0.5)
        ax.set_xlim(0, [1, 0.2][j])
        ax.set_yticks([])
        ax.set_facecolor("none")
        ticks = np.linspace(0, [1, 0.2][j], 5)
        ax.set_xticks(ticks, [f"{v:.0%}" for v in ticks])
        ax.tick_params(axis="x", length=0, labelsize=9, pad=5, colors=gray)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DCE4EB", lw=1)
        for i, (key, label, col) in enumerate(rows):
            y = len(rows) - 1 - i
            entry = left[key]["acc"] if not j else estimate(key)
            est, ci = entry["value"], entry["ci"]
            ax.plot(ci, [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([est], [y], s=55, color=col, zorder=3, edgecolor="white", linewidth=0.75)
            ax.text(
                1.06,
                y,
                f"{est:.1%}",
                transform=ax.get_yaxis_transform(),
                fontsize=10.7,
                va="center",
                color=col,
                weight="bold",
            )
    text(
        0.035,
        0.081,
        "Lines give 95% intervals over worlds. A sleep miss means the predicted map is closer to the awake rendering of the same scene.",
        10,
        gray,
    )
    text(
        0.035,
        0.036,
        "Default projections restore the original head average. The last row applies the learned projections without learned selection.",
        10,
        gray,
    )
    fig.savefig(ROOT / "findings.png", dpi=138)
    plt.close(fig)


if __name__ == "__main__":
    main()
