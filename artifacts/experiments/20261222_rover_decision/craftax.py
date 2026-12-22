"""Make the original AP1 result legible. All statistics are from world 1's saved S1 report."""

from pathlib import Path
import json
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, ticker
from matplotlib.lines import Line2D
import numpy as np


def make():
    data = json.loads(Path("../../saccade_ap1/p1_world1/s1/results.json").read_text())
    assert data["checkpoint_sha256"] == "aa9474087a1e281d2e79e2cf33ba74dfb35b45cfa63e877913620628d79bee58"
    panel = data["s1_ap1"]["place"]
    order = ["recent", "gap_9_16", "gap_17_64", "gap_65_256", "gap_257_plus", "unseen"]
    rows = {
        k: panel[k]["prior"]["sensed_minus_control_ground"]
        for k in [*order, "archive", "archive_after_seen_change"]
    }
    target = rows["archive"]
    for k in ("mean", "reference"):
        assert abs(sum(rows[z][k] * rows[z]["n"] for z in order[1:5]) / target["n"] - target[k]) < 1e-8
    Path("craftax.json").write_text(
        json.dumps(
            dict(
                sha256=data["checkpoint_sha256"],
                episodes=data["dev_episodes"],
                control="current empty-store prior, real history intact",
                scores=rows,
            ),
            indent=1,
        )
        + "\n"
    )
    fig = plt.figure(figsize=(13, 8.12), facecolor="#fbfaf6")
    text = "#172e43"
    lab = "#476072"
    ink = "#007966"
    red = "#a55235"
    pale = "#d8e3df"

    def t(x, y, s, size, c=text, bold=False, **kw):
        fig.text(x, y, s, color=c, fontsize=size, weight="bold" if bold else "normal", va="center", **kw)

    t(
        0.055,
        0.935,
        "SACCADE     /     CRAFTAX CLASSIC                                       WORLD 1      ·      TEST OF PLACE MEMORY",
        11,
        ink,
        True,
    )
    t(0.055, 0.852, "What does Saccade remember when it returns?", 25, text, True)
    t(0.055, 0.777, "For terrain last seen over eight steps ago, recall raised next-frame accuracy", 16)
    t(0.055, 0.720, f"from {target['reference']:.1%} to {target['mean']:.1%}.", 16, ink, True)
    t(
        0.30,
        0.720,
        f"{target['n']:,} cell predictions in {target['episodes']} held-out episodes. Gain +26.6 points (95% CI +25.1 to +28.3).",
        11,
        lab,
    )
    ax = fig.add_axes([0.259, 0.244, 0.615, 0.364], facecolor="none")
    ax.set_xlim(55, 105)
    ax.set_ylim(-0.5, 5.5)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.0f}%"))
    ax.tick_params(length=0, labelsize=11, colors=lab)
    ax.grid(axis="x", color=pale, lw=1)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    t(0.055, 0.654, "Last seen", 11, lab, True)
    t(0.935, 0.654, "Cells", 11, lab, True, ha="right")
    for x, s, c in [(0.304, "Current read withheld", red), (0.605, "Place memory available", ink)]:
        t(x - 0.022, 0.654, "●", 13, c)
        t(x, 0.654, s, 11, c, True)
    for i, (key, tag) in enumerate(
        zip(
            order,
            [
                "Within 8 steps",
                "9–16 steps ago",
                "17–64 steps ago",
                "65–256 steps ago",
                "257+ steps ago",
                "Never seen",
            ],
        )
    ):
        y = 5 - i
        yf = 0.244 + 0.364 * (y + 0.5) / 6
        r = rows[key]
        a = 100 * r["reference"]
        b = 100 * r["mean"]
        t(0.055, yf, tag, 12, text, key == "gap_257_plus")
        t(0.935, yf, f"{r['n']:,}", 11, lab, ha="right")
        ax.plot([a, b], [y, y], lw=3, color="#afc3be", solid_capstyle="round")
        for value, direction, c in [(a, -1, red), (b, 1, ink)]:
            ax.scatter(value, y, s=59, c=c, zorder=4, edgecolors="white", linewidths=0.65)
            ax.annotate(
                f"{value:.1f}%",
                (value, y),
                xytext=(10 * direction, 0),
                textcoords="offset points",
                fontsize=11,
                c=c,
                weight="bold",
                va="center",
                ha="left" if direction == 1 else "right",
            )
    fig.add_artist(Line2D([0.055, 0.94], [0.175, 0.175], transform=fig.transFigure, color="#bccac6"))
    t(
        0.055,
        0.127,
        "Same checkpoint, observed history, sensed motion and sampling noise. Only the current memory read changes.",
        11,
        text,
        True,
    )
    t(
        0.055,
        0.075,
        "Ground type read from generated tokens. One trained world, one-step predictions. Intervals resample episodes. No navigation claim.",
        10.6,
        lab,
    )
    fig.savefig("craftax.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make()
