"""Summary of decisions with world-clustered intervals. No raw frame display or sampling."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent


def chart():
    data = json.loads((ROOT / "statistics.json").read_text())
    ink = "#162B42"
    dim = "#4D6177"
    teal = "#0F7966"
    orange = "#AD4525"
    grey = "#67849B"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.edgecolor": "none"})
    fig = plt.figure(figsize=(12.2, 6.35), dpi=155, facecolor="white")
    fig.text(0.035, 0.924, "One history, two questions", fontsize=21, weight="bold")
    fig.text(
        0.035,
        0.866,
        "AP1 world 1    /    96 held-out worlds    /    2 fits  ×  4 paired draws",
        color=dim,
        fontsize=11,
    )
    fig.add_artist(Line2D([0.035, 0.965], [0.828, 0.828], lw=0.8, c="#CBDAE1", transform=fig.transFigure))
    for i, (tag, title, sub, items) in enumerate(
        [
            (
                "change",
                "What is there now?",
                "573 returns after a witnessed change",
                [
                    ("empty", "No read", grey),
                    ("ridge", "Four-store blend", grey),
                    ("latest", "Newest observation", grey),
                    ("refine", "Learned read", teal),
                    ("pre", "Only old evidence", orange),
                    ("post", "Only updated evidence", teal),
                ],
            ),
            (
                "bind",
                "Can it recall both occasions?",
                "284 pairs with the same view and command",
                [
                    ("off", "No cue", grey),
                    ("exchange", "Cues exchanged", orange),
                    ("refine", "Learned read", teal),
                    ("two", "Two candidates only", grey),
                    ("cosine", "Exact cue lookup", grey),
                    ("exact", "Real answer supplied", grey),
                ],
            ),
        ]
    ):
        left = 0.035 + i * 0.48
        fig.text(left, 0.754, title, fontsize=14, weight="bold")
        fig.text(left, 0.705, sub, fontsize=10, color=dim)
        ax = fig.add_axes([left + 0.173, 0.218, 0.245, 0.45])
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="x", labelsize=9, colors=dim, length=0, pad=5)
        ax.grid(axis="x", color="#e5ebef", lw=0.85, zorder=0)
        ax.set_axisbelow(True)
        for j, (a, label, color) in enumerate(items):
            result = data[tag][a]
            k = len(items) - 1 - j
            lo, hi = result["ci"]
            mid = result["value"]
            ax.barh(k, mid, height=0.49, color=color, alpha=0.82, zorder=2)
            ax.plot([lo, hi], [k, k], c=ink, lw=1.35, marker="|", ms=6, zorder=4)
            ax.text(
                -0.043,
                k,
                label,
                ha="right",
                va="center",
                fontsize=9.9,
                weight="bold" if a == "refine" else "normal",
                color=teal if a == "refine" else ink,
            )
            ax.text(
                1.045,
                k,
                f"{mid:.1%}",
                ha="left",
                va="center",
                fontsize=10.1,
                weight="bold" if a == "refine" else "normal",
                color=teal if a == "refine" else ink,
            )
    fig.add_artist(
        Rectangle(
            (0.031, 0.033), 0.938, 0.095, transform=fig.transFigure, facecolor="#F0F5F7", edgecolor="none"
        )
    )
    fig.text(
        0.046,
        0.087,
        "Left measures correct terrain. Right requires both historical answers on the same draw. Lines show 95% intervals over worlds.",
        fontsize=9.7,
    )
    fig.text(
        0.046,
        0.053,
        "Exact cue lookup and supplied answers test whether the evidence can be used. They are diagnostic controls.",
        fontsize=9.5,
        color=dim,
    )
    fig.savefig(ROOT / "questions.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart()
