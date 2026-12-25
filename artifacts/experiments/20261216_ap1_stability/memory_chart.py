"""Plot the crossed intervention and its paired negative control. Values are predictions, not delivered rewards."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json

HERE = Path(__file__).parent


def fmt(x):
    return f"{x * 100:.1f}%" if x >= 0.001 else f"{x * 100:.3f}%"


def main():
    bg = "#fbfaf6"
    ink = "#102f38"
    mid = "#42646a"
    green = "#086864"
    amber = "#a84318"
    fig = plt.figure(figsize=(13.8, 6.8), facecolor=bg)

    def label(x, y, s, weight=False, size=12, color=ink, ha="left"):
        fig.text(
            x, y, s, fontsize=size, color=color, weight="bold" if weight else "normal", va="center", ha=ha
        )

    label(0.036, 0.942, "AP1    /    CRAFTAX CLASSIC     •     172 HELD-OUT GAMES", True, 11, green)
    label(0.036, 0.858, "Does AP1 remember which action already paid?", True, 23)
    label(
        0.036,
        0.789,
        "Probability assigned to another large reward for a successful repeat. The first reward arrived 96–531 steps before the repeat.",
        False,
        12,
        mid,
    )
    z = np.load(HERE / "run/cross.npz")
    probs = z["pred"][:, :, :, 0].mean(0)
    cols = [
        "Full history",
        "Hide stone\nreward",
        "Hide furnace\nreward",
        "Hide stone\ncommand",
        "Hide furnace\ncommand",
    ]
    for k in range(5):
        x = 0.205 + k * 0.151
        label(x + 0.070, 0.676, cols[k], True, 12, mid, "center")
        for i in range(2):
            y = 0.58 - i * 0.151
            p = probs[i, k]
            rect = mpl.patches.FancyBboxPatch(
                (x, y - 0.065),
                0.139,
                0.127,
                boxstyle="round,pad=0.002,rounding_size=.009",
                fc=mpl.colors.to_rgba(green, 0.09 + min(p * 1.3, 0.91)),
                ec="none",
                transform=fig.transFigure,
            )
            fig.patches.append(rect)
            label(x + 0.0695, y, fmt(p), True, 18, "white" if p > 0.4 else ink, "center")
    label(0.038, 0.58, "Place stone again", True, 13)
    label(0.038, 0.429, "Place furnace again", True, 13)
    fig.add_artist(mpl.lines.Line2D([0.038, 0.951], [0.31, 0.31], color="#d0dad4", lw=1))
    report = json.loads((HERE / "negative.json").read_text())
    row = report["contrast_outcome"]
    label(0.038, 0.253, "Did the repeat actually work?", True, 14)
    label(0.038, 0.198, "132 games contained both kinds of attempt.", False, 11, mid)
    label(0.48, 0.254, "Successful", True, 12, green)
    label(0.48, 0.191, "Failed", True, 12, amber)
    for k, (v, y) in enumerate([(row["mean"], 0.254), (row["reference"], 0.191)]):
        col = [green, amber][k]
        fig.patches.append(
            mpl.patches.Rectangle((0.6, y - 0.014), 0.40 * v, 0.028, transform=fig.transFigure, fc=col)
        )
        label(0.61 + 0.40 * v, y, f"+{v * 100:.1f} pp", True, 11, col)
    label(
        0.038,
        0.105,
        "Bars show how much more the forecast changed when we hid the matching reward instead of the other one.",
        False,
        11,
        mid,
    )
    label(
        0.038,
        0.06,
        "All later observations, actions and gaze stayed fixed. The game awarded no second achievement.",
        False,
        11,
        mid,
    )
    fig.savefig(HERE / "memory.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
