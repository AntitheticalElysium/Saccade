"""Measured aggregate results and a real sequence, selected by visibility only."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
d = json.loads((ROOT / "results.json").read_text())
navy = "#102d40"
sub = "#465e6b"
green = "#00756a"
rust = "#ad4124"
blue = "#345da4"
light = "#f9f8f3"
plt.rcParams.update(
    {
        "figure.facecolor": light,
        "axes.facecolor": light,
        "font.family": "DejaVu Sans",
        "text.color": navy,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "xtick.color": sub,
        "ytick.color": sub,
    }
)


def figure():
    f = plt.figure(figsize=(13.9, 6.65))
    f.text(0.043, 0.92, "The association held until the outcome changed", size=23, weight="bold")
    f.text(
        0.043,
        0.858,
        "A appeared with B, then B with C. A later observation changed which outcome went with B, while unrelated pairs stayed fixed.",
        size=12.3,
        color=sub,
    )
    for j, (key, title, subtitle, col) in enumerate(
        [
            ("cross_mean", "Infer the link", "Both legs independently exchanged", green),
            ("direct_both_treat", "Recall directly", "Correct before, now and historically", blue),
            ("both_treat", "Revise indirectly", "Correct before and after the change", rust),
        ]
    ):
        x = 0.232 + 0.255 * j
        f.text(x, 0.742, title, weight="bold", size=14.6, color=col)
        f.text(x, 0.699, subtitle, size=9.4, color=sub)
        ax = f.add_axes([x, 0.249, 0.198, 0.409], xlim=(0, 100), ylim=(-0.55, 3.55))
        ax.set_yticks([])
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.tick_params(length=0, labelsize=10)
        ax.grid(axis="x", color="#dbdfda", lw=1)
        ax.set_axisbelow(True)
        for idx, name in enumerate(
            ["Single read", "Repeated retrieval", "Contextual keys", "Both mechanisms"]
        ):
            y = 3 - idx
            v = d[key]["mean"][idx] * 100
            if not j:
                ax.text(
                    -0.96,
                    y,
                    name,
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    weight="bold" if idx == 1 else "normal",
                    size=12.4,
                )
            ax.barh(y, v, height=0.45, color=col, alpha=0.89)
            l0, h = np.array(d[key]["ci"][idx]) * 100
            ax.plot([l0, h], [y, y], color=navy, lw=2)
            ax.text(
                1.05,
                y,
                f"{v:.1f}",
                fontsize=12,
                va="center",
                transform=ax.get_yaxis_transform(),
                weight="bold",
            )
    f.text(
        0.043,
        0.121,
        "A direct question supplied B. An indirect question supplied only A, so the model had to recover the connection.",
        size=12.2,
        weight="bold",
    )
    f.text(
        0.043,
        0.064,
        "Percent of predictions meeting each criterion. Intervals are pointwise 95% over 128 disjoint four-world groups. Three fits per arm.",
        size=10.7,
        color=sub,
    )
    f.savefig(ROOT / "comparison.png", dpi=144)
    plt.close(f)


def scene():
    from cases import dataset, reversal

    x = dataset("test")
    m, mask = reversal(x)
    j = np.flatnonzero(m & (x["rows"][:, 6] == 1) & (x["illumination"].min(1) >= 0.7) & (mask.sum(1) == 1))[0]
    v = x["rows"][j]
    src = x["group"][j]
    p = np.load(ROOT / "run" / f"obs{src}.npz")
    sel = [0, 2, 4, 6, 7]
    ids = x["indices"][j, sel]
    pics = p["frames"][ids, :49, :, :]
    f = plt.figure(figsize=(14.8, 5.45))
    f.text(0.032, 0.90, "A real update, followed by a return from another life", size=22, weight="bold")
    f.text(
        0.032,
        0.818,
        "The boxes mark the strips in the experiment. A tree disappeared from the third strip. Only the center strip was provided as the cue.",
        size=12,
        color=sub,
    )
    u, w = np.divmod(np.where(mask[j])[0][0], 3)
    for i, title in enumerate(
        ["First encounter", "Second encounter", "Update", "Question", "Later observation"]
    ):
        a = 0.032 + i * 0.193
        ax = f.add_axes([a, 0.26, 0.165, 0.385])
        ax.imshow(pics[i], interpolation="nearest")
        ax.set_axis_off()
        f.text(a, 0.705, title, size=13, weight="bold")
        f.text(a, 0.175, f"Step {v[i + 1]:,}", size=11.8, color=sub)
        for c, s, color in [
            [(0, "A", blue), (6, "B", green)],
            [(0, "B", green), (6, "C", rust)],
            [(0, "B", green), (6, "D", rust)],
            [(3, "A", blue)],
            [(6, "D", rust)],
        ][i]:
            ax.add_patch(
                Rectangle(
                    (7 * c - 0.46, -0.48), 20.94, 48.95, edgecolor=color, lw=3, fill=False, clip_on=False
                )
            )
            ax.text(
                7 * c + 10,
                3,
                s,
                ha="center",
                va="center",
                color="white",
                fontsize=10.5,
                weight="bold",
                bbox=dict(facecolor=color, edgecolor="none", pad=2),
            )
        if i in [1, 2, 4]:
            ax.add_patch(
                Rectangle((7 * (6 + w) - 0.5, 7 * u - 0.5), 7, 7, edgecolor="#ffee60", lw=1.8, fill=False)
            )
    f.text(
        0.032,
        0.061,
        "The later observation supplies the target only after prediction. These are original game frames shown for explanation.",
        size=11,
        color=sub,
    )
    f.savefig(ROOT / "sequence.png", dpi=144)
    plt.close(f)


if __name__ == "__main__":
    figure()
    scene()
