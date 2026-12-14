"""Display only measured endpoints. All cohorts compare the same roots within each panel."""

import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from .stats import OUT

read = lambda n: json.load(open(OUT / (n + ".json")))
d = read("results")
screens = read("screens")
base = read("../../20261214_spatial_motion/run/adaptation")["280"]
ink = "#172B43"
pal = ["#536987", "#8A94A5", "#B9581F", "#4288A4", "#057662"]
names = ["Native AP1", "Spatial RoPE", "Visual correction", "Paired training", "Paired + RoPE"]
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": ink, "font.size": 10}
)
fig = plt.figure(figsize=(12, 6.05), dpi=155, facecolor="#FFFFFF")
fig.text(
    0.04,
    0.925,
    "The scene follows the chosen move more often. Path accuracy drops.",
    fontsize=17,
    weight="bold",
)
fig.text(
    0.04,
    0.867,
    "Ridge memory   /   two seeds   /   same 64 episodes   /   higher is better in all three comparisons",
    fontsize=11,
    color="#50627B",
)
axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.04, 1, 1]})
fig.subplots_adjust(left=0.17, right=0.95, top=0.66, bottom=0.245, wspace=0.3)


def panel(ax, x, title, detail):
    y = np.arange(5)[::-1]
    ax.text(0, 1.17, title, transform=ax.transAxes, weight="bold", fontsize=12)
    ax.text(0, 1.05, detail, transform=ax.transAxes, fontsize=9.4, color="#53657A")
    ax.barh(y, 100 * np.asarray(x), height=0.56, color=pal)
    for i, val in zip(y, x):
        ax.text(100 * val + 2.2, i, f"{100 * val:.1f}", va="center", ha="left", size=10, weight="bold")
    ax.set_yticks(y, names if ax is axes[0] else [""] * 5)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlim(0, 113)
    ax.set_ylim(-0.5, 4.5)
    ax.tick_params(length=0, pad=6, colors="#42556B")
    ax.grid(axis="x", color="#E4E9F0", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


switch = (
    np.array(
        [base[k]["both_cues_correct"] for k in d["order"][:3]]
        + [screens[a + "_anchor_all"]["alt"]["both"] for a in ("native", "spatial")]
    )
    / 384
)
panel(axes[0], switch, "Can the cue steer?", "Move and stay both correct")
panel(
    axes[1],
    d["32"]["original"]["both_end"]["means"],
    "Does the scene agree?",
    "Camera at memory address, step 32",
)
panel(
    axes[2],
    d["32"]["own"]["game_end"]["means"],
    "Is it the right place?",
    "Address at real game position, step 32",
)
fig.text(
    0.04,
    0.116,
    "Left    192 development situations per seed, same command and history, opposite movement cues.",
    fontsize=9.7,
    color="#42556B",
)
fig.text(
    0.04,
    0.066,
    "Middle    384 matched trajectories.      Right    128 independent trajectories per method, same commands and random draws.",
    fontsize=9.7,
    color="#42556B",
)
fig.savefig(OUT.parent / "control.png")
