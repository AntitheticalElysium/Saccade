"""Study readout. Values are episode paired. Counterfactual pairs are a different, development-only cohort."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .stats import ROOT

d = json.load(open(ROOT / "results.json"))
a = json.load(open(ROOT / "adaptation.json"))["280"]
c = ["#53657A", "#097F79", "#B75C22"]
ink = "#18293E"
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink}
)
fig = plt.figure(figsize=(11.6, 5.45), dpi=160, facecolor="white")
fig.text(0.048, 0.917, "Did the dreamed scene follow the move used by memory?", size=18, weight="bold")
fig.text(
    0.048,
    0.854,
    "Four ridge stores  /  280 updates per arm  /  two continuations of a shared pretrained lineage",
    size=11,
    color="#50627B",
)
axes = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=(1.8, 1)))
fig.subplots_adjust(left=0.082, right=0.98, top=0.675, bottom=0.215, wspace=0.16)
fig.legend(
    [Line2D([0], [0], color=color, lw=7) for color in c],
    ["Native AP1", "Learned spatial attention", "Native with visual correction"],
    frameon=False,
    ncol=3,
    loc="upper left",
    bbox_to_anchor=(0.04, 0.828),
    columnspacing=2.6,
)


def style(ax, title, desc):
    ax.text(0, 1.10, title, transform=ax.transAxes, size=12, weight="bold")
    ax.text(0, 1.015, desc, transform=ax.transAxes, size=9.5, color="#64748b")
    ax.set_ylim(0, 107)
    ax.set_axisbelow(True)
    ax.set_yticks(range(0, 101, 25), [str(p) + "%" for p in range(0, 101, 25)])
    ax.tick_params(axis="both", length=0, pad=6, colors="#52617a")
    ax.grid(axis="y", color="#E1E7EE", linewidth=0.8)
    for s in ax.spines.values():
        s.set_visible(False)


def bars(ax, x, v, width, fmt):
    ax.bar(x, v, width=width, color=c, zorder=2)
    for i, j in zip(x, v):
        ax.text(i, j + 2, fmt(j), ha="center", size=10, weight="bold")


style(
    axes[0], "Endpoint agreement on shared paths", "Both visual readouts must end at the committed position."
)
for i, h in enumerate(("15", "32")):
    bars(
        axes[0],
        i + np.array([-0.25, 0, 0.25]),
        np.array(d[h]["sample"]["both_end"]["means"]) * 100,
        0.222,
        lambda x: f"{x:.1f}",
    )
axes[0].set_xticks([0, 1], ["15 steps", "32 steps"])
style(axes[1], "Same history, opposite moves", "Both images must follow their own instruction.")
v = [a[k]["both_cues_correct"] for k in ("native", "spatial", "correction")]
bars(axes[1], np.array([-0.25, 0, 0.25]), np.array(v) * 100 / 384, 0.22, lambda x: f"{x:.1f}")
axes[1].set_xticks([0], ["Move and stay both correct"])
fig.text(
    0.048,
    0.094,
    "Left   64 games × 2 seeds × 3 sources of sampled movements.  Right   192 development cases × 2 seeds, with a confidence check.",
    color="#475974",
    size=9.6,
)
fig.text(
    0.048,
    0.047,
    "Agreement tests internal consistency. A consistent dream can still choose a different path from the real game.",
    color="#475974",
    size=9.6,
)
fig.savefig(ROOT.parent / "comparison.png")
