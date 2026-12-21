"""Show direct estimates and paired uncertainty, including the predeclared adjacent-shift null."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent
navy = "#172f49"
grey = "#506779"
teal = "#007966"
blue = "#315fa0"
orange = "#ae4939"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": navy,
        "xtick.color": grey,
        "ytick.color": navy,
        "axes.labelcolor": grey,
    }
)


def get(name):
    return json.loads((R / (name + ".json")).read_text())


def fmt(v):
    return f"{v:+.2f}".replace("-", "−")


def panel(a, labels, numbers, colors, ticks, lim, title, subtitle, unit, digits=2):
    a.set_facecolor("#f4f7f9")
    a.grid(axis="x", color="#d6dee5", zorder=0, linewidth=0.8)
    a.set_axisbelow(True)
    for i, (d, c) in enumerate(zip(numbers, colors)):
        v = d["value"]
        l, r = d["ci"]
        a.plot([l, r], [i] * 2, color=c, linewidth=2, solid_capstyle="round")
        a.scatter([v], [i], s=90, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        a.text(
            1.03,
            i,
            f"{v:.{digits}f}",
            ha="left",
            va="center",
            transform=a.get_yaxis_transform(),
            color=c,
            weight="bold",
        )
    a.set_yticks(range(len(labels)), labels)
    a.tick_params(axis="both", length=0, pad=8)
    a.set_xticks(ticks)
    a.set_xlim(lim)
    a.set_ylim(len(labels) - 0.35, -0.65)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlabel(unit, labelpad=9)
    a.text(0, 1.23, title, transform=a.transAxes, fontsize=14, fontweight="bold")
    a.text(0, 1.095, subtitle, transform=a.transAxes, fontsize=10, color=grey)


def scale(x, s):
    return dict(value=x["value"] * s, ci=np.array(x["ci"]) * s)


def plot():
    f = get("forecast")
    v = get("visual")
    fig = plt.figure(figsize=(13, 6.2), facecolor="white")
    fig.text(0.045, 0.915, "One experience history, two learned uses", fontsize=21, fontweight="bold")
    fig.text(
        0.045,
        0.852,
        "Joint training kept both single-reader gains. Withholding the other reader tests how much each one contributes.",
        fontsize=11,
        color=grey,
    )
    labels = ["Both readers", "Spatial only", "Belief only", "Softmax only¹", "Outcome code²"]
    arms = ["joint", "space", "belief", "soft", "scaffold"]
    colors = [teal, navy, navy, blue, blue]
    panel(
        fig.add_axes([0.151, 0.305, 0.285, 0.395]),
        labels,
        [scale(v[k]["change"]["accuracy"], 100) for k in arms],
        colors,
        [40, 50, 60, 70, 80],
        (30, 91),
        "Changed terrain",
        "576 places across 96 worlds",
        "Correct terrain (%)   →   higher is better",
        1,
    )
    panel(
        fig.add_axes([0.632, 0.305, 0.28, 0.395]),
        labels,
        [scale(f[k]["joint"]["all"], 1000) for k in arms],
        colors,
        [135, 140, 145, 150, 155, 160],
        (132, 164),
        "Reward and survival",
        "24 new maps under four conditions",
        "←   lower loss is better (millinats per step)",
        1,
    )
    fig.text(
        0.045,
        0.145,
        "¹ Both readers, with only softmax in the spatial read.      ² Both readers, with the additional observed outcome code.",
        color=grey,
    )
    fig.text(
        0.045,
        0.082,
        "Lines show 95% intervals over worlds or map roots. The paired comparisons use the same test histories in every arm.",
        color=grey,
    )
    fig.savefig(R / "joint.png", dpi=152)
    plt.close(fig)


def follow():
    r = get("replication")
    f = plt.figure(figsize=(10, 6.3), facecolor="white")
    f.text(0.05, 0.91, "How precisely does Mamba need the past?", size=19, weight="bold")
    f.text(
        0.05,
        0.851,
        "Later predictions made after changing the evidence available from earlier lives. The weights stay fixed.",
        color=grey,
    )
    a = f.add_axes([0.34, 0.225, 0.51, 0.455])
    keys = ["wrong", "lag8", "lag32", "permuted", "uniform_old", "cut"]
    labels = [
        "Shift by one step",
        "Shift by eight steps",
        "Shift by 32 steps",
        "Shuffle within each life",
        "Give old entries equal weight",
        "Remove earlier lives",
    ]
    d = [scale(r[k]["overall"], 1000) for k in keys]
    mx = max(max(x["ci"]) for x in d)
    panel(
        a,
        labels,
        d,
        [orange, *([blue] * 2), teal, teal, navy],
        np.arange(0, mx + 0.1, max(1, round(mx / 5))),
        (-0.3, mx * 1.08),
        "Cost of each intervention",
        "48 additional maps × four environments",
        "Increase in joint loss (millinats per step)",
        3,
    )
    a.axvline(0, color="#93a3ac", lw=1, zorder=1)
    f.text(
        0.05,
        0.055,
        "A positive cost favors intact memory. The intervals use 10,000 paired resamples of whole maps.",
        color=grey,
    )
    f.savefig(R / "binding.png", dpi=148)
    plt.close(f)


if __name__ == "__main__":
    plot()
    if (R / "replication.json").exists():
        follow()
