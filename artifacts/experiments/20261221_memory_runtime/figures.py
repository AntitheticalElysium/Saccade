"""Compact decision figures from the archived paired estimates."""

from pathlib import Path
import json, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
navy = "#1d3148"
blue = "#32619d"
teal = "#007967"
red = "#aa4739"
soft = "#eef3f7"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.labelcolor": navy,
    }
)


def read(name):
    return json.loads((root / (name + ".json")).read_text())


def style(a, title):
    a.grid(axis="x", zorder=0, color="#d6dee7", linewidth=0.75)
    a.set_facecolor(soft)
    a.set_axisbelow(True)
    for s in a.spines.values():
        s.set_visible(False)
    a.tick_params(length=0, pad=6)
    a.set_title(title, loc="left", fontsize=13, color=navy, weight="bold", pad=14)


def dots(a, est, names, colors, scale=100):
    for i, (e, c) in enumerate(zip(est, colors)):
        x = e.get("mean", e.get("value", e.get("delta"))) * scale
        lo, hi = np.array(e["ci"]) * scale
        a.plot([lo, hi], [i, i], lw=2.3, color=c, solid_capstyle="round", zorder=1)
        a.scatter(x, i, c=c, s=93, zorder=3, edgecolors="white", linewidth=1.4)
        a.text(
            1.03,
            i,
            f"{x:+.2f}".replace("-", "−"),
            color=c,
            va="center",
            weight="bold",
            transform=a.get_yaxis_transform(),
        )
    a.set_yticks(range(len(names)), names)
    a.set_ylim(len(names) - 0.4, -0.6)
    a.axvline(0, c=navy, alpha=0.4, lw=1)


def time():
    fig = plt.figure(figsize=(13, 5.7))
    fig.text(0.04, 0.90, "Which reader needs time?", size=21, weight="bold")
    fig.text(
        0.04,
        0.826,
        "For a remembered situation, the timing code added little. For a place that changed, age mattered even with order intact.",
        size=11,
    )
    a = fig.add_axes([0.059, 0.245, 0.378, 0.415])
    style(a, "Overlapping time fields")
    t = np.geomspace(1, 5000, 500)
    c = np.linspace(0, np.log(5000), 16)
    for i, mean in enumerate(c):
        yy = np.exp(-0.5 * ((np.log(t) - mean) / (1.15 * c[1])) ** 2)
        a.plot(t, yy, c=teal, alpha=0.92 if i % 3 == 0 else 0.28, lw=1.8)
    a.set_xscale("log")
    a.set_xticks([1, 10, 100, 1000, 5000], ["1", "10", "100", "1,000", "5,000"])
    a.set_xlim(1, 5000)
    a.set_ylim(0, 1.05)
    a.set_yticks([0, 0.5, 1])
    a.set_xlabel("Elapsed observations (log scale)", labelpad=9)
    b = fig.add_axes([0.616, 0.245, 0.29, 0.415])
    style(b, "Mamba forecast gain")
    names = ["Remove age", "Refit slope", "Time fields", "Relative phases"]
    z = read("time_scores")["repeat"]
    dots(
        b,
        [z[k + "-over-native"]["all"] for k in ["none", "log", "fields", "phase"]],
        names,
        [navy, navy, teal, blue],
        1e6,
    )
    b.set_xlabel("Millionths of a nat per observation", labelpad=9)
    b.set_xlim(-16, 62)
    fig.text(
        0.04,
        0.074,
        "Right panel uses 48 roots × four conditions. Positive favors the alternative. Lines are 95% paired intervals over maps.",
        fontsize=10,
    )
    fig.savefig(root / "time.png", dpi=136)
    plt.close(fig)


def writer():
    fig = plt.figure(figsize=(13, 5.6))
    fig.text(0.04, 0.915, "One-pass writing after matched adaptation", size=20, weight="bold")
    fig.text(
        0.04,
        0.838,
        "Each model learned for 411 updates from the joint checkpoint. Full histories were replayed at the normal context noise level.",
        fontsize=11,
    )
    a = fig.add_axes([0.158, 0.275, 0.261, 0.386])
    style(a, "Terrain accuracy")
    z = read("adapted")["ramp_scored-vs-reference_independent"]
    dots(
        a,
        [z[k]["difference"] for k in ["change", "occluded", "stable"]],
        ["Changed places", "After obstruction", "Stable places"],
        [teal, navy, navy],
    )
    a.set_xlim(-0.75, 1.9)
    a.set_xlabel("Difference in points   →   higher is better", labelpad=9)
    b = fig.add_axes([0.666, 0.275, 0.239, 0.386])
    style(b, "Ordinary frame error")
    y = read("trace")["extra"]
    dots(
        b,
        [z["ordinary"]["difference"], y["intact-vs-reference"]],
        ["Original 192", "Additional 3,072"],
        [red, teal],
    )
    b.axvline(1, ls="--", color=red, alpha=0.55)
    b.set_xlim(-0.86, 5.86)
    b.set_xlabel("←   lower is better   (percent)", labelpad=9)
    fig.text(
        0.04,
        0.075,
        "One pass vs isolated writing. Lines show 95% paired intervals over 96 worlds. The dashed line marks the 1% error warning.",
        size=10,
    )
    fig.savefig(root / "writing.png", dpi=136)
    plt.close(fig)


if __name__ == "__main__":
    time()
    writer()
