"""Graphs of actual measured contrasts, on common outcome and joint-forecast scales."""

from pathlib import Path
import json, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent


def get(k):
    return json.loads((R / (k + ".json")).read_text())


ink = "#142b42"
teal = "#087461"
red = "#ad4234"
grey = "#5a6e7f"
blue = "#3f59a5"
line = "#e0e8ec"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "xtick.color": grey,
        "ytick.color": ink,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
    }
)


def plot():
    q = get("balance")["prospective"]
    f = plt.figure(figsize=(11.8, 6.1), facecolor="white")
    f.text(0.045, 0.91, "Independent rule variation fixed the clock-only regression", weight="bold", size=17)
    f.text(
        0.045,
        0.852,
        "Extra predictive value of reading Mamba’s stored experience, measured on 24 fresh maps under four rule combinations.",
        size=10.8,
        color=grey,
    )
    f.text(0.045, 0.775, "Rules at evaluation", weight="bold", size=11)
    f.text(
        0.277, 0.775, "Gain in reward and continuation log score, nats per transition", weight="bold", size=11
    )
    a = f.add_axes([0.277, 0.232, 0.672, 0.491])
    a.set_xlim(-0.072, 0.025)
    a.set_ylim(3.62, -0.65)
    a.set_yticks([])
    a.set_xticks([-0.06, -0.04, -0.02, 0.0, 0.02])
    a.tick_params(length=0, pad=8, labelsize=10)
    a.axvline(0, color=grey, lw=1.0)
    a.grid(axis="x", color=line, lw=0.8)
    a.set_axisbelow(True)
    for j, (key, label) in enumerate(
        [
            ("standard", "Standard"),
            ("clocks", "Changed clocks only"),
            ("damage", "Changed damage only"),
            ("both", "Both changed"),
        ]
    ):
        f.text(0.045, 0.232 + 0.491 * (3.62 - j) / 4.27, label, va="center", size=11)
        for arm, offset, color in [
            ("percept+latent_oldgain", -0.16, red),
            ("percept+latent_newgain", 0.16, teal),
        ]:
            v = q[arm][key]
            x = v["mean"]
            lo, hi = v["ci"]
            y = j + offset
            a.plot([lo, hi], [y, y], color=color, lw=2.3, solid_capstyle="round")
            a.scatter([x], [y], color=color, s=57, edgecolors="white", lw=0.7, zorder=3)
            a.text(hi + 0.001, y, f"{x:+.4f}", va="center", ha="left", size=9.2, color=color, weight="bold")
        if j < 3:
            a.axhline(j + 0.5, color=line, lw=0.65)
    f.text(0.047, 0.114, "●  Original training mix", color=red, weight="bold", size=10.5)
    f.text(
        0.282,
        0.114,
        "●  Clock and damage settings varied independently",
        color=teal,
        weight="bold",
        size=10.5,
    )
    f.text(
        0.046,
        0.048,
        "Compared with equally trained no-history controls. Bars are 97.5% paired intervals over maps. Each point averages three fits.",
        size=9.5,
        color=grey,
    )
    f.savefig(R / "paired.png", dpi=132)
    plt.close(f)


def roles():
    q = get("screen")["metrics"]
    f = plt.figure(figsize=(12.2, 6.35), facecolor="white")
    f.text(0.041, 0.905, "Which part of the memory mattered?", weight="bold", size=19)
    f.text(
        0.041,
        0.846,
        "Same pre-action access point, same recurrent consumer and training cases. Less loss is better.",
        size=11,
        color=grey,
    )
    items = [
        ("legacy", "Original mixed reader"),
        ("legacy+only", "Original, reward bin alone"),
        ("percept+scalar", "Scalar reward and termination"),
        ("percept+latent", "Learned successor code"),
        ("percept+softmax", "Outcome bins, explicit softmax"),
        ("percept+pooled", "Outcome bins, pooled"),
        ("percept", "Outcome bins, associative"),
    ]
    a = f.add_axes([0.32, 0.194, 0.605, 0.55])
    a.set_xlim(0.120, 0.164)
    a.set_ylim(len(items) - 0.5, -0.5)
    a.set_yticks(range(len(items)), [s[1] for s in items], size=10.7)
    a.set_xticks([0.12, 0.13, 0.14, 0.15, 0.16])
    a.tick_params(length=0, pad=7)
    a.grid(axis="y", color=line, lw=0.7)
    a.set_axisbelow(True)
    base = -q["percept+none"]["joint"]["all"]["mean"]
    a.axvline(base, color=ink, ls="--", lw=1.1)
    a.text(base, -0.76, "No history", ha="center", size=10)
    for j, (key, label) in enumerate(items):
        loss = -q[key]["joint"]["all"]["mean"]
        color = teal if loss < base else red
        a.plot([base, loss], [j, j], lw=2.2, color=color)
        a.scatter(loss, j, color=color, s=57, edgecolors="white", lw=0.8, zorder=3)
        a.text(
            loss + (0.00075 if loss >= base else -0.00075),
            j,
            f"{loss:.4f}",
            color=color,
            weight="bold",
            ha="left" if loss >= base else "right",
            va="center",
            size=10,
        )
    f.text(
        0.045,
        0.092,
        "Reward and continuation loss per step on 480,000 held-out transitions. One matched fit per variant. The original module was refitted.",
        color=grey,
        size=9.7,
    )
    f.text(
        0.045,
        0.047,
        "The categorical and successor readers were subsequently repeated across three fits and tested on new rule combinations.",
        color=grey,
        size=9.7,
    )
    f.savefig(R / "readers.png", dpi=132)


if __name__ == "__main__":
    plot()
    roles()
