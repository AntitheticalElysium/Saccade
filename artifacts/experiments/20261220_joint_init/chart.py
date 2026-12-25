"""Two independently scored parts of an encounter. Values are from archived, fixed AP1 tapes."""

from pathlib import Path
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent


def read(s):
    return json.loads((root / f"{s}.json").read_text())


ink = "#162D39"
muted = "#4E6973"
gray = "#81959F"
teal = "#007965"
orange = "#C66020"
f = plt.figure(figsize=(12, 6.65), dpi=150, facecolor="#FBFCFC")


def txt(x, y, s, z=12, c=ink, w="normal", ha="left"):
    f.text(x, y, s, fontsize=z, ha=ha, va="center", color=c, weight=w)


def graph(x, span, lo, hi, ticks):
    ax = f.add_axes([x, 0.195, span, 0.465], facecolor="none")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.57, 2.57)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_xticks(ticks, [f"{v}%" for v in ticks])
    ax.tick_params(length=0, colors=muted, labelsize=10, pad=7)
    ax.grid(axis="x", color="#DFE8E8", lw=1)
    return ax


def plot(ax, i, metric, color, highlight=False):
    x, low, high = np.array(metric) * 100
    ax.plot([low, high], [i, i], lw=2.5, c=color, solid_capstyle="round", zorder=3)
    ax.scatter([x], [i], s=50, color=color, edgecolor="white", linewidth=0.8, zorder=4)
    ax.text(
        high + ax.get_xlim()[1] * 0.024,
        i,
        f"{x:.1f}",
        c=color,
        ha="left",
        va="center",
        size=10,
        weight="bold" if highlight else "normal",
    )


txt(0.046, 0.92, "Finding an encounter and reading its evidence", 22, ink, "bold")
txt(
    0.047,
    0.865,
    "752 cross-life questions   /   48 contributing worlds   /   95% intervals by world",
    11,
    muted,
)
txt(0.047, 0.753, "1    Which event ranks first?", 14, ink, "bold")
txt(0.047, 0.706, "Useful earlier example, added score alone", 11, muted)
txt(0.534, 0.753, "2    What changed in that event?", 14, ink, "bold")
txt(0.534, 0.706, "Exact increment with the right event supplied", 11, muted)
left = graph(0.164, 0.315, -1, 47, [0, 10, 20, 30, 40])
right = graph(0.659, 0.318, 0, 116, [0, 25, 50, 75, 100])
for i, (src, label) in enumerate([("belief", "Mamba"), ("eye", "Eye"), ("physical", "Spatial")]):
    y = 2 - i
    left.text(-3.6, y, label, ha="right", va="center", color=ink, size=12, weight="bold")
    for shift, color, arm in [(0.145, teal, "copy"), (-0.145, gray, "independent")]:
        plot(left, y + shift, read("address_" + arm)["arrival_" + src]["first_valid_event"], color, shift > 0)
for i, (key, label) in enumerate(
    [("V", "Trained value"), ("same_change", "View change"), ("same_innovation", "Forecast error")]
):
    y = 2 - i
    right.text(-5.2, y, label, ha="right", va="center", color=ink, size=11, weight="bold")
    for shift, color, arm in [(0.145, teal, "belief"), (-0.145, orange, "eye")]:
        plot(right, y + shift, read("values_copy")[arm + "_" + key], color, True)


def label(x, c, s):
    txt(x, 0.109, "●", 11, c)
    txt(x + 0.018, 0.109, s, 10, muted)


label(0.052, teal, "Copied initialization")
label(0.25, gray, "Independent")
label(0.545, teal, "Mamba · 256 channels")
label(0.766, orange, "Eye · 64 channels")
txt(
    0.047,
    0.042,
    "Fixed AP1 histories after the command. Left excludes all other scores and spatial filtering. Right uses fresh diagnostic decoders.",
    9,
    muted,
)
f.savefig(root / "two_questions.png", dpi=150)
