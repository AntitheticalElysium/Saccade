"""Conceptual architecture for review. No fitted system is represented."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

paper = "#fbfaf6"
ink = "#112f41"
teal = "#006858"
blue = "#225595"
rust = "#964621"
sub = "#496373"
fig = plt.figure(figsize=(14, 8.1), facecolor=paper)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(810, 0))
ax.set_axis_off()


def label(x, y, s, sz=13, c=ink, bold=False, ha="left"):
    ax.text(x, y, s, fontsize=sz, color=c, fontweight="bold" if bold else "normal", va="center", ha=ha)


def block(x, y, w, h, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1,rounding_size=12", facecolor=color, edgecolor="none"
        )
    )


def arrow(x, y, u, v, c):
    ax.add_patch(
        FancyArrowPatch(
            (x, y), (u, v), shrinkA=0, shrinkB=0, lw=2, mutation_scale=16, color=c, arrowstyle="-|>"
        )
    )


def line(x, y, u, v, c):
    ax.plot([x, u], [y, v], lw=1.5, color=c)


label(52, 44, "SACCADE    /    DESIGN PROPOSAL", 11, teal, True)
label(50, 95, "One experience can answer different questions", 24, ink, True)
label(
    52,
    143,
    "An example from the same encounter history, with questions expressed in words for clarity.",
    13,
    sub,
)
block(50, 196, 501, 401, "#e4edf8")
label(75, 233, "Shared history", 19, blue, True)
label(75, 273, "Each entry preserves what was acquired.", 12, ink)
for j, (t, s) in enumerate(
    [
        ("Earlier", "A tree was here."),
        ("After acting", "I saw grass and gained wood."),
        ("Later", "A creature crossed the clearing."),
    ]
):
    y = 330 + 62 * j
    label(76, y, t, 11.8, blue, True)
    label(210, y, s, 12, ink)
line(75, 501, 525, 501, "#bdcfe0")
label(76, 538, "Learned features can be rebuilt.", 12.5, ink, True)
label(76, 568, "The observation and its source stay linked.", 12, sub)
label(661, 299, "Request", 12, teal, True, "center")
arrow(756, 326, 571, 326, teal)
arrow(571, 447, 756, 447, blue)
label(661, 476, "Evidence", 12, blue, True, "center")
for j, (title, role) in enumerate(
    [
        ("Denoiser", "What should be visible when I return?"),
        ("Mamba", "What does that encounter mean for danger?"),
        ("Eye", "Which uncertain detail is worth inspecting?"),
        ("Motor tokens", "Which past action helped in this situation?"),
    ]
):
    y = 196 + j * 104
    block(776, y, 574, 89, "#e2f1ec")
    label(798, y + 26, title, 14, teal, True)
    label(798, y + 58, role, 12.3)
line(1062, 607, 1062, 643, sub)
line(1062, 643, 300, 643, sub)
arrow(300, 643, 300, 607, sub)
label(700, 679, "A look or action changes what the agent observes next.", 13, sub, True, "center")
line(50, 721, 1350, 721, "#c7d3d4")
label(
    50,
    759,
    "A recollection is not a new sighting. Imagined continuations stay in a private branch.",
    12.7,
    rust,
    True,
)
fig.savefig(Path(__file__).with_name("flow.png"), dpi=136, facecolor=paper)
