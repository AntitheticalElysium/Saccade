"""Explanatory example of three compatible mechanisms, no trained performance implied."""

from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ink = "#142e41"
sub = "#456172"
green = "#006f62"
blue = "#245791"
rust = "#974311"
paper = "#fcfbf6"
f = plt.figure(figsize=(14, 8.7), facecolor=paper)
a = f.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(870, 0))
a.set_axis_off()


def tx(x, y, s, sz=13, c=ink, w=False, ha="left"):
    a.text(x, y, s, fontsize=sz, color=c, va="center", ha=ha, fontweight="bold" if w else "normal")


def box(x, y, w, h, bg):
    a.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.15,rounding_size=12", facecolor=bg, edgecolor="none")
    )


def arr(x, x1, y, c):
    a.add_patch(
        FancyArrowPatch(
            (x, y), (x1, y), shrinkA=0, shrinkB=0, color=c, arrowstyle="-|>", lw=1.65, mutation_scale=15
        )
    )


tx(51, 43, "SACCADE    /    ASSOCIATIVE MEMORY    /    ILLUSTRATIVE EXAMPLE", 11, green, True)
tx(49, 95, "When does the connection form?", 25, ink, True)
tx(52, 143, "The agent has two experiences. It has never seen the fork and the water together.", 14, sub)
for x, k, t in [
    (52, "FIRST VISIT", "A fork leads to a footbridge."),
    (719, "SECOND VISIT", "The footbridge leads to water."),
]:
    box(x, 182, 628, 104, "#e9eff6")
    tx(x + 22, 211, k, 11, blue, True)
    tx(x + 22, 250, t, 16.4, ink, True)
tx(52, 329, "THREE WAYS TO INFER WHERE THE WATER IS", 11, sub, True)
for j, (title, left, middle, right, c, bg) in enumerate(
    [
        (
            "While observing",
            "I see the bridge.",
            "The fork comes to mind.",
            "The new memory can also be\nfound using the fork as a cue.",
            green,
            "#e0f0ea",
        ),
        (
            "Between visits",
            "I revisit the memories.",
            "Both share the bridge.",
            "Learning can strengthen\nthe route association.",
            blue,
            "#e6edf8",
        ),
        (
            "When recalling",
            "I reach the fork.",
            "I recall the bridge.",
            "The bridge becomes a new\ncue for recalling the water.",
            rust,
            "#f7ebdf",
        ),
    ]
):
    y = 360 + j * 122
    box(52, y, 1295, 104, bg)
    tx(74, y + 51, title, 13, c, True)
    tx(290, y + 51, left, 12.6)
    arr(509, 554, y + 51, c)
    tx(580, y + 51, middle, 12.6)
    arr(835, 880, y + 51, c)
    tx(909, y + 51, right, 12.6)
a.plot([52, 1348], [755, 755], lw=1, color="#cdd4d6")
tx(
    52,
    796,
    "All three can support the same answer. They differ in when the earlier experience must be available.",
    13,
    ink,
    True,
)
tx(52, 836, "The route is inferred. The two original experiences remain distinct.", 12.5, sub)
f.savefig(Path(__file__).with_name("flow.png"), dpi=144, facecolor=paper)
