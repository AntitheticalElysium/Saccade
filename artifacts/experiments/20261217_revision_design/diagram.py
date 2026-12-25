"""The proposed dependency graph. This image contains no measurements."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

bg = "#faf9f4"
navy = "#122d41"
grey = "#4a6173"
teal = "#00685f"
blue = "#305c9c"
rust = "#9f4124"
fig = plt.figure(figsize=(14, 8.65), facecolor=bg)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(865, 0))
ax.set_axis_off()


def label(x, y, title, size, col=navy, bold=False):
    ax.text(
        x, y, title, color=col, fontsize=size, fontweight="bold" if bold else "normal", ha="left", va="center"
    )


def block(x, y, w, h, head, body, fg=navy, fill="#eef1f1"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=.5,rounding_size=11", facecolor=fill, edgecolor="none"
        )
    )
    label(x + 20, y + 32, head, 14, fg, True)
    for i, row in enumerate(body):
        label(x + 20, y + 68 + i * 25, row, 11.7, navy)


def arrow(x, y, x2, y2, c):
    ax.add_patch(
        FancyArrowPatch(
            (x, y), (x2, y2), color=c, arrowstyle="-|>", lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=16
        )
    )


label(53, 44, "SACCADE    /    AP1    /    PROPOSED PHASE 2", 11, teal, True)
label(50, 97, "Remember the encounter. Revise the expectation.", 25, navy, True)
label(
    52,
    145,
    "The same observation can matter to the agent even when it tells us little about the ground behind it.",
    14,
    grey,
)
block(
    50,
    198,
    349,
    150,
    "Observed transition",
    ["Periphery, one sharp glimpse,", "sensed pose and uncertainty,", "previous command and outcome"],
)
block(
    460,
    198,
    444,
    150,
    "One time-ordered encounter",
    [
        "Preserve what was sensed and where.",
        "Bind what happened only after it occurs.",
        "Keep the source and the episode distinct.",
    ],
    blue,
    "#e4ebf8",
)
block(
    964,
    198,
    385,
    150,
    "What happened here?",
    [
        "Query by place, content and context.",
        "Return a specific experience,",
        "competing evidence or no match.",
    ],
    blue,
    "#e4ebf8",
)
arrow(403, 273, 454, 273, navy)
arrow(908, 273, 958, 273, blue)
arrow(682, 353, 682, 417, teal)
label(700, 385, "One update per observation", 11, teal, True)
block(
    50,
    424,
    349,
    167,
    "Previous estimate",
    [
        "Aligned prediction for this place,",
        "past support and uncertainty.",
        "Unrelated places retain their state.",
    ],
    teal,
    "#e0efea",
)
block(
    460,
    424,
    444,
    167,
    "How much should change?",
    [
        "Learn from later prediction which part",
        "of the new evidence belongs here.",
        "Keep uncertainty when the view is poor.",
    ],
    teal,
    "#e0efea",
)
block(
    964,
    424,
    385,
    167,
    "What is here now?",
    ["Read the revised estimate from", "any matched viewpoint. Allow", "uncertainty and an empty read."],
    teal,
    "#e0efea",
)
arrow(403, 506, 454, 506, teal)
arrow(908, 506, 958, 506, teal)
ax.plot([51, 1345], [641, 641], color="#cbd5d6", lw=1)
label(52, 683, "Example", 12, rust, True)
label(222, 683, "The agent saw a tree, cut it down, then saw a creature cross the clearing.", 13, navy, True)
label(52, 727, "Current answer", 12, teal, True)
label(
    222,
    727,
    "Grass likely remains under the creature. The creature matters for the immediate forecast.",
    12.4,
)
label(52, 766, "Past evidence", 12, blue, True)
label(222, 766, "All three encounters remain available, including the tree and the blocked sighting.", 12.4)
label(
    52,
    825,
    "Only real observations enter factual memory. A recalled event cannot become a new observation by being read again.",
    11.9,
    grey,
)
fig.savefig(Path(__file__).with_name("design.png"), dpi=145, facecolor=bg)
