"""A schematic of the proposed flow. No trained result is implied."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ink = "#112f41"
green = "#00655a"
blue = "#24599c"
sub = "#48606f"
white = "#fcfaf6"
rust = "#a24322"
fig = plt.figure(figsize=(14, 9.2), facecolor=white)
a = fig.add_axes([0, 0, 1, 1], xlim=(0, 1400), ylim=(920, 0))
a.set_axis_off()


def text(x, y, label, s=12, c=ink, w=False):
    a.text(x, y, label, va="center", color=c, fontsize=s, fontweight="bold" if w else "normal")


def box(x, y, w, h, title, body, color=ink, bg="#edf1f2"):
    a.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=12", facecolor=bg, edgecolor="none")
    )
    text(x + 18, y + 26, title, 14, color, True)
    for j, r in enumerate(body):
        text(x + 18, y + 60 + 23 * j, r, 11.9)


def arrow(x, y, u, v, color=ink, style="-"):
    a.add_patch(
        FancyArrowPatch(
            (x, y),
            (u, v),
            shrinkA=0,
            shrinkB=0,
            color=color,
            arrowstyle="-|>",
            lw=2,
            mutation_scale=16,
            linestyle=style,
        )
    )


def line(xs, ys, c):
    a.plot(xs, ys, lw=2, color=c)


text(52, 42, "SACCADE    /    AP1    /    PROPOSED MEMORY", 11, green, True)
text(50, 90, "One observation, two ways to remember it", 24, ink, True)
text(52, 143, "AT THE TIME OF THE ENCOUNTER", 11, sub, True)
box(50, 169, 361, 124, "Sense and look", ["Coarse view, lighting and", "one selected sharp crop"])
box(
    473,
    169,
    448,
    124,
    "Preserve the observation",
    ["Bind the actual sensory inputs to the", "fixation, motion, time and source."],
    blue,
    "#e5eef9",
)
box(
    985,
    169,
    365,
    124,
    "Link the transition",
    ["Attach the executed action and", "its consequence when observed."],
)
arrow(416, 231, 466, 231)
arrow(980, 231, 927, 231)
arrow(696, 299, 696, 344, blue)
box(
    50,
    350,
    1300,
    109,
    "One ordered history of distinct encounters",
    ["A tree was here.    →    I saw the clearing.    →    A creature crossed it.    →    I left the area."],
    blue,
    "#e5eef9",
)
text(529, 501, "LATER, WHEN A QUESTION ARISES", 11, sub, True)
arrow(359, 465, 359, 548, green)
arrow(1040, 465, 1040, 548, blue)
box(
    50,
    556,
    620,
    142,
    "What is likely here now?",
    [
        "Match the requested place across past viewpoints.",
        "Process its sightings in order, judging each observation.",
        "The clearing can persist underneath the creature.",
    ],
    green,
    "#e1f1e9",
)
box(
    730,
    556,
    620,
    142,
    "What happened on an earlier visit?",
    [
        "Use the current context to ask about a particular event.",
        "Return its evidence or decline the match.",
        "Recover the tree, the action or the creature separately.",
    ],
    blue,
    "#e5eef9",
)
arrow(359, 704, 359, 744, green)
arrow(1040, 704, 1040, 744, blue)
text(50, 770, "Physical prediction", 14, green, True)
text(50, 802, "Four learned projections feed eight denoiser blocks.", 12)
text(730, 770, "Belief and gaze", 14, blue, True)
text(730, 802, "Later phases test how recall changes belief and the next look.", 12)
a.plot([50, 1350], [841, 841], lw=1, color="#bfcdd5")
text(
    50,
    875,
    "Phase 2 tests revision and event retention. Reading an encounter again adds no new observation to the history.",
    12,
    sub,
)
fig.savefig(Path(__file__).with_name("flow.png"), dpi=145, facecolor=white)
