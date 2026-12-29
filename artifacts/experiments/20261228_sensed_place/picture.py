"""Summarize the causal sensor boundary and what the fixed replay measured."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

H = Path(__file__).resolve().parent
INK = "#16314A"
MUTE = "#4C6277"
BG = "#F7F9FA"
TEAL = "#006E62"
BLUE = "#375798"
RED = "#A14F2D"
EDGE = "#CDDBE1"


def create():
    scores = json.loads((H / "evidence.json").read_text())["dev"]
    f = plt.figure(figsize=(14, 8.9), facecolor=BG)

    def text(x, y, t, size=10, color=INK, **extra):
        return f.text(x, y, t, fontsize=size, color=color, **extra)

    text(
        0.05,
        0.940,
        "SACCADE    /    AP1.6          •          MEMORY MAZE    /    96 HELD-OUT WORLDS",
        11,
        TEAL,
        weight="bold",
    )
    text(0.05, 0.865, "What a camera can teach itself", 26, weight="bold")
    text(
        0.05,
        0.816,
        "One motion must explain how many surfaces move. An image can correct its filing, then help predict later views.",
        11.4,
        MUTE,
    )
    stages = [
        ("Advance", "Measured step or\ncommand prior"),
        ("Predict", "The view from the\nexpected pose"),
        ("Observe", "Actual view,\nincluding parallax"),
        ("Revise", "Check landmarks\nagainst memory"),
        ("Remember", "File the sighting with\nits estimated pose"),
    ]
    for i, (name, desc) in enumerate(stages):
        x = 0.05 + i * 0.185
        box = FancyBboxPatch(
            (x, 0.665),
            0.160,
            0.113,
            boxstyle="round,pad=0.004,rounding_size=.008",
            transform=f.transFigure,
            facecolor="#E4EBF7" if i < 2 else "#E0F1EE",
            edgecolor="none",
        )
        f.patches.append(box)
        text(x + 0.080, 0.742, name, 11, BLUE if i < 2 else TEAL, weight="bold", ha="center")
        text(x + 0.080, 0.688, desc, 9.9, INK, ha="center", linespacing=1.3)
        if i != 4:
            f.patches.append(
                FancyArrowPatch(
                    (x + 0.164, 0.72),
                    (x + 0.181, 0.72),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    lw=1.2,
                    color=MUTE,
                    transform=f.transFigure,
                )
            )
    text(
        0.05, 0.608, "Local depth improves before the agent can reliably return to a place", 15, weight="bold"
    )
    text(
        0.05,
        0.57,
        "Matched two-frame fits on the same 96 training mazes. All variants infer depth from the same coarse RGB view.",
        10.2,
        MUTE,
    )
    order = ["video", "action", "both", "noisy", "instrument"]
    names = ["Video alone", "Commands¹", "Video + commands", "Noisy steps", "Exact steps²"]
    y = np.arange(len(names))

    def table(x, nm, header, unit, limit, divide, fmt):
        text(x, 0.502, header, 11, weight="bold")
        text(x, 0.47, unit, 9.2, MUTE)
        a = f.add_axes([x, 0.218, 0.196, 0.238], facecolor=BG)
        q = np.array([scores[n][nm] for n in order]) / divide
        for j, v in enumerate(q):
            c = TEAL if j >= 3 else BLUE
            a.barh(j, v[0], height=0.45, color=c)
            a.plot(v[1:], [j, j], color="#182F43", lw=1.3, solid_capstyle="round")
            a.text(
                v[2] + 0.04 * limit,
                j,
                fmt.format(v[0]),
                ha="left",
                va="center",
                color=c,
                fontsize=9.8,
                weight="bold",
            )
        a.set(ylim=(4.5, -0.5), xlim=(0, limit * 1.31))
        a.set_yticks(y, names if nm == "range" else [""] * len(y))
        for side in a.spines.values():
            side.set_visible(False)
        a.tick_params(axis="both", colors=MUTE, labelsize=9.7, length=0, pad=6)
        a.set_xticks([0, limit / 2, limit], labels=["0", f"{limit / 2:g}", f"{limit:g}"])
        a.set_axisbelow(True)
        a.grid(axis="x", color=EDGE, lw=0.8)

    table(0.185, "range", "Estimated depth", "Within a factor of 1.25 (%)", 100, 0.01, "{:.1f}")
    table(
        0.462, "position64", "Drift after 64 steps", "Position error (m, lower is better)", 5, 1.0, "{:.2f}"
    )
    table(
        0.735, "nearest", "Old evidence in the right cell", "Newest eligible sample (%)", 100, 0.01, "{:.1f}"
    )
    text(
        0.05,
        0.143,
        "Intervals resample whole mazes. For scoring alone, unanchored fits share one scale per model across all test mazes.",
        9.7,
        MUTE,
    )
    text(
        0.05,
        0.105,
        "¹ Commands alone estimate movement in this control.  ² Exact short steps are a simulator-sensor ceiling. Neither uses a depth label.",
        9.7,
        MUTE,
    )
    text(
        0.05,
        0.048,
        "Address score before the new image arrives, on 9,944 old surface returns with usable prior evidence. Rendering quality requires a separate test.",
        9.6,
        TEAL,
        weight="bold",
    )
    f.savefig(H / "camera.png", dpi=153, facecolor=BG)
    plt.close(f)


if __name__ == "__main__":
    create()
