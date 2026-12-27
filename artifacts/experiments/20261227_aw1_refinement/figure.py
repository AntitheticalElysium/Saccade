"""Paired outcomes only. Run after both first-choice motor fits and the live exchange."""

from pathlib import Path
import sys, json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

H = Path(__file__).resolve().parent
NAVY = "#16324E"
MUTED = "#526980"
LINE = "#CAD7DD"
BG = "#F5F7FA"
TEAL = "#00786C"
SKY = "#E0EEF8"
LIGHT = "#D7EEE9"
COBALT = "#365C94"
GOLD = "#B06024"
GLOW = "#FAEAD6"


def read(name):
    return json.loads((H / (name + ".json")).read_text())


def draw(starts=256, worlds=144, episodes=256):
    o = read(f"pooled_{worlds}_8_decisions")
    t = o["groups"]["all"]
    r = read(f"pooled_live_matched_{starts}")
    gaze = read(f"pooled_live_feedback_{starts}")
    assay = read(f"pooled_gaze_{episodes}")
    yoke = read(f"pooled_exchange_{starts}")
    assert r["tags"] == gaze["tags"] == yoke["agents"] == assay["agents"]
    assert len(r["tags"]) == len(o["file"]) == 2 and t["worlds"] == worlds
    price = [read(q + "_timing")["means"] for q in r["tags"]]
    assert r["n"] == gaze["n"] == starts and assay["episodes"] == episodes
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.color": MUTED,
            "ytick.color": NAVY,
            "text.color": NAVY,
        }
    )
    fig = plt.figure(figsize=(13.4, 9.8), dpi=168, facecolor=BG)

    def text(x, y, s, fs=10, c=NAVY, w="normal", ha="left"):
        return fig.text(x, y, s, ha=ha, va="center", color=c, fontsize=fs, weight=w)

    def line(a, b, y):
        fig.add_artist(plt.Line2D([a, b], [y, y], transform=fig.transFigure, lw=0.8, c=LINE))

    def box(x, y, w, txt, fill, ink):
        fig.add_artist(
            FancyBboxPatch(
                (x, y - 0.019),
                w,
                0.038,
                boxstyle="round,pad=0.002,rounding_size=0.005",
                lw=0,
                facecolor=fill,
                transform=fig.transFigure,
            )
        )
        text(x + w / 2, y, txt, 9, ink, "bold", "center")

    text(
        0.05,
        0.958,
        "SACCADE     /     CRAFTAX CLASSIC      ·      AW1     /     TWO POLICY INITIALIZATIONS",
        10,
        TEAL,
        "bold",
    )
    text(0.05, 0.907, "What does the motor keep after a look?", 23, NAVY, "bold")
    text(
        0.05,
        0.859,
        f"One pretrained world. Each policy learned from the same commands. Tests use {t['n']:,} decisions on {worlds} maps and {starts} fresh games.",
        10.6,
        MUTED,
    )
    for x, s in [
        (0.05, "Policy"),
        (0.20, "Before"),
        (0.341, "After"),
        (0.496, "Action from"),
        (0.664, "Log loss ↓"),
        (0.774, "Return ↑"),
        (0.878, "Time¹"),
    ]:
        text(x, 0.797, s, 10, MUTED, "bold")
    line(0.05, 0.95, 0.773)
    labels = [
        ("packed", "Fresh states", 8, 8, "fresh", "First + correction"),
        ("carry", "Carry", 8, 8, "carry", "First + correction"),
        ("late", "After only", 0, 8, "fresh", "Final state"),
        ("split", "Split", 4, 4, "carry", "Final state"),
    ]
    for j, (key, name, before, after, kind, tag) in enumerate(labels):
        y = 0.736 - j * 0.059 - (j // 2) * 0.011
        text(0.05, y, name, 11, NAVY, "bold")
        if before:
            box(0.20, y, 0.093, f"{before} layers", SKY, COBALT)
            text(0.317, y, "→", 16, MUTED, "normal", "center")
        else:
            text(0.244, y, "—", 11, MUTED, "normal", "center")
        stage = f"{after} layers, " + ("reuse" if kind == "carry" else "fresh")
        box(0.341, y, 0.13, stage, LIGHT if kind == "carry" else SKY, TEAL if kind == "carry" else COBALT)
        text(0.496, y, tag, 9.4)
        text(0.664, y, f"{t['agents'][key]['nll'][0]:.4f}", 11, NAVY, "bold")
        text(0.774, y, f"{r['arms'][key + '_predictive']['reward'][0]:.2f}", 11, NAVY, "bold")
        ms = np.mean([p[key][2] for p in price])
        text(0.878, y, f"{ms:.0f} ms", 10)
        if j == 1:
            line(0.05, 0.95, y - 0.035)
    line(0.05, 0.95, 0.514)
    text(
        0.05,
        0.491,
        "¹ Time for one 64-step motor forward and backward on fixed evidence. The log loss is in nats. Real games last up to 256 actions.",
        9.4,
        MUTED,
    )
    text(0.05, 0.438, "When the intention reaches the eye", 16, NAVY, "bold")
    text(
        0.05,
        0.400,
        "Keep the carried policy. Only the look selector changes. Points favor the matching motor signal when they sit to the right of zero.",
        10.1,
        MUTED,
    )
    sign = ["Periphery only", "Prior belief", "Exchanged plan"]
    offline = [assay["paired"]["intent_minus_" + key]["score"] for key in ("image", "belief", "intent_swap")]
    active = [gaze["differences"]["carry_intent_minus_carry_" + key]["reward"] for key in ("image", "belief")] + [
        yoke["intent_minus_exchanged"]["reward"]
    ]
    for j, (values, title, note) in enumerate(
        [
            (offline, "Demonstration log score", f"{assay['n']:,} moments  ·  all 49 locations  ·  nats"),
            (active, "Real reward", f"{starts} matched starts  ·  actions chosen by the policy"),
        ]
    ):
        x = 0.05 + j * 0.465
        text(x, 0.348, title, 11.7, NAVY, "bold")
        text(x, 0.322, note, 9.4, MUTED)
        ticks = np.array(values, dtype=float)
        ax = fig.add_axes([x + 0.123, 0.145, 0.28, 0.151], facecolor=BG)
        ax.set_axisbelow(True)
        ax.grid(axis="x", c=LINE)
        ax.axvline(0, color=MUTED, linewidth=1.3)
        for row, (v, lo, hi) in enumerate(ticks):
            ax.plot([lo, hi], [row] * 2, linewidth=2.0, color=TEAL)
            ax.plot(v, row, "o", color=TEAL, mec=BG, mew=1.1, ms=7)
        ax.set_yticks(range(3), sign)
        a, b = ticks.min(), ticks.max()
        l, u = min(0, a), max(0, b)
        pad = max((u - l) * 0.12, 1e-6)
        ax.set_xlim(l - pad, u + pad)
        ax.set_ylim(2.45, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="both", labelsize=9)
    text(
        0.05,
        0.076,
        "Lines show paired 95% intervals over games, grouping swapped pairs. The two fits share one AP1 parent.",
        9.4,
        MUTED,
    )
    text(
        0.05,
        0.049,
        "The main policies used the eye’s uniform fallback. The look selectors were fitted separately and tested with frozen policies.",
        9.4,
        MUTED,
    )
    fig.savefig(H / "decision.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    draw(*map(int, sys.argv[1:]))
