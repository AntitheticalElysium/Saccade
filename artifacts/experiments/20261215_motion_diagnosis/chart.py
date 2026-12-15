"""Static evidence graphic. Each column has its own stated inclusion rule."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from .metrics import ROOT, read


def main():
    row = read("checks")["forks"]["sample_failed"]
    fresh = read("first_extra")["15"]["directional_first"]
    old = read("first")["15"]["directional_first"]
    n = row["scene"]["n"]
    wrong = fresh["n"]
    ink = "#102a39"
    green = "#00786f"
    accent = "#b84828"
    paper = "#f8faf9"
    muted = "#475c6a"
    fig = plt.figure(figsize=(13, 7.4), facecolor=paper)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1300), ylim=(740, 0))
    ax.axis("off")

    def txt(x, y, s, size=13, color=ink, bold=False, **kw):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            va="center",
            family="DejaVu Sans",
            **kw,
        )

    def line(x1, y1, x2, y2):
        ax.plot((x1, x2), (y1, y2), lw=1, color="#cbd8d9")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", color=muted, lw=1.5, mutation_scale=13)
        )

    def bar(x, y, label, val, total, col):
        txt(x, y, label, 13)
        txt(x + 530, y, f"{val} / {total}", 13, col, True, ha="right")
        ax.add_patch(Rectangle((x, y + 19), 530, 11, color="#e1e9ea", lw=0))
        ax.add_patch(Rectangle((x, y + 19), 530 * val / total, 11, color=col, lw=0))

    txt(52, 36, "SACCADE     /     AP1     /     CRAFTAX CLASSIC", 10, green, True)
    txt(52, 86, "Where the imagined movement goes wrong", 24, ink, True)
    line(52, 126, 1240, 126)
    line(647, 155, 647, 605)
    txt(52, 170, "A   ·   Real history", 18, ink, True)
    txt(692, 170, "B   ·   Generated history, 15 steps", 18, ink, True)
    txt(52, 216, f"The motion predictor missed {n} of 3,072 trials.", 13, muted)
    txt(52, 244, "Which images showed the actual movement?", 13, muted)
    txt(692, 216, f"First divergence on a move key in {wrong} paths.", 13, muted)
    txt(692, 244, "Which intervention recovered the recorded step?", 13, muted)
    bar(52, 306, "Native scene", round(row["scene"]["mean"] * n), n, green)
    bar(52, 378, "Scene forced toward predicted motion", round(row["correction"]["mean"] * n), n, accent)
    bar(692, 306, "Read out motion at block six", fresh["six_hit"], wrong, muted)
    bar(692, 378, "Restore just the destination token", fresh["at_destination_hit"], wrong, green)
    bar(692, 450, "Restore the preceding observation", fresh["real_hit"], wrong, green)
    txt(52, 455, "Command + real past", 12, ink, True)
    arrow(264, 455, 293, 455)
    txt(301, 455, "Two movement estimates", 12, ink, True)
    txt(52, 523, "The image could still be correct when the", 13, ink)
    txt(52, 552, "separate motion predictor was wrong.", 13, ink)
    txt(692, 523, "Both scene readers agreed with the predictor on", 13, ink)
    txt(
        692,
        552,
        f"{fresh['both_follow_prior']} of {wrong} first misses. In the original panel it was {old['both_follow_prior']} of {old['n']}.",
        13,
        ink,
    )
    line(52, 606, 1240, 606)
    txt(52, 645, "A", 11, green, True)
    txt(
        82,
        645,
        "192 engine states × four directions × two checkpoints × two draws. Image motion is measured by registration.",
        11,
        muted,
    )
    txt(52, 678, "B", 11, green, True)
    txt(
        82,
        678,
        "192 other episodes × two checkpoints. Each substitution keeps the command and random draw fixed.",
        11,
        muted,
    )
    txt(
        82,
        708,
        "Matching a recorded path tests replay fidelity. Other futures may also be plausible.",
        11,
        muted,
    )
    fig.savefig(ROOT.parent / "motion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
