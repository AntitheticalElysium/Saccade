"""Direction-specific control beside factual prediction on the same roots."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import HERE, OUT


def main():
    results = json.load(open(OUT / "selected.json"))["screen"]
    arms = ("none", "global", "remap", "rigid", "innovation", "centered", "visual")
    names = (
        "Native AP1",
        "Global motion input",
        "Remapped visual input",
        "Rigid transport",
        "Learned innovation",
        "Motor-prior correction",
        "Visual-error correction",
    )
    y = np.arange(len(arms))
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.4, 3.9), width_ratios=(1.2, 1), sharey=True, layout="constrained"
    )
    ax.scatter([100 * results[k]["alternate_move"] for k in arms], y - 0.12, s=55, c="#087b79", label="Told move")
    ax.scatter(
        [100 * results[k]["alternate_stay"] for k in arms],
        y + 0.12,
        s=53,
        marker="x",
        c="#93492c",
        label="Told stay",
    )
    ax.set_xlim(-4, 105)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Confident agreement on all requests (%)")
    ax.set_title("Contrary movement instruction", loc="left", weight="bold", fontsize=12)
    ax.legend(loc="center", bbox_to_anchor=(0.52, 0.54), frameon=False, fontsize=9)
    values = [100 * (results[k]["factual_mse"] / results["none"]["factual_mse"] - 1) for k in arms]
    bx.barh(y, values, color=["#445a65" if k != "visual" else "#007b75" for k in arms], height=0.53)
    bx.axvline(0, color="#657880", lw=0.85)
    bx.set_xlim(-3, 70)
    bx.set_xlabel("Change in pixel MSE from native (%)")
    bx.set_title("Original factual movement", loc="left", weight="bold", fontsize=12)
    for pos, (k, value) in enumerate(zip(arms, values)):
        bx.text(
            max(1, value + 1),
            pos,
            ("baseline" if k == "none" else f"{value:+.3f}%" if abs(value) < 0.1 else f"{value:+.1f}%"),
            va="center",
            fontsize=9,
        )
    for a in (ax, bx):
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.grid(axis="x", color="#8b999d", alpha=0.13)
    fig.savefig(HERE / "motion_control.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
