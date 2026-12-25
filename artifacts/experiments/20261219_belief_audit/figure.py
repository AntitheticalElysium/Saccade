"""Display the two different tests separately. The record manipulation uses the true target and is diagnostic."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def chart():
    old = json.loads((ROOT / "saved.json").read_text())["counters"]
    diag = json.loads((ROOT / "local.json").read_text())["all"]
    fig = plt.figure(figsize=(13.5, 7.2), dpi=140, facecolor="white")
    ink = "#142e46"
    gray = "#516378"
    green = "#047962"
    rust = "#c5542c"
    pale = "#bbcbd5"

    def put(x, y, text, size=11, color=ink, bold=False, align="left"):
        fig.text(
            x, y, text, fontsize=size, color=color, ha=align, va="center", weight="bold" if bold else "normal"
        )

    put(0.04, 0.94, "When the world’s rule changes, the old prediction persists", 20, ink, True)
    put(
        0.04,
        0.884,
        "Frozen AP1 decoder   /   Phase 3 fine-tuned belief   /   Paired draws on actual Craftax histories",
        11,
        gray,
    )
    fig.add_artist(Line2D([0.04, 0.96], [0.845, 0.845], lw=0.7, color=pale, transform=fig.transFigure))
    put(0.04, 0.786, "What did the model predict?", 14, ink, True)
    put(0.04, 0.741, "508 cases where the standard answer was wrong", 10.5, gray)
    put(0.54, 0.786, "Which input controls the drink counter?", 14, ink, True)
    put(0.54, 0.741, "71 drink cases in 7 worlds, two separate scoring draws", 10.5, gray)
    x = 0.04
    for q, (tag, label) in enumerate(
        [("drink_conflict", "Drink"), ("cow_conflict", "Cow"), ("plant_conflict", "Plant")]
    ):
        y = 0.665 - q * 0.136
        d = old[tag]
        s = d["world_on"]
        put(x, y, label + "  ·  " + str(d["n"]) + " cases", 11.5, ink, True)
        put(x + 0.411, y, f"{100 * s['right']:.2f}% correct", 10.8, green, True, "right")
        left = x
        for k, color in [("default", rust), ("unchanged", gray), ("other", pale), ("right", green)]:
            v = s[k] if k in s else 1 - s["default"] - s["unchanged"] - s["right"]
            fig.add_artist(
                Rectangle((left, y - 0.079), v * 0.411, 0.057, transform=fig.transFigure, color=color, lw=0)
            )
            if v > 0.135:
                put(left + v * 0.411 / 2, y - 0.05, f"{v:.1%}", 10, "white", True, "center")
            left += v * 0.411
    for i, (name, color) in enumerate(
        [("Standard rule", rust), ("Counter unchanged", gray), ("Other error", pale), ("Correct", green)]
    ):
        left = x + i % 2 * 0.211
        y = 0.252 - 0.046 * (i // 2)
        fig.add_artist(
            Rectangle((left, y - 0.009), 0.011, 0.019, transform=fig.transFigure, color=color, lw=0)
        )
        put(left + 0.017, y, name, 10.3, gray)
    labels = [
        ("base", "Unedited prediction"),
        ("prior10", "Target-directed belief, ≤10%"),
        ("prior50", "Target-directed belief, ≤50%"),
        ("visual_cache", "Edit recent visual tokens"),
        ("target_record", "Edit current S4D record"),
        ("sham", "Same-digit replacement"),
    ]
    for i, (key, label) in enumerate(labels):
        y = 0.66 - i * 0.079
        val = diag[key]["held"]
        color = rust if key == "target_record" else ink
        left = 0.77
        put(0.54, y, label, 10.6, color, key == "target_record")
        fig.add_artist(
            Rectangle((left, y - 0.014), 0.136, 0.028, transform=fig.transFigure, color="#ecf1f4", lw=0)
        )
        fig.add_artist(
            Rectangle((left, y - 0.014), 0.136 * val, 0.028, transform=fig.transFigure, color=color, lw=0)
        )
        put(0.96, y, f"{val:.1%}", 10.6, color, True, "right")
    put(0.54, 0.203, "Fraction drawing the true next digit", 10.1, gray)
    fig.add_artist(Rectangle((0.033, 0.035), 0.934, 0.105, color="#edf4f5", lw=0, transform=fig.transFigure))
    put(
        0.048,
        0.105,
        "The record edit supplied a fictitious prior count one below the answer. The decoder could then apply its usual +1.",
        10.8,
        ink,
        True,
    )
    put(
        0.048,
        0.067,
        "This identifies a causal input pathway. It gives the model information unavailable to the agent and cannot be used as a fix.",
        10.5,
        gray,
    )
    fig.savefig(ROOT / "counter.png")
    plt.close(fig)


if __name__ == "__main__":
    chart()
