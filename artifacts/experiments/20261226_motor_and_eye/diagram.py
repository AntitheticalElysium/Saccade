"""Architecture and proximal evidence in the checkpoint. No hard-coded experiment measurements."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import json

D = Path(__file__).resolve().parent
a = json.loads((D / "eye.json").read_text())["redraw"]
f = plt.figure(figsize=(15.6, 8.8), dpi=116, facecolor="#f7fafc")
ax = f.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 15.6)
ax.set_ylim(0, 8.8)
ax.axis("off")
ink = "#102640"
mute = "#495f79"
teal = "#006d68"
orange = "#af4326"
blue = "#344e88"


def txt(x, y, v, size=13, color=ink, align="left", bold=False):
    ax.text(x, y, v, ha=align, va="center", fontsize=size, color=color, fontweight="bold" if bold else "normal", linespacing=1.23)


def box(x, y, w, h, label, color=ink, fill="#ffffff", sub=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.019,rounding_size=0.10", facecolor=fill, edgecolor=color, linewidth=1.35
        )
    )
    txt(x + w / 2, y + h / 2 + (0.143 if sub else 0), label, 13, color, "center", True)
    if sub:
        txt(x + w / 2, y + h / 2 - 0.166, sub, 10.8, color, "center")


def arrow(points, color=mute, style="-"):
    if len(points) > 2:
        ax.plot(*zip(*points[:-1]), color=color, lw=1.8, linestyle=style)
    ax.add_patch(
        FancyArrowPatch(
            *points[-2:], color=color, linewidth=1.8, mutation_scale=14, arrowstyle="-|>", linestyle=style, shrinkA=0, shrinkB=1
        )
    )


txt(0.5, 8.34, "Does the first guess guide the look?", 24, ink, bold=True)
txt(0.5, 7.89, "How information flows in the 5,000-update maze pilot, and one alternative under test", 14, mute)
txt(0.5, 7.25, "CURRENT COMPUTATION", 12, blue, bold=True)
txt(3.5, 7.25, "Same motor weights, two independent states. Only the final decision combines them.", 13, mute)
box(0.52, 6.05, 2.85, 0.87, "New instruction", blue, "#ecf2fe", "and sensed movement")
box(0.52, 4.68, 2.85, 0.87, "Shared sensory input", ink, "#ffffff", "coarse view, prior, history")
box(4.10, 6.05, 2.69, 0.87, "Early motor A", blue, "#ecf2fe", "8 layers, 4 reads")
box(4.1, 4.68, 2.69, 0.87, "Eye chooses where", teal, "#e6f5f2", "no new instruction")
box(7.47, 4.68, 2.80, 0.87, "Look and update", teal, "#e6f5f2", "detail, updated belief")
box(10.94, 4.68, 2.28, 0.87, "Late motor B", blue, "#ecf2fe", "8 layers, 4 reads")
box(10.94, 6.05, 2.28, 0.87, "Combine", ink, "#ffffff", "A + projection of B")
box(13.85, 6.05, 1.26, 0.87, "Act", ink)
arrow([(3.37, 6.49), (4.1, 6.49)], blue)
arrow([(3.37, 5.12), (4.1, 5.12)], teal)
arrow([(3.73, 5.12), (3.73, 6.18), (4.1, 6.18)])
arrow([(6.79, 5.12), (7.47, 5.12)], teal)
arrow([(10.27, 5.12), (10.94, 5.12)], teal)
arrow([(6.79, 6.49), (10.94, 6.49)], blue)
arrow([(12.08, 5.55), (12.08, 6.05)], blue)
arrow([(13.22, 6.49), (13.85, 6.49)])
txt(8.86, 6.08, "No A → eye or A → B link", 12, orange, "center", True)
txt(13.57, 5.12, "B also sees\nthe request", 10.8, blue)
txt(0.5, 4.20, "ONE-STREAM TEST", 12, teal, bold=True)
txt(3.5, 4.2, "The same eight tokens keep developing. The eye can be tested with or without a message.", 13, mute)
box(0.52, 3.04, 2.85, 0.87, "Prior and request", blue, "#ecf2fe", "before the current crop")
box(4.10, 3.04, 2.69, 0.87, "Prepare", teal, "#e6f5f2", "layers 1–4, 2 reads")
box(7.47, 3.04, 2.80, 0.87, "Look and update", teal, "#e6f5f2", "same sensory contract")
box(10.94, 3.04, 2.28, 0.87, "Refine", teal, "#e6f5f2", "layers 5–8, 2 reads")
box(13.85, 3.04, 1.26, 0.87, "Act", ink)
arrow([(3.37, 3.48), (4.1, 3.48)], teal)
arrow([(6.79, 3.48), (7.47, 3.48)], orange, "--")
arrow([(10.27, 3.48), (10.94, 3.48)], teal)
arrow([(13.22, 3.48), (13.85, 3.48)], teal)
arrow([(5.45, 3.04), (5.45, 2.68), (12.08, 2.68), (12.08, 3.04)], teal)
txt(8.85, 2.46, "Carry the token state across the look", 11.5, teal, "center", True)
txt(0.53, 2.51, "Dashed arrow = optional message", 11.5, orange)
ax.axhline(2.14, xmin=0.034, xmax=0.968, color="#cbd6df")
txt(0.52, 1.82, f"CURRENT PILOT    /    {a['n']} genuine instruction changes in {a['worlds']} mazes", 11.7, ink, bold=True)
for x, tag, detail, col in [
    (0.52, "change_from_prior", "Changed action after the full update", blue),
    (5.62, "same_location_change", "Changed action from blurring alone", orange),
    (10.77, "full_both", "Correct under both instructions", teal),
]:
    txt(x, 1.24, f"{100 * a[tag][0]:.2f}%", 22, col, bold=True)
    txt(x, 0.82, detail, 12, mute)
txt(
    0.52,
    0.33,
    "All 49 locations compared on the same history. The two requested actions differ. Single-step sensitivity says little about a future memory benefit.",
    11.2,
    mute,
)
f.savefig(D / "flow.png", dpi=116)
