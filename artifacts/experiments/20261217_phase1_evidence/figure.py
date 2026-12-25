"""Paired causal contrasts and the error budget. Read only from saved reports."""

from .common import ROOT
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import json

bg = "#fbfaf6"
ink = "#132c3d"
dark = "#566b78"
green = "#00796b"
blue = "#386cad"
rust = "#b74a2a"
sand = "#c6b8a2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": ink,
        "axes.facecolor": bg,
        "figure.facecolor": bg,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.color": dark,
        "ytick.color": dark,
    }
)


def read(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def build():
    d = read("effects")
    f = plt.figure(figsize=(12, 7.6))
    f.text(0.044, 0.93, "Which old evidence should have changed?", weight="bold", size=21)
    f.text(
        0.044,
        0.874,
        "Change in the probability of drawing the correct terrain, in percentage points. Same real history and noise within each comparison.",
        color=dark,
        size=10.6,
    )
    coords = [0.38, 0.209, 0.492, 0.56]
    ax = f.add_axes(coords)
    left = [
        ("A_marginal", "Remove outdated viewpoints"),
        ("B_marginal", "Refresh revisited viewpoints"),
        ("AB", "Both corrections"),
        ("table", "Bypass compression only"),
        ("table_AB_vs_AB", "Bypass after both corrections"),
        ("latest_pose", "Use the newest eligible viewpoint"),
        ("clear", "Supply only clear updated writes"),
    ]
    values = [100 * x for k, label in left for s in ("primary", "separate") for x in d[s]["hit"][k]["ci95"]]
    xmin = min(min(values) - 0.8, -1.5)
    xmax = max(values) + 0.8
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.52, len(left) - 0.44)
    ax.axvline(0, c=dark, lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d8e0e1", lw=0.72)
    ax.axhspan(3.5, 4.5, facecolor="#dfefea", zorder=-1)
    ax.set_yticks([])
    ax.tick_params(axis="both", length=0)
    for i, (k, label) in enumerate(left):
        row = len(left) - 1 - i
        ax.text(
            -0.055,
            row,
            label,
            va="center",
            ha="right",
            transform=ax.get_yaxis_transform(),
            size=11.5,
            weight="bold" if i == 2 else "normal",
        )
        for cohort, c, dy in [("primary", green, 0.137), ("separate", blue, -0.137)]:
            stat = d[cohort]["hit"][k]
            y = row + dy
            lo, hi = [x * 100 for x in stat["ci95"]]
            v = stat["difference"] * 100
            ax.plot([lo, hi], [y, y], color=c, lw=2.15, solid_capstyle="round")
            ax.scatter([v], [y], s=57, c=c, edgecolor=bg, lw=0.8, zorder=6)
            ax.text(
                1.047,
                y,
                f"{v:+.2f}",
                va="center",
                ha="left",
                transform=ax.get_yaxis_transform(),
                size=10.3,
                color=c,
                weight="bold",
            )
    f.text(0.047, 0.808, "Original panel  •  310 returns in 117 games", color=green, weight="bold")
    f.text(0.505, 0.808, "Separate panel  •  256 returns in 256 other games", color=blue, weight="bold")
    f.text(
        0.045,
        0.105,
        "The first two effects average over both settings of the other correction. All remaining rows use the factual read as reference",
        size=10.2,
    )
    f.text(
        0.045,
        0.073,
        "except the fifth, which isolates compression after revision. Intervals are pointwise 95% over games. The report also adjusts",
        size=10.2,
    )
    f.text(
        0.045,
        0.041,
        "the three primary intervals for multiple comparisons. Interventions use known history and do not represent a trained policy.",
        size=10.2,
    )
    f.savefig(ROOT / "attribution.png", dpi=160)
    plt.close(f)
    f = plt.figure(figsize=(11, 6.6))
    f.text(0.043, 0.915, "What the world drew on return", size=21, weight="bold")
    f.text(
        0.043,
        0.85,
        "310 previously changed places   /   32 noise draws each   /   frozen AP1 world 1",
        size=11,
        color=dark,
    )
    cols = [green, rust, sand]
    for x, c, n in zip(
        [0.045, 0.345, 0.67], cols, ["Current state", "Previous distinct state", "Other error"]
    ):
        f.add_artist(Rectangle((x, 0.773), 0.018, 0.026, transform=f.transFigure, color=c))
        f.text(x + 0.028, 0.778, n, size=11, color=ink)
    y = read("checks_changed")["primary"]["arm"]
    for j, (k, label) in enumerate(
        [
            ("F", "Learned blend"),
            ("A", "Drop old-only views"),
            ("B", "Revise mixed histories"),
            ("AB", "Apply both"),
            ("clear", "Clear updated writes"),
            ("stale", "Old observation"),
        ]
    ):
        h = 0.655 - j * 0.091
        pos = 0.274
        active = y[k]
        for c, m in zip(cols, ["hit", "old", "other"]):
            m = active[m]
            f.add_artist(Rectangle((pos, h), 0.558 * m, 0.049, color=c, transform=f.transFigure, lw=0))
            pos += 0.558 * m
        f.text(0.045, h + 0.015, label, size=11.2, weight="bold" if k == "AB" else "normal")
        f.text(0.858, h + 0.014, f"{active['hit']:.1%}", size=11.8, color=green, weight="bold")
        f.text(0.937, h + 0.014, f"{active['old']:.1%}", size=11.8, color=rust, weight="bold")
    f.text(0.854, 0.723, "Current", color=dark, size=9)
    f.text(0.938, 0.723, "Previous", color=dark, size=9)
    f.text(
        0.045,
        0.107,
        "Each intervention changes one physical location in the current read. The final row deliberately supplies stale evidence.",
        size=10,
        color=dark,
    )
    f.text(
        0.045,
        0.061,
        "An old response can occur even under the empty-memory prior. The color categories describe outputs, not causes.",
        size=10,
        color=dark,
    )
    f.savefig(ROOT / "outcomes.png", dpi=155)
    plt.close(f)


if __name__ == "__main__":
    build()
