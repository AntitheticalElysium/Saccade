"""Recompute the scientific figure from the graded, paired outcomes. No fitted or smoothed points."""

from pathlib import Path
import json, os
import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "run" / "mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


def get(name):
    return json.loads((HERE / (name + ".json")).read_text())


def points():
    plain = get("scan_comparison")
    axes = get("axis_comparison")
    later = get("timing_comparison")["original"]
    assert axes["dated_full"]["pooled"] == plain["dated_full"]["pooled"]
    assert later["pooled_full"]["pooled"] == plain["pooled_full"]["pooled"]
    rows = [
        ("Mamba", plain["pooled_full"]),
        ("Mamba, later questions", later["later_full"]),
        ("Camera-relative inputs", axes["dated_full"]),
        ("Heading from start", axes["compass_full"]),
        ("Time from start", axes["calendar_full"]),
        ("Both anchored at start", axes["common_full"]),
    ]
    if (HERE / "crossed_comparison.json").is_file():
        rows.append(
            (
                "Anchored, later questions",
                get("crossed_comparison")["original"]["joined_full"],
            )
        )
    rows.append(("Selective update", plain["reference_full"]))

    def pair(d):
        m, lo, hi = d["difference"]
        assert lo <= m <= hi
        return np.array([-100 * m, -100 * hi, -100 * lo])

    for label, data in rows:
        q = data["pooled"]["poor"]
        assert q["position"]["cases"] == 96 and q["hidden"]["cases"] == 1387
        yield label, pair(q["position"]), pair(q["hidden"])


def draw():
    rows = list(points())
    n = len(rows)
    base = Path("/usr/share/fonts/noto")

    def style(bold=False):
        f = base / ("NotoSans-SemiBold.ttf" if bold else "NotoSans-Regular.ttf")
        return (
            fm.FontProperties(fname=str(f))
            if f.is_file()
            else fm.FontProperties(weight="bold" if bold else "normal")
        )

    fig = plt.figure(figsize=(11.9, 3.35 + n * 0.52), dpi=100, facecolor="#ffffff")
    ink = "#122735"
    soft = "#465e6c"
    neutral = "#40586c"
    green = "#076456"
    rust = "#b03926"
    muted = "#d9e0e3"

    def label(x, y, s, size=14, b=False, c=ink, ha="left"):
        return fig.text(
            x, y, s, fontsize=size, fontproperties=style(b), va="center", ha=ha, color=c
        )

    label(0.026, 0.94, "Correcting motion and remembering a distance", 21, True)
    label(
        0.026,
        0.88,
        "Memory Maze   /   Geometry task alone   /   Severe motion drift   /   Error saved in cm",
        13,
        False,
        soft,
    )
    label(0.026, 0.767, "Estimator", 14, True)
    label(0.026, 0.717, "Two fits per condition", 11.8, False, soft)
    left = 0.307
    right = 0.682
    width = 0.228
    label(left, 0.767, "Movement over 256 steps", 14, True)
    label(left, 0.717, "Compared with measured motion", 11.8, False, soft)
    label(right, 0.767, "Two hidden places", 14, True)
    label(right, 0.717, "Versus the estimate at disappearance", 11.8, False, soft)
    top, bottom = 0.674, 0.215
    for j, (name, *_) in enumerate(rows):
        y = top - (j + 0.5) * (top - bottom) / n
        label(
            0.026,
            y,
            name,
            12.4,
            name in ("Mamba", "Both anchored at start", "Selective update"),
        )
    for i in (0, 2, n - 1, n):
        y = top - i * (top - bottom) / n
        fig.add_artist(plt.Line2D([0.026, 0.977], [y, y], lw=0.9, color=muted))
    for ix, (x, limits, ticks) in enumerate(
        ((left, (-1, 31), [0, 10, 20, 30]), (right, (-7.4, 3.2), [-6, -4, -2, 0, 2]))
    ):
        ax = fig.add_axes(
            [x, bottom, width, top - bottom], frameon=False, facecolor="none"
        )
        ax.set_xlim(*limits)
        ax.set_ylim(-0.5, n - 0.5)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(labelsize=11.4, colors=soft, length=0, pad=6)
        for step in ticks:
            ax.axvline(
                step,
                color="#82939d" if step == 0 else "#e1e6e7",
                lw=1.15 if step == 0 else 0.65,
                zorder=-2,
            )
        for j, line in enumerate(rows):
            m, lo, hi = line[ix + 1]
            y = n - 1 - j
            c = green if lo > 0 else rust if hi < 0 else neutral
            ax.plot([lo, hi], [y, y], lw=2.1, color=c, solid_capstyle="round")
            ax.scatter(
                m, y, marker="s" if j == n - 1 else "o", s=61, color=c, lw=0, zorder=4
            )
            pos = top - (j + 0.5) * (top - bottom) / n
            label(
                x + width + 0.068,
                pos,
                format(m, "+.1f").replace("-", "−"),
                13,
                True,
                c,
                ha="right",
            )
    label(
        0.026,
        0.097,
        "Positive values mean less error. Whiskers show paired 95% intervals from resampling entire walks.",
        11.5,
        False,
        soft,
    )
    label(
        0.026,
        0.05,
        "96 walks, 1,387 periods with both objects out of sight. The two fitted models stay fixed when resampling.",
        11.5,
        False,
        soft,
    )
    fig.savefig(HERE / "movement-and-distance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
