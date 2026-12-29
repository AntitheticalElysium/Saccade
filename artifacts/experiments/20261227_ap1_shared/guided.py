"""Observed training eye coverage. Read the validated maps made by attention.py."""

from pathlib import Path
import json, sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = "#65758D"
NEW = "#087B71"
TEXT = "#173454"
GREY = "#516781"
LINE = "#D5DFE5"
FILL = "#F5F7FA"
BG = "#FFFFFF"


def reader(role):
    choices = []
    for i in range(1, 11):
        file = HERE / f"attention_{role}_{i}.json"
        if not file.exists():
            break
        z = json.loads(file.read_text())
        assert z["phase"] == i and z["role"] == role
        choices.append(z)
    return choices


def draw(end=None):
    new = reader("new")
    old = reader("old")
    end = end or len(new)
    assert 1 < end <= len(new) and end <= len(old)
    mpl.rcParams.update(
        {
            "font.size": 10,
            "text.color": TEXT,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
        }
    )
    fig = plt.figure(figsize=(12, 7.6), dpi=150, facecolor=FILL)
    fig.text(
        0.06, 0.946, "SACCADE     /     CRAFTAX      ·      FIXATION TRACE", fontsize=11, weight="bold", color=NEW
    )
    fig.text(0.06, 0.883, "Where the eye actually looked", fontsize=24, weight="bold")
    fig.text(
        0.06,
        0.844,
        "Each interval covers 2.56M observations. A released eye chooses 80% of looks. Otherwise all looks are uniform.",
        fontsize=11,
        color=GREY,
    )
    active = [r for r in new[:end] if r["share"] > 0.5]
    maps = [
        ("New, first learned", active[0]),
        ("New, last learned", active[-1]),
        ("New, latest", new[end - 1]),
        ("AP1.5, same age", old[end - 1]),
    ]
    cmap = LinearSegmentedColormap.from_list("pine", ["#d8e6ed", "#81C3BA", "#36A89C", "#08776F", "#073E3D"])
    upper = max(np.max(a["frequencies"]) for _, a in maps)
    heat = []
    for i, (label, row) in enumerate(maps):
        x = 0.05 + 0.233 * i
        ax = fig.add_axes([x, 0.493, 0.20, 0.277])
        arr = np.asarray(row["frequencies"])
        im = ax.imshow(arr, cmap=cmap, norm=mpl.colors.PowerNorm(0.5, vmin=0, vmax=upper))
        heat.append(im)
        ix = np.unravel_index(np.argmax(arr), arr.shape)
        ax.set_title(label, fontsize=11.5, fontweight="bold", loc="left", color=TEXT, pad=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticks(np.arange(6) + 0.5, minor=True)
        ax.set_yticks(np.arange(6) + 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=0.7, alpha=0.66)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.axhline(4.5, lw=1.9, color="#F6B460")
        if row["share"] > 0.5:
            ax.text(
                ix[1],
                ix[0],
                f"{arr[ix] * 100:.0f}%",
                ha="center",
                va="center",
                size=7.5,
                weight="bold",
                color="white" if arr[ix] > 0.25 * upper else TEXT,
            )
        slot = f"v{row['serving'][0]}" if row["share"] > 0.5 else "uniform"
        ax.set_xlabel(f"{row['phase']}   ·   {slot}   ·   HUD {row['hud']:.1%}", color=GREY, size=9.6, labelpad=7)
    fig.text(
        0.06,
        0.405,
        "The 49 possible centers of a 3×3 look. Darker cells were chosen more often. Below the gold line, the crop touches the HUD.",
        fontsize=10,
        color=GREY,
    )
    for k, (name, desc) in enumerate([("zombie", "Covers a zombie"), ("arrow", "Covers an arrow")]):
        ax = fig.add_axes([0.08 + 0.465 * k, 0.102, 0.39, 0.213], facecolor=FILL)
        ax.set_title(desc + " when present (%)", loc="left", color=TEXT, weight="bold", fontsize=12, pad=9)
        x = np.arange(1, end + 1)
        y = lambda a, metric: np.array([r["windows"][name][metric] for r in a[:end]]) * 100
        ax.grid(axis="y", color=LINE)
        for age, row in enumerate(new[:end], 1):
            if row["share"] < 0.5:
                ax.axvspan(age - 0.45, age + 0.45, color="#DEE7ED", zorder=-1, linewidth=0)
        ax.plot(x, y(old, "rate"), "o--", c=OLD, label="AP1.5", lw=1.8, ms=4)
        ax.plot(x, y(new, "same_centers"), ":", c="#BD642E", label="Same centers, unrelated scene", lw=2)
        ax.plot(x, y(new, "rate"), "o-", c=NEW, label="New", lw=2.5, ms=4)
        limit = max(y(new, "rate").max(), y(old, "rate").max()) * 1.37
        ax.set_ylim(0, max(30, limit))
        ax.set_xticks(x)
        ax.set_xlim(0.5, end + 0.5)
        if k == 0:
            ax.legend(
                ncols=3,
                frameon=False,
                fontsize=8.8,
                loc="lower left",
                bbox_to_anchor=(-0.025, 0.75),
                columnspacing=0.9,
            )
    fig.text(
        0.06,
        0.032,
        "Shading marks intervals with uniform looks in the new run. Coverage gives a chance to see a target, including in the dark.",
        color=GREY,
        size=9,
    )
    name = HERE / "sight.png" if end == 10 else HERE / "run" / f"sight_{end}.png"
    fig.savefig(name, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(int(sys.argv[1]) if len(sys.argv) > 1 else None)
