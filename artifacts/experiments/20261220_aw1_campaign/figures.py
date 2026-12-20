"""Render measurements from saved game-clustered scores only."""

from analysis import np, ROOT
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import json

ink = "#122942"
cool = "#16685d"
blue = "#405cb3"
grey = "#627080"
rule = "#dce2eb"
paper = "#ffffff"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": ink,
        "xtick.color": grey,
        "ytick.color": ink,
    }
)


def read(file):
    return json.loads((ROOT / (file + ".json")).read_text())


def intervals(ax, title, rows, bounds, ticks):
    ax.set_title(title, loc="left", weight="bold", fontsize=12.5, pad=13)
    ax.axvline(0, color="#7c8492", lw=1, zorder=1)
    for j, (_, v, c) in enumerate(rows):
        m, l, r = v
        ax.plot([l, r], [j, j], lw=2.3, color=c, zorder=2, solid_capstyle="round")
        ax.scatter(m, j, s=57, c=c, zorder=3, edgecolors="white", linewidths=0.8)
        ax.text(bounds[1], j, f"{m:+.3f}", ha="right", va="center", fontsize=10, color=c, weight="bold")
    ax.set_xlim(*bounds)
    ax.set_ylim(len(rows) - 0.48, -0.52)
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=rule, linewidth=0.7)
    ax.grid(axis="y", color=rule, alpha=0.5, linewidth=0.65)


def results():
    f = plt.figure(figsize=(12.7, 6.25), facecolor=paper)
    f.text(0.045, 0.914, "Revising the action after looking improved real play", size=19, weight="bold")
    f.text(
        0.045,
        0.852,
        "Craftax Classic   /   AP1 world 1      •      Change in discounted return over 256 commands. Higher is better.",
        size=11,
        color=grey,
    )
    d = lambda file, k: read(file)["comparisons"][k]["discounted"]
    a = f.add_axes([0.226, 0.48, 0.73, 0.267])
    b = f.add_axes([0.226, 0.154, 0.73, 0.207])
    bins = (-0.42, 1.05)
    ticks = np.arange(-0.4, 0.81, 0.2)
    intervals(
        a,
        "Provisional decision plus revision",
        [
            (label, d(file + "_games", "revise_minus_" + kind), color)
            for kind, ctrl, color in [("prior", "pre-look", cool), ("post", "post-look", blue)]
            for file, label in [("motor", "First 320 vs " + ctrl), ("second", "Next 320 vs " + ctrl)]
        ],
        bins,
        ticks,
    )
    intervals(
        b,
        "Adding motor signals to the eye, against predictive gaze alone",
        [
            (label, d("ramp_games", key + "_minus_00"), ink)
            for key, label in [("10", "Intention  ·  B3"), ("01", "Action credit  ·  C2"), ("11", "B3 + C2")]
        ],
        bins,
        ticks,
    )
    f.text(
        0.045,
        0.043,
        "Bars show paired 95% intervals over reset maps. The second panel of maps reuses the trained motors. Eye tests use the first 320 maps.",
        fontsize=9.1,
        color=grey,
    )
    f.savefig(ROOT / "play.png", dpi=148)
    plt.close(f)


def gazes():
    d = read("spatial")
    q = read("gaze_detail")["values"]
    f = plt.figure(figsize=(13, 5.32), facecolor="white")
    f.text(0.04, 0.898, "Where each eye looked on the same Craftax histories", size=18, weight="bold")
    f.text(
        0.04,
        0.831,
        "Share of sampled fixation centers, 320 DEV games after the first eight observations. Same color scale for all policies.",
        size=10.7,
        color=grey,
    )
    names = [
        ("live_endpoint", "Endpoint"),
        ("live_direct", "Every layer"),
        ("live_00", "Predictive"),
        ("live_10", "Intention"),
        ("ramp_01", "Action credit"),
        ("ramp_11", "Both"),
    ]
    cmap = LinearSegmentedColormap.from_list("sea", ["#eef5fa", "#adcfda", "#5394b6", "#264578", "#0c203c"])
    for j, (k, name) in enumerate(names):
        pos = 0.04 + 0.16 * j
        a = f.add_axes([pos, 0.364, 0.134, 0.39])
        h = np.array(d[k])
        im = a.imshow(100 * h, vmin=0, vmax=100 * max(np.max(d[x]) for x, _ in names), cmap=cmap)
        a.axhline(4.5, c="#c77815", lw=1.8, ls="--")
        a.set_title(name, size=11.5, weight="bold", pad=8)
        a.set_axis_off()
        fmt = lambda c: "{:.1f}%".format(100 * q[k][c]["estimate"][0])
        f.text(pos + 0.067, 0.321, "HUD  " + fmt("hud"), ha="center", fontsize=10, color=grey)
        f.text(
            pos + 0.067,
            0.268,
            "Zombie  " + fmt("zombies"),
            ha="center",
            fontsize=10,
            color=cool,
            weight="bold",
        )
    strip = f.add_axes([0.041, 0.132, 0.182, 0.021])
    bar = f.colorbar(im, cax=strip, orientation="horizontal", format="%.1f%%")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=0)
    f.text(
        0.265,
        0.144,
        "Centers below the dashed line include at least one HUD row in the 3×3 view.",
        size=10,
        color=grey,
    )
    f.text(
        0.265,
        0.086,
        "Zombie coverage is the fraction of frames with a zombie in view where the crop includes one.",
        size=10,
        color=grey,
    )
    f.savefig(ROOT / "gaze.png", dpi=148)
    plt.close(f)


if __name__ == "__main__":
    results()
    gazes()
