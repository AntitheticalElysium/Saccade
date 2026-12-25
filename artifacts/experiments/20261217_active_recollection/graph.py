"""Draw only measured quantities from the checked JSON summaries."""

from .core import ROOT, read, np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

navy = "#162a3c"
jade = "#007f72"
rust = "#bd4d2f"
blue = "#306495"
gray = "#617387"
cream = "#fbfaf6"
mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "text.color": navy,
        "xtick.color": gray,
        "ytick.color": navy,
        "axes.facecolor": cream,
        "figure.facecolor": cream,
    }
)


def start(title, description, height=6.8):
    f = plt.figure(figsize=(12, height))
    f.text(0.042, 0.927, title, size=20, weight="bold")
    f.text(0.042, 0.866, description, size=11.2, color=gray)
    return f


def panel(
    f, rect, title, labels, vals, colours, limits=(0, 1.07), ticks=(0, 0.25, 0.5, 0.75, 1.0), chance=True
):
    ax = f.add_axes(rect)
    f.text(rect[0], 0.758, title, size=13, weight="bold")
    ax.set_xlim(*limits)
    ax.set_ylim(-0.55, len(vals) - 0.42)
    if chance:
        ax.axvline(0.5, color=gray, ls=(0, (2, 4)), lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe5e4", linewidth=0.75)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for i, (tag, row, c) in enumerate(zip(labels, vals, colours)):
        j = len(vals) - i - 1
        m = row["mean"]
        lo, hi = row["ci95"]
        ax.plot([lo, hi], [j, j], c=c, lw=2.25, solid_capstyle="round", zorder=3)
        ax.scatter([m], [j], s=53, color=c, edgecolor="white", lw=0.8, zorder=4)
        ax.text(
            1.046,
            j,
            f"{m:.1%}",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=c,
            weight="bold",
            size=10,
        )
        ax.text(-0.04, j, tag, ha="right", va="center", transform=ax.get_yaxis_transform(), size=10.1)
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=9, pad=6)
    for z in ax.spines.values():
        z.set_visible(False)
    return ax


def figures():
    a = read("variation")
    m = read("matched_education")
    f = start(
        "Which memory guided the decision?",
        "Two routes, identical recent screens. The better route depends on which resource earned a reward earlier.",
    )
    parts = [
        ("Belief history", a["calibration"]["26"]["recall"]),
        ("Shared code", m["validation"]["26"]["learned"]),
    ]
    parts += [
        ("Belief history", a["transfer"]["26"]["recall"]),
        ("Random code", m["transfer"]["26"]["random"]),
        ("Shared code", m["transfer"]["26"]["learned"]),
    ]
    ax = panel(
        f,
        [0.164, 0.246, 0.253, 0.45],
        "Decision accuracy",
        [x for x, v in parts],
        [v["correct"] for x, v in parts],
        [blue, jade, blue, gray, jade],
    )
    ax.axhline(2.5, color="#cbd1cc", lw=1)
    ax.text(
        -0.46, 4.51, "FAMILIAR PAIRS", transform=ax.get_yaxis_transform(), color=gray, size=8, weight="bold"
    )
    ax.text(
        -0.46, 2.45, "HELD-OUT PAIR", transform=ax.get_yaxis_transform(), color=gray, size=8, weight="bold"
    )
    z = m["transfer"]["26"]
    panel(
        f,
        [0.652, 0.246, 0.235, 0.45],
        "Held-out pair, same fitted reader",
        ["Intact", "No reward number", "Last eight only", "Swap old encounter", "Swap prospective reads"],
        [z[n]["correct"] for n in ["learned", "no_reward", "eight", "first", "exchange"]],
        [jade, blue, gray, rust, rust],
    )
    f.text(
        0.042,
        0.118,
        "At step 26, the shared code earned %.3f vs %.3f over all 208 eligible held-out games."
        % (z["learned"]["pay"]["mean"], z["learned"]["pay"]["reference"]),
        size=11.7,
        weight="bold",
    )
    f.text(
        0.042,
        0.061,
        "Accuracy uses decisive crossings only. Lines show 95% intervals over games. The held-out task also changes starting equipment.",
        size=9.9,
        color=gray,
    )
    f.savefig(ROOT / "choices.png", dpi=158)
    plt.close(f)
    read("orient")["0.875"]["unique"]
    read("updated")
    read("witness")
    f = start(
        "When an older view is useful",
        "Two separate experiments on recorded play. The first asks where to look. The second asks which observation to keep.",
    )
    q = np.load(ROOT / "paired.npz")

    def val(key, j):
        num = q[key][:, j]
        n = q[key][:, 1]
        r = np.random.default_rng(15121).integers(len(num), size=(2000, len(num)))
        z = num[r].sum(1) / n[r].sum(1)
        return dict(mean=num.sum() / n.sum(), ci95=np.quantile(z, [0.025, 0.975]))

    panel(
        f,
        [0.179, 0.242, 0.23, 0.463],
        "Find the only matching target",
        [
            "Recent evidence",
            "With place recall",
            "Hide older values",
            "Replace other site",
            "Replace target site",
        ],
        [
            val("orient/0.875/unique/recent", 3),
            val("orient/0.875/unique/recent", 2),
            val("remove/unique/remove_long", 3),
            val("remove/local/replace_specific", 2),
            val("remove/local/replace_specific", 3),
        ],
        [gray, jade, blue, blue, rust],
        (0.49, 1.0),
        (0.5, 0.65, 0.8, 0.95),
        False,
    )
    values = []
    labels = []
    for prefix, panel_key in [("Obstructed", "occlusion"), ("Changed", "witnessed")]:
        for row, label in [("latest", "Latest"), ("content", "Learned update")]:
            values.append(val("updated/content/" + panel_key + "/latest", 3 if row == "latest" else 2))
            labels.append(prefix + " · " + label)
    panel(
        f,
        [0.698, 0.242, 0.19, 0.463],
        "Read out terrain later",
        labels,
        values,
        [gray, jade, gray, jade],
        (0.75, 1.01),
        (0.75, 0.85, 0.95),
        False,
    )
    f.text(
        0.042,
        0.12,
        "With 7/8 input signal, changing the target memory had a specific effect on gaze.",
        size=11.8,
        weight="bold",
    )
    f.text(
        0.042,
        0.061,
        "Left 311 searches with a supplied cue. Right 1,955 occlusions and 5,743 witnessed changes before compression. Axes are truncated.",
        size=9.5,
        color=gray,
    )
    f.savefig(ROOT / "recollection.png", dpi=158)
    plt.close(f)


def interference():
    z = read("negative")
    f = start(
        "Which encounter mattered?",
        "The agent saw both destinations. Only its history distinguishes which future interaction can earn a reward.",
    )
    a = np.load(ROOT / "paired.npz")
    i = np.random.default_rng(15121)

    def item(test, key):
        x = a[f"negative/{test}/{key}/accuracy"]
        n = x[:, 1]
        y = x[:, 2]
        rows = i.integers(len(n), size=(2000, len(n)))
        return dict(mean=y.sum() / n.sum(), ci95=np.quantile(y[rows].sum(1) / n[rows].sum(1), [0.025, 0.975]))

    parts = [
        ("bare", "One attempt"),
        ("bare_again", "Four extra attempts"),
        ("delayed", "Delayed + 5–7 extra"),
    ]
    ax = f.add_axes([0.20, 0.24, 0.23, 0.45])
    f.text(0.20, 0.758, "Training experience", size=13, weight="bold")
    for j, (tag, label) in enumerate(parts):
        y = 2 - j
        x1, x2 = [z[tag][k]["accuracy"]["mean"] for k in ["ordinary", "exposed"]]
        ax.plot([x1, x2], [y, y], c="#c8d6d8", lw=3)
        ax.text(-0.07, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", size=10)
        for v, c, h in [(x1, blue, 0.17), (x2, jade, -0.17)]:
            ax.scatter([v], [y], color=c, s=53, zorder=3)
            ax.text(v, y + h, f"{v:.1%}", color=c, weight="bold", va="center", ha="center", size=10)
    ax.set_xlim(0.45, 1.05)
    ax.set_ylim(-0.46, 2.51)
    ax.set_yticks([])
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe5e4")
    ax.tick_params(length=0, pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    f.text(0.087, 0.684, "Single attempt", size=10, weight="bold", color=blue)
    f.text(0.239, 0.684, "With failed attempts", size=10, weight="bold", color=jade)
    keys = ["exposed", "exposed_hud", "exposed_erased", "exposed_redirect", "exposed_field"]
    panel(
        f,
        [0.688, 0.24, 0.205, 0.45],
        "Delayed test, same reader",
        ["Intact", "Swap the old HUD", "Erase rewards", "Move reward to a miss", "Swap the old scene"],
        [item("delayed", k) for k in keys],
        [jade, blue, gray, gray, rust],
    )
    f.text(
        0.042,
        0.117,
        "The adjustment changed 266 event-selection parameters. Sensory codes, route forecasts and valuation stayed fixed.",
        size=11.2,
        weight="bold",
    )
    f.text(
        0.042,
        0.056,
        "The delayed test has 40 decisive games. All four variants must match and the better route must switch. Intervals resample games.",
        size=9.8,
        color=gray,
    )
    f.savefig(ROOT / "which_event.png", dpi=158)
    plt.close(f)


if __name__ == "__main__":
    figures()
    interference()
