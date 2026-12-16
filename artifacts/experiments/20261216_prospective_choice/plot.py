"""Paired reward gains on one-decision and repeated-decision panels."""

from .lab import HERE, read, np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


def plot():
    main = read(HERE / "decisions.json")["ordinary"]["contrast"]
    sec = read(HERE / "robust.json")["contrasts"]["ordinary"]
    trans = read(HERE / "reprojected.json")["ordinary"]
    first = read(HERE / "attribution.json")["ordinary"]["first"]
    play = read(HERE / "play.json")
    repeat = read(HERE / "replay.json")
    day = read(HERE / "early.json")
    dark = read(HERE / "night.json")
    ink = "#152e42"
    green = "#027568"
    blue = "#246996"
    grey = "#516875"

    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "xtick.color": grey,
            "ytick.color": ink,
        }
    )
    fig = plt.figure(figsize=(13.6, 10.2), facecolor="white")

    def put(x, y, s, size=11, c=ink, w="normal"):
        fig.text(x, y, s, fontsize=size, color=c, fontweight=w)

    put(0.045, 0.94, "Does recalling a destination change the reward?", 21, ink, "bold")
    put(
        0.045,
        0.9,
        "AP1 world 1   /   Craftax Classic   /   Gains against matched controllers with complete visible-route information",
        11.3,
        grey,
    )

    def panel(y0, title, desc, items, h):
        put(0.045, y0, title, 14, ink, "bold")
        put(0.045, y0 - 0.035, desc, 10.7, grey)
        ax = fig.add_axes([0.34, y0 - 0.048 - h, 0.37, h])
        ax.set_ylim(-0.5, len(items) - 0.5)
        ax.set_yticks(np.arange(len(items)), [x[0] for x in items[::-1]])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.grid(color="#dbe4e8", axis="x")
        allx = np.array([q[1]["ci95"] for q in items])
        lo = min(0, allx.min())
        hi = max(0, allx.max())
        space = (hi - lo) * 0.08
        ax.set_xlim(lo - space, hi + space)
        ax.axvline(0, color=ink, lw=1.25)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: "0" if abs(x) < 0.00001 else f"{x:+.3f}"))
        for j, (label, r, c) in enumerate(items[::-1]):
            a, b = r["ci95"]
            x = r["difference"]
            ax.plot([a, b], [j, j], color=c, lw=3.1, solid_capstyle="round")
            ax.scatter([x], [j], s=74, color=c, edgecolors="white", lw=1, zorder=4)
            ax.text(
                1.043,
                j,
                f"{x:+.4f}    [{a:+.4f}, {b:+.4f}]",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=10.1,
                color=c,
                fontweight="bold",
            )

    panel(
        0.825,
        "One decision   ·   3,027 ordinary starts in 1,009 games",
        "Choose one of eight plans. Each plan ends with an interaction. Both arms see the full current view.",
        [
            ("Address from motion", main["address_visible"]["total"], green),
            ("Learned attention", main["query_visible"]["total"], green),
            ("Projected whole view", trans["sight"]["total"], green),
            ("Recorded experience only", sec["local_true_vs_local_visible"]["total"], blue),
            ("First movement only", first["address"]["visible"], blue),
        ],
        0.224,
    )
    panel(
        0.46,
        "Repeated choices   ·   Five decisions over 25 real steps",
        "Initial panel, then two fixed-time replications. The daylight and night tests include every game reaching that starting point.",
        [
            ("Mixed starts  ·  address (192)", play["address"]["total"], grey),
            ("Mixed starts  ·  whole view", repeat["store"]["total"], grey),
            ("Day  ·  address (928)", day["address_vs_visible"]["total"], green),
            ("Day  ·  whole view", day["store_vs_sight"]["total"], green),
            ("Night  ·  address (640)", dark["address_vs_visible"]["total"], blue),
            ("Night  ·  whole view", dark["store_vs_sight"]["total"], blue),
        ],
        0.266,
    )
    put(
        0.045,
        0.078,
        "Dots show mean discounted game reward gained. Lines show paired 95% intervals with games resampled as units.",
        10.7,
        grey,
    )
    put(
        0.045,
        0.045,
        "Each row has its own matched baseline. The two panels have different horizons and axis scales. The first movement test shares the follow-through.",
        10.2,
        grey,
    )
    fig.savefig(HERE / "choice.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    plot()
