"""Static scientific plate. Direct sensor samples with their measured change in the world prediction."""

from pathlib import Path
import numpy as np, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from opening import HERE, HOME, RAW
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ink = "#143142"
muted = "#486372"
teal = "#08766B"
blue = "#1964A1"
clay = "#AD4D12"
line = "#CBDADE"
white = "#FFFFFF"


def panel(tag, out):
    with np.load(HOME / f"door-{tag}.npz") as inp:
        item = json.loads(str(inp["item"]))
        with np.load(HOME / "read" / f"door-{tag}.npz") as measurement:
            trial = json.loads(str(measurement["stats"]))
            t = trial["t"]
            y = measurement["pred"].astype(float).mean(0)
            a, b = measurement["goal"].astype(float)
            v = (b - a) * measurement["mask"][:, None]
            effect = ((y[:, 1] - y[:, 0]) * v).sum((1, 2)) / (v * v).sum()
        s = int(inp["change"][:t, 4].argmax())
        at = inp["frame"]
        transformed = inp["image"]
        with np.load(RAW / f"raw-{item['g']:05}.npz") as data:
            source = data[f"{item['j']}_image"][:, :, :, :3]
        assert not np.isin(np.arange(t - 65, t), at).any()

        def changed(i):
            return transformed[np.flatnonzero(at == i)[0], :, :, :3]

        return dict(
            tag=tag,
            size=item["size"],
            before=item["before"],
            s=s,
            t=t,
            gap=trial["gap"],
            score=effect,
            pixels=trial["pixels"],
            images=[source[s], changed(s), source[t - 1], source[t], changed(t)],
        )


def render():
    summary = json.loads((HERE / "door_results.json").read_text())
    stats = summary["changed"]
    n = summary["n"]
    scenes = summary["scenes"]
    rank = []
    for tag in scenes:
        with np.load(HOME / "read" / f"door-{tag}.npz") as q:
            rank.append((int(json.loads(str(q["stats"]))["pixels"]), tag))
    examples = [panel(tag, summary) for _, tag in sorted(rank, reverse=True)[:2]]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig = plt.figure(figsize=(13.1, 9.3), facecolor=white)

    def text(x, y, value, size=11, color=ink, weight=400, align="left", **kw):
        return fig.text(x, y, value, fontsize=size, va="center", ha=align, weight=weight, color=color, **kw)

    def rule(x, w, y):
        fig.add_artist(
            Line2D([x, x + w], [y, y], transform=fig.transFigure, color=line, lw=1, solid_capstyle="butt")
        )

    text(0.045, 0.956, "Which memory predicted the opening?", 23, ink, 700)
    text(
        0.045,
        0.916,
        "AP1.6 at 50% training  /  56 paired mazes  /  Same route, task and camera movement  /  66–471 identical intervening frames",
        10.6,
        muted,
    )
    rule(0.045, 0.91, 0.88)
    text(0.045, 0.849, "How much did the forecast change when we varied each input?", 13.3, ink, 700)
    ax = fig.add_axes([0.31, 0.646, 0.478, 0.17])
    ax.set_xlim(-0.048, 0.73)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(axis="x", labelsize=9.3, length=0, pad=5)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color=line, lw=0.8, alpha=0.8)
    ax.axvline(0, lw=1, color=muted, alpha=0.55)
    options = [
        ("Whole system", "whole", ink),
        ("Spatial archive alone", "archive", teal),
        ("Mamba and sensory record", "belief_record", blue),
        ("Mamba alone", "belief", blue),
    ]
    for r, (label, tag, color) in enumerate(options):
        q, lo, hi = stats[tag]["response"]
        y = 0.646 + 0.17 * ((3.5 - r) / 4)
        ax.plot([lo, hi], [3 - r] * 2, color=color, linewidth=2.75, zorder=3)
        ax.scatter(q, 3 - r, c=color, marker="o", s=52, zorder=4)
        text(0.045, y, label, 11.3, ink, 400)
        number = "≈0.00%" if abs(q) < 0.0001 else f"{q * 100:+.1f}%".replace("-", "−")
        text(0.825, y, number, 12.3, color, 700, align="right")
        text(0.955, y, f"{round(stats[tag]['proportion'][0] * n)} of {n}", 10.4, muted, 400, align="right")
    text(0.955, 0.839, "Right direction", 9, muted, 400, align="right")
    text(
        0.045,
        0.588,
        "The horizontal range is a 95% interval over mazes. 100% would reproduce the full change along the observed direction in latent space.",
        9.6,
        muted,
    )
    rule(0.045, 0.91, 0.56)
    text(0.045, 0.527, "The two largest openings on camera", 13.3, ink, 700)
    text(0.955, 0.527, "Actual sensor images", 10.8, muted, 400, "right")
    width = 0.118
    h = width * 13.1 / 9.3
    xs = [0.212, 0.34, 0.502, 0.665, 0.793]
    for x, txt in zip(
        xs, ["Earlier · wall", "Earlier · open", "Last shared view", "Return · wall", "Return · open"]
    ):
        text(x + width / 2, 0.48, txt, 10.1, muted, 400, "center")
    for index, a in enumerate(examples):
        bottom = 0.29 - index * 0.19
        for x, img in zip(xs, a["images"]):
            tile = fig.add_axes([x, bottom, width, h])
            tile.imshow(img, interpolation="nearest")
            tile.axis("off")
        text(0.045, bottom + h * 0.83, f"{a['size']} × {a['size']} maze", 12.5, ink, 700)
        text(0.045, bottom + h * 0.61, f"{a['gap']} identical frames", 9.6, muted)
        text(0.045, bottom + h * 0.43, f"{a['pixels']} wall pixels", 9.6, muted)
        change = a["score"][0]
        label = f"{100 * change:+.1f}%".replace("-", "−")
        text(0.045, bottom + h * 0.17, f"{label} response", 11.3, teal if change > 0.0 else clay, 700)
    rule(0.045, 0.91, 0.076)
    text(
        0.045,
        0.043,
        "Each return is the first changed image after the gap. The model made its forecast before it saw that image. No motor was evaluated.",
        9.7,
        muted,
    )
    fig.savefig(HERE / "passages.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    render()
