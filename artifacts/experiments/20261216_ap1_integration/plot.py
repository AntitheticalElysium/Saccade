"""Static matched-checkpoint scientific figures. Purple outlines mark the same central window across panels."""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

d = Path(__file__).parent


def load(name):
    return json.load(open(d / (name + ".json")))


def draw():
    tr, views, entities = [load(k) for k in ("trace", "panel", "targeted")]
    bg = "#F7FAF9"
    ink = "#123441"
    muted = "#446475"
    pos = "#03695F"
    off = "#AA412B"
    ramp = LinearSegmentedColormap.from_list(
        "view", ["#edf2ee", "#c5e4df", "#78c7bd", "#258e89", "#0c5258", "#062534"]
    )
    fig = plt.figure(figsize=(14, 8.15), facecolor=bg)

    def text(x, y, s, size=12, color=ink, bold=False, ha="left"):
        fig.text(
            x, y, s, color=color, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va="center"
        )

    text(0.032, 0.952, "AP1     /     CRAFTAX CLASSIC      •      WORLD 1", 11, pos, True)
    text(0.032, 0.894, "Where each eye wanted to look", 24, ink, True)
    text(
        0.032,
        0.844,
        "1,024 matching DEV observations   ·   49 possible crop centres   ·   Candidates evaluated before each release",
        13,
        muted,
    )
    for j, r in enumerate(tr):
        i = j + 1
        x = 0.032 + (j % 5) * 0.192
        top = 0.781 - (j // 5) * 0.344
        yes = r["candidate"] == r["published"]
        z = views[str(i)]["candidate"]
        p = np.array(z["marginal"]["p"]).reshape(7, 7)
        text(x, top, f"{i * 10}%   ·   v{r['candidate']}", 13, ink, True)
        text(x + 0.169, top, "✓" if yes else "×", 18, pos if yes else off, True, "right")
        ax = fig.add_axes([x, top - 0.234, 0.169, 0.207])
        ax.set_aspect("auto")
        view = ax.imshow(
            p, interpolation="nearest", aspect="auto", cmap=ramp, norm=PowerNorm(0.55, vmin=0, vmax=0.25)
        )
        for k in np.arange(0.5, 6.5, 1):
            ax.axvline(k, c=bg, lw=1)
            ax.axhline(k, c=bg, lw=1)
        ax.add_patch(Rectangle((2.53, 1.53), 0.94, 0.94, fill=False, ec="#bc4c18", lw=1.45))
        ax.axis("off")
        text(
            x,
            top - 0.262,
            f"Zombie coverage   {entities[str(i)]['candidate']['zombies']['mean']:.0%}",
            11,
            ink,
            True,
        )
        text(x, top - 0.288, f"Status coverage    {z['marginal']['hud']:.0%}", 11, muted)
    cax = fig.add_axes([0.035, 0.062, 0.29, 0.016])
    bar = fig.colorbar(view, cax=cax, orientation="horizontal", ticks=[0, 0.02, 0.05, 0.10, 0.15, 0.25])
    bar.ax.set_xticklabels(["0", "2%", "5%", "10%", "15%", "25%"])
    bar.ax.tick_params(labelsize=10, colors=muted, length=0)
    bar.outline.set_visible(False)
    text(0.033, 0.101, "Mean probability of choosing a centre", 11, ink)
    text(0.368, 0.092, "✓  Released", 12, pos, True)
    text(0.5, 0.092, "×  Held back", 12, off, True)
    text(0.368, 0.048, "Orange square marks the player-centred crop.", 11, muted)
    text(0.658, 0.092, "Coverage counts any crop touching the target.", 11, muted)
    text(0.658, 0.048, "The final world serves v3521, released at 60%.", 11, ink, True)
    fig.savefig(d / "evolution.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    draw()
