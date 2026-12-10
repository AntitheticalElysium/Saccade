"""Render the stored, paired Craftax fixations on their actual observation frames."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from saccade import chooser as C, data as D
from .measure_mobs import Facts

ACQUIRE = 24
COHORTS = (("ordinary", "Ordinary play"),
           ("changed_reward", "Nonzero reward"),
           ("terminal", "Before episode ends"))
COLORS = ((250, 191, 84), (91, 241, 157))


def shares(group, arm):
    indices = np.asarray([r["looks"][arm] for r in group])
    return 100 * np.bincount(indices.ravel(), minlength=49).reshape(7, 7) / indices.size


def representative(group, used):
    """Choose an unused episode nearest the group's median bottom-row share."""
    def bottom(row):
        return np.count_nonzero(np.asarray(row["looks"]["0.8"][0]) // 7 >= 5)
    med = np.median([bottom(row) for row in group])
    return min((r for r in group if r["root"]["key"] not in used),
               key=lambda r: (abs(bottom(r) - med), r["root"]["key"], r["root"]["tick"]))


def heatmap(groups, path):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.65), layout="constrained", sharex=True, sharey=True)
    grid = [shares(group, "0.8") - shares(group, "0.0") for group in groups]
    peak = max(abs(a).max() for a in grid)
    for ax, delta, (_, label) in zip(axes, grid, COHORTS):
        im = ax.imshow(delta, cmap="RdBu_r", vmin=-peak, vmax=peak, extent=(.5, 7.5, 7.5, .5))
        ax.set(title=label, xticks=range(1, 8), yticks=range(1, 8), xlabel="Crop centre column")
        ax.axhline(5.5, ls="--", lw=1, c="#434343", alpha=.65)
        for i in range(7):
            for j in range(7):
                v = delta[i, j]
                if abs(v) >= 2.5:
                    ax.text(j + 1, i + 1, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(v) >= .57 * peak else "#171717")
    axes[0].set_ylabel("Crop centre row")
    fig.colorbar(im, ax=axes, shrink=.84, label="Change vs uniform (percentage points)")
    fig.suptitle("Where the Craftax eye puts its crop", fontsize=16)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def replay(groups, episodes, path):
    picks, used = [], set()
    for group, (_, title) in zip(groups, COHORTS):
        row = representative(group, used)
        root = row["root"]
        episode = episodes[root["episode"]]
        assert root["key"] == episode.key
        used.add(episode.key)
        frames = D.frames_of(episode, root["tick"] - ACQUIRE, root["tick"] - 1)
        assert frames.shape == (ACQUIRE, D.GRID*D.CELL, D.GRID*D.CELL, 3)
        looks = [C.CENTRES[row["looks"][arm][0]].numpy() for arm in ("0.0", "0.8")]
        picks.append((title, frames, looks, root))
    side, unit = 252, 4 * D.CELL
    face = ImageFont.truetype("DejaVuSans.ttf", 19)
    small = ImageFont.truetype("DejaVuSans.ttf", 14)
    frames = []
    for t in range(ACQUIRE):
        canvas = Image.new("RGB", (817, 624), "#171c23")
        draw = ImageDraw.Draw(canvas)
        for c, (title, raw, looks, _) in enumerate(picks):
            x = 14 + c * 270
            draw.text((x, 12), title, font=face, fill="#f4f6fb")
            for i, (trace, color) in enumerate(zip(looks, COLORS)):
                y = 61 + i * 279
                draw.text((x, y - 22), ("Uniform", "80% learned mix")[i], font=small, fill=color)
                im = Image.fromarray(raw[t]).resize((side, side), Image.Resampling.NEAREST)
                canvas.paste(im, (x, y))
                r, c = map(int, trace[t])
                left, top = x + (c-1)*unit, y + (r-1)*unit
                box = (left, top, left + 3*unit - 1, top + 3*unit - 1)
                draw.rectangle((box[0]-1, box[1]-1, box[2]+1, box[3]+1), outline="#101317", width=5)
                draw.rectangle(box, outline=color, width=3)
        draw.text((14, 601), f"Recorded observation {t+1:02d}/{ACQUIRE}  |  same frames in each pair",
                  font=small, fill="#ced5dd")
        frames.append(canvas)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=330, loop=0, optimize=True)
    return [root for _, _, _, root in picks]


def zombie_examples(rows, episodes, path):
    facts = Facts()
    chosen = {}
    for row in rows:
        root = row["root"]
        if root["split"] != "dev":
            continue
        ep = episodes[root["episode"]]
        assert ep.key == root["key"]
        t = np.arange(root["tick"]-ACQUIRE, root["tick"])
        ids = facts.indices(ep, t)
        cells, visible, distance = facts.screen(ids, "zombies")
        windows = np.asarray(row["looks"]["0.8"][0])
        for i in np.flatnonzero((facts.light[ids] < .5) & (visible & (distance <= 2)).any(-1)):
            targets = cells[i, visible[i] & (distance[i] <= 2)]
            hit = bool(np.isin(targets, C.WIN[windows[i]].numpy()).any())
            if hit not in chosen and ep.key not in {item[0].key for item in chosen.values()}:
                chosen[hit] = ep, int(t[i]), int(windows[i]), targets
        if len(chosen) == 2:
            break
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4), layout="constrained")
    from matplotlib.patches import Rectangle

    for hit, ax in zip((True, False), axes):
        ep, tick, window, zombies = chosen[hit]
        ax.imshow(D.frames_of(ep, tick, tick)[0], interpolation="nearest")
        r, c = C.CENTRES[window].numpy()
        unit = D.CELL
        ax.add_patch(Rectangle(((c-1)*unit-.5, (r-1)*unit-.5), 3*unit, 3*unit,
                               fill=False, edgecolor="#5bf19d", linewidth=2))
        for zombie in zombies:
            row, col = divmod(int(zombie), D.GRID)
            ax.add_patch(Rectangle((col*unit-.5,row*unit-.5), unit, unit,
                                   fill=False, edgecolor="#ffd56c", linewidth=2, linestyle="--"))
        ax.set_title("Crop covers a zombie" if hit else "Crop misses the zombie")
        ax.set_axis_off()
    fig.suptitle("Recorded night looks · Green crop · Amber zombie tile", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(directory):
    rows = json.loads((directory / "eval/paired_rows.json").read_text())
    groups = [[r for r in rows if r["root"]["split"] == "dev" and r["root"]["cohort"] == k] for k, _ in COHORTS]
    assert all(len(group) == 100 for group in groups)
    episodes = D.load_split({"data": {"corpus": "artifacts/craftax_support_v2", "monitor_fraction": .05}})["dev"]
    heatmap(groups, directory / "eval/gaze_heatmaps.png")
    examples = replay(groups, episodes, directory / "eval/gaze_replay.gif")
    zombie_examples(rows, episodes, directory / "eval/zombie_gaze.png")
    print(json.dumps(examples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
