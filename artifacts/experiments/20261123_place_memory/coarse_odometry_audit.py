"""Estimate relative camera displacement from coarse pixels and the command alone."""

import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from saccade import data as D
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
SEED = 20261123
CAP = 257
ACTION_SHIFT = np.array([(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)])


def periphery(frames):
    """The Classic 7x9 map, with each 7x7 RGB cell average-pooled to 3x3."""
    tile = frames[:, :49].reshape(len(frames), 7, 7, 9, 7, 3).transpose(0, 1, 3, 2, 4, 5)
    regions = [(0, 3), (2, 5), (4, 7)]
    x = [np.round(tile[..., a:b, c:d, :].mean(axis=(-3, -2), dtype=np.float32))
         for a, b in regions for c, d in regions]
    return np.concatenate(x, axis=-1)


def motion(rgb, actions):
    result = np.zeros((len(actions), 2), dtype=np.int16)
    margin = np.full(len(actions), np.nan)
    row, col = np.indices((7, 9))
    for command, (dy, dx) in enumerate(ACTION_SHIFT[1:], start=1):
        idx = np.flatnonzero(actions == command)
        yy, xx = row + dy, col + dx
        common = (yy >= 0) & (yy < 7) & (xx >= 0) & (xx < 9)
        # Exclude the player sprite under either correspondence hypothesis.
        common &= ~((row == 3) & (col == 4)) & ~((yy == 3) & (xx == 4))
        cur_y, cur_x = row[common], col[common]
        new = rgb[idx + 1][:, cur_y, cur_x]

        def cost(prev_y, prev_x):
            err = np.abs(new - rgb[idx][:, prev_y, prev_x]).mean(-1)
            keep = int(.8 * err.shape[-1])
            return np.partition(err, keep - 1, axis=-1)[:, :keep].mean(-1)

        stay, move = cost(cur_y, cur_x), cost(yy[common], xx[common])
        result[idx[move < stay]] = dy, dx
        margin[idx] = np.abs(move - stay)
    return result, margin


def read_episode(ep, labels, s):
    length = min(CAP, ep.T + 1)
    rows = [[(0, 1, t, 4, 4) for t in range(length)]]
    batch = D.gather([ep], rows)
    actions = batch["prev_action"][0, 1:]
    tick = perf_counter()
    estimate, margin = motion(periphery(batch["frames"][0]), actions)
    elapsed = perf_counter() - tick
    sl = slice(s, s + length)
    truth = np.diff(labels["s_pos"][sl].astype(int), axis=0)
    intended = ACTION_SHIFT[np.where(actions <= 4, actions, 0)]
    assert np.all((truth == intended).all(1) | (truth == 0).all(1))
    return {
        "correct": (estimate == truth).all(-1),
        "attempt_only": (intended == truth).all(-1),
        "move_command": (actions >= 1) & (actions <= 4),
        "moved": (truth != 0).any(1),
        "night": labels["s_light"][sl][1:] < .5,
        "margin": margin,
        "error": estimate - truth,
        "attempt_error": intended - truth,
        "processing_s": elapsed,
    }


def summarize(rows):
    keys = ("correct", "attempt_only", "move_command", "moved", "night", "margin")
    z = {k: np.concatenate([r[k] for r in rows]) for k in keys}
    masks = {
        "all": np.ones(len(z["correct"]), bool),
        "move_commands": z["move_command"],
        "actually_moved": z["move_command"] & z["moved"],
        "blocked": z["move_command"] & ~z["moved"],
        "night_move_commands": z["move_command"] & z["night"],
    }
    out = {name: {"n": int(use.sum()), **{k: float(z[k][use].mean()) for k in ("correct", "attempt_only")}}
           for name, use in masks.items()}
    lower = np.nanquantile(z["margin"], .1)
    low = z["move_command"] & (z["margin"] <= lower)
    out["bottom_decile_of_visual_margins"] = {"n": int(low.sum()), "correct": float(z["correct"][low].mean())}
    for key in ("error", "attempt_error"):
        intervals = []
        for row in rows:
            displacement = np.concatenate((np.zeros((1, 2)), row[key].cumsum(0)))
            intervals.extend((displacement[16:] == displacement[:-16]).all(1))
        out[f"{key}_16_frame_relative_pose"] = {"n": len(intervals), "correct": float(np.mean(intervals))}
    return {"episodes": len(rows), "rows": out,
            "CPU_pool_and_alignment_ms_per_transition": 1000 * sum(r["processing_s"] for r in rows) / len(z["correct"])}


def main():
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    choose = np.flatnonzero((labels["ep_eps"] < .99) & (labels["ep_T"] >= 64))
    ids = np.sort(np.random.default_rng(SEED).choice(choose, 48, replace=False))
    episodes = S.episodes(labels)
    offs = np.r_[0, np.cumsum(labels["ep_T"] + 1)]
    rows = [read_episode(episodes[i], labels, offs[i]) for i in ids]
    out = {"dev_episodes": ids.tolist(), "prefix_cap": CAP, **summarize(rows)}
    (HERE / "coarse_odometry_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
