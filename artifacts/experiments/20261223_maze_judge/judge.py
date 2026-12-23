"""Grades a model's answers to the panel's questions (PLAN.md, 2). It knows the panel and the answers: no model, no memory, no Saccade.

    python judge.py PANEL.npz ANSWERS.npz OUT.json

ANSWERS holds any of these, one row per row of the panel:
  recall [cells, 4]        the error of each cell of the frame, drawn with: its own memory; none; average contents; another maze's contents
                           (the maze it is paired with, 2i and 2i + 1), everything else equal. Further recall_NAME arrays are reported, never judged.
                           On the panel of whole turns, the judged cells are those last in view 9 to 64 steps ago
  parts [cells, 1 + n]     reported: with its own memory; then with one part removed at a time (PARTS)
  distance [cells, 2]      reported: log (distance read from the token / true), of the real token and of one drawn from pure noise
  move [forks, 6, 3]       the motion predicted for each command from the recorded past: forward, left (metres), turn to the left (radians)
  move_prompt              the same with another prompt on the picture's frame
  draw [drawn, 6, 6]       the error of the picture predicted for command a (row) against the true picture after command b (column)
  count [rows, 6]          the probability of a reward if the prompt were object 0, 1, ... (nan beyond the maze's objects)
Intervals are 95%, resampling the pairs of mazes within each size.
"""
import json, sys
from pathlib import Path

import numpy as np

SIMILAR, WALL, MARGIN = 30, 0.05, 0.02                                   # degrees; metres a wall must change; the share of its error that counts:
                                                                         # what a gain must save at least, and a guard may lose at most
NEW, JUST, MIDDLE, RETURN = 1, 2, 3, 4                                   # panel.py's labels
ARMS = ("none", "average contents", "another maze's contents")


def interval(v, maze, large, draws=4000):
    pair, boot = maze // 2, np.random.default_rng(0)
    ids, inv = np.unique(pair, return_inverse=True)
    s, c, big = np.bincount(inv, v), np.bincount(inv), np.array([large[pair == i][0] for i in ids])
    num, den = 0, 0
    for q in np.unique(big):
        i = np.flatnonzero(big == q)[boot.integers((big == q).sum(), size=(draws, (big == q).sum()))]
        num, den = num + s[i].sum(1), den + c[i].sum(1)
    return [float(v.mean()), *np.percentile(num / den, [2.5, 97.5]).tolist()]


def tested(v, maze, large):
    """A quantity that should be above zero: pooled with its interval, and in each size."""
    return {"all": interval(v, maze, large), "9x9": float(v[~large].mean()), "15x15": float(v[large].mean()), "rows": len(v), "pairs of mazes": len(np.unique(maze // 2))}


def above(r, least=1e-9):
    """Its interval and both sizes above `least` (by default: rounding is not a gain)."""
    return min(r["all"][1], r["9x9"], r["15x15"]) > least


def recall(p, e, turns=False):
    label, maze, large = p["cell_label"], p["cell_maze"], p["cell_size"] == 15
    back, similar, thing = label == (MIDDLE if turns else RETURN), p["cell_angle"] < SIMILAR, p["cell_on_object"] >= 5

    def saved(m):
        return {"cells": int(m.sum()), "error with its own": float(e[m, 0].mean()), **{f"saved against {a}": tested(e[m, i + 1] - e[m, 0], maze[m], large[m]) for i, a in enumerate(ARMS)}}
    if turns:                                                            # what was in view as the turn began
        out = {"after a whole turn": saved(back), "in view within 8 steps": saved(label == JUST)}
        refs = [out["after a whole turn"][f"saved against {a}"] for a in ARMS]
        least = MARGIN * e[back, 0].mean()
        return out | {"verdict": "harm" if any(r["all"][2] < -least for r in refs) else "gain" if all(above(r, least) for r in refs) else "unclear"}
    groups = {"long returns": back, "long returns, seen from a similar direction": back & similar, "long returns, from other directions only": back & ~similar,
              "long returns, objects": back & thing, "long returns, walls": back & (p["cell_kind"] == 2) & ~thing, "long returns, floor": back & (p["cell_kind"] == 1) & ~thing,
              "out of view for 9 to 64 steps": label == MIDDLE, "in view within 8 steps": label == JUST, "never in view": label == NEW}
    out = {k: saved(m) for k, m in groups.items() if len(np.unique(maze[m] // 2)) > 1 and len(np.unique(large[m])) == 2}
    cost = {k: interval(e[label == q, 0] - (1 + MARGIN) * e[label == q, 1], maze[label == q], large[label == q]) for k, q in (("in view within 8 steps", JUST), ("never in view", NEW))}
    out["cost beyond the margin elsewhere"] = cost
    # Better than no memory, than average contents and than another maze's: on long returns together, and never worse on those seen only from
    # other directions, which copying can't serve (Codex, 20261223_ap15_review: both could hide behind the first two references).
    refs = [[out[k][f"saved against {a}"] for a in ARMS] for k in ("long returns", "long returns, from other directions only")]
    least = [MARGIN * e[m, 0].mean() for m in (back, back & ~similar)]
    harm = [any(r["all"][2] < -x for r in q) for q, x in zip(refs, least)] + [c[1] > 0 for c in cost.values()]
    out["from other directions"] = "harm" if harm[1] else "gain" if all(above(r, least[1]) for r in refs[1]) else "unclear"
    out["verdict"] = "harm" if any(harm) else "gain" if all(above(r, least[0]) for r in refs[0]) else "unclear"
    return out


PARTS = ("the record", "recalling while writing", "the direction in the choice", "turning what is recalled")


def parts(p, e):
    """What removing each part costs, as a share of the error (above zero: the part helps)."""
    maze, large, out = p["cell_maze"], p["cell_size"] == 15, {}
    apart = lambda p: (p["cell_label"] == RETURN) & (p["cell_angle"] >= SIMILAR)
    for k, q in (("long returns", RETURN), ("long returns, from other directions only", apart), ("out of view for 9 to 64 steps", MIDDLE), ("in view within 8 steps", JUST), ("never in view", NEW)):
        m = q(p) if callable(q) else p["cell_label"] == q
        if len(np.unique(maze[m] // 2)) > 1:
            out[k] = {name: [100 * v / e[m, 0].mean() for v in interval(e[m, i] - e[m, 0], maze[m], large[m])] for i, name in enumerate((f"{q}, % of the error" for q in PARTS), 1)}
    return out


def distance(p, d):
    solid = p["cell_label"] != 0
    return {k: {"median error, %": 100 * float(np.median(np.abs(np.expm1(d[solid, i])))), "within 15%, % of cells": 100 * float((np.abs(d[solid, i]) < 0.15).mean())} for i, k in enumerate(("real token", "drawn from pure noise"))}


def follows(d, apart):
    """d [n, 6, 6]: how far the answer for command a (row) is from the truth after command b (column); apart: the pairs whose truths differ.
    -> per moment, how much nearer an answer is to its own command's truth than to the others' (an answer that ignores the command: exactly
    0), and the share of commands whose own truth is the nearest."""
    own = np.einsum("naa->na", d)[:, :, None]
    beats = np.where(apart, d > own, True).all(2)
    return ((d - own) * apart).sum((1, 2)) / np.maximum(apart.sum((1, 2)), 1), 100 * float(beats[apart.any(2)].mean())


def size(x):
    return np.linalg.norm(x, axis=-1)                                    # a radian counts as a metre


def held_back(p, y):
    """The share of the motion without walls that a prediction withholds, per command."""
    free = p["move_motion_no_walls"][..., :2]
    return ((free - y[..., :2]) * free).sum(-1) / np.maximum((free ** 2).sum(-1), 1e-9)


def move(p, y, other=None):
    maze, large, true, free = p["move_maze"], p["move_large"], p["move_motion"], p["move_motion_no_walls"]
    effect, error, recorded = size((true - free)[..., :2]), size((y - true)[..., :2]), p["move_recorded"]
    rest = np.arange(6) != recorded[:, None]
    apart = size(true[:, :, None] - true[:, None]) > WALL
    nearer, nearest = follows(size(y[:, :, None] - true[:, None]), apart)
    # First meetings: the step before touched no wall, so nothing but sight tells. Commands not taken, that would have moved the body 10 cm.
    asked = rest & ~p["move_against"][:, None] & (size(free[..., :2]) > 0.1)
    hit, open_ = asked & (effect > WALL), asked & (effect < 1e-6)
    speed = np.digitize(size(free[..., :2]), np.quantile(size(free[..., :2])[hit], [.25, .5, .75]))
    cell, row, col = np.arange(6) * 4 + speed, *np.nonzero(hit)

    def apart(q):
        """Held back at a wall, minus in the open, for the same command at the same speed."""
        b = held_back(p, q)
        rest_ = np.array([b[open_ & (cell == c)].mean() if (open_ & (cell == c)).any() else np.nan for c in range(24)])
        return b[hit] - rest_[cell[hit]]
    ok = np.isfinite(apart(true))
    mine, blind, truth = (apart(q)[ok] for q in (y, p["move_blind"], true))
    row = row[ok]
    out = {"moments": len(y), "first meetings with a wall": int(ok.sum()), "held back at a wall beyond the open, of the motion": tested(mine, maze[row], large[row]), "truly": float(truth.mean()),
           "without seeing": float(blind.mean()), "beyond what blindness gives": tested(mine - blind, maze[row], large[row]),
           "error there (m)": float(error[hit].mean()), "error in the open (m)": float(error[open_].mean()), "error of the turn (radians)": float(np.abs(y - true)[..., 2].mean()),
           "nearer to its own command's motion than to the others' (m)": tested(nearer, maze, large), "commands whose own motion is nearest, %": nearest}
    out["knows walls"] = above(out["held back at a wall beyond the open, of the motion"]) and above(out["beyond what blindness gives"])
    out["follows commands"] = above(out["nearer to its own command's motion than to the others' (m)"]) and nearest > 50
    if other is not None:
        out["cost of another prompt beyond the margin (m)"] = interval((size((other - true)[..., :2]) - (1 + MARGIN) * error).mean(1), maze, large)
        out["the prompt moves the body"] = out["cost of another prompt beyond the margin (m)"][1] > 0
    return out


def draw(p, d):
    maze, large, fork = p["draw_maze"], p["draw_large"], p["draw_fork"]
    m = p["draw_motion"]
    apart = size(m[:, :, None] - m[:, None]) > WALL                      # commands that lead to different views from there
    v, nearest = follows(d, apart)
    out = {"moments": len(fork), "saved against the other commands' pictures": tested(v, maze, large), "commands whose own picture is nearest, %": nearest}
    out["pictures follow commands"] = above(out["saved against the other commands' pictures"]) and nearest > 50
    return out


def count(p, y):
    maze, large, touched, n = p["count_maze"], p["count_large"], p["count_touched"], p["count_objects"]
    real, y = np.arange(6) < n[:, None], np.clip(np.nan_to_num(y), 1e-4, 1 - 1e-4)
    loss = lambda q: (-np.where(np.arange(6) == touched[:, None], np.log(q), np.log(1 - q)) * real).sum(1) / n
    hit, base = touched >= 0, np.clip(np.broadcast_to(1 / n[:, None], y.shape), 1e-4, 1 - 1e-4)
    right = y[hit, touched[hit]]
    wrong = np.where(real[hit] & (np.arange(6) != touched[hit][:, None]), y[hit], -1).max(1)
    out = {"touches": int(hit.sum()), "P(reward), the prompted object touched": float(right.mean()), "P(reward), another touched": float(((y * real).sum(1)[hit] - right).sum() / (n[hit] - 1).sum()),
           "P(reward), none touched": float((y * real)[~hit].sum() / real[~hit].sum()), "touches where the right prompt pays most, %": 100 * float((right > wrong).mean()),
           "saved against knowing the touch but not the prompt (nats)": tested((loss(base) - loss(y))[hit], maze[hit], large[hit])}
    out["follows the prompt"] = above(out["saved against knowing the touch but not the prompt (nats)"])
    return out


def load(path):
    p = dict(np.load(path))
    large = np.zeros(len(p["mazes"]), bool)
    large[p["cell_maze"]] = p["cell_size"] == 15
    if "move_maze" in p:
        p["move_blind"] = np.load(Path(path).with_name(Path(path).stem + "-blind.npz"))["motion"]
        for k in ("move", "draw", "count"):
            p[f"{k}_large"] = large[p[f"{k}_maze"]]
        at = {v: i for i, v in enumerate(zip(p["move_maze"].tolist(), p["move_t"].tolist()))}
        p["draw_motion"] = p["move_motion"][[at[v] for v in zip(p["draw_maze"].tolist(), p["draw_t"].tolist())]]
    return p


def grade(p, a):
    turns = "move_maze" not in p
    out = {k: recall(p, a[k].astype(np.float64), turns) for k in a if k.startswith("recall")}
    if "move" in a and not turns:
        out["move"] = move(p, a["move"], a.get("move_prompt"))
    return out | {k: f(p, a[k].astype(np.float64)) for k, f in (("draw", draw), ("count", count), ("parts", parts), ("distance", distance)) if k in a and not (turns and k in ("draw", "count"))}


if __name__ == "__main__":
    out = grade(load(sys.argv[1]), dict(np.load(sys.argv[2])))
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
