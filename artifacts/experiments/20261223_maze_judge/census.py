"""What the corpus covers, by the four questions (PLAN.md, 1). Data only, the first corpus and the new one by the same code.

    python census.py v1 G [G ...] | v2 G [G ...]        # -> census-NAME.json and a printed table

Whether a cell's centre was in view is read from the recorded depth images: it falls inside the earlier picture and that pixel's depth
agrees within 8%. (The judge's panel uses rays in the simulator instead; `panel.py` is checked against this.)
"""
import collections, json, sys
from pathlib import Path

import numpy as np

HOME = Path.home() / ".cache/saccade_runs"
RAW = {"v1": HOME / "20261222_maze_3d/raw", "v2": HOME / "20261223_maze_judge/raw"}
FOCAL, MID, FRAMES = 32 / np.tan(np.radians(40)), 32., 12
px = (7 * np.arange(9) + 3.5 - MID) / FOCAL
RAY = np.stack([np.tile(px, 9), -np.repeat(px, 9), -np.ones(81)], 1)


def moves(cam, rot):
    f = -rot[:, :2, 2]
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    s, a, b = np.diff(cam[:, :2], axis=0), f[:-1], f[1:]
    return np.stack([(s * a).sum(1), a[:, 0] * s[:, 1] - a[:, 1] * s[:, 0], np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))], 1)


def last_seen(cam, rot, depth, code, t):
    """Per cell of frame t: steps since its centre was in view, and since it was from within 30 degrees of today's direction (0: never)."""
    x = cam[t] + (RAY * depth[t][:, None]) @ rot[t].T
    rel = np.einsum("spi,sij->spj", x[None] - cam[:t, None], rot[:t])
    w = np.maximum(-rel[..., 2], 1e-9)
    c, r = MID + FOCAL * rel[..., 0] / w, MID - FOCAL * rel[..., 1] / w
    on = (rel[..., 2] < -0.05) & (c >= 0) & (c < 63) & (r >= 0) & (r < 63)
    d = 0.1 * 1000 ** (code[np.arange(t)[:, None], np.where(on, r, 0).astype(int), np.where(on, c, 0).astype(int)] / 255.)
    seen = on & (np.abs(np.log(d / w)) < 0.08)
    a, b = x[None] - cam[:t, None], x - cam[t]
    near = np.einsum("spi,pi->sp", a, b) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1) > np.cos(np.pi / 6)
    ago = lambda m: np.where(m.any(0), m[::-1].argmax(0) + 1, 0)
    return ago(seen), ago(seen & near), depth[t] < 99


def maze(q, name, rng):
    cam, rot, a, reward = q("cam").astype(float), q("rot").reshape(-1, 3, 3).astype(float), q("action"), q("reward")
    m, layout, T = moves(cam, rot), q("layout"), len(a)
    ahead, squares = np.isin(a, (1, 4, 5)), np.floor(cam[:, :2] / 2 + layout.shape[0] / 2).astype(int)
    stall = ahead & (m[:, 0] < 0.1) & (np.r_[0, m[:-1, 0]] < 0.5)          # commanded forward, and hardly moved

    def turns(steps, angle):                                              # stretches that turn that far while moving less than a metre
        yaw = np.r_[0, np.cumsum(m[:, 2])]
        on = (np.abs(yaw[steps:] - yaw[:-steps]) > np.radians(angle)) & (np.linalg.norm(cam[steps:, :2] - cam[:-steps, :2], axis=1) < 1)
        return (np.diff(np.r_[0, on]) == 1).sum()
    out = {"steps": T, "forward commands": ahead.sum(), "stalls": stall.sum(), "mazes with a stall": stall.any(), "free squares": (layout > 0).sum(),
           "squares entered": len({tuple(s) for s in squares}), "rewards": (reward > 0).sum(), "turns of 120 degrees on the spot": turns(8, 120), "full turns on the spot": turns(24, 330),
           "commands that do nothing": (a == 0).sum()}
    if name == "v2":
        wall, touched, shown = q("wall") > 0, q("touched"), q("shown_pixels") >= 6
        onset = wall & ~np.r_[False, wall[:-1]]
        goal, seen = q("goal"), np.maximum.accumulate(shown, 0)
        k = np.arange(T + 1)
        new = touched & ~np.r_[0, touched[:-1]].astype(touched.dtype)
        out |= {"steps against a wall": wall.sum(), "walls met": onset.sum(), "walls met with motion": (onset & (np.r_[0, m[:-1, 0]] > 0.2)).sum(),
                "of them, moving again within 10 steps": sum(bool((m[t + 1:t + 11, 0] > 0.2).any()) for t in np.flatnonzero(onset)),
                "touches of another object": sum(bin(int(v) & ~(1 << int(goal[t]))).count("1") for t, v in enumerate(new)),
                "frames": T + 1, "frames with an object (6 pixels or more)": shown.any(1).sum(), "prompted object in view": shown[k, goal].sum(),
                "prompted object seen before, out of view": (seen[k, goal] & ~shown[k, goal]).sum()}
    code, depth = q("image")[..., 3], q("depth").reshape(T + 1, 81).astype(float)
    for t in np.sort(rng.choice(np.arange(64, T + 1), FRAMES, replace=False)):
        last, near, solid = last_seen(cam, rot, depth, code, int(t))
        for k, v in {"cells": solid, "cells never seen": last == 0, "cells last seen 9-64 steps ago": (last > 8) & (last < 65), "cells last seen 65+ steps ago": last >= 65,
                     "of them, seen from a similar direction": (last >= 65) & (near > 0)}.items():
            out[k] = out.get(k, 0) + (v & solid).sum()
    return {k: float(v) for k, v in out.items()}


def table(rows):
    s, n = collections.Counter(), len(rows)
    for r in rows:
        s.update(r)
    per = lambda k, d: 100 * s[k] / max(s[d], 1)
    each = lambda k: s[k] / n
    out = {"mazes": n, "stalls, % of forward commands": per("stalls", "forward commands"), "mazes with a stall, %": 100 * each("mazes with a stall"),
           "squares entered, % of the free ones": per("squares entered", "free squares"), "rewards per maze": each("rewards"),
           "turns of 120 degrees on the spot, per maze": each("turns of 120 degrees on the spot"), "full turns on the spot, per maze": each("full turns on the spot"), "commands that do nothing, %": per("commands that do nothing", "steps"),
           "cells last seen 9-64 steps ago, %": per("cells last seen 9-64 steps ago", "cells"), "cells last seen 65+ steps ago, %": per("cells last seen 65+ steps ago", "cells"),
           "of them, from a similar direction too, %": per("of them, seen from a similar direction", "cells last seen 65+ steps ago"), "cells never seen, %": per("cells never seen", "cells")}
    if s["frames"]:
        out |= {"steps against a wall, %": per("steps against a wall", "steps"), "walls met, per maze": each("walls met"), "walls met with motion, per maze": each("walls met with motion"),
                "of the walls met, moving again within 10 steps, %": per("of them, moving again within 10 steps", "walls met"), "touches of another object, per maze": each("touches of another object"),
                "frames with an object, %": per("frames with an object (6 pixels or more)", "frames"), "prompted object in view, %": per("prompted object in view", "frames"),
                "prompted object seen before, out of view, %": per("prompted object seen before, out of view", "frames")}
    return out


def main():
    name, rows = sys.argv[1], []
    for g in map(int, sys.argv[2:]):
        raw = np.load(RAW[name] / f"raw-{g:05d}.npz")
        for j in range(24):
            q = lambda k: raw[f"{j}_{k}"]
            habit = "bursts" if name == "v2" and q("bursts") else "turns" if f"{j}_turns" in raw and q("turns") else ""
            rows.append((int(q("size")), habit, maze(q, name, np.random.default_rng([g, j]))))
        print(name, g, flush=True, file=sys.stderr)
    groups = {"all": lambda s, b: True, "9x9": lambda s, b: s == 9, "15x15": lambda s, b: s == 15}
    if name == "v2":
        groups |= {"with bursts": lambda s, b: b == "bursts", "with turns": lambda s, b: b == "turns", "neither": lambda s, b: not b}
    out = {k: table(q) for k, f in groups.items() if (q := [r for s, b, r in rows if f(s, b)])}
    Path(f"census-{name}{'-turns' if 'with turns' in out else ''}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{name:52s}" + "".join(f"{k:>13s}" for k in out))
    for k in out["all"]:
        print(f"{k:52s}" + "".join(f"{v[k]:13.2f}" for v in out.values()))


if __name__ == "__main__":
    main()
