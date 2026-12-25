"""The judge's questions and their true answers, from the simulator (PLAN.md, 2). Nothing here knows of Saccade or of any memory.

    V=~/.cache/sims/memory-maze-venv/bin/python
    $V panel.py cells G [G ...]     # -> OUT/cells-G.npz: for the chosen frames, when each cell's surface was last in view
    $V panel.py join dev            # -> OUT/dev.npz: every question of the split
    $V panel.py join turns          # -> OUT/turns.npz: only cells, at the end of whole turns on the spot (batches 130 and 131)

A cell is 7 x 7 pixels; nine of its pixels (rows and columns 1, 3, 5) are followed. A pixel's surface point is where its ray meets the
scene. It was in view at an earlier frame if it falls inside that picture and a ray from that camera reaches the same point (within a millimetre;
not the same piece by name: floors and walls are made of overlapping pieces). Mazes don't change, so one scene serves the whole episode.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

import collect as C

OUT = C.RAW.parent / "panel"
SPLITS = {"dev": range(2, 6), "final": range(6, 10), "turns": range(130, 132)}
FRAMES, LONG, RECENT, ENOUGH = 48, 65, 8, 5                              # frames per maze; steps; steps; points of a cell's nine
FOCAL, MID = 32 / np.tan(np.radians(40)), 32.                            # 64 x 64 pixels, 80 degrees; the first 63 are kept
at = (7 * np.arange(9)[:, None] + np.array([1, 3, 5])).ravel()           # the 27 rows (and columns) of followed pixels
PIXEL = np.stack(np.meshgrid(at, at, indexing="ij"), -1).reshape(9, 3, 9, 3, 2).transpose(0, 2, 1, 3, 4).reshape(729, 2)     # cell, then its nine
RAY = np.stack([(PIXEL[:, 1] + .5 - MID) / FOCAL, -(PIXEL[:, 0] + .5 - MID) / FOCAL, -np.ones(729)], 1)
SKY, FLOOR, WALL, OBJECT = 0, 1, 2, 3
MIXED, NEW, JUST, MIDDLE, RETURN = 0, 1, 2, 3, 4


def cast(z, origin, direction):
    """Unit directions -> the geom each ray meets (-1: none) and how far."""
    n = len(direction)
    geom, far = np.empty(n, np.int32), np.empty(n)
    mujoco.mj_multiRay(z.m, z.d, origin.copy(), np.ascontiguousarray(direction).ravel(), np.array([1, 1, 1, 1, 1, 0], np.uint8), 1, -1, geom, far, None, n, 200.)
    return geom, far


def scene(g, j):
    z = C.new(g, j)[0]
    for i in range(z.m.ngeom):
        if z.m.geom(i).name.startswith("walker/"):
            z.m.geom_group[i] = 5                                        # the camera's own body is never in its way
    kind = np.array([WALL if z.walls[i] or "wall" in z.m.geom(i).name else OBJECT if i in z.geoms else FLOOR for i in range(z.m.ngeom)])
    return z, kind


def surface(z, cam, rot, which=slice(None)):
    """The scene points the chosen pixels show, and their geoms."""
    d = RAY[which] @ rot.T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    geom, far = cast(z, cam, d)
    return cam + d * np.where(geom >= 0, far, 0)[:, None], geom, d


def in_view(z, cam, rot, x, geom):
    """Points x of one frame in every earlier camera -> seen [frames, points], and the pixel (row, column) each fell on."""
    rel = np.einsum("spi,sij->spj", x[None] - cam[:, None], rot)
    w = np.maximum(-rel[..., 2], 1e-9)
    px = np.stack([MID - FOCAL * rel[..., 1] / w, MID + FOCAL * rel[..., 0] / w], -1)
    inside = (rel[..., 2] < -0.05) & (px >= 0).all(-1) & (px < 63).all(-1) & (geom >= 0)
    seen = np.zeros(inside.shape, bool)
    for s in np.flatnonzero(inside.any(1)):
        i = np.flatnonzero(inside[s])
        v = x[i] - cam[s]
        far = np.linalg.norm(v, axis=1)
        seen[s, i] = np.abs(cast(z, cam[s], v / far[:, None])[1] - far) < 1e-3
    return seen, np.where(inside[..., None], px, 0).astype(int)


def frames(z, cam, rot, shown, rng):
    """A third of the frames where the most cell centres had been out of view for LONG steps, at least 8 apart; up to a third where an object
    comes back after LONG steps; the rest at random."""
    centre, score = np.arange(4, 729, 9), {}
    for t in range(LONG + 8, len(cam), 8):
        x, geom, _ = surface(z, cam[t], rot[t], centre)
        seen = in_view(z, cam[:t], rot[:t], x, geom)[0]
        score[t] = int((seen[:t - LONG + 1].any(0) & ~seen[t - LONG + 1:].any(0)).sum())
    best = sorted(score, key=lambda t: -score[t])[:FRAMES // 3]
    back = set()
    for o in range(1, shown.max() + 1):
        on = np.flatnonzero((shown == o).any((1, 2)))
        for b in on[1:][np.diff(on) >= LONG]:                            # the first of three frames where it fills a sixth of some cell
            fills = [t for t in range(b, min(b + 3, len(cam))) if (shown[t] == o).reshape(9, 7, 9, 7).sum((1, 3)).max() >= 8]
            back |= set(fills[:1])
    back = rng.permutation(sorted(back - set(best)))[:FRAMES // 3].astype(int)
    chosen = np.concatenate([best, back])
    rest = np.setdiff1d(np.arange(LONG + 8, len(cam)), chosen)
    return np.sort(np.concatenate([chosen, rng.choice(rest, FRAMES - len(chosen), replace=False)])).astype(int)


def rounds(who, action, rng):
    """The last four frames of whole turns on the spot (20 forced commands to one side): what was in view as the turn began comes back."""
    spin = np.r_[0, (who == C.FORCED) & np.isin(action, (2, 3)), 0]
    start, stop = (np.flatnonzero(np.diff(spin) == v) for v in (1, -1))
    ends = np.concatenate([np.arange(b, a, -C.ROUND) for a, b in zip(start, stop) if b - a >= C.ROUND] or [np.empty(0, int)])
    t = np.unique((ends[:, None] - np.arange(4)).ravel())
    return np.sort(rng.permutation(t[t >= 30])[:FRAMES])


def cells(g):
    raw, out = np.load(C.RAW / f"raw-{g:05d}.npz"), []
    for j in range(C.N):
        q = lambda k: raw[f"{j}_{k}"]
        z, kind = scene(g, j)
        assert np.array_equal(z.layout, q("layout")) and np.allclose(z.d.geom_xpos[z.geoms], q("objects"))
        cam, rot, image, depth = q("cam"), q("rot").reshape(-1, 3, 3), q("image")[..., :3], q("depth").reshape(-1, 81)
        rng = np.random.default_rng([C.SEED, g, j, 4])
        for t in (rounds(q("who"), q("action"), rng) if g in SPLITS["turns"] else frames(z, cam, rot, q("shown"), rng)):
            t = int(t)
            x, geom, d = surface(z, cam[t], rot[t])
            seen, px = in_view(z, cam[:t], rot[:t], x, geom)
            ago, nine = t - np.arange(t), seen.reshape(t, 81, 9)
            count, sky = nine.sum(-1), (geom.reshape(81, 9) < 0).any(1)
            old, recent, just = (count[(ago >= lo) & (ago <= hi)] for lo, hi in ((LONG, 9999), (1, LONG - 1), (1, RECENT)))
            top = lambda c: c.max(0) if len(c) else np.zeros(81, int)
            past = np.linalg.norm(x[None] - cam[:t, None], axis=-1)
            cos = np.einsum("spi,pi->sp", x[None] - cam[:t, None], d) / np.maximum(past, 1e-9)
            angle = np.degrees(np.arccos(np.clip(cos.reshape(t, 81, 9).mean(-1), -1, 1)))      # between then and now, averaged over the cell
            whole = count >= ENOUGH
            label = np.select([sky, count.sum(0) == 0, top(just) >= ENOUGH, (top(old) >= ENOUGH) & (recent.sum(0) == 0),
                               (top(recent) >= ENOUGH) & (just.sum(0) == 0)], [MIXED, NEW, JUST, RETURN, MIDDLE], MIXED)

            def copy(ok):
                """The cell's nine colours as the most similar whole sighting among `ok` showed them; its angle, and how much farther it was."""
                a = np.where(whole & ok[:, None], angle, np.inf)
                s = a.argmin(0) if t else np.zeros(81, int)
                has, k = np.isfinite(a[s, np.arange(81)]), np.arange(729).reshape(81, 9)
                rgb, vis = image[s[:, None], px[s[:, None], k, 0], px[s[:, None], k, 1]].astype(float), nine[s, np.arange(81)]
                mean = (rgb * vis[..., None]).sum(1) / np.maximum(vis.sum(1), 1)[:, None]
                rgb = np.where(vis[..., None], rgb, mean[:, None])
                far = past[s[:, None], k].mean(1) / np.maximum(np.linalg.norm(x - cam[t], axis=1).reshape(81, 9).mean(1), 1e-9)
                return np.where(has[:, None, None], rgb, -1).astype(np.int16), np.where(has, a[s, np.arange(81)], -1), np.where(has, far, -1)
            before, today = copy(ago >= LONG), image[t][PIXEL[:, 0], PIXEL[:, 1]].reshape(81, 9, 3)
            late = copy((ago >= 5) & (ago < LONG))
            last = np.where(whole.any(0), whole[::-1].argmax(0) + 1, 0)                          # steps since the cell was last whole in view
            ray = np.einsum("pi,i->p", x[4::9] - cam[t], -rot[t][:, 2])
            gap = np.where(sky, 0, np.abs(ray / depth[t] - 1))                                  # the ray's distance against the drawn picture's
            kinds = np.where(geom >= 0, kind[geom], SKY).reshape(81, 9)
            out.append(dict(batch=np.full(81, g), slot=np.full(81, j), size=np.full(81, int(q("size"))), t=np.full(81, t), cell=np.arange(81), label=label,
                            last=last, kind=kinds[:, 4], on_object=(kinds == OBJECT).sum(1), angle=before[1], farther=before[2],
                            today=today, before=before[0], late=late[0], gap=gap))
        z.env.close()
        print(g, j, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"cells-{g:05d}.npz", **{k: np.concatenate([o[k] for o in out]) for k in out[0]})


def history(q, t):
    """What a player knows without eyes: its last nine commands and last three motions, before step t."""
    cam, rot, a = q("cam"), q("rot"), q("action")
    done = np.array([C.motion((cam[i], rot[i]), (cam[i + 1], rot[i + 1])) for i in range(len(a))])
    ago = lambda k: np.maximum(np.asarray(t) - k, 0)
    return np.concatenate([np.stack([a[ago(k)] for k in range(1, 9)], 1), np.concatenate([done[ago(k)] for k in (1, 2, 3)], 1)], 1)


def join(split):
    """Every question of a split. A maze's number is its place in the split; mazes 2i and 2i + 1 have one size and lend each other contents."""
    order = sorted(((g, j) for g in SPLITS[split] for j in range(C.N)), key=lambda v: (sum(v) % 2, v))     # the 9 x 9 mazes first
    number = {v: n for n, v in enumerate(order)}
    parts = [np.load(OUT / f"cells-{g:05d}.npz") for g in SPLITS[split]]
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    c["maze"] = np.array([number[v] for v in zip(c.pop("batch").tolist(), c.pop("slot").tolist())])
    i = np.lexsort((c["cell"], c["t"], c["maze"]))
    out = {f"cell_{k}": v[i] for k, v in c.items()}
    move, draw, count = [], [], []
    for n, (g, j) in enumerate(order if split != "turns" else []):       # (no forks there)
        raw = np.load(C.RAW / f"raw-{g:05d}.npz")
        q = lambda k: raw[f"{j}_{k}"]
        t, action, goal, sizes = q("fork_t"), q("action"), q("goal"), len(q("colours"))
        move.append(dict(maze=np.full(len(t), n), t=t, recorded=action[t], motion=q("fork_motion"), motion_no_walls=q("fork_motion_no_walls"),
                         against=q("wall")[t - 1] > 0, past=history(q, t)))
        draw.append(dict(maze=np.full(len(q("fork_drawn")), n), t=t[q("fork_drawn")], fork=q("fork_drawn")))
        # A question about reward: a step, a command, and what it touches. Every step or fork that touches one object, and as many that touch none.
        real = np.stack([np.arange(len(action)), action, q("touched")], 1)
        fork = np.stack([np.repeat(t, 6), np.tile(np.arange(6), len(t)), q("fork_touched").ravel()], 1)
        row = np.concatenate([real, fork[fork[:, 1] != np.repeat(action[t], 6)]])
        hit = row[np.isin(row[:, 2], 1 << np.arange(sizes))]
        near = np.linalg.norm(q("cam")[row[:, 0], None, :2] - q("objects")[None, :, :2], axis=-1).min(1) < 3
        none = row[(row[:, 2] == 0) & near]
        none = none[np.random.default_rng([C.SEED, g, j, 5]).permutation(len(none))[:len(hit)]]
        row = np.concatenate([hit, none])
        count.append(dict(maze=np.full(len(row), n), t=row[:, 0], action=row[:, 1], prompt=goal[row[:, 0]], objects=np.full(len(row), sizes),
                          touched=np.where(row[:, 2] > 0, np.log2(np.maximum(row[:, 2], 1)).astype(int), -1)))
    for name, rows in (("move", move), ("draw", draw), ("count", count)) if split != "turns" else ():
        out.update({f"{name}_{k}": np.concatenate([r[k] for r in rows]) for k in rows[0]})
    out["mazes"] = np.array(order)
    np.savez_compressed(OUT / f"{split}.npz", **out)
    print(split, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    if sys.argv[1] == "join":
        join(sys.argv[2])
    else:
        for g in sys.argv[2:]:
            cells(int(g))
