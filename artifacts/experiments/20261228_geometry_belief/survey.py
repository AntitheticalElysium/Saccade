"""Diagnostic labels. The actor and world see none of these. No simulator execution."""

import numpy as np
from pathlib import Path
import json, time, sys

HERE = Path(__file__).parent
OUT = HERE / "run"
RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
PICK = np.arange(7, 1000, 8)
BOXES = [2, 4, 6, 8]
DIST, THETA = [v.reshape(-1) for v in np.meshgrid(BOXES, np.deg2rad(np.arange(0, 360, 30)), indexing="ij")]


def last_seen(p):
    return np.maximum.accumulate(np.where(p, np.arange(len(p))[:, None], -3000), 0)


def turn(u, x):
    c, s = np.cos(u), np.sin(u)
    return np.stack([x[..., 0] * c - x[..., 1] * s, x[..., 0] * s + x[..., 1] * c], -1)


def outside(camera, heading, center):
    q = center[None] - camera[:, None, :]
    # Enclosing circle around the 2m square. The real horizontal field is 80°.
    return (q * heading[:, None]).sum(-1) < np.linalg.norm(q, axis=-1) * np.cos(
        np.deg2rad(42) + np.arcsin(np.clip(1.415 / np.maximum(1.0e-9, np.linalg.norm(q, axis=-1)), 0, 1))
    )


def ray_evidence(cam, rot, depth, size, layout):
    px = (7 * np.arange(9) + 3.5 - 32) / (32 / np.tan(np.radians(40)))
    r = np.stack([np.tile(px, 9), -np.repeat(px, 9), -np.ones(81)], 1)
    dirs = np.einsum("fij,pj->fpi", rot, r)
    pos = cam[:, None] + dirs * depth.reshape(len(cam), 81, 1)
    xy = pos[:, :, :2] / 2 + size / 2
    dif = np.abs(xy - xy.round())
    # The camera's hit at a wall lies on a tile edge. Only assign hits with a unique side.
    vertical = (
        (pos[..., 2] > 0.11)
        & (dif.min(-1) < 0.0075)
        & (dif.max(-1) > 0.055)
        & (depth.reshape(len(cam), -1) < 95)
    )
    floor = (np.abs(pos[..., 2]) < 0.045) & (dif.min(-1) > 0.06)
    index = dif.argmin(-1)
    side = xy.copy()
    k, q = np.where(vertical)
    a = index[k, q]
    side[k, q, a] = xy[k, q, a].round() - (dirs[k, q, a] < 0) + 0.5
    cx, cy = np.floor(side).astype(int).transpose(2, 0, 1)
    valid = (cx >= 0) & (cy >= 0) & (cx < size) & (cy < size)
    correct = layout[cy.clip(0, size - 1), cx.clip(0, size - 1)] == floor
    legal = (floor | vertical) & valid
    stats = dict(
        wall=int((vertical & valid).sum()),
        floor=int((floor & valid).sum()),
        wrong=int((~correct & legal).sum()),
    )
    inside = np.floor(cam[:, :2] / 2 + size / 2).astype(int)
    valid_self = layout[inside[:, 1], inside[:, 0]] == 1
    stats["inside"] = int(valid_self.sum())
    # The correctness of a ray's label cannot decide whether it counts as witnessed.
    evidence = np.zeros((len(cam), size * size), bool)
    k, q = np.where(legal)
    evidence[k, cy[k, q] * size + cx[k, q]] = True
    evidence[np.arange(len(cam)), inside[:, 1] * size + inside[:, 0]] = True
    return evidence, stats


def targets(raw, j):
    get = lambda k: raw[f"{j}_{k}"]
    xy, rot = get("cam"), get("rot").reshape(-1, 3, 3)
    v = -rot[:, :2, 2]
    a = np.arctan2(v[:, 1], v[:, 0])
    center = xy[:, :2]
    layout = get("layout")
    size = len(layout)
    assert size == int(get("size"))
    p = np.c_[np.cos(THETA) * DIST, np.sin(THETA) * DIST]
    pt = turn(a[PICK, None], p[None]) + center[PICK, None]
    tile = pt / 2 + size / 2
    ix = np.floor(tile).astype(int)
    safe = (np.abs(tile - tile.round()).min(-1) > 0.04) & (ix >= 0).all(-1) & (ix < size).all(-1)
    i = ix[..., 0].clip(0, size - 1)
    z = ix[..., 1].clip(0, size - 1)
    ii = i + size * z
    hit, stats = ray_evidence(xy, rot, get("depth"), size, layout)
    witnessed = last_seen(hit)[PICK[:, None], ii]
    ux, uy = np.meshgrid(np.arange(size), np.arange(size))
    possible = ~outside(
        center, v / np.linalg.norm(v, axis=1, keepdims=True), np.c_[ux.ravel(), uy.ravel()] * 2 + 1 - size
    )
    visible = last_seen(possible)[PICK[:, None], ii]
    age = PICK[:, None] - witnessed
    occ = (1 - layout[z, i]).astype(np.float32)
    wall = dict(
        wall=occ, ok=safe, witness=age.astype(np.int16), escape=(PICK[:, None] - visible).astype(np.int16)
    )
    px = get("shown_pixels").astype(int)
    obj = get("objects")
    n = len(obj)
    xy = turn(-a[PICK, None], obj[None, :, :2] - center[PICK, None])

    def pad(x, fill):
        return np.pad(x, [(0, 0), (0, 6 - n)] + [(0, 0)] * (x.ndim - 2), constant_values=fill)

    r = pad(px, 0)
    active = np.arange(6)[None] < n
    ago = PICK[:, None] - last_seen(r > 0)[PICK]
    notice = PICK[:, None] - last_seen(r >= 25)[PICK]
    balls = dict(
        where=pad(xy, 0).astype(np.float32),
        pixels=r[PICK].astype(np.uint16),
        when=ago.astype(np.int16),
        noticed=notice.astype(np.int16),
        goal=get("goal")[PICK],
        present=active,
        colours=pad(get("colours")[None], 0)[0],
        xyz=pad(obj[None], 0)[0],
        all_counts=r.astype(np.uint16),
    )
    motion = np.concatenate(
        [np.zeros((1, 3)), np.c_[turn(-a[:-1], np.diff(center, axis=0)), np.angle(np.exp(1j * np.diff(a)))]]
    )
    measured = np.c_[center, np.unwrap(a)]
    return dict(
        **wall,
        **balls,
        step=motion.astype(np.float32),
        pose=measured,
        size=size,
        commands=get("action").astype(np.int16),
        reward=get("reward"),
        requested=get("goal"),
    ), stats


def run(shards):
    tic = time.monotonic()
    for g in shards:
        assert g in set(range(10, 26)) | {2, 3, 4, 5}
        dst = OUT / f"survey{g}.npz"
        if dst.exists():
            continue
        report = []
        with np.load(RAW / f"raw-{g:05d}.npz") as raw:
            parts = []
            for i in range(24):
                row, stats = targets(raw, i)
                report.append(stats)
                parts.append(row)
        summary = {k: sum(x[k] for x in report) for k in report[0]}
        print(g, summary, round(time.monotonic() - tic, 2), flush=True)
        assert (
            summary["inside"] >= 24 * 1000 and summary["wrong"] / (summary["wall"] + summary["floor"]) < 0.02
        )
        with dst.with_suffix(".partial").open("wb") as z:
            np.savez(z, **{k: np.stack([v[k] for v in parts]) for k in parts[0]}, report=json.dumps(summary))
        dst.with_suffix(".partial").replace(dst)


if __name__ == "__main__":
    run(list(map(int, sys.argv[1:])) if sys.argv[1:] else [*range(10, 21), 2, 3, 4, 5])
