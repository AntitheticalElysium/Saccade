"""Physical scoring only. Never feeds the true scene geometry to the learner."""

from pathlib import Path
import sys
import torch
import numpy as np
from scipy.spatial import cKDTree

import data_view as D
import optics as O
import grade

panel = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"
fixture = D.OUT / "eligible.npz"


def uvs(xy, z, camera):
    a = camera[:, 2]
    diff = xy - camera[:, :2]
    f, left = (O.rot(torch.as_tensor(diff), torch.as_tensor(-a)).numpy()).T
    depth = O.C * f - O.S * z
    h = O.S * f + O.C * z
    factor = O.FOCAL / np.maximum(0.05, depth)
    u = (O.CENTER - factor * left) / 7
    v = (O.CENTER - factor * h) / 7
    return u, v, depth


def project(points, view, target):
    u, v, depth = uvs(points[:, :2], points[:, 2], view)
    yes = (depth > 0.05) & (np.floor(u) == target % 9) & (np.floor(v) == target // 9)
    return yes


def acquire():
    """Which old 9x9 samples really could have carried these unseen surfaces?"""
    with np.load(panel) as f:
        valid = f["cell_label"] == 4
        groups = f["mazes"]
        times = np.stack(
            [
                f[k][valid]
                for k in ["cell_maze", "cell_t", "cell_cell", "cell_angle", "cell_size", "cell_kind"]
            ],
            1,
        )
    assert (times[:, 1] >= 65).all()
    examples = []
    for batch in D.SPLIT["dev"]:
        _, depth, pts, ab = grade.judge_data(batch)
        for j in range(len(pts)):
            (m,) = np.where((groups == [batch, j]).all(1))[0]
            rows = np.flatnonzero(times[:, 0] == m)
            if not len(rows):
                continue
            t, c = times[rows, 1:3].astype(int).T
            camera = ab[j].numpy()
            x = pts[j].numpy().copy()
            x[..., 2] -= x[0, 0, 2] - O.rays(9, "cpu")[2, 0, 0].item() * depth[j, 0, 0].item()
            old = x.reshape(-1, 3)
            tree = cKDTree(old)
            found = tree.query_ball_point(x[t, c], r=0.25)
            n = np.array([len(u) for u in found])
            k = np.repeat(np.arange(len(t)), n)
            src = np.concatenate(found).astype(int)
            ok = (t[k] - src // 81 >= 65) & project(old[src], camera[t[k]], c[k])
            # geom chosen earlier must have been a surface; exclude the sky in the truth.
            ok &= depth[j].numpy().ravel()[src] < 25
            k, src = k[ok], src[ok]
            examples.append(np.c_[rows[k], src // 81, src % 81])
        print(
            "index", batch, "returns", len(times), "pairs so far", sum(len(p) for p in examples), flush=True
        )
    matched = np.concatenate(examples)
    print("viable", len(np.unique(matched[:, 0])), len(matched))
    np.savez_compressed(fixture, rows=times, choices=matched, groups=groups)


def truth():
    u = []
    d = []
    for group in D.SPLIT["dev"]:
        v, z, _, _ = grade.judge_data(group)
        u.append(v)
        d.append(z)
    return torch.cat(u), torch.cat(d)


def paths(steps, depth, rows, links, order, query=None):
    # Projection is invariant to the choice of common unit of distance.
    p = O.integrate(steps.double())
    if query is None:
        q = p
    else:
        start = torch.cat([torch.zeros_like(p[:, :1]), p[:, :-1]], 1)
        q = O.compose(start, query.double())
    m, t, c = rows[:, :3].astype(int).T
    lane = order[m]
    ix, ts, cell = links.T
    stream = lane[ix]
    x = O.rays(9, "cpu").flatten(1).T[cell] * depth[stream, ts, cell][:, None]
    old = p[stream, ts]
    now = q[lane, t]
    pt = torch.cat([old[:, :2] + O.rot(x[:, :2], old[:, 2]), x[:, 2:]], 1).numpy()
    reached = project(pt, now.numpy()[ix], c[ix])
    n = np.bincount(ix, minlength=len(t))
    count = np.bincount(ix, weights=reached, minlength=len(t))
    # Compute the same result for a single representative occurrence.
    newest = np.full(len(t), -1)
    order2 = np.lexsort((cell, ts, ix))
    newest[ix[order2]] = order2
    return np.stack([n > 0, count > 0, reached[newest] & (n > 0), count / n.clip(1)], axis=1)


def retrieve(steps, d, query=None):
    with np.load(fixture) as e:
        rows, links, groups = e["rows"], e["choices"], e["groups"]
    order = (groups[:, 0] - 2) * 24 + groups[:, 1]
    assert len(set(order)) == 96
    hits = paths(steps, d, rows, links, order, query)
    return rows, hits


def stats(rows, y):
    seen = y[:, 0] > 0
    whole = {}
    for cohort, sub in dict(
        all=rows[:, 0] >= 0,
        small=rows[:, 4] == 9,
        large=rows[:, 4] == 15,
        turn=rows[:, 3] >= 30,
        object=rows[:, 5] == 3,
    ).items():
        if not np.any(sub & seen):
            continue
        v = y[sub]
        m = rows[sub, 0].astype(int)

        def ci(score, denom):
            count = np.bincount(m, denom, minlength=96)
            hits = np.bincount(m, score, minlength=96)
            bs = np.random.default_rng(1507).choice(np.unique(m), size=(5000, len(np.unique(m))))
            rate = hits[bs].sum(1) / count[bs].sum(1).clip(1)
            return [float(hits.sum() / count.sum()), *np.quantile(rate, [0.025, 0.975])]

        whole[cohort] = dict(
            n=len(v),
            available=int(v[:, 0].sum()),
            any_all=ci(v[:, 1], np.ones(len(v))),
            any_available=ci(v[:, 1], v[:, 0]),
            newest=ci(v[:, 2], v[:, 0]),
            share=ci(v[:, 3], v[:, 0]),
        )
    return whole


def predictions(name):
    got = [dict(np.load(D.OUT / f"pred-{name}-{i}.npz")) for i in D.SPLIT["dev"]]
    return [torch.from_numpy(np.concatenate([q[k] for q in got])) for k in ("step", "distance")]


def use(name, u, d, query=None):
    rows, hit = retrieve(u, d, query)
    k = stats(rows, hit)
    print(
        name,
        *[t + ":" + str(round(z["any_available"][0], 4)) for t, z in k.items()],
        "any incl missing",
        round(k["all"]["any_all"][0], 5),
        "newest",
        round(k["all"]["newest"][0], 4),
        flush=True,
    )
    np.savez_compressed(D.OUT / f"answer-{name}.npz", hits=hit)
    return k


if __name__ == "__main__":
    if sys.argv[1] == "index":
        acquire()
        u, d = truth()
        out = {"exact": use("exact", u, d)}
        print(out)
    else:
        raise ValueError("Use the report script")
