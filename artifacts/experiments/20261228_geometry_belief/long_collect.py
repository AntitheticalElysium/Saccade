"""New large-maze sensor histories. No teacher labels, policy, GPU or launch-package edits."""

import sys, time, json, gc
from pathlib import Path
from collections import defaultdict
from scipy.spatial import cKDTree
import numpy as np
import transfer_panel as T
from transfer_panel import S, P, R

BASE = R.OUT / "long"
BASE.mkdir(exist_ok=True)
CELL = np.arange(4, 729, 9)
COUNT = 4000


def photograph(z):
    image = z.cam.render().copy()[:63, :63]
    ray = z.cam.render(depth=True).copy()[np.ix_(S.CELL, S.CELL)]
    a = image.reshape(9, 7, 9, 7, 3).astype(np.uint16)
    short = np.stack(
        [np.stack([a[:, r : r + 3, :, s : s + 3].sum((1, 3)) for s in (0, 2, 4)], 2) for r in (0, 2, 4)], 1
    )
    rgb = ((short + 4) // 9).astype("uint8").reshape(27, 27, 3)
    return rgb, np.minimum(ray.ravel(), 100.0).astype("float32")


def survey(z, cam, rotation, depth):
    rot = rotation.reshape(-1, 3, 3)
    old = cam[:, None, :] + np.einsum("bij,pj,bp->bpi", rot, P.RAY[CELL], depth)
    tree = cKDTree(old.reshape(-1, 3))
    for i in range(z.m.ngeom):
        if z.m.geom(i).name.startswith("walker/"):
            z.m.geom_group[i] = 5
    answers = []
    checks = []
    relative = []
    for t in range(97, COUNT + 1, 32):
        x, geom, _ = P.surface(z, cam[t], rot[t])
        centers = x[CELL]
        # Compare the visible surface calculation against the recorded image depth away from sky.
        at = (geom[CELL] >= 0) & (depth[t] < 25.0)
        checks.extend(np.linalg.norm(centers[at] - old[t, at], axis=-1).tolist())
        axial = (centers[at] - cam[t]) @ (-rot[t, :, 2])
        relative.extend(abs(axial / depth[t, at] - 1.0).tolist())
        recent = P.in_view(z, cam[t - 64 : t], rot[t - 64 : t], x, geom)[0]
        use = (~recent.any(0).reshape(81, 9).any(-1)) & ((geom >= 0).reshape(81, 9).all(-1))
        use &= np.linalg.norm(centers - old[t], axis=1) < 0.06
        ids = np.where(use)[0]
        if not len(ids):
            continue
        nearby = tree.query_ball_point(centers[ids], r=0.25)
        if not sum(map(len, nearby)):
            continue
        targets = np.repeat(ids, list(map(len, nearby)))
        sources = np.concatenate(nearby).astype(int)
        when, ray = np.divmod(sources, 81)
        candidate = (when <= t - 65) & (depth[when, ray] < 25)
        xyz = (old[when, ray] - cam[t]) @ rot[t]
        d = (-xyz[:, 2]).clip(min=0.05)
        u = np.floor((P.MID + P.FOCAL * xyz[:, 0] / d) / 7)
        v = np.floor((P.MID - P.FOCAL * xyz[:, 1] / d) / 7)
        match = candidate & (-xyz[:, 2] > 0.05) & (u == targets % 9) & (v == targets // 9)
        winner = np.full(81, -1, int)
        np.maximum.at(winner, targets[match], sources[match])
        cells = np.flatnonzero(winner >= 0)
        if not len(cells):
            continue
        then, cell = np.divmod(winner[cells], 81)
        sub = P.in_view(z, cam[then], rot[then], x, geom)[0].reshape(len(then), 81, 9)
        ok = sub[np.arange(len(cells)), cells].sum(-1) >= 5
        answers.extend(zip(then[ok], cell[ok], [t] * int(ok.sum()), cells[ok]))
    a = np.array(answers, dtype=int)
    assert len(a) > 0 and np.all(a[:, 2] - a[:, 0] >= 65)
    quality = np.array([np.percentile(x, [50, 95, 99]) for x in (checks, relative)])
    # Even unaltered TRAIN depth and raycasting disagree by 1–2 cm at the median.
    # The stricter per-question screen of 6 cm above has not changed.
    print("depth_check", len(checks), quality.tolist(), flush=True)
    assert quality[0, 0] < 0.03 and quality[1, 1] < 0.05, quality
    return a, quality


def one(j):
    g = 6280 + int(j % 2 == 0)
    z, actor, size, seed = S.new(g, j)
    assert size == 15
    gl = z.inner.physics.contexts.gl
    with gl.make_current() as ctx:
        dev = ctx.call(R.renderer)
    assert "llvmpipe" in dev.lower()
    obj = z.d.geom_xpos[z.geoms].copy()
    shots = defaultdict(list)
    for t in range(COUNT + 1):
        if t and t % 1000 == 0:
            print("route", j, t, flush=True)
        p, m = z.pose()
        x, d = photograph(z)
        if not t:
            a, b, _ = z.look()
            assert np.allclose(b.ravel(), d)
            checks = a[..., :3].reshape(9, 7, 9, 7, 3)
            assert np.array_equal(checks[:, 2:5, :, 2:5].mean((1, 3)).round(), x[1::3, 1::3])
        shots["cam"].append(p)
        shots["rotation"].append(m)
        shots["depth"].append(d)
        shots["rgb"].append(x)
        if t < COUNT:
            action, who = actor.act(p, -m.reshape(3, 3)[:2, 2])
            z.step(action)
            shots["actions"].append(action)
    assert np.allclose(obj, z.d.geom_xpos[z.geoms])
    values = {k: np.stack(x) for k, x in shots.items()}
    rows, quality = survey(z, values["cam"], values["rotation"], values["depth"])
    z.env.close()
    return dict(**values, model_seed=seed, group=g, j=j, renderer=dev, rows=rows, quality=quality)


def run(ids):
    tic = time.monotonic()
    for j in ids:
        assert 0 <= j < 24
        dest = BASE / f"{j}.npz"
        if dest.exists():
            continue
        q = one(j)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, **q)
        dest.with_suffix(".part").replace(dest)
        print(j, q["model_seed"], len(q["rows"]), q["quality"], round(time.monotonic() - tic, 1), flush=True)
        del q
        gc.collect()


if __name__ == "__main__":
    run(list(map(int, sys.argv[1:])) if sys.argv[1:] else range(24))
