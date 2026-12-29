"""Physical tests, after predictions have been made. No utility called here supplies training features."""

from pathlib import Path
import math
import numpy as np
from functools import lru_cache

HERE = Path(__file__).resolve().parent
G = HERE.parent / "20261228_geometry_belief/run"
ELIGIBLE = HERE.parent / "20261228_sensed_place/run/eligible.npz"
angle = math.atan(0.1)
C, S = math.cos(angle), math.sin(angle)
F = 32 / math.tan(math.radians(40))
# Every ray, in its acquisition camera. z and the distance are unchanged by the planar interpretation.
v, u = np.meshgrid((np.arange(9) * 7 + 3.5 - 32) / F, (np.arange(9) * 7 + 3.5 - 32) / F, indexing="ij")
RAYS = np.stack([C - S * v, -u, -S - C * v], -1).reshape(-1, 3)
omega = 2 * np.pi / np.geomspace(16.0, 4096.0, 12)
phase = np.arange(1001)[:, None] * omega[None]
dates = np.c_[np.cos(phase), np.sin(phase)] / np.sqrt(24)


def turn(th, x):
    return np.stack(
        [np.cos(th) * x[..., 0] - np.sin(th) * x[..., 1], np.sin(th) * x[..., 0] + np.cos(th) * x[..., 1]], -1
    )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x).clip(1e-8)[..., None]


@lru_cache(maxsize=2)
def raw(g):
    with np.load(G / f"rays{g}.npz") as r:
        return r["pose"].astype(float), r["correct"].astype(float)


@lru_cache(maxsize=1)
def rays():
    with np.load(ELIGIBLE) as r:
        base, index, pairs = r["rows"], r["groups"], r["choices"]
    row, source, cell = pairs.astype(int).T
    # latest, then largest numbered eligible point on a tie, as in last time.
    order = np.lexsort([cell, source, row])
    keep = np.r_[row[order][:-1] != row[order][1:], True]
    uses = order[keep]
    maze, t, dest = base[row[uses], :3].astype(int).T
    g, j = index[maze].astype(int).T
    assert len(uses) == 9944 and np.all(t - source[uses] >= 65)
    return np.stack([g, j, source[uses], cell[uses], t, dest], 1)


def address(g, j, x):
    cases = rays()
    s, k, t, dest = cases[(cases[:, 0] == g) & (cases[:, 1] == j), 2:].T
    sensed = x["pose"].astype(float)
    pos, depth = raw(g)
    true = pos[j]
    local = RAYS[k] * depth[j, s, k, None]

    def project(path, delta=0):
        point = turn(path[s, 2], local[:, :2]) + path[s, :2] + delta
        f, left = turn(-path[t, 2], point - path[t, :2]).T
        d = C * f - S * local[:, 2]
        scale = F / d.clip(0.05)
        col = (32 - scale * left) / 7
        row = (32 - scale * (S * f + C * local[:, 2])) / 7
        return (d > 0.05) & (np.floor(col) == dest % 9) & (np.floor(row) == dest // 9)

    out = {"exact": project(true), "file": project(sensed)}
    for name in x.files:
        if name.startswith("field_"):
            h = x[name].astype(float)
            delta = np.einsum("qcd,qd->qc", h[t], dates[s] - dates[t])
            if name == "field_full" and "multiplier" in x.files:
                delta *= x["multiplier"][t, s, None]
            out[name[6:]] = project(sensed, delta)
    return {n: np.asarray([len(yes), yes.sum()], float) for n, yes in out.items()}


@lru_cache(maxsize=2)
def survey(g):
    with np.load(G / f"survey{g}.npz") as f:
        y = {n: f[n] for n in ("when", "where", "noticed", "present", "all_counts", "goal")}
    with np.load(G / f"objects/{g}-171.npz") as f:
        y["reports"] = f["reports"]
    return y


def items(g, j):
    # Reuse the earlier frozen color detector. This access to the old sighting is deliberate.
    info = survey(g)
    age, reach, seen, there, pixels, asked, rep = [
        info[k][j] for k in ("when", "where", "noticed", "present", "all_counts", "goal", "reports")
    ]
    eligible = (age >= 65) & (seen < 1500) & there & (norm(reach) > 0.05)
    i, k = np.triu_indices(6, 1)
    at, pair = np.where(
        eligible[:, i] & eligible[:, k] & ((unit(reach)[:, i] * unit(reach)[:, k]).sum(-1) < 0.5)
    )
    moment = np.arange(7, 1000, 8)[at]
    which = np.stack([i[pair], k[pair]], -1)
    gone = moment[:, None] - age[at[:, None], which] + 1
    cut = gone.max(-1)
    assert (moment - cut >= 64).all()
    s, cell, hit = rep[gone - 1, which].transpose(2, 0, 1).astype(int)
    assert (s < gone).all()
    a = reach[at[:, None], which].astype(float)
    dist = norm(a[:, 0] - a[:, 1])
    return moment, which, s, cell, cut, dist, hit, pixels, a


def relation(g, j, x, selected, flags=("full",)):
    date, objects, s, cell, cut, target, hit, pixels, ego = items(g, j)
    path = x["pose"].astype(float)
    truth, d = raw(g)
    local = RAYS[cell] * d[j, s, cell, None]

    def old(p):
        return turn(p[s, 2], local[..., :2]) + p[s, :2]

    filed = old(path)
    exact = old(truth[j])

    def sep(x):
        return norm(x[:, 0] - x[:, 1])

    ref = sep(exact)
    diff = dates[s[:, 0]] - dates[s[:, 1]]

    def stats(h, t):
        change = np.einsum("ncd,nd->nc", h[t], diff)
        dist = norm(filed[:, 0] - filed[:, 1] + change)
        return np.abs(dist - target), np.abs(dist - ref)

    isolated = np.array(
        [not pixels[selected[a:b]][:, :, ids].any() for a, b, ids in zip(cut, date, objects)], dtype=bool
    )
    last = {}
    for u, (a, b) in enumerate(zip(objects, cut)):
        last[tuple(a) + (int(b),)] = u
    unique = np.zeros(len(date), dtype=bool)
    unique[list(last.values())] = True
    base = dict(
        file=np.abs(sep(filed) - target), truth=np.abs(ref - target), file_ray=np.abs(sep(filed) - ref)
    )
    both = hit.all(1)
    for name in flags:
        h = x["field_" + name].astype(float)
        for tag, when in [("later", date), ("gone", cut)]:
            base[name + "_" + tag], base[name + "_ray_" + tag] = stats(h, when)
            change = np.einsum("ncd,nkd->nkc", h[when], dates[s] - dates[date, None])
            vec = turn(-path[date, None, 2], filed + change - path[date, None, :2])
            base[name + "_bearing_" + tag] = norm(vec - ego).mean(1)
    masks = {"all": np.ones(len(date), bool), "distinct": unique, "isolated": isolated, "identified": both}

    def tally(ok):
        return {k: np.array([int(ok.sum()), z[ok].sum()], float) for k, z in base.items()}

    return {key: tally(mask) for key, mask in masks.items()}
