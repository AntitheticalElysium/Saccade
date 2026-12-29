"""Does Mamba know where it has been? (PLAN.md, question 3.) A linear reading of its state after each frame, fitted on some mazes and read on others.

    CUDA_VISIBLE_DEVICES= python bowl.py where OUT_FOLDER
"""
from pathlib import Path

import numpy as np

AGO = (1, 8, 32, 128)


def turn(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)


def read(x, y, g, folds=6):
    """Ridge regression, whole mazes held out; its strength chosen inside the fitting mazes. -> the share of the variance it tells, on mazes it never saw, with its 95% interval over mazes."""
    ids, out = np.unique(g), np.zeros_like(y)
    for f in range(folds):
        test = np.isin(g, ids[f::folds])
        rest = np.setdiff1d(ids, ids[f::folds])
        inner = np.isin(g, rest[::4]) & ~test
        fit = ~test & ~inner
        def solve(a, lam):
            m, s = x[a].mean(0), x[a].std(0) + 1e-6
            z, ym = (x - m) / s, y[a].mean(0)
            w = np.linalg.solve(z[a].T @ z[a] + lam * a.sum() * np.eye(x.shape[1]), z[a].T @ (y[a] - ym))
            return z @ w + ym
        lams = (1e-4, 1e-3, 1e-2, 1e-1, 1.)
        best = min(lams, key=lambda l: ((solve(fit, l)[inner] - y[inner]) ** 2).sum())
        out[test] = solve(~test, best)[test]
    miss, all_ = ((out - y) ** 2).sum(1), ((y - y.mean(0)) ** 2).sum(1)
    a, b = (np.array([v[g == i].sum() for i in ids]) for v in (miss, all_))
    i = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))
    lo, hi = np.percentile(1 - a[i].sum(1) / b[i].sum(1), [2.5, 97.5])
    return 1 - a.sum() / b.sum(), lo, hi, np.median(np.sqrt(miss))


def main(folder):
    files = sorted(Path(folder).glob("maze-*.npz"))
    X, M, P, G = [], [], [], []
    for n, p in enumerate(files):
        z = np.load(p)
        v = z["geometry"][:, :12].reshape(-1, 3, 4)
        X.append(z["after"].astype(np.float64)), M.append(z["felt"][:, :3].astype(np.float64)), G.append(np.full(len(v), n))
        P.append(np.concatenate([z["geometry"][:, 336:338], np.unwrap(np.arctan2(v[:, 2, 1], v[:, 2, 0]))[:, None]], 1).astype(np.float64))
    print(f"{len(files)} mazes. Share of the variance told on mazes never seen (1: all, 0: nothing), and the median error\n{'':46s}{'from Mamba':>34s}{'from its last motion alone':>34s}")
    show = lambda r, u: f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}], {r[3]:.2f} {u}"
    for ago in AGO:
        def of(f):
            return np.concatenate([f(p)[max(AGO):] for p in P])
        x, m, g = (np.concatenate([a[max(AGO):] for a in A]) for A in (X, M, G))
        lag = lambda p: np.concatenate([p[:1].repeat(ago, 0), p[:-ago]])
        spot = of(lambda p: turn(lag(p)[:, :2] - p[:, :2], -p[:, 2]))
        face = of(lambda p: np.stack([np.cos(lag(p)[:, 2] - p[:, 2]), np.sin(lag(p)[:, 2] - p[:, 2])], 1))
        print(f"{f'the place it was at {ago} steps ago, from here':46s}{show(read(x, spot, g), 'm'):>34s}{show(read(m, spot, g), 'm'):>34s}")
        print(f"{f'the way it faced {ago} steps ago':46s}{show(read(x, face, g), ''):>34s}{show(read(m, face, g), ''):>34s}")
    start = of(lambda p: turn(p[:1, :2] - p[:, :2], -p[:, 2]))
    face = of(lambda p: np.stack([np.cos(p[0, 2] - p[:, 2]), np.sin(p[0, 2] - p[:, 2])], 1))
    print(f"{'the place where it started, from here':46s}{show(read(x, start, g), 'm'):>34s}{show(read(m, start, g), 'm'):>34s}")
    print(f"{'the way it faced at the start':46s}{show(read(x, face, g), ''):>34s}{show(read(m, face, g), ''):>34s}")
