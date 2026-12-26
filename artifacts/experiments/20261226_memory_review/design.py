"""Deterministic donors, selected from law and noise settings only."""

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "artifacts/craftax_persistent_v1" / "labels"


def meta():
    config = []
    for g in range(89, 95):
        with np.load(SOURCE / f"batch-{g:06d}.npz") as z:
            mask = z["ep_life"] == 0
            np.testing.assert_array_equal(z["ep_world"][mask], 24 * g + np.arange(24))
            names = z["laws"].tolist()
            config.append(np.column_stack((z["ep_eps"][mask], z["ep_laws"][mask])))
    return dict(zip(["eps", *names], np.concatenate(config).T))


def groups():
    strata = meta()
    idx = np.arange(144)
    types = {"own": idx, "other": (idx + 72) % 144, "none": np.full_like(idx, -1), "life": idx}
    four = {}
    for law in ("recover_period", "zombie_damage"):
        n = len(four)
        rng = np.random.default_rng(481 + n)
        e, y = strata["eps"], strata[law]
        peer, diff = np.full((2, len(idx)), -2)
        ties = []
        for x in np.unique(e):
            bins = {k: list(rng.permutation(np.flatnonzero((e == x) & (y == k)))) for k in np.unique(y)}
            while True:
                keys = sorted(
                    [k for k in rng.permutation(list(bins)) if len(bins[k]) > 1], key=lambda k: -len(bins[k])
                )
                if len(keys) < 2:
                    break
                v = np.array([bins[k].pop() for k in keys[:2] for _ in range(2)])
                peer[v] = v[[1, 0, 3, 2]]
                diff[v] = v[[2, 3, 0, 1]]
                ties.append(v)
        on = np.flatnonzero(peer >= 0)
        for d, same in ((peer, True), (diff, False)):
            assert (d[on] != on).all() and (e[on] == e[d[on]]).all() and ((y[on] == y[d[on]]) == same).all()
            assert np.array_equal(np.sort(d[on]), on)
        four[law] = np.array(ties)
        types[law + "_same"], types[law + "_other"] = peer, diff
    return types, four


if __name__ == "__main__":
    types, four = groups()
    print({n: len(v) for n, v in four.items()})
    np.savez_compressed(HERE / "assignments.npz", **types, **four, **{f"meta_{n}": v for n, v in meta().items()})
