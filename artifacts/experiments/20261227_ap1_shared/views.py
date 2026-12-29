"""Compare the existing Craftax DEV cells, clustering by world.

Use identical snapshots of the scene for own and denied spatial histories.
Mamba continues to see its own real past throughout. No switches on the past
used to form the world before the test. A higher denied/own ratio can also
come from making the denied result worse. Keep both raw means.
"""

import json
import sys
import numpy as np

from forecast import D, REVIEW, R

sys.path.insert(0, str(REVIEW))
from paired import load, cuts, scene, ci, bootstrap, totals

WORLDS = np.linspace(0, 143, 24, dtype=int)


def worlds(n):
    return np.arange(144) if n == 144 else WORLDS[:n]


def scores(dev, role, age, n):
    if dev == "archive":
        assert age in (1, 2) and role in ("old", "pilot")
        ref = load("craftax", age, "places", other=role == "old")
        return ref["rows"][np.isin(ref["rows"][:, 0], worlds(n))].astype(float)
    folder = R / f"spatial_{dev}_{role}_{age}"
    assert 0 < n <= len(WORLDS) or n == 144
    rows = []
    for idx in worlds(n):
        with np.load(folder / f"{idx:03d}.npz") as tape:
            v = tape["rows"].astype(float)
            assert np.all(v[:, 0] == idx) and np.isfinite(v).all()
            rows.append(v)
    return np.concatenate(rows)


def full(x, y, mask):
    a, b = x[mask], y[mask]
    table = scene(a, b, a[:, 0])
    # Within one agent the code error remains useful. Its scale can move between agents.
    z, n, w = totals([a[:, 8], a[:, 9], b[:, 8], b[:, 9]], a[:, 0])
    p = bootstrap(len(n))
    u, v, j, k = (p @ z.T / (p @ n)[:, None]).T
    table["latent"] = dict(
        left_own=u[0], left_off=v[0], right_own=j[0], right_off=k[0], left_effect=ci(v / u), right_effect=ci(k / j)
    )
    return table


def run(left, right, n=24):
    def get(spec):
        dev, role, h = spec.split("_")
        return scores(dev, role, int(h), n)

    x = get(left)
    y = get(right)
    shared = min(len(x), len(y))
    assert shared == len(x) == len(y)
    np.testing.assert_array_equal(x[:, :3], y[:, :3])
    z = np.load(REVIEW / "craftax_cells.npz")
    labels = z["rows"]
    labels = labels[np.isin(labels[:, 0], worlds(n))]
    np.testing.assert_array_equal(x[:, :3], labels[:, :3])
    c = dict(zip(z["names"].tolist(), labels.T))
    groups = cuts("craftax", c) | {"returns": np.isin(c["kind"], [1, 2, 3])}
    out = dict(left=left, right=right, worlds=worlds(n), groups={})
    for name, mask in groups.items():
        if mask.sum() < 30 or np.unique(x[mask, 0]).size < 3:
            continue
        m = full(x, y, mask)
        out["groups"][name] = m
        if name in ("current", "away", "life", "revision", "returns", "unseen"):
            print(
                name,
                m["cells"],
                round(m["with_new"], 7),
                round(m["with_old"], 7),
                "ratio",
                np.round(m["ratio"], 4),
                "denied/own",
                np.round(m["gain_new"], 3),
                "previous",
                np.round(m["gain_old"], 3),
            )
    out["paired_visible"] = {}
    for q in ("away", "life", "revision", "returns"):
        if q not in out["groups"]:
            continue
        # Resample visible and returning cells from the same world together.
        masks = (groups["current"], groups[q])
        ids = np.searchsorted(worlds(n), x[:, 0])
        w = bootstrap(n)

        def weighted(a, on):
            denom = w @ np.bincount(ids[on], minlength=n)
            if not denom.min():
                raise ValueError("some bootstrap draws miss the whole panel")
            return (w @ np.bincount(ids[on], a[on], minlength=n)) / denom

        new, prev = [weighted(y_[:, 3], masks[1]) - weighted(y_[:, 3], masks[0]) for y_ in (x, y)]
        out["paired_visible"][q] = dict(
            left=ci(new),
            right=ci(prev),
            extra_cost=ci(new - prev),
            ratio=ci(new / prev) if np.min(prev) > 0 else None,
        )
    (D / f"views_{left}_{right}_{n}.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
