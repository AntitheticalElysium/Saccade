"""Score the recent public experiment snapshots at the moment a view could be predicted.
Use only recorded previous estimates for filing, never the final retrospectively edited trace.
"""

from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import addresses as A
import data_view as D
from transfer import drift
from grade import ci

base = Path.home() / ".cache/saccade_runs/20261228_motion_teaches_sight"


def component(labels):
    with np.load(A.fixture) as f:
        rows, links = f["rows"], f["choices"].astype(int)
    fresh = labels[0].endswith("-fresh")
    assert all(n.endswith("-fresh") == fresh for n in labels)
    ids = list(range(25, 37)) + list(range(48, 60)) if fresh else list(range(1, 25))
    first_id = 0 if fresh else 4
    allowed = np.isin(rows[:, 0], ids[first_id:])
    selected = np.flatnonzero(allowed)
    links = links[allowed[links[:, 0]]]
    links[:, 0] = np.searchsorted(selected, links[:, 0])
    rows = rows[allowed]
    ix, stamp, cell = links.T
    m, t, c = rows[:, :3].astype(int).T
    m = np.searchsorted(ids, m)
    assert np.all(t[ix] - stamp >= 65)
    geometry = [drift.maze(i) for i in ids]
    rel = np.stack([x[1] for x in geometry])
    direct = np.stack([x[0] for x in geometry])
    radius = rel[m[ix], stamp, cell]
    trial = {}
    first = {}
    for name in labels:
        fn = base / f"walk-{name}.npz"
        full = dict(np.load(fn))
        true, x = full["true"], full["path"]
        np.testing.assert_allclose(direct[..., :2], true[..., :2], atol=1e-6)
        steps = np.stack(
            [
                drift.sensed(y, drift.ROBOTS["poor"], np.random.default_rng([7, i + 1 + 100 * int(fresh)]))
                for i, y in enumerate(true)
            ]
        )
        if "-none" in name:
            steps = drift.between(true[:, :-1], true[:, 1:])
        last = x[m, t - 1].copy()
        if "was" in full:
            stretch = int(full["stretch"])
            at = (t - 1) // stretch
            old = full["was"][at[ix], m[ix], stamp]
        else:
            old = x[m[ix], stamp]
        assert np.isfinite(old).all()
        raw = drift.ahead(last, steps[m, t - 1])

        def measure(old, query):
            seen = np.c_[drift.turn(radius[:, :2], old[:, 2]) + old[:, :2], radius[:, 2]]
            current = query[ix].copy()
            p = A.project(seen, current, c[ix])
            n = np.bincount(ix, minlength=len(m))
            count = np.bincount(ix, p.astype(float), minlength=len(m))
            newest = np.full(len(m), -1)
            order = np.lexsort((cell, stamp, ix))
            newest[ix[order]] = order
            hits = np.stack([n > 0, count > 0, p[newest] & (n > 0), count / n.clip(1)], 1)
            return A.stats(rows, hits)["all"], hits

        correct, hit = measure(old, raw)
        after, _ = measure(old, x[m, t])
        # True camera plus measured depths checks the absolute and relative coordinate convention.
        ceiling, _ = measure(true[m[ix], stamp], true[m, t])
        assert ceiling["newest"][0] > 0.995

        def avg(a):
            return ci(a[first_id:, 200:].mean(1))

        dist = np.linalg.norm(x[..., :2] - true[..., :2], axis=-1)
        item = dict(
            prior=correct,
            observed=after,
            ceiling=ceiling,
            metric=avg(dist),
            inside95=avg(dist < 2.45 * full["sigma"][..., 0]),
            source=hashlib.sha256(fn.read_bytes()).hexdigest(),
        )
        if "was" in full:
            item["no_refile"] = measure(x[m[ix], stamp], raw)[0]
            item["all_final_illegal"] = measure(full["last"][m[ix], stamp], raw)[0]
        if fresh:
            item["sizes"] = A.stats(rows, hit)
        first[name] = hit
        trial[name] = item
        print(
            name,
            *[
                round(v, 4)
                for v in (
                    item["metric"][0],
                    correct["newest"][0],
                    after["newest"][0],
                    correct["any_available"][0],
                    item["inside95"][0],
                )
            ],
        )
    ref = "both-exact-own-old-poor" + ("-rows2048-cells12-fresh" if fresh else "")
    rng = np.random.default_rng(771).integers(first_id, 24, (5000, 24 - first_id))
    for name in first:
        if name == ref:
            continue

        def ratio(j):
            cnt = np.bincount(m, weights=first[name][:, 0], minlength=24)
            sm = np.bincount(m, weights=first[name][:, j] - first[ref][:, j], minlength=24)
            return [sm.sum() / cnt.sum(), *np.quantile(sm[rng].sum(1) / cnt[rng].sum(1), [0.025, 0.975])]

        trial[name]["difference"] = dict(latest=ratio(2), any=ratio(1))
    (D.HOME / ("fresh.json" if fresh else "external.json")).write_text(
        json.dumps(trial, indent=1, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


if __name__ == "__main__":
    component(sys.argv[1:])
