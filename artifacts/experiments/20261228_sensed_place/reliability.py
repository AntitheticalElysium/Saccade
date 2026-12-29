"""Diagnostic only. Is there evidence *before* a picture for trusting movement?
No detector fitted and no policy hand-off. One fixed optically taught command prediction.
"""

import json
import numpy as np
from transfer import D, drift, panel
from teach import getrows
from grade import ci


def area(a, b):
    # Matrix of matched-duration segments. Bootstrap resamples the underlying
    # walks, so clean and corrupted variations always stay together.
    comp = np.sign(np.round(b[:, None] - a[None, :], 14)).mean(2) * 0.5 + 0.5
    n = len(a)
    pick = np.random.default_rng(267).integers(n, size=(3000, n))
    counts = np.stack([np.bincount(p, minlength=n) for p in pick]) / n
    trial = ((counts @ comp) * counts).sum(1)
    return dict(area=[comp.mean(), *np.quantile(trial, [0.025, 0.975])], paired=ci(comp.diagonal()))


def errors(u, v):
    # Camera movement has one unobservable common length factor. Optimize
    # this nuisance scale on the completed part of each segment only.
    q = v[..., :2]
    p = u[..., :2]
    mag = (p * p).sum((2, 3))
    cb = (p * q).sum((2, 3)) / np.maximum((q * q).sum((2, 3)), 1.0e-12)
    diff = np.divide(
        np.square(p - cb[..., None, None] * q).sum((2, 3)), mag, out=np.zeros_like(mag), where=mag > 0
    )
    heading = np.square(v[..., 2] - u[..., 2]).mean(2)
    return diff, heading


def run():
    rng = np.random.default_rng(42)
    data = [drift.maze(m)[0] for m in range(96)]
    u = np.stack([drift.between(q[:-1], q[1:]) for q in data])
    command = getrows(list(D.SPLIT["dev"]), "walkprior").numpy().astype(np.float64)
    idx = (panel[:, 0] - 2) * 24 + panel[:, 1]
    v = command[idx, 1:]
    assert v.shape == u.shape == (96, 1000, 3)
    perts = np.stack(
        [drift.sensed(q, drift.ROBOTS["poor"], np.random.default_rng([37, i])) for i, q in enumerate(data)]
    )
    slip = np.stack(
        [drift.sensed(q, (0.05, 0.0, 0.0), np.random.default_rng([75, i])) for i, q in enumerate(data)]
    )
    scaled = u.copy()
    scaled[..., :2] *= 1.15
    stats = {}
    for length in (8, 32, 64, 128, 256):
        # A window ends just before any new visual samples are admitted.
        start = rng.integers(0, 1001 - length, size=128)
        take = start[:, None] + np.arange(length)[None]
        v0 = v[:, take]
        clean = errors(u[:, take], v0)
        row = {}
        for tag, given in (("poor", perts), ("slip", slip)):
            h = errors(given[:, take], v0)
            row[tag] = [area(x, y) for x, y in zip(clean, h)]
        row["scale_max_gap"] = float(np.abs(clean[0] - errors(scaled[:, take], v0)[0]).max())
        stats[length] = row
        print(
            length,
            *[round(row["poor"][i]["area"][0], 3) for i in (0, 1)],
            round(row["slip"][0]["area"][0], 3),
            row["scale_max_gap"],
        )
    (D.HOME / "reliability.json").write_text(json.dumps(stats, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
