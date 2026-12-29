"""No scoring code enters the learner. Scores cluster on mazes, conditional on one location reader."""

import json
import numpy as np
from combined import D, A, G, eligible, records, drift, N, INDEX

WALKS = [
    "measured-0",
    "measured-2",
    "estimated-0",
    "estimated-2",
    "estimated-2-wrong",
    "estimated-2-rotate",
    "clean-0",
    "clean-2",
    "command-0",
    "command-2",
    "joint-0",
    "joint-2",
    "video-0",
    "video-2",
    "estimated-2-height",
    "estimated-2-valid",
    "measured-2-relative",
    "measured-2-misclass",
]


def rebase(x, zero, scale=1.0):
    return np.concatenate(
        (scale * drift.turn(x[..., :2] - zero[..., :2], -zero[..., 2]), x[..., 2:] - zero[..., 2:]), -1
    )


def walk(u):
    angle = np.cumsum(np.pad(u[..., 2], ((0, 0), (1, 0))), 1)
    xy = np.cumsum(np.pad(drift.turn(u[..., :2], angle[:, :-1]), ((0, 0), (1, 0), (0, 0))), 1)
    return np.concatenate((xy, angle[..., None]), -1)


def ratios(a, b):
    w = np.random.default_rng(565).integers(0, len(a), (5000, len(a)))
    return [a.sum() / b.sum(), *np.quantile(a[w].sum(1) / b[w].sum(1).clip(1), [0.025, 0.975])]


def grade(prefix="combined", inputs=WALKS):
    sample = records()
    rows, ix, m, t, s, cell, asked = eligible()
    m_old = m[ix]
    # The place learner keeps a height above ground in its third component. Projection instead needs
    # height relative to the camera. Use the independent judge's measured offsets for scoring only.
    src_rel = np.stack([drift.maze(i)[1] for i in INDEX])[m_old, s, cell]
    src_pos = sample["pose"].numpy()
    truth = rebase(src_pos, src_pos[:, 0:1])
    size = len(t)
    order = np.lexsort((cell, s, ix))
    latest = np.full(size, -1)
    latest[ix[order]] = order
    n = np.bincount(ix, minlength=size)
    count = np.bincount(m, weights=n > 0, minlength=N)
    allmeas = {}
    results = {}

    def hit(filed, q, rel, scale=1.0):
        pt = np.c_[scale * (filed[:, :2] + drift.turn(rel[:, :2], filed[:, 2])), scale * rel[:, 2]]
        query = q[ix].copy()
        query[:, :2] *= scale
        ok = A.project(pt, query, asked[ix])
        found = np.bincount(ix, weights=ok, minlength=size)
        value = ok[latest] & (n > 0)
        stats = A.stats(rows, np.stack([n > 0, found > 0, value, found / n.clip(1)], 1))
        return dict(
            latest=stats["all"]["newest"],
            any=stats["all"]["any_available"],
            small=stats["small"]["newest"][0],
            large=stats["large"]["newest"][0],
        ), np.bincount(m, weights=value, minlength=N)

    ideal, _ = hit(truth[m_old, s], truth[m, t], src_rel)
    assert ideal["latest"][0] > 0.995

    for name in inputs:
        path = D.OUT / f"{prefix}-{name}.npz"
        if not path.is_file():
            continue
        d = dict(np.load(path))
        y = d["online"]
        u = d["steps"]
        prior = d["prior"]
        scale = 1.0
        if name.split("-")[0] in ("command", "joint", "video"):
            scale = json.loads((D.HOME / f"dev_{str(d['label'])}.json").read_text())["scale"]
        for counted in (False, True):
            label = name if not counted else name.split("-")[0] + "-dead"
            if label in results:
                continue
            track = walk(u) if counted else y
            old = track[m_old, s] if counted else d["old"]
            q = drift.ahead(track[m, t - 1], prior[m, t - 1])
            local = src_rel if name.startswith("measured") else d["relative"]
            fixed, raw = hit(old, q, local)
            # All scores use a positive-depth cutoff in the learner's unit.
            # The next comparison changes only the old depth to physical truth.
            rng, _ = hit(old, q, src_rel / scale)
            metric = rebase(track, track[:, 0:1], scale=scale)
            assert np.isfinite(metric).all()
            delta = metric[:, 200:, :2] - truth[:, 200:, :2]
            distance = np.linalg.norm(delta, axis=-1)
            result = dict(address=fixed, oracle_range=rng, error=G.ci(distance.mean(1)), report_scale=scale)
            if prefix.startswith("matched-"):
                result["after_observation"] = hit(old, track[m, t], local)[0]
            if not counted:
                sigma = scale * np.sqrt(d["cov"][:, 200:, :2, :2].trace(axis1=-1, axis2=-2) / 2)
                result["confidence95"] = G.ci((distance < 2.45 * sigma).mean(1))
                result["confidence68"] = G.ci((distance < 1.51 * sigma).mean(1))
                result["assumed_sigma"] = G.ci(sigma.mean(1))
                initial, _ = hit(track[m_old, s], q, local)
                result["without_refile"] = initial
            results[label] = result
            allmeas[label] = (raw, distance.mean(1))
    paired = {}
    for a, (n1, m1) in allmeas.items():
        if a.endswith("dead"):
            continue
        for b in [a.split("-")[0] + k for k in ("-dead", "-0", "-2", "-2-wrong")]:
            if b == a or b not in allmeas:
                continue
            n0, m0 = allmeas[b]
            paired[a + " minus " + b] = dict(address=ratios(n1 - n0, count), metric=G.ci(m1 - m0))
    print("eligible", count.sum(), "perfect", ideal["latest"][0])
    for k, r in results.items():
        print(
            k,
            *[
                round(v, 4)
                for v in [
                    r["address"]["latest"][0],
                    r["address"]["any"][0],
                    r["oracle_range"]["latest"][0],
                    r["error"][0],
                    r.get("confidence95", [0])[0],
                ]
            ],
        )
    bundle = dict(eligible=count.sum(), exact=ideal, scores=results, differences=paired)
    complete = len(allmeas) == len(inputs) + len(set(k.split("-")[0] for k in inputs))
    dest = D.HOME / (prefix + ".json") if complete else D.OUT / (prefix + "-part.json")
    dest.write_text(json.dumps(bundle, indent=1, allow_nan=False, default=lambda v: v.item()) + "\n")
    print(dest)
    return allmeas, count


if __name__ == "__main__":
    grade()
