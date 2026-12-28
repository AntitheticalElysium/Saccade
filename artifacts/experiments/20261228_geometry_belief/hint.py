"""Deliberately privileged test of the state difference. No update to the agent."""

from pathlib import Path
import numpy as np
import json, time, gc
from survey import OUT, PICK, turn

ROOT = Path(__file__).resolve().parent


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.0e-14)


def inputs(k, kind):
    q = []
    r = []
    groups = []
    a = []
    b = []
    if kind == "positive":
        angle = []
        for name in ("read2-stored", "counter/stored"):
            p = np.load(OUT / f"{name}.npz")["pred"]
            angle.append(unit(p[..., 48:66].reshape(2, 96, 125, 6, 3)[..., :2]).mean(0))
    for g in range(2, 6):
        poses = np.load(OUT / f"survey{g}.npz")["pose"]
        for j in range(24):
            f = OUT / f"matrix{k}" / f"{g}-{j}.npz"
            if not f.exists():
                continue
            with np.load(f) as z:
                if "ctr" not in z or not z["never"].any():
                    continue
                use = z["never"].astype(bool)
                which = z["ctr"][use]
                pos = z["owner"][which]
                at = z["pick"][pos]
                pairs = z["col"][which]
                assert len(np.unique(pairs, axis=0)) == 1
                v = unit(z["bearing"][which])
                slots = np.zeros((len(which), 6, 2))
                ix = np.arange(len(which))
                slots[ix, pairs[:, 0]] = v
                slots[ix, pairs[:, 1]] = -v
                q.append(slots)
                w = poses[j, PICK[at], 2] - poses[j, 0, 2]
                r.append(turn(w[:, None], slots))
                groups.append(np.full(len(which), g * 24 + j))
                if kind == "positive":
                    for table, book in zip((a, b), angle):
                        table.append(book[(g - 2) * 24 + j, at].reshape(len(at), -1))
                else:
                    a.append(z[kind][pos].reshape(len(at), -1))
                    b.append(z["alt_" + kind][use].reshape(len(at), -1))
    f = lambda values: np.concatenate(values)
    case = f(groups)
    assert len(case) == 404 and len(np.unique(case)) == 24
    return (
        f(a),
        f(b),
        {key: unit(f(x).reshape(len(case), 12)) for key, x in (("body", q), ("initial", r))},
        case,
    )


def matrices(a, b):
    n = len(a)
    norma = np.zeros(n)
    s = np.zeros((n, n))
    displacement = np.zeros_like(s)
    # Chunk over features for bounded resident size. The difference can be small.
    for k in range(0, a.shape[1], 4096):
        x = a[:, k : k + 4096].astype(np.float64)
        y = b[:, k : k + 4096].astype(np.float64)
        d = x - y
        displacement += d @ d.T
        s += x @ d.T
        norma += (x * x).sum(1)
    mag = displacement.diagonal().clip(min=0.0) ** 0.5
    delta = displacement / np.maximum(mag[:, None] * mag[None, :], 1.0e-24)
    left = s / mag[None, :].clip(min=1.0e-12)
    right = (s - displacement) / mag[None, :].clip(min=1.0e-12)
    assert np.allclose(left - right, delta * mag[:, None], atol=1.0e-7)
    return (
        delta,
        left,
        right,
        dict(
            no_effect=int((mag == 0).sum()), median=float(np.median(mag / np.sqrt(norma.clip(min=1.0e-10))))
        ),
    )


def judge(xs, keys, group):
    grams = keys @ keys.T
    fit, left, right = (x * grams for x in xs)
    games, g = np.unique(group, return_inverse=True)
    n = len(g)
    m = len(games)
    counts = np.bincount(g)
    ridge = np.diag(counts[g].astype(float))
    identity = np.eye(m)[g]
    equal = identity / counts[None, :]
    predictor = np.zeros((n, m))
    final = np.zeros((2, n))
    for r in range(m):
        use = np.where(g != r)[0]
        hold = np.where(g == r)[0]
        tx = np.ix_(hold, use)
        # 24 right-hand sides give the full readout under independently flipped worlds.
        coeff = np.linalg.solve((fit + ridge)[np.ix_(use, use)], identity[use])
        predictor[hold] = fit[tx] @ coeff
        assert np.all(predictor[hold, r] == 0.0)
        for i, x in enumerate((left, right)):
            final[i, hold] = x[tx] @ coeff.sum(1)
    rng = np.random.default_rng(9482)
    signs = np.r_[np.ones((1, m)), rng.choice([-1, 1], size=(9999, m))]
    acc = lambda z: (z > 0) + 0.5 * (z == 0)
    margins = []
    for y in np.array_split(signs, 20):
        scores = (predictor @ y.T) * y[:, g].T
        margins.append((equal.T @ acc(scores)).mean(0))
    values = np.concatenate(margins)
    unassisted = (acc(final[0]) + acc(-final[1])) * 0.5
    base = predictor.sum(1)
    seen = equal.T @ acc(base)
    assert abs(seen.mean() - values[0]) < 1.0e-8
    assert np.array_equal(base > 0, final[0] > final[1])
    return dict(
        walks=m,
        n=n,
        win_worlds=int((seen > 0.5).sum()),
        equal_world=float(values[0]),
        micro=float(acc(base).mean()),
        signflip_p=float((values >= values[0] - 1.0e-12).mean()),
        null=np.percentile(values[1:], [2.5, 50, 97.5]).tolist(),
        average_margin=float(np.mean(equal.T @ base)),
        one_at_a_time=float(np.mean(equal.T @ unassisted)),
        both=float(np.mean(equal.T @ ((final[0] > 0) & (final[1] < 0)))),
    )


if __name__ == "__main__":
    doc = {}
    tic = time.monotonic()
    for k, kind in ((2, "positive"), (2, "out"), (5, "out"), (2, "mat"), (5, "mat")):
        a, b, q, g = inputs(k, kind)
        *parts, desc = matrices(a, b)
        del a, b
        gc.collect()
        tab = doc[f"{kind}{k}"] = {"intervention": desc}
        for frame, key in q.items():
            z = tab[frame] = judge(parts, key, g)
            print(
                k,
                kind,
                frame,
                round(z["equal_world"], 4),
                z["signflip_p"],
                round(z["one_at_a_time"], 4),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
    (ROOT / "hint.json").write_text(json.dumps(doc, indent=1) + "\n")
