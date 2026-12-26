"""Re-analysis of saved measurements. Sampling unit is a complete world, never an individual cell or transition."""

from pathlib import Path
import sys
import json
import numpy as np
from functools import lru_cache

D = Path(__file__).resolve().parent
G = Path.home() / ".cache/saccade_runs/20261225_grown_together"
R = D / "run"


def dump(name, out):
    p = D / f"{name}.json"
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    tmp.replace(p)


def load(world, k, name, other=False):
    p = G / f"{world}-{k:02d}-{name}{'-today' if other else ''}.npz"
    if not p.is_file():
        return None
    # A job may still be inside np.savez. Only use the completed result.
    if not p.with_suffix(".done").is_file():
        return None
    with np.load(p) as f:
        return dict(f)


@lru_cache(35)
def bootstrap(n):
    # Block sums. One vector of counts for each resample.
    return np.vstack(
        (np.ones(n), np.random.default_rng(n + 2200).multinomial(n, np.full(n, 1.0 / n), 6000))
    ).astype(float)


def ci(data):
    return [float(data[0]), *np.quantile(data[1:], [0.025, 0.975])]


def ci_diff(a, ids):
    us, j = np.unique(ids, return_inverse=True)
    w = bootstrap(len(us))
    return ci((w @ np.bincount(j, a)) / (w @ np.bincount(j)))


def totals(arr, ids):
    uq, j = np.unique(ids, return_inverse=True)
    n = np.bincount(j)
    y = np.stack([np.bincount(j, k) for k in arr], 0)
    return y, n, uq


def estimate(arr, ids):
    y, n, uq = totals(np.asarray(arr), ids)
    w = bootstrap(len(n))
    d = (w @ y.T) / (w @ n)[:, None]
    return [ci(q) for q in d.T]


def cuts(world, c):
    k = c["kind"]
    m = dict(current=k == 0, unseen=k == 5)
    if world == "craftax":
        rev = k == 3
        ordinary = k == 1
        life = k == 2
        prior = c["previously_clear"]
        sparse = (c["last_run"] < 0.05 * prior) & (prior > 0)
        m.update(
            away=ordinary,
            life=life,
            revision=rev,
            away_9_64=ordinary & (c["lag"] <= 64),
            away_65=ordinary & (c["lag"] >= 65),
            away_256=ordinary & (c["lag"] >= 256),
            revision_65=rev & (c["lag"] >= 65),
            revision_same=rev & (c["cross"] == 0),
            revision_life=rev & (c["cross"] > 0),
            revision_minority=rev & sparse,
            revision_once=rev & (c["last_run"] == 1),
            life_65=life & (c["lag"] >= 65),
            life_256=life & (c["lag"] >= 256),
            sleep=c["sleep"] > 0,
            asleep_now=c["sleep_onset"] > 0,
        )
        for cat, name in ((ordinary, "away"), (life, "life"), (rev, "revision")):
            m[name + "_dark"] = cat & (c["light"] < 0.5)
            m[name + "_bright"] = cat & (c["light"] >= 0.5)
            m[name + "_awake"] = cat & (c["sleep"] == 0)
    else:
        m.update(away=k == 1, angle=k == 4, all_return=(k == 1) | (k == 4))
        for tag in ("current", "away", "angle", "all_return"):
            for size in (9, 15):
                m[tag + str(size)] = m[tag] & (c["size"] == size)
    return m


def scene(x, y, ids):
    vals = np.vstack([x[:, 3:8].T, y[:, 3:8].T])
    z, n, w = totals(vals, ids)
    resample = bootstrap(len(n))
    a, b, c, d, e, f, g, h, i, j = (resample @ z.T / (resample @ n)[:, None]).T
    r = dict(
        worlds=len(n),
        cells=len(x),
        with_new=a[0],
        with_old=f[0],
        none_new=b[0],
        none_old=g[0],
        floor_new=e[0],
        floor_old=j[0],
        noise_new=c[0],
        noise_old=h[0],
        noise_off_new=d[0],
        noise_off_old=i[0],
        ratio=ci(a / f),
        denied=ci(b / g),
        floor=ci(e / j),
        gain_new=ci(b / a),
        gain_old=ci(g / f),
        ratio_over_denied=ci((a / f) / (b / g)),
        extra_abs_saving=ci((b - a) - (g - f)),
        noise=ci(c / h),
        noise_denied=ci(d / i),
        noise_over_denied=ci((c / h) / (d / i)),
        wins=int((z[0] < z[5]).sum()),
        median_world_ratio=float(np.median(z[0] / z[5])),
        equal_world=ci((resample @ (z[0] / n)) / (resample @ (z[5] / n))),
        worst_world_delta=[int(w[(z[0] - z[5]).argmax()]), float((z[0] - z[5]).max() / len(x))],
        trimmed_ratio=float(np.minimum(x[:, 3], 0.05).sum() / np.minimum(y[:, 3], 0.05).sum()),
        extreme=[int((x[:, 3] > 0.05).sum()), int((y[:, 3] > 0.05).sum())],
        real_adjusted=ci((a - e) / (f - j)) if np.min(f - j) > 0 else None,
    )
    if len(w) > 1:
        loo = (z[0].sum() - z[0]) / (z[5].sum() - z[5])
        r["omit"] = [loo.min(), loo.max()]
    return r


def places(world, k):
    a = load(world, k, "places")
    b = load(world, k, "places", True)
    if a is None or b is None:
        return
    x = a["rows"].astype(float)
    y = b["rows"].astype(float)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.array_equal(x[:, :3], y[:, :3])
    z = np.load(D / (world + "_cells.npz"))
    np.testing.assert_array_equal(z["rows"][:, :3], x[:, :3])
    c = dict(zip(z["names"].tolist(), z["rows"].T))
    out = {}
    for tag, mask in cuts(world, c).items():
        if mask.sum() < 30:
            continue
        m = scene(x[mask], y[mask], x[mask, 0])
        out[tag] = m
        fmt = lambda v: "%.3f [%.3f,%.3f]" % tuple(v)
        print(
            world,
            k,
            tag,
            m["cells"],
            fmt(m["ratio"]),
            fmt(m["denied"]),
            fmt(m["ratio_over_denied"]),
            fmt(m["noise"]),
            fmt(m["noise_over_denied"]),
        )
    dump(f"place_{world}_{k}", out)


if __name__ == "__main__":
    for case in ("craftax", "maze"):
        for level in (2, 1):
            places(case, level)
