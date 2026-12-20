"""Primary clustered scoring on the paired reset panel. No training artifacts are edited here."""

from pathlib import Path
import json, numpy as np, sys

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"


def save(k, x):
    (ROOT / (k + ".json")).write_text(json.dumps(x, allow_nan=False, indent=1) + "\n")


def gather(name, expected=320):
    rows = []
    for f in sorted((RUN / name).glob("block????.npz")):
        with np.load(f) as v:
            rows.append(dict(v))
    assert rows, name
    assert len(set(int(f["stamp"]) for f in rows)) == 1
    for z in rows:
        if "site_twin" in z:
            z["site_twin"][:, 0] = z["rows"][z["site_twin"][:, 0]]
    y = {}
    for k in rows[0]:
        if k in ("stamp", "names"):
            y[k] = rows[0][k]
            assert all(np.array_equal(f[k], y[k]) for f in rows)
        else:
            y[k] = np.concatenate([f[k] for f in rows])
    assert len(y["rows"]) == len(np.unique(y["rows"])) == expected, (name, len(y["rows"]))
    return y


def trajectories(x):
    done = x["done"].astype(bool)
    h = done.shape[1]
    length = np.where(done.any(1), done.argmax(1) + 1, h)
    t = np.arange(h)
    keep = t[None] < length[:, None]
    r = x["reward"] * keep
    end = x["ach"][np.arange(len(r)), length - 1]
    assert np.isfinite(r).all()
    out = {
        "undiscounted": r.sum(1, dtype=float),
        "discounted": (r * 0.997**t).sum(1),
        "alive": 1.0 - done.any(1),
        "length": length,
        "achievements": end.sum(1),
        "positive": r.clip(min=0).sum(1),
        "negative": r.clip(max=0).sum(1),
        "moved": ((x["move"] != 0).any(2) & keep).sum(1),
        "looks": np.array([len(np.unique(row[:n])) for row, n in zip(x["choice"], length)]),
        "pay64": r[:, :64].sum(1),
    }
    out.update({f"ach_{j}": end[:, j].astype(float) for j in range(end.shape[1])})
    return {name: np.c_[v, np.ones(len(v))] for name, v in out.items()}


def factual(z, k, who=""):
    games = z["rows"]
    n = len(games)
    conf = z["conf"]
    legal = z["legal"]
    out = {}

    def metric(name, x, mask):
        out[name] = np.stack([(x * mask).sum(1, dtype=float), mask.sum(1, dtype=float)], 1)

    metric("outcome", conf[:, :, :2].sum(-1), legal)
    metric("changed", conf[:, :, 0], legal & (z["reward"] != 0) & ~z["dead"])
    metric("death", conf[:, :, 1], legal & z["dead"])
    metric("quiet", conf[:, :, 0], legal & (z["reward"] == 0) & ~z["dead"])
    metric("survival", conf[:, :, 1], legal & ~z["dead"])
    metric("maxprob", conf[:, :, 2], legal)
    if k:
        j = z["names"].tolist().index(k)
        for i in range(8):
            metric("imitate_" + str(i + 1), -z["nll"][:, :, j, i], z["mask"][:, :, i])
        metric("accuracy", z["top"][:, :, j] == z["label"][:, :, 0], z["mask"][:, :, 0])
    ids, t, c = z["site_twin"].T
    p = np.argsort(games)
    g = p[np.searchsorted(games[p], ids)]

    def site(name, values, use):
        out[name] = np.stack(
            [np.bincount(g[use], weights=values[use], minlength=n), np.bincount(g[use], minlength=n)], 1
        )

    norm = c & 1 != 0
    x = z["site_expert"]
    site("visual", z["site_visual"][:, 0], norm)
    site("visual_vs_uniform", z["site_visual"][:, 0] - z["site_visual"][:, 1], norm)
    site("outcome_vs_uniform", z["site_joint"][:, 0] - z["site_joint"][:, 1], norm)
    site("sensitivity", z["site_sensitivity"], norm)
    if k and k != "unrevised":
        y = z["site_motor_" + k]
        for ix, name in [
            (1, "allocation"),
            (2, "physical_vs_swapped_intention"),
            (3, "physical_vs_neutral_intention"),
            (4, "acuity"),
        ]:
            site(name, y[:, 0] - y[:, ix], norm & x)
            site("tv_" + name, z["site_delta_" + k][:, ix - 1], norm)
            site(name + "_all", y[:, 0] - y[:, ix], x)
    return out


def judge(table, comparisons, name, games):
    n = len(games)
    rng = np.random.default_rng(158188)
    w = rng.multinomial(n, np.ones(n) / n, 10000).astype(float)
    samples = {}
    absval = {}
    raw = {}
    for arm, m in table.items():
        absval[arm] = {}
        samples[arm] = {}
        for k, r in m.items():
            assert len(r) == n and np.isfinite(r).all()
            if r[:, 1].sum() == 0:
                continue
            raw[arm + "__" + k] = r
            total = np.vstack([r.sum(0), w @ r])
            v = np.divide(total[:, 0], total[:, 1], out=np.full(10001, np.nan), where=total[:, 1] > 0)
            samples[arm][k] = v
            absval[arm][k] = dict(
                estimate=[float(v[0]), *np.nanquantile(v[1:], [0.025, 0.975]).tolist()], n=int(r[:, 1].sum())
            )
    results = {}
    for pair in comparisons:
        common = set.intersection(*(set(samples[a]) for a in pair))
        d = {}
        for k in sorted(common):
            x = samples[pair[0]][k] - samples[pair[1]][k]
            if len(pair) > 2:
                x = x - samples[pair[2]][k] + samples[pair[3]][k]
            ci = 0.0125 if k in ("visual", "outcome") else 0.025
            d[k] = [float(x[0]), *np.nanquantile(x[1:], [ci, 1 - ci]).tolist()]
        results["_minus_".join(pair) if len(pair) == 2 else "interaction"] = d
    save(name, dict(values=absval, comparisons=results))
    np.savez_compressed(ROOT / f"{name}.npz", ep=games, **raw)
    print(name, n, flush=True)
    for arm, z in absval.items():
        print(
            arm,
            {
                k: round(y["estimate"][0], 6)
                for k, y in z.items()
                if k in ["accuracy", "imitate_1", "discounted", "undiscounted", "outcome", "visual", "acuity"]
            },
            flush=True,
        )


def report(mode):
    if mode == "motor":
        tasks = {k: ("motors", k) for k in ["post", "prior", "revise", "unrevised"]}
        pairs = [("post", "prior"), ("revise", "prior"), ("revise", "post")]
    elif mode == "eyes":
        tasks = {k: ("live_" + k, None) for k in ["direct", "endpoint", "late"]}
        pairs = [("direct", "endpoint"), ("direct", "late"), ("late", "endpoint")]
    elif mode == "cross":
        tasks = {k: ("live_" + k, "revise") for k in ["00", "01", "10", "11"]}
        pairs = [
            ("11", "00"),
            ("11", "10"),
            ("11", "01"),
            ("10", "00"),
            ("01", "00"),
            ("11", "10", "01", "00"),
        ]
    else:
        raise ValueError(mode)
    for kind in ["samples"] if mode == "eyes" else ["samples", "games"]:
        d = {}
        order = None
        for tag, (file, k) in tasks.items():
            if k == "unrevised" and kind == "games":
                continue
            path = kind + "_" + file + ("_" + k if kind == "games" else "")
            v = gather(path)
            if order is None:
                order = v["rows"]
            assert np.array_equal(order, v["rows"])
            d[tag] = trajectories(v) if kind == "games" else factual(v, k)
        compare = list(pairs)
        if mode == "motor" and kind == "samples":
            compare.append(("revise", "unrevised"))
        judge(d, compare, mode + "_" + kind, order)


if __name__ == "__main__":
    report(sys.argv[1])
