"""Whole-world paired statistics. A life is not an independent replicate."""

from outcomes import np, json, R, D, tags, sys

P = R / "run"


def save(k, s):
    (R / (k + ".json")).write_text(json.dumps(s, indent=1, allow_nan=False) + "\n")


def load(s):
    zs = [dict(np.load(P / f"{s}{g}.npz")) for g in range(37, 41)]
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0]}


def score(docs, title):
    allm = load("meta")
    rng = np.random.default_rng(321111)
    w = rng.multinomial(96, np.ones(96) / 96, size=10000).astype(float)
    v = allm["varied"][:, None]
    ok = allm["valid"] & ~allm["first"]
    assert (ok.sum(1) == 5000).all()
    slim = lambda a: a[ok].reshape(96, 5000)
    groups = {k: slim(allm[k]) for k in ("eligible", "hit", "dead")}
    later = slim(np.cumsum(allm["first"], 1) > 1)
    groups.update(
        all=np.ones_like(later),
        varied=np.broadcast_to(v, later.shape),
        standard=np.broadcast_to(~v, later.shape),
        rest=v & ~groups["hit"],
        early=~later,
        late=later,
        late_varied=later & v,
        late_standard=later & ~v,
        late_rest=later & v & ~groups["hit"],
    )
    output = {}
    raw = {}
    for name, d in docs.items():
        x = np.asarray(d, float)
        if x.ndim == 2:
            x = x[None]
        assert x.shape[1:] == later.shape and np.isfinite(x).all()
        row = {}
        for group, mask in groups.items():
            count = mask.sum(1)
            values = np.sum(x * mask, axis=2)
            total = values.mean(0)
            den = w @ count
            draws = (w @ total) / np.maximum(1.0, den)
            row[group] = dict(
                worlds=int((count > 0).sum()),
                cases=int(count.sum()),
                mean=total.sum() / count.sum(),
                interval=np.quantile(draws[den > 0], [0.0125, 0.9875]).tolist(),
                seeds=(values.sum(1) / count.sum()).tolist(),
            )
            raw[name + "__" + group] = np.c_[total, count]
        output[name] = row
    save(title, output)
    np.savez_compressed(R / (title + ".npz"), **raw)


def laws():
    m = load("meta")
    cases = {}
    for cohort in ["new_life", "eligible", "hit"]:
        for grp, subset in [("all", np.ones(96, bool)), ("varied", m["varied"]), ("standard", ~m["varied"])]:
            a, b = np.where(m[cohort] & subset[:, None])
            if not len(a):
                continue
            true = m["values"][a, -1]
            cases[grp + "_" + cohort] = dict(
                cases=len(a),
                worlds=len(np.unique(a)),
                accuracy=(true == m["guess"][a, b]).mean(),
                base=(true == 2).mean(),
            )
    save("decoding", cases)
    ok = m["valid"] & ~m["first"]
    vals = {}
    for tag in tags:
        group = "control" if tag == "control" else "neutral"
        vals[tag] = (
            np.stack([np.load(P / f"scores_{g}_{group}.npz")[tag] for g in range(37, 41)])
            .reshape(96, 5250, 2)[ok]
            .reshape(96, 5000, 2)
        )
    assert np.isfinite(vals["true"]).all() and np.array_equal(
        vals["true"][~m["varied"]], vals["neutral"][~m["varied"]]
    )
    scored = {}
    for k, u in vals.items():
        scored[k] = u.sum(-1)
    for a, b in [
        ("true", "neutral"),
        ("true", "clocks"),
        ("damage", "neutral"),
        ("clocks", "neutral"),
        ("past", "neutral"),
        ("other", "neutral"),
        ("true", "control"),
    ]:
        delta = vals[a] - vals[b]
        scored[a + "-" + b] = delta.sum(-1)
        scored[a + "-" + b + "_r"] = delta[:, :, 0]
        scored[a + "-" + b + "_c"] = delta[:, :, 1]
    score(scored, "supply")


def stats():
    sets = {}
    for name in ["none", "pooled", "address"]:
        files = [dict(np.load(P / (name + f"_{i}.npz"))) for i in range(3231, 3234)]
        sets[name] = {key: np.stack([q[key] for q in files]) for key in files[0]}
    save("curves", {k: q["curve"].tolist() for k, q in sets.items()})
    base = sets["none"]["raw"]
    vals = {"base": base}
    for name, q in sets.items():
        assert np.allclose(q["raw"], base)
        x = q["intact"]
        vals[name] = x
        for which in ["raw", "wrong", "denied"]:
            vals[name + "-" + which] = x - q[which]
        if name != "none":
            vals[name + "-none"] = x - sets["none"]["intact"]
    vals["address-pooled"] = vals["address"] - vals["pooled"]
    score(vals, "benefit")


if __name__ == "__main__":
    laws()
    if "laws" not in sys.argv:
        stats()
