"""Timing and history coverage. Geometry from the measured camera table, terrain for scoring only."""

from layout import RUN, ROOT, lane, inventory
import numpy as np
import json


def relayout(idx, field):
    offset = idx["a"] + idx["before"]
    return field[idx["src"][offset] // 81, idx["src"][offset] % 81]


def eligible(z, d):
    usable = (np.arange(z["n"]) - d["first"] >= 8) & z["anchor"] & ~z["done"] & ~z["final"]
    return usable[:, None] & d["archived"] & (d["gap"] > 8)


def train_rows(z, d, p, seed, n=96):
    # Timing, learned correspondence and observed periphery only.
    t, c = np.nonzero(eligible(z, d))
    assert len(t)
    unique = np.unique(t)
    rng = np.random.default_rng(seed)
    # Accessible replay contrast. Disagreement between earlier *observed* evidence and last observation.
    # This affects sampling only, no agent feature, label or change detector.
    u = d["a"][t, c]
    n0 = d["amount"][t, c]
    first = d["src"][u]
    last = d["src"][u + n0 - 1]
    a, b = p[first // 81, first % 81].astype(float), p[last // 81, last % 81].astype(float)
    mse = np.square(a - b).mean(-1)
    assert (last // 81 <= t - 9).all()
    priority = np.zeros(z["n"])
    np.maximum.at(priority, t, mse)

    def sample(sub, k):
        return rng.choice(sub, k, replace=len(sub) < k)

    high = unique[priority[unique] > 0]
    if not len(high):
        high = unique
    pool = high[priority[high] >= np.quantile(priority[high], 0.8)]
    out = np.r_[sample(unique, n // 2), sample(pool, n // 2)]
    return out, rng.permutation(n), priority


def cases(z, d, k):
    # Enumerate real relationships twice at a common location. Both source cells are outside the
    # preceding window. At test retain both encounters. No target time or correct memory ID as cue.
    t, c = np.where(eligible(z, d) & k["clear"])
    if len(t) == 0:
        return np.zeros((0, 4), int)
    prior = {}
    out = []
    for i, s in zip(t, c):
        place = d["id"][i, s]
        val = z["packed"][i, s]
        cmd = z["prev"][i]
        new = (i, s, val, cmd)
        record = prior.setdefault(place, {})
        found = [u for u in record.values() if u[2] != val and i - u[0] >= 9]
        if found:
            u, sc, v, cu = max(found, key=lambda a: (int(a[1] == s), int(a[-1] == cmd), a[0]))
            out.append([u, sc, i, s])
        record[val, s, cmd] = new
    return np.array(out, dtype=int).reshape(-1, 4)


def select(z, d, k, seed):
    r = np.random.default_rng(seed)
    ok = eligible(z, d) & k["clear"]
    base = ok & k["witness"]
    t, c = np.where(base)
    # One first qualifying return per distinct change for the primary test.
    if len(t):
        _, j = np.unique(np.stack([d["id"][t, c], k["boundary"][t, c]], 1), axis=0, return_index=True)
    else:
        j = []
    tags = {}

    def take(name, rows, n):
        if len(rows) > n:
            rows = rows[r.choice(len(rows), n, replace=False)]
        tags[name] = rows

    take("change", np.stack([t[j], c[j]], 1), 6)
    for key in ["stable", "stale", "passive", "same", "once", "occluded"]:
        m = ok & k[key]
        if key == "occluded":
            m &= k["stable"]
        take(key, np.column_stack(np.where(m)), 2 if key in ["occluded", "stable"] else 1)
    # Uniform held-out anchored frames, scored over the complete observable field.
    choices = np.flatnonzero((np.arange(z["n"]) - d["first"] >= 8) & z["anchor"] & ~z["done"])
    choose = r.choice(choices, 2, replace=False)
    tags["ordinary"] = np.stack([choose, np.full(2, -1)], 1)
    pair = cases(z, d, k)
    if len(pair):
        take("pair", pair, 4)
        take("matched", pair[(pair[:, 1] == pair[:, 3]) & (z["prev"][pair[:, 0]] == z["prev"][pair[:, 2]])], 3)
    else:
        tags.update(pair=pair, matched=pair)
    return tags


def training_inventory():
    out = []
    for iw in range(96):
        g, i = divmod(iw, 24)
        z = lane(g, i)
        d, k = inventory(z)
        p = np.load(RUN / f"{g}_p.npy", mmap_mode="r")[i]
        u, order, prob = train_rows(z, d, p, 183650 + iw)
        pairs = cases(z, d, k)
        matched = (pairs[:, 1] == pairs[:, 3]) & (z["prev"][pairs[:, 0]] == z["prev"][pairs[:, 2]])
        obj = dict(world=iw, events=len(pairs), exact=int(matched.sum()))
        for name, rows in [("uniform", u[:48]), ("contrast", u[48:])]:
            sel = eligible(z, d)[rows]
            obj[name] = {
                sub: int((sel & k[sub][rows]).sum())
                for sub in ["witness", "across", "stable", "passive", "occluded", "once", "stale"]
            }
            obj[name].update(sites=int(sel.sum()), frames=len(np.unique(rows)))
        out.append(obj)
    print(
        "pairs", sum(d["events"] for d in out), sum(d["exact"] for d in out), sum(d["exact"] > 0 for d in out)
    )
    for name in ["uniform", "contrast"]:
        print(name, {k: sum(z[name][k] for z in out) for k in out[0][name]})
    (ROOT / "training_inventory.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    training_inventory()
