"""Score-side checks with a second address calculation. No inference and no access to predictions."""

import numpy as np
from cohorts import select, inventory, lane, ROOT, RUN


def trace(z, ts, c, world):
    t = int(ts)
    point = z["pos"][t] + np.array([c // 9 - 3, c % 9 - 4])
    off = point[None, :] - z["pos"]
    view = (np.abs(off[:, 0]) <= 3) & (np.abs(off[:, 1]) <= 4) & (np.abs(off).sum(1) > 0) & z["anchor"]
    idx = 31 + off[:, 0] * 9 + off[:, 1]
    src = np.flatnonzero(view)
    inside = src < t
    assert view[t] and idx[t] == c and z["anchor"][t]
    assert not view[t - 8 : t].any()
    blocks = z["packed"][src, idx[src]]
    assert z["packed"][t, c] < 32
    return point, src, idx[src], blocks, inside


def audit(w):
    g, j = divmod(w, 24)
    z = lane(g, j)
    d, k = inventory(z)
    s = select(z, d, k, 11032029 + w)
    p = np.load(RUN / f"{g}_p.npy", mmap_mode="r")[j]
    rows = []
    for tag in ("change", "stable", "stale", "same", "occluded", "passive", "once"):
        for t, c in s[tag]:
            loc, src, where, labels, past = trace(z, t, c, w)
            valid = past & (labels < 32)
            after = z["packed"][t, c]
            assert valid.any() and labels[valid][-1] == after
            assert d["amount"][t, c] == past.sum()
            was = valid & (labels != after)
            if tag in ["stable", "occluded"]:
                assert not was.any()
                if tag == "occluded":
                    assert labels[past][-1] >= 32
                continue
            assert was.any()
            updated = valid & (src > src[was][-1])
            assert k["boundary"][t, c] == src[updated][0]
            older = labels[was][-1]
            assert k["old"][t, c] == older
            if tag == "once":
                assert updated.sum() == 1
            if tag == "change":
                rows.append(
                    [
                        w,
                        t,
                        c,
                        z["prev"][t],
                        older,
                        after,
                        src[updated][0],
                        src[was][-1],
                        past.sum(),
                        updated.sum(),
                        was.sum(),
                        (valid & (where == c)).sum(),
                        int(np.all(labels[valid & (where == c)] != after) and (valid & (where == c)).any()),
                    ]
                )
    pairs = []
    for a, c, b, y in s["matched"]:
        pa, src, where, labels, _ = trace(z, a, c, w)
        pb, srcb, _, _, _ = trace(z, b, y, w)
        assert np.array_equal(pa, pb) and np.array_equal(src, srcb)
        assert z["prev"][a] == z["prev"][b] and c == y
        assert z["packed"][a, c] != z["packed"][b, c]
        codes = (z["prev"][src] == z["prev"][a]) & ~z["first"][src]
        for t in (a, b):
            equal = (p[src[codes] - 1] == p[t - 1]).all((1, 2))
            assert equal.any()
            pairs.append(
                [
                    w,
                    a,
                    b,
                    t,
                    c,
                    len(src),
                    int(equal.sum()),
                    len(set(labels[codes][equal].tolist())),
                    z["life"][a] != z["life"][b],
                ]
            )
    return rows, pairs


def report():
    rows = []
    pairs = []
    for w in range(120, 216):
        a, b = audit(w)
        rows.extend(a)
        pairs.extend(b)
    rows = np.array(rows, dtype=int)
    pairs = np.array(pairs, dtype=int)
    assert len(np.unique(rows[:, [0, 6, 2, 1]], axis=0)) == len(rows)
    np.savez_compressed(ROOT / "cases.npz", change=rows, matched=pairs)
    print(len(rows), len(pairs), int((pairs[:, 6] > 1).sum()), int((pairs[:, 7] > 1).sum()))
    print("changed", np.percentile(rows[:, 8:11], [10, 50, 90], axis=0))
    print("matched", np.percentile(pairs[:, 5], [10, 50, 90]))


if __name__ == "__main__":
    report()
