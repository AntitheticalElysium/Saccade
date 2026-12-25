"""Does last-view coverage hide acquisition earlier in that visit? Same eligible targets as opportunities.py."""

from sites import L, eligible, XY, RUN, ROOT
import json, numpy as np


def run():
    L.RUN = RUN
    cover = np.stack([(abs(XY - np.array(divmod(j, 9))).max(1) <= 1) for j in range(81)])
    out = {}
    for w in range(312, 408):
        g, l = divmod(w, 24)
        z = L.lane(g, l)
        d, k = L.inventory(z)
        t, c = np.nonzero(eligible(z, d) & k["clear"])
        e = d["a"][t, c] + d["amount"][t, c] - 1
        ix, slot = divmod(d["src"], 81)
        pos = d["id"][ix, slot]
        s, a = ix[e], slot[e]
        active = (np.arange(z["n"]) - d["first"] >= 8) & ~z["done"] & ~z["final"] & z["valid"]
        ok = active[s]
        t, c, s, a, e = (i[ok] for i in (t, c, s, a, e))
        fix = np.load(RUN / f"{g}_fix.npy", mmap_mode="r")[l, : z["n"]].astype(int)
        choice = (fix[:, 0] - 1) * 7 + fix[:, 1] - 1
        fresh = np.r_[True, (pos[1:] != pos[:-1]) | (np.diff(ix) != 1) | (np.diff(z["life"][ix]) != 0)]
        start = np.maximum.accumulate(np.where(fresh, np.arange(len(ix)), 0))
        actual = cover[slot, choice[ix]]
        uni = cover[slot].mean(1)

        def total(x):
            sums = np.r_[0.0, np.cumsum(x)]
            return sums[e + 1] - sums[start[e]]

        got = total(actual) > 0
        ref = -np.expm1(total(np.log1p(-uni)))
        assert (got >= cover[a, choice[s]]).all()
        assert np.allclose(s - ix[start[e]], e - start[e])
        for name, sel in [
            ("all", s >= 0),
            ("single", z["life"][s] == z["life"][t]),
            ("previous", z["life"][s] != z["life"][t]),
            ("witnessed", k["witness"][t, c]),
            ("night", z["light"][s] < 0.4),
            ("obstructed", k["occluded"][t, c]),
        ]:
            out.setdefault(name, []).append(
                [sel.sum(), got[sel].sum(), ref[sel].sum(), (e - start[e] + 1)[sel].sum()]
            )
    res = {}
    for name, vals in out.items():
        d = np.array(vals)
        n, a, b, Ln = d.sum(0)
        boot = np.random.default_rng(59122).multinomial(len(d), np.ones(len(d)) / len(d), size=10000) @ d
        lo, hi = np.quantile((boot[:, 1] - boot[:, 2]) / boot[:, 0], [0.025, 0.975])
        res[name] = dict(n=int(n), actual=a / n, uniform=b / n, frames=Ln / n, delta=[(a - b) / n, lo, hi])
        print(name, res[name])
    (ROOT / "visits.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    run()
