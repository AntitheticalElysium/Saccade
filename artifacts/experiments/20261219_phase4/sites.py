"""One sampled pair per world and available stratum. Location interventions are diagnostic only."""

from fresh import ROOT, RUN, BASE
import sys
import numpy as np

sys.path.insert(0, str(BASE))
import layout as L
from cohorts import eligible

XY = np.indices((7, 7)).reshape(2, -1).T + 1
SEED = 571115


def inside(c):
    return abs(XY - np.array(divmod(int(c), 9))).max(1) <= 1


def pair(rng, i):
    return rng.choice(np.where(abs(XY - XY[i]).max(1) >= 3)[0])


def run():
    L.RUN = RUN
    rows = []
    for w in range(312, 408):
        rng = np.random.default_rng(SEED + w)
        g, l = divmod(w, 24)
        z = L.lane(g, l)
        d, k = L.inventory(z)
        fix = np.load(RUN / f"{g}_fix.npy", mmap_mode="r")[l].astype(int)
        n = z["n"]
        life = z["life"]
        T = np.arange(n)
        ok = (T - d["first"] >= 8) & ~z["done"] & ~z["final"] & z["valid"]

        def add(tag, s, t, a=-1, c=-1):
            assert s < t and ok[s] and t - d["first"][t] >= 8
            i = (fix[s, 0] - 1) * 7 + fix[s, 1] - 1
            b = pair(rng, i)
            h = j = -1
            q = rng.integers(49)
            if a >= 0:
                assert t - s > 8 and d["id"][s, a] == d["id"][t, c]
                h = rng.choice(np.flatnonzero(inside(a)))
                j = pair(rng, h)
                q = rng.choice(np.flatnonzero(inside(c)))
            rows.append(
                (
                    w,
                    tag,
                    s,
                    t,
                    i,
                    b,
                    a,
                    c,
                    h,
                    j,
                    q,
                    life[t] - life[s],
                    z["var"],
                    z["light"][s],
                    z["light"][t],
                    z["done"][t],
                    z["reward"][t],
                )
            )

        for lo, hi in [(1, 4), (5, 8), (9, 32), (33, 64), (65, 128)]:
            lag = rng.integers(lo, hi + 1)
            cand = np.where(ok[:-lag] & (life[:-lag] == life[lag:]) & z["valid"][lag:])[0]
            if len(cand):
                s = rng.choice(cand)
                add(str(hi), s, s + lag)
        cand = np.flatnonzero(ok & (life < life[ok].max()))
        if len(cand):
            s = rng.choice(cand)
            add("later", s, rng.choice(np.flatnonzero(ok & (life > life[s]))))
        t, c = np.nonzero(eligible(z, d) & k["clear"])
        s, a = divmod(d["src"][d["a"][t, c] + d["amount"][t, c] - 1], 81)
        assert np.all(t - s == d["gap"][t, c])
        for tag, mask in [
            ("return", life[s] == life[t]),
            ("cross", life[s] != life[t]),
            ("change", k["witness"][t, c]),
        ]:
            cand = np.flatnonzero(mask & ok[s])
            if len(cand):
                i = rng.choice(cand)
                add(tag, s[i], t[i], a[i], c[i])
    dtype = [
        (k, "U8" if k == "tag" else "f4" if k in ["light", "light2", "reward"] else "i4")
        for k in "w tag s t i b a c h j q lives var light light2 done reward".split()
    ]
    x = np.array(rows, dtype=dtype)
    np.savez_compressed(ROOT / "sites.npz", sites=x)
    print(np.unique(x["tag"], return_counts=True))


if __name__ == "__main__":
    run()
