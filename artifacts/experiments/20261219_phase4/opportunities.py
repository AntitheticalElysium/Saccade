"""Descriptive census of when a real observation reappears after an absence. No candidate learns from these labels."""

from sites import L, eligible, XY, RUN, ROOT
import json, numpy as np


def run():
    L.RUN = RUN
    covering = np.stack([(abs(XY - np.array(divmod(j, 9))).max(1) <= 1) for j in range(81)])
    out = {}
    for w in range(312, 408):
        g, l = divmod(w, 24)
        z = L.lane(g, l)
        d, k = L.inventory(z)
        t, c = np.nonzero(eligible(z, d) & k["clear"])
        s, a = divmod(d["src"][d["a"][t, c] + d["amount"][t, c] - 1], 81)
        active = (np.arange(z["n"]) - d["first"] >= 8) & ~z["done"] & ~z["final"] & z["valid"]
        ok = active[s]
        t, c, s, a = (i[ok] for i in (t, c, s, a))
        fix = np.load(RUN / f"{g}_fix.npy", mmap_mode="r")[l, : z["n"]].astype(int)
        choice = (fix[:, 0] - 1) * 7 + fix[:, 1] - 1
        prev = z["life"][s] < z["life"][t]
        light = z["light"][s]
        stalk = k["witness"][t, c]
        for name, sel in [
            ("all", s >= 0),
            ("single", ~prev),
            ("previous", prev),
            ("witnessed", stalk),
            ("witnessed_clear", stalk & k["clear"][s, a]),
            ("night", light < 0.4),
            ("obstructed", k["occluded"][t, c]),
        ]:
            mat = np.zeros((z["n"], 49), np.int16)
            np.add.at(mat, s[sel], covering[a[sel]])
            counts = np.bincount(s[sel], minlength=z["n"])
            actual = mat[np.arange(z["n"]), choice]
            uniform = mat.mean(-1)
            dic = dict(
                world=w,
                sources=int(active.sum()),
                eligible=int((counts > 0).sum()),
                cells=int(counts.sum()),
                learned=int(actual.sum()),
                uniform=uniform.sum(),
                any_learned=int((actual > 0).sum()),
                any_uniform=(mat > 0).mean(-1).sum(),
                max_possible=int(mat.max(1).sum()),
            )
            out.setdefault(name, []).append(dic)
    result = {}
    for name, allrows in out.items():
        d = {k: np.array([row[k] for row in allrows]) for k in allrows[0]}
        rng = np.random.default_rng(241219)
        rep = rng.multinomial(96, np.ones(96) / 96, 10000)
        totals = {k: float(v.sum()) for k, v in d.items() if k != "world"}

        def share(a, b):
            frac = (rep @ a) / (rep @ b)
            return [a.sum() / b.sum(), *np.quantile(frac, [0.025, 0.975])]

        rec = dict(
            counts=totals,
            per_source=share(d["eligible"], d["sources"]),
            learned=share(d["learned"], d["cells"]),
            uniform=share(d["uniform"], d["cells"]),
            coverage=share(d["learned"] - d["uniform"], d["cells"]),
            any=share(d["any_learned"] - d["any_uniform"], d["eligible"]),
        )
        result[name] = rec
        print(
            name,
            totals["cells"],
            *(np.round(rec[k], 4) for k in ("per_source", "learned", "uniform", "coverage")),
        )
    (ROOT / "opportunities.json").write_text(json.dumps(result, indent=1) + "\n")
    (ROOT / "opportunities_by_world.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
