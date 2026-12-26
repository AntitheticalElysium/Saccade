"""Analyze the counterfactual horizon probe from matching rows in the isolated review."""

from paired import D, R, estimate, np, dump, json
from cue_results import fwd


def score(k):
    expected = json.load(open(D / "legal.json"))
    if sum(1 for i, m in expected.items() if m["second"]) > len(
        {p.stem.split("_")[1] for p in R.glob(f"legal{k}_*.npz")}
    ):
        return
    raw = []
    for p in sorted(R.glob(f"legal{k}_*.npz")):
        n = dict(np.load(p))
        z = dict(np.load(R / p.name.replace("legal", "probe")))
        assert n["strict"].any() or n["valid"].any()
        for label in ("i", "t", "altcmd", "goalcmd", "own", "swapped", "offered", "eligible_count", "paid"):
            n[label] = z[label]
        n["original_attention"] = z["attention"][:, :, :, :5]
        n["instant_attention"] = z["swap_attention"][:, :, :, :5]
        raw.append(n)
    u = {n: np.concatenate([v[n] for v in raw]) for n in raw[0]}
    ids = u["i"]
    if int(u["strict"].sum()) != sum(v["count"] for v in expected.values()):
        return
    assert np.all(u["goalcmd"][u["valid"]] != u["altcmd"][u["valid"]])
    mm = u["strict"]
    out = {}
    for key, y in (("sustained", "alt"), ("instant", "swapped")):
        v = out[key] = {}
        a = u["own"]
        b = u[y]
        z = a.argmax(-1)
        zz = b.argmax(-1)
        ac = u["goalcmd"]
        bc = u["altcmd"]
        o = np.arange(len(z))

        def gap(w):
            return w[o, ac.clip(max=5)] - w[o, bc.clip(max=5)]

        metric = dict(
            own=z == ac,
            alternate=zz == bc,
            both=(z == ac) & (zz == bc),
            change=z != zz,
            net=0.5 * ((z == ac) * 1.0 - (zz == ac) + (zz == bc) - (z == bc)),
            log_gain=0.5 * (gap(a) - gap(b)),
            absolute_logit=np.abs(a - b).mean(-1),
        )
        q = u["original_attention"]
        t = u["attention" if key == "sustained" else "instant_attention"]
        for view, n in (("pixels", 1), ("geometry", 3)):
            ma, mb = q[..., n].reshape(len(q), -1), q[..., n + 1].reshape(len(q), -1)
            na, nb = t[..., n].reshape(len(t), -1), t[..., n + 1].reshape(len(t), -1)
            eff = 0.5 * (ma - na + nb - mb)
            m = np.zeros(len(z), int)
            for i in np.unique(ids[mm]):
                best = eff[mm & (ids != i)].mean(0).argmax()
                m[ids == i] = best
            metric[view + " assigned"] = 0.5 * (ma[o, m] + nb[o, m])
            metric[view + " untargeted"] = 0.5 * (na[o, m] + mb[o, m])
            metric[view + " net"] = eff[o, m]
            metric[view + " maximum"] = eff.max(-1)
        for name, on in (
            ("strict", mm),
            ("all", u["valid"]),
            ("paid", mm & (u["paid"] > 0)),
            ("unpaid", mm & (u["paid"] == 0)),
            ("established", mm & (u["steps"] >= 64)),
        ):
            if len(np.unique(ids[on])) < 2:
                continue
            v[name] = {
                "n": int(on.sum()),
                "worlds": len(np.unique(ids[on])),
                **dict(zip(metric, estimate([z[on] for z in metric.values()], ids[on]))),
            }
        v["n_switch"] = int(metric["change"][mm].sum())
        v["n_both"] = int(metric["both"][mm].sum())
        print(k, key, int(mm.sum()), v["n_switch"], v["n_both"], v["strict"]["net"], v["strict"]["pixels net"])
    dump(f"coherent_{k}", out)


if __name__ == "__main__":
    for k in (1, 2):
        score(k)
