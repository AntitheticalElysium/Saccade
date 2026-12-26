"""Common evaluation on the same legal, contrary instructions. Cluster resampling by complete maze."""

from paired import np, D, R, estimate, ci, dump, json, bootstrap
from cue_results import fwd
from cue_design import PICK


def run():
    plan = json.loads((D / "legal.json").read_text())
    tot = sum(v["count"] for v in plan.values())
    records = []
    for p in sorted(R.glob("legal1_*.npz")):
        stem = p.stem[6:]
        key = R / f"prior_swapped{stem}.npz"
        if not key.is_file():
            continue
        old = np.load(R / f"prior_own{stem}.npz")
        alt = np.load(key)
        x = dict(np.load(p))
        if not x["strict"].any():
            continue
        z = dict(np.load(R / f"probe1{stem}.npz"))
        sample = dict(
            id=z["i"],
            frame=z["t"],
            x=z["goalcmd"],
            y=z["altcmd"],
            offer=z["offered"][:, 1:3],
            wanted=z["goal"],
            other=z["other"],
            paid=z["paid"],
            lag=x["steps"],
        )
        on = x["strict"]
        assert np.all(on <= z["choice"])
        for n, v in zip(["old", "cue", "direct"], [alt["scores"], old["cue"], old["direct"]]):
            a = old["scores"]
            sample[n] = np.stack([a, v], 1)
        sample["old_att"] = np.stack([old["attention"], alt["attention"]], 1)
        sample["cue_att"] = np.stack([old["attention"], old["cue_attention"]], 1)
        sample["direct_att"] = np.stack([old["attention"], old["direct_attention"]], 1)
        for k in (1, 2):
            u = R / f"legal{k}{stem}.npz"
            if not u.exists():
                continue
            act = np.load(R / f"probe{k}{stem}.npz")
            new = np.load(u)
            assert np.array_equal(on, new["strict"])
            sample[f"joint{k}"] = np.stack([act["own"], new["alt"]], 1)
            sample[f"joint{k}_att"] = np.stack([act["attention"][:, :, :, :5], new["attention"]], 1)
        records.append({k: v[on] for k, v in sample.items()})
    n = sum(len(q["x"]) for q in records)
    if n != tot:
        print("completed", n, "of", tot)
        return
    z = {k: np.concatenate([r[k] for r in records]) for k in set.intersection(*[set(r) for r in records])}
    out = {}
    i, xx, yy = z["id"], z["x"], z["y"]
    ids = np.unique(i)
    assert (xx != yy).all() and max(xx.max(), yy.max()) < 6
    assert len(ids) == sum(v["count"] > 0 for v in plan.values())
    assert len(set(zip(z["id"], z["frame"]))) == len(i)
    vals = {}
    rows = np.arange(n)
    cases = ("old", "cue", "direct", "joint1", "joint2")
    for name in cases:
        if name not in z:
            continue
        u = z[name]
        a, b = u[:, 0].argmax(-1), u[:, 1].argmax(-1)
        l = fwd(u[:, 0])
        r = fwd(u[:, 1])
        q = dict(
            own=a == xx,
            alter=b == yy,
            balanced=0.5 * ((a == xx) * 1.0 + (b == yy)),
            both=(a == xx) & (b == yy),
            switched=a != b,
            reversed=(a == yy) & (b == xx),
            net=0.5 * ((a == xx) * 1.0 - (b == xx) + (b == yy) - (a == yy)),
            netlog=0.5 * (l[rows, xx] - r[rows, xx] + r[rows, yy] - l[rows, yy]),
            nll=-0.5 * (l[rows, xx] + r[rows, yy]),
        )
        v = z[name + "_att"]
        for col, index in [("target", 1), ("geometry", 3)]:
            p = v.reshape(n, 2, -1, v.shape[-1])
            d = 0.5 * (p[:, 0, :, index] + p[:, 1, :, index + 1])
            e = 0.5 * (p[:, 0, :, index + 1] + p[:, 1, :, index])
            boost = d - e
            best = np.zeros(n, int)
            for j in ids:
                best[i == j] = boost[i != j].mean(0).argmax()
            q[col + "_mass"] = d[rows, best]
            q[col + "_wrong"] = e[rows, best]
            q[col + "_lead"] = boost[rows, best]
            q[col + "_hit"] = d[rows, best] > 0.5
            q[col + "_zero"] = 1.0 - 0.5 * (p[rows, 0, best, 0] + p[rows, 1, best, 0])
        vals[name] = q
    for one in ("joint1", "joint2", "direct"):
        if one in vals:
            ref = "old" if one != "direct" else "cue"
            vals[ref + "_less_" + one] = {k: v * 1.0 - vals[one][k] for k, v in vals[ref].items()}
    for key, on in (("all", i >= 0), ("established", z["lag"] >= 64), ("first", z["paid"] == 0)):
        results = out[key] = dict(n=int(on.sum()), mazes=len(np.unique(i[on])))
        for name, items in vals.items():
            rr = {k: v for k, v in zip(items, estimate([v[on] for v in items.values()], i[on]))}
            if name in cases:
                rr.update(n_both=int(items["both"][on].sum()), n_switched=int(items["switched"][on].sum()))
            results[name] = rr
            if key == "all":
                print(
                    n,
                    name,
                    *[
                        k + ":" + " ".join(f"{j:.4f}" for j in rr[k])
                        for k in ("both", "net", "netlog", "target_lead")
                    ],
                )
    dump("historical_motor", out)


if __name__ == "__main__":
    run()
