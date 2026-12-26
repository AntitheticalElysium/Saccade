"""Matched trends using the same scored rows at both checkpoints. Descriptive, not separate trajectory replicates."""

from paired import D, R, load, estimate, dump, np, json
from forecast_metrics import groupset, native, ids
from motor_metrics import metrics
from cue_results import extract


def outputs(obj, active, group):
    res = {}
    for n, sel in active.items():
        if sel.sum() < 5:
            continue
        res[n] = dict(n=int(sel.sum()), **dict(zip(obj, estimate([k[sel] for k in obj.values()], group[sel]))))
    return res


def movement(w):
    m = [load(w, k, "motor") for k in (1, 2)]
    if any(t is None for t in m):
        return
    tables = [z["rows"] for z in m]
    a, b = tables
    np.testing.assert_array_equal(a[:, : 4 if w == "craftax" else 2], b[:, : 4 if w == "craftax" else 2])
    i, t, need, best = a[:, :4].astype(int).T
    cluster = np.searchsorted(np.unique(i), i) // 2
    ok = need < 2
    masks = {"all": ok, "recorded": need == 0}
    if w == "craftax":
        c = np.load(D / "craftax_metadata.npz")
        p = np.full((144, int(c["clock"].max() + 3)), -1, int)
        rid = np.arange(144)[:, None]
        p[rid, c["clock"]] = np.arange(2520)
        x = p[i, t]
        awake = ~c["sleep"][i, x]
        np.testing.assert_array_equal(c["full"][i, x][ok], best[ok])
        masks.update(
            awake=awake & ok,
            history=awake & (need == 0),
            stable=awake & (need == 1),
            change=awake & (need == 0) & (c["prev"][i, x] != best),
        )
    else:
        facts = np.load(D / "maze_metadata.npz")
        z = np.load(D / "maze_advice.npz")
        a0, _, _, best, thing, wall, both = z["y"][np.searchsorted(z["ids"], i), t].T
        assert all(np.array_equal(a0, v[:, 3]) or np.array_equal(best, v[:, 3]) for v in tables)
        shown = facts["area"][i, t] >= 25
        known = facts["known"][i, t]
        eligible = best < 6
        wanted = ((best != thing) | (best != wall)) & eligible & ~shown
        masks = dict(
            all=eligible,
            history=wanted,
            object=wanted & (best != thing) & known,
            layout=wanted & (best != wall) & known,
            search=eligible & ~known,
            shown=shown & eligible,
            invisible=known & eligible & (facts["age"][i, t] >= 65),
            newgoal=eligible & facts["switch"][i, t],
        )
    variants = []
    for z in m:
        names = z["names"].tolist()
        labels = z["rows"][:, 4 + len(names) :]
        variants.append(dict(zip(names, (labels == best[:, None]).astype(float).T)))
    early, late = variants
    delta = {k: late[k] - v for k, v in early.items() if k in late}
    delta.update({"change in cost of " + k: delta["own"] - s for k, s in delta.items() if k != "own"})
    return outputs(delta, masks, cluster)


def reward():
    parts = []
    for age in [1, 2]:
        new = native(age)
        old = native(age, True)
        if old is None or new is None:
            return
        a = new[0][:, :, :, 0]
        v = old[0][:, 0, :, 0]
        parts.append(np.stack([a[:, 0], v, a[:, 0] - v, a[:, 0] - a[:, 1], a[:, 0] - a[:, 2]]))
    changes = parts[1] - parts[0]
    return outputs(
        dict(zip(["new gain", "old gain", "extra gain", "new swap change", "new denial change"], changes)),
        groupset,
        ids,
    )


def cue():
    y = [extract(k) for k in (1, 2)]
    if any(v is None or len(v["i"]) != 1344 for v in y):
        return
    x = y[0]
    for item in ("i", "t", "goalcmd", "altcmd", "choice"):
        np.testing.assert_array_equal(x[item], y[1][item])

    def score(p):
        a = p["own"].argmax(-1)
        b = p["swapped"].argmax(-1)
        h = p["goalcmd"]
        z = p["altcmd"]
        return np.stack([(a == h) & (b == z), a != b, 0.5 * ((a == h) * 1.0 + (b == z) - (a == z) - (b == h))])

    return outputs(
        dict(zip(["both", "switch", "benefit"], score(y[1]) - score(x))),
        {"strict": x["choice"], "paid": x["choice"] & (x["paid"] > 0), "unpaid": x["choice"] & (x["paid"] == 0)},
        x["i"],
    )


def run():
    out = {}
    for w in ("craftax", "maze"):
        z = movement(w)
        if not z:
            continue
        out[w] = z
        for n in ("all", "history"):
            print(
                w,
                n,
                z[n]["n"],
                np.asarray(z[n]["own"]) * 100,
                np.asarray(z[n]["change in cost of last 64 steps"]) * 100,
            )
    f = reward()
    if f:
        out["reward"] = f
        print(f["late"])
    a = cue()
    if a:
        out["cue"] = a
        print(a["strict"])
    if out:
        dump("age_change", out)


if __name__ == "__main__":
    run()
