from paired import estimate, dump, np, D

x = np.load(D / "walls.npz")
r = x["rows"]
w = x["reps"]
labels = np.array(["body", "line", "goal", "side"])
sel = r[:, 3] != r[:, 4]
ids = r[:, 0]
assert sel.sum() == 3375 and len(r) == 47847 and len(np.unique(ids)) == 120
out = {}
for k, m in {"hard": sel, "easy": ~sel, "all": ids >= 0, "early": r[:, 1] <= 110}.items():
    d = out[k] = dict(n=int(m.sum()))
    base = {
        "body": r[:, 5] == r[:, 3],
        "line": r[:, 6] == r[:, 3],
        "body_slots": r[:, 7],
        "line_slots": r[:, 8],
        "body_returns": r[:, 9],
        "line_returns": r[:, 10],
    }
    d["original"] = {tag: val for tag, val in zip(base, estimate([s[m] for s in base.values()], ids[m]))}
    v = w[m, :, :, 1] == r[m, None, None, 3]
    for j, name in enumerate(("disk3", "32cell", "64cell", "4wall", "8wall")):
        items = v[:, :, j]
        vectors = {
            **dict(zip(labels, items.T)),
            "line over body": items[:, 1] * 1.0 - items[:, 0],
            "line over goal": items[:, 1] * 1.0 - items[:, 2],
            "line over side": items[:, 1] * 1.0 - items[:, 3],
            **{n + "_returns": w[m, i, j, 0] for i, n in enumerate(labels)},
        }
        d[name] = dict(zip(vectors, estimate(list(vectors.values()), ids[m])))
        if k in ("hard", "all"):
            print(
                k,
                name,
                *[t + " %.1f" % (d[name][t][0] * 100) for t in labels],
                np.round(np.array(d[name]["line over body"]) * 100, 2),
            )
dump("wall_budget", out)
