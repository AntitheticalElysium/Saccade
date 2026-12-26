"""Grade exact row and local payment interventions, clustered by recipient maze."""

from paired import np, json, estimate, dump, D, R, load
from cue_results import fwd
from cue_design import PICK


def main():
    design = json.loads((D / "grounded_goal.json").read_text())["choices"]
    readings = []
    nat = load("maze", 2, "motor")
    choice = {(int(x[0]), int(x[1])): int(x[4 + len(nat["names"])]) for x in nat["rows"]}
    for tag, v in design.items():
        r = dict(np.load(R / f"paid_maze_{tag}.npz"))
        names = r["names"].tolist()
        masknames = r["masknames"].tolist()
        scored = r["valid"]
        assert scored.sum() == v["n"]
        z = {k: r[k][scored] for k in ("time", "labels", "offered", "logits", "mass")}
        z["age"] = z["time"] - r["prev"]
        z["group"] = np.full(len(z["time"]), int(tag))
        z["native"] = np.array([choice[(int(tag), t)] for t in z["time"]])
        readings.append(z)
    x = {k: np.concatenate([z[k] for z in readings]) for k in readings[0]}
    scores = x["logits"]
    y = x["labels"].astype(int)
    assert (y < 6).all() and len(y) == 521
    group = x["group"]
    labels = scores.argmax(-1)
    lp = fwd(scores.reshape(-1, 6)).reshape(scores.shape)
    logp = lp[np.arange(len(lp)), :, y]
    correct = (labels == y[:, None]).astype(float)
    report = dict(
        n=len(y),
        mazes=len(np.unique(group)),
        agreement=float((x["native"] == labels[:, 0]).mean()),
        median_age=float(np.median(x["age"])),
    )
    print(report)
    arrays = {}
    for j, key in enumerate(names):
        d = {
            "accuracy": correct[:, j],
            "lp_cost": logp[:, 0] - logp[:, j],
            "cost": correct[:, 0] - correct[:, j],
            "flips": labels[:, 0] != labels[:, j],
        }
        if key in masknames:
            ix = masknames.index(key)
            v = x["mass"][..., ix]
            d.update(
                average=v.mean((1, 2)),
                maximum=v.max((1, 2)),
                identified=v[:, 0, 35],
                n=x["offered"][:, ix],
                available=x["offered"][:, ix] > 0,
            )
        arrays[key] = d
    for k, p, q in [("event", "before", "after"), ("span", "before_span", "after_span")]:
        arrays[k + "_over_neighbors"] = {
            n: arrays[k][n] - 0.5 * (arrays[p][n] + arrays[q][n])
            for n in ("lp_cost", "cost", "flips", "average", "maximum")
        }
    for n, d in arrays.items():
        res = report[n] = dict(zip(d, estimate(list(d.values()), group)))
        if "lp_cost" in d:
            equal = [float(d["lp_cost"][group == i].mean()) for i in np.unique(group)]
            res["average_maze"] = float(np.mean(equal))
            res["positive"] = sum(x > 0 for x in equal)
        print(
            n,
            *[
                a + " %.4f [%.4f,%.4f]" % tuple(res[a])
                for a in ("lp_cost", "cost", "flips", "maximum")
                if a in res
            ],
        )
    report["separate"] = {}
    other = ~np.isin(group, PICK)
    for key, w in arrays.items():
        report["separate"][key] = dict(zip(w, estimate([v[other] for v in w.values()], group[other])))
    report["separate"]["n"] = int(other.sum())
    report["separate"]["groups"] = len(np.unique(group[other]))
    dump("paid_goal_edit", report)


if __name__ == "__main__":
    main()
