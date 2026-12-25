"""Inference contrasts standardized to the available population. Rates are nats per observed step."""

from archive import ROOT, RUN, save, Boot, WORLDS
import numpy as np
import sys


def report():
    if "--raw" in sys.argv:
        rows = [dict(np.load(RUN / f"replay{i}.npz")) for i in WORLDS]
        z = {
            k: np.stack([r[k] for r in rows])
            for k in rows[0]
            if k not in ["source", "arms", "bins", "metrics"]
        }
        z.update({k: rows[0][k] for k in ["arms", "bins", "metrics"]})
        z["sources"] = np.concatenate([r["source"] for r in rows])
        z["source_world"] = np.repeat(z["world"], z["nfocus"])
        assert z["sources"].shape == (752, 15) and z["source_world"].shape == (752,)
        np.savez_compressed(ROOT / "replay.npz", **z)
    else:
        z = dict(np.load(ROOT / "replay.npz"))
    arms = list(z["arms"])
    score = z["scores"]
    world = z["world"]
    src = z["sources"]
    counts = z["n"]
    np.testing.assert_allclose(z["ages"].sum(-1), np.tile(counts[:, None], (1, 4)), rtol=0.00001)
    res = {}
    b = Boot(world)
    for j, key in enumerate(z["metrics"]):
        den = z["den"][:, j]
        actual = score[:, j, :]
        res[key] = {"count": den.sum(), "total": actual.sum(0), "values": actual.sum(0) / den.sum()}
        for name in arms[1:]:
            i = arms.index(name)
            res[key]["on-" + name] = b.estimate(actual[:, 0] - actual[:, i], den)
    pop = counts.sum()
    common = np.isin(world, [216, 240, 264, 288])
    ans = dict(
        names=arms,
        total=pop,
        order=z["bins"],
        age=z["ages"].sum(0) / pop,
        same_four=z["ages"][common].sum(0) / counts[common].sum(),
        four_count=counts[common].sum(),
        questions=z["focus"].sum(0) / z["nfocus"].sum(),
        over99=z["count_null"].sum(0) / pop,
        rms=np.sqrt(z["rms"].sum(0) / pop / 256),
        residual=np.average(z["inj"], weights=counts, axis=0),
        outcomes=res,
        source_mean=src[:, 1:5].mean(0),
        source_peak=src[:, 1:5].max(0),
        source_ge1pct=(src[:, 1:5] > 0.01).sum(0),
        source_rank=src[:, 5:9].mean(0),
        empty=src[:, 9:11].mean(0),
        forced_min=src[:, 11:15].min(0),
        forced_avg=src[:, 11:15].mean(0),
        forced_lt99=(src[:, 11:15] < 0.99).sum(0),
    )
    save("readings", ans)
    print("total", pop, arms, ans["rms"])
    print("age", ans["age"])
    print("strict", ans["questions"])
    print("mean, peak, forced min", ans["source_mean"], ans["source_peak"], ans["forced_min"])
    for k in ["joint", "reward", "changed_reward", "terminal", "counter_joint"]:
        print(
            k,
            res[k]["count"],
            [
                (n, round(res[k]["on-" + n]["mean"], 7), np.round(res[k]["on-" + n]["ci"], 7))
                for n in arms[1:]
            ],
        )


if __name__ == "__main__":
    report()
