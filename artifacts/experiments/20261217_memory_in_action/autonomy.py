"""Recompute returns directly from outcomes through the first terminal transition."""

from .core import np, restore, measure, log, read, write, cat, save
from .dataset import arr


def summaries():
    t = restore("policy")
    j = cat([restore(f"sensory{g:04d}") for g in range(0, 320, 16)])
    np.testing.assert_array_equal(t["ep"], j["ep"])
    e = j["ep"]
    t.update(j)
    sets = ["reference", "memory", "matched", "wrong", "empty"]
    out = {}
    records = dict(ep=e)
    for name in sets:
        item = {k: t[name + "_" + k] for k in ["death", "reward", "act", "fix", "prob", "step", "ach"]}
        end = item["death"]
        n = len(end)
        length = np.where(end.any(1), end.argmax(1) + 1, end.shape[1])
        keep = np.arange(256) < length[:, None]
        r = item["reward"] * keep
        h = item["ach"][np.arange(n), length - 1]
        p = item["prob"]
        np.testing.assert_allclose(p.sum(-1)[keep], 1.0, atol=1.0e-3)
        initial = np.array([v[0] for v in item["fix"]])
        np.testing.assert_array_equal(t["memory_fix"][:, 0], initial)

        def trajectory(v):
            return np.array(
                [
                    len(np.unique(np.vstack((np.zeros((1, 2)), x[:k].cumsum(0))), axis=0))
                    for x, k in zip(v, length)
                ]
            )

        discounted = r * (0.997 ** np.arange(256))
        pos = item["step"].cumsum(1)
        travel = np.linalg.norm(pos, axis=2) * keep
        out[name] = dict(
            total=discounted.sum(1),
            undiscounted=r.sum(1),
            death=length * 0 + end.any(1),
            length=length,
            achievements=h.sum(1),
            explored=trajectory(item["step"]),
            max_travel=travel.max(1),
            early=discounted[:, :64].sum(1),
            first128=discounted[:, :128].sum(1),
            late=discounted[:, 128:].sum(1),
            negative=np.minimum(0, r).sum(1),
            interaction=((item["act"] == 5) & keep).sum(1),
            actual_moves=(item["step"].any(-1) & keep).sum(1),
        )
        records.update({name + "_" + k: v for k, v in out[name].items()})
        records.update({name + "_" + k: item[k] for k in ["reward", "death", "act", "ach"]})
        if name != "matched":
            orig = read("policy")[name]["total"]
            assert abs(orig["reference"] - out[name]["total"].mean()) < 1.0e-7
    z = {k: {j: measure(e, v, y=row[j]) for j, v in out["memory"].items()} for k, row in out.items()}
    for k, row in z.items():
        log(k, row["total"])
    save("live", **records)
    # Supervision and first-step metrics matched exactly.
    d = restore("motor_test_store:aux")
    other = restore("motor_test_sight:aux")
    keep = arr("dev", "actor", "expert")
    label = arr("dev", "actor", "act")
    ep = arr("dev", "actor", "ep")

    def acc(x):
        return (x["pred_full"] == label).mean(0)

    m = measure(ep, d["nll_full"][:, :, 0].mean(0), keep[:, 0], other["nll_full"][:, :, 0].mean(0))
    write(
        "autonomy",
        dict(
            live=z,
            nll=m,
            accuracy=measure(ep, acc(d)[:, 0], keep[:, 0], acc(other)[:, 0]),
            future=measure(ep, d["nll_full"].mean(0), keep, other["nll_full"].mean(0)),
        ),
    )


if __name__ == "__main__":
    summaries()
