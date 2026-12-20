"""Is the detached proposal informative even if the eye cannot use it?"""

from judge import E, SEEDS, np, write, RUN
from tape import sites, load


def main():
    data = [np.load(RUN / f"intent{k}.npz") for k in SEEDS]
    x = sites("train")
    t = x[:, 4] > 0
    old = load("train", "prev")
    new = load("dev", "prev")
    assert np.all(old >= 0) and np.all(new >= 0)
    # A first-order action-only prior fitted on TRAIN commands with the same masking.
    m = np.ones((17, 17), float)
    np.add.at(m, (old[t], x[t, 5]), 1)
    broadcast = lambda p: np.broadcast_to(p[None], (len(data), len(new), 17))
    globalprior = m.sum(0) / m.sum()
    p = {
        "intent": np.stack([z["dev"] for z in data]).astype(float),
        "transition": broadcast((m / m.sum(1, keepdims=True))[new]),
        "frequency": broadcast(globalprior),
        "foreign": np.stack([z["dev"][z["dev_perm"]] for z in data]).astype(float),
    }
    a = E.act

    def metrics(z):
        return {
            "logp": np.log(z.clip(min=1e-20))[:, np.arange(len(a)), a],
            "modal": (z.argmax(2) == a).astype(float),
            "entropy": -(z * np.log(z.clip(min=1e-20))).sum(2),
            "mass": z.max(-1),
        }

    score = {k: metrics(v) for k, v in p.items()}
    out = {}
    for j in ["transition", "frequency", "foreign"]:
        keep = E.ordinary & E.demo
        res = {}
        for metric in score[j]:
            z = score["intent"][metric]
            b = score[j][metric]
            raw = (z - b).mean(0)
            res[metric] = dict(
                real=float(z[:, keep].mean()),
                comparator=float(b[:, keep].mean()),
                delta=E.grouped(keep, raw[:, None])[0].tolist(),
                fits=(z - b)[:, keep].mean(-1).tolist(),
            )
        out[j] = res
    for z in data:
        split = z["fold"]
        assert not set(x[split == 0, 0]) & set(x[split == 1, 0])
        assert (E.ep[z["dev_perm"]] != E.ep).all()
    print(out["transition"])
    write("proposal", out)


if __name__ == "__main__":
    main()
