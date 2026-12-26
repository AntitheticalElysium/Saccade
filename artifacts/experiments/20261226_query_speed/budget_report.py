"""Predictive comparisons with the complete ledger. Resample whole games."""

from records import D, load, np, save, metadata, estimate
import sys


def run(world):
    x = load(world, 2, "how-motor")["rows"]
    ids = np.unique(x[:, 0].astype(int))
    p = [dict(np.load(D / "run" / f"budget_{i}.npz")) for i in ids if (D / "run" / f"budget_{i}.npz").exists()]
    assert len(p) == 48
    arms = p[0]["arms"]
    n = len(arms)
    assert all(np.array_equal(u["arms"], arms) for u in p)
    tape = np.concatenate([u["tape"] for u in p])
    raw = np.concatenate([u["scores"] for u in p]).astype(float)
    w = tape[:, 0]
    selected = raw.argmax(2)
    logp = raw - np.logaddexp.reduce(raw, 2, keepdims=True)
    kl = (np.exp(logp[:, :1]) * (logp[:, :1] - logp)).sum(-1)
    truth = tape[:, 3].astype(int)
    ok = truth < logp.shape[-1]
    nats = -logp[np.arange(len(logp)), :, truth.clip(0, logp.shape[-1] - 1)]
    panels = metadata(world, tape) | dict(all=ok)
    out = {}
    ordinary = arms.tolist().index("usual")
    for group, mask in panels.items():
        mask = mask & ok
        if not mask.any():
            continue
        change = (selected != selected[:, :1]).astype(float)
        correct = (selected == truth[:, None]).astype(float)
        loss = nats - nats[:, :1]
        a = np.stack([change, kl, correct, nats, loss], -1)
        baseline = a[:, ordinary : ordinary + 1]
        pair = np.concatenate([a, a - baseline], -1)
        score = np.array(estimate(pair[mask].reshape(mask.sum(), -1).T, w[mask])).reshape(n, 10, 3)
        fields = ["change", "kl", "teacher", "nll", "extra_loss"]
        d = out[group] = dict(
            n=mask.sum(),
            worlds=len(np.unique(w[mask])),
            arms={k: dict(zip(fields + ["delta_" + z for z in fields], v)) for k, v in zip(arms, score)},
        )
        def different(a, b):
            return estimate([selected[mask,arms.tolist().index(a)] != selected[mask,arms.tolist().index(b)]],w[mask])[0]
        d["different_draws"]=different("usual","second")
        d["calibration_alone"]=different("exam","adjusted")
        if group in ("all", "old", "paid", "strict_unpaid"):
            print(world, group, d["n"], d["worlds"])
            for k, v in d["arms"].items():
                print(k, *[round(v[h][0], 6) for h in ("change", "kl", "teacher", "nll")])
    save("budget_" + world, out)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(w)
