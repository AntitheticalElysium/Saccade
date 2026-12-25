"""Can out-of-fold calibration distinguish post-crop overreaction from no usable information?"""

from judge import RUN, E, SEEDS, np, paired, write, policies
from tape import torch, raw, load, sites, guard
from decisions import engines
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import time


@torch.no_grad()
def infer():
    torch.set_num_threads(2)
    tick = time.monotonic()
    nets = engines(SEEDS)
    bp = torch.from_numpy(raw("train", "pre")).float()
    bc = torch.from_numpy(raw("train", "post")).float()
    kv = torch.from_numpy(load("train", "kv"))
    fine = torch.from_numpy(load("train", "fine"))
    folds = np.load(RUN / "intent9217.npz")["fold"]
    rows = sites("train")
    assert not (set(rows[folds == 0, 0]) & set(rows[folds == 1, 0]))
    pre = np.zeros((3, len(bp), 17))
    post = np.zeros_like(pre)
    for fold in (0, 1):
        guard()
        for ix in torch.tensor(np.where(folds == fold)[0]).split(64):
            x = kv[ix]
            z = fine[ix]
            for seed, engine in enumerate(nets[fold::2]):
                state = engine.initial(x, bp[ix])
                pre[seed, ix] = engine.logits(state)[:, 0].softmax(1).numpy()
                revised = engine.update(state, z, bc[ix])
                post[seed, ix] = engine.logits(revised)[:, 0].softmax(1).numpy()
        print("fold", fold, time.monotonic() - tick, flush=True)
    for k, label in enumerate(SEEDS):
        f = np.load(RUN / f"intent{label}.npz")
        assert np.array_equal(f["fold"], folds)
        np.testing.assert_allclose(pre[k], f["train"], atol=1.0e-5)
    np.savez(RUN / "oof.npz", pre=pre, post=post)


def fit(a, b, y):
    x = np.log(np.stack([a, b], axis=-1).clip(min=1e-15))
    ix = np.arange(len(y))

    def score(w):
        z = x @ w
        return np.mean(logsumexp(z, 1) - z[ix, y])

    def fit2(bounds):
        result = minimize(score, [0.5, 0.5], method="L-BFGS-B", bounds=bounds)
        assert np.isfinite(result.fun)
        return result.x

    w0 = fit2([(0, 10), (0, 0)])
    w1 = fit2([(0, 0), (0, 10)])
    w = fit2([(0, 10), (0, 10)])
    plain = minimize(
        lambda u: -np.log(((1 - u[0]) * a + u[0] * b)[ix, y].clip(min=1e-15)).mean(), [0.5], bounds=[(0, 1)]
    )
    return dict(pre=w0.tolist(), post=w1.tolist(), logpool=w.tolist(), probability=float(plain.x[0]))


def main():
    if not (RUN / "oof.npz").exists():
        infer()
    d = dict(np.load(RUN / "oof.npz"))
    train = sites("train")
    usable = train[:, 4] > 0
    w = [fit(a[usable], b[usable], train[usable, 5]) for a, b in zip(d["pre"], d["post"])]
    write("coefficients", w)
    print(w, flush=True)
    choices = policies(True)
    data = np.load(RUN / "decisions.npz")
    init = data["prior"].astype(float)
    after = data["branch"].astype(float)
    blur = np.load(RUN / "blur_predictions.npy").astype(float)
    table = {}
    for label in ["intent", "published", "uniform", "factual", "blur"]:
        if label == "factual":
            pick = np.eye(49)[data["index"]][None]
        elif label == "blur":
            pick = choices["intent"]
        else:
            pick = choices[label]
        p = init[:, E.ordinary, None]
        a = blur if label == "blur" else after[:, E.ordinary]
        ac = E.act[E.ordinary]
        choose = pick[:, E.ordinary]
        log = lambda q: np.log(q.clip(min=1e-20))
        weights = lambda key, j: np.array([v[key][j] for v in w])[:, None, None, None]
        fraction = np.array([v["probability"] for v in w])[:, None, None, None]
        ll = {}
        pay = {}
        for k in ["pre", "post", "logpool", "probability", "raw"]:
            if k == "probability":
                prob = (1 - fraction) * p + fraction * a
            elif k == "raw":
                prob = p + 0 * a
            else:
                prob = softmax(weights(k, 0) * log(p) + weights(k, 1) * log(a), -1)
            term = np.take_along_axis(log(prob), ac[None, :, None, None], axis=-1)[..., 0]
            ll[k] = np.sum(choose * term, axis=2)
            pay[k] = np.einsum(
                "sew,sewa,ea->se", np.broadcast_to(choose, term.shape), prob, E.actual[E.ordinary]
            )
        for typ, vals, mask in [("imitation", ll, E.ordinary & E.demo), ("reward", pay, E.ordinary)]:
            stored = {k: np.zeros((3, len(E.ep))) for k in vals}
            for k, v in vals.items():
                stored[k][:, E.ordinary] = v
            table[label + "_" + typ] = (stored, mask)
    q = paired(
        "calibration", table, [("logpool", "pre"), ("post", "pre"), ("probability", "raw"), ("pre", "raw")]
    )
    for k, v in q.items():
        print(
            k,
            [
                (
                    n,
                    np.round(v[n + "_imitation"]["delta"], 6).tolist(),
                    np.round(v[n + "_reward"]["delta"], 6).tolist(),
                )
                for n in ("intent", "factual")
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
