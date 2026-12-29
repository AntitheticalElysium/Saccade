"""Is the agent worse at recognizing changes, or reluctant to predict them?
Keep calibration separate from ranking. No model weights are trained.
"""

import sys, gc

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from forecast import setup, R, REVIEW
from outcomes import gather, save
from paired import estimate


def path(role, k):
    return R / f"odds_{role}_{k}"


def collect(role, k, offset=0, step=1):
    p, x = setup(role, k)
    torch = p.torch
    NET, cfg = p.load()
    out = NET.outcome
    zero = int(out.bin_of(torch.tensor(0.0)))
    z = dict(np.load(REVIEW / "craftax_metadata.npz"))
    dest = path(role, k)
    dest.mkdir(exist_ok=True)
    with torch.no_grad():
        for i in range(offset, 144, step):
            f = dest / f"{i:03d}.npz"
            if f.exists():
                continue
            torch.manual_seed(19961 + i)
            ev = p.encode(NET, cfg, i)
            c = ev["c"]
            valid = ~c["first"][0]
            r = c["reward"][0, valid]
            np.testing.assert_allclose(r.numpy(), z["reward"][i])
            np.testing.assert_array_equal(np.flatnonzero(valid.numpy()), z["clock"][i] + 1)
            if p.NEW:
                before, _, _ = p.TRAIN.live(NET, cfg, c, ev["pe"], ev["e"], None, None)
            else:
                before = p.yhat(NET, ev)
            h = out.features(before[0, valid], None)
            probs = out.bin_logp(h).double()
            ix = out.bin_of(r)
            assert (ix.ne(zero) == r.ne(0.0)).all() and (ix.lt(zero) == r.lt(0.0)).all()
            actual = probs[torch.arange(len(r)), ix]
            n = probs[:, :zero].logsumexp(-1)
            flat = probs[:, zero]
            positive = probs[:, zero + 1 :].logsumexp(-1)
            logit = torch.stack(
                [
                    torch.logaddexp(n, positive) - flat,
                    n - torch.logaddexp(flat, positive),
                    -out.cont_logit(h, r).double(),
                ],
                -1,
            )
            v = logit.numpy()
            assert np.isfinite(v).all() and torch.isfinite(actual).all()
            with f.with_suffix(".tmp").open("wb") as dest0:
                np.savez_compressed(dest0, odds=v, observed=actual.numpy())
            f.with_suffix(".tmp").replace(f)
            if i % 10 == 0:
                p.note(role, k, i)
            del before, ev, h
            gc.collect()
    assert not torch.cuda.is_initialized()


def ranking(x, y):
    pos = y.sum()
    neg = len(y) - pos
    assert min(pos, neg) > 0
    ranks = rankdata(x)
    auc = (ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg)
    inds = np.argsort(-x)
    end = np.r_[np.diff(x[inds]) != 0, True]
    n = np.cumsum(y[inds])[end]
    precision = n / (np.flatnonzero(end) + 1)
    ap = np.sum(precision * np.diff(np.r_[0, n])) / pos
    return dict(roc=auc, average_precision=ap, frequency=y.mean(), prediction=expit(x).mean())


def calibrate(x, y, fold, bias):
    adj = np.empty_like(x)
    norms = []
    for i in range(6):
        fit = fold != i
        u = x[fit]
        v = y[fit].astype(float)

        def work(ab):
            a, b = ab
            q = a + b * u
            error = expit(q) - v
            return np.logaddexp(0.0, q * (1.0 - 2 * v)).mean(), np.array([error.mean(), (error * u).mean()])

        res = minimize(
            work,
            [0.0, 1.0],
            jac=True,
            method="L-BFGS-B",
            bounds=[(-30, 30), (1.0, 1.0) if bias else (0.0, 10.0)],
            options=dict(ftol=1e-13, gtol=1e-9),
        )
        assert res.success, (res.message, res.x)
        a, b = res.x
        norms.append([a, b])
        adj[~fit] = a + b * x[~fit]
    return adj, norms


def score(role, k, meta):
    label = meta["reward"]
    stored = []
    real = []
    for i in range(144):
        with np.load(path(role, k) / f"{i:03d}.npz") as z:
            stored.append(z["odds"])
            real.append(z["observed"])
    known = np.asarray(real)
    _, ref, _ = gather(role, k)
    err = np.abs(known - ref[:, 0, :, 0])
    # All evaluations use the CPU reference, the historical pilot includes
    # an independent random sensory control in the recorded encoder.
    assert err.mean() < 0.002
    g = np.arange(144)[:, None]
    phase = meta["clock"] + 1 >= 1265
    age_meta = dict(replay_abs=err.mean(), replay_max=err.max(), age=k)
    metrics, raw = {}, {}
    for name, t in [("late", phase), ("awake", phase & ~meta["sleep"]), ("asleep", phase & meta["sleep"])]:
        group = np.broadcast_to(g, label.shape)[t]
        fold = group // 24
        table = metrics[name] = {}
        values = raw[name] = {}
        for x, target, key in zip(
            np.moveaxis(np.array(stored), -1, 0),
            (label != 0, label < 0, meta["death"].astype(bool)),
            ("change", "negative", "end_given_reward"),
        ):
            u = x[t]
            y = target[t]
            summary = table[key] = ranking(u, y)
            each = values[key] = {}
            for mode in ("native", "bias", "both"):
                if mode == "native":
                    q = u
                else:
                    q, summary[mode + "_fits"] = calibrate(u, y, fold, mode == "bias")
                per = np.logaddexp(0.0, np.where(y, -q, q))
                each[mode] = per
                if key == "change" and mode == "native":
                    rest = -known[t] - per
                    assert np.abs(rest[~y]).max() < 0.00002 and rest.min() > -0.00002
                    each["magnitude_given_change"] = rest
                if key == "end_given_reward" and mode == "native":
                    assert np.abs(per + ref[:, 0, :, 1][t]).mean() < 0.002
            summary["mean_loss"] = {l: float(q.mean()) for l, q in each.items()}
    return dict(**age_meta, metrics=metrics), raw


def compare(k):
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    names = ["new", "old"] + (["pilot"] if k <= 2 else [])
    raw = {}
    report = {}
    for role in names:
        info, data = score(role, k, meta)
        report[role] = info
        raw[role] = data
        for group in ("late", "awake"):
            print(role, group)
            for name, rec in info["metrics"][group].items():
                print(
                    name,
                    np.round([rec[v] for v in ("frequency", "prediction", "roc", "average_precision")], 5),
                    "loss",
                    np.round(list(rec["mean_loss"].values()), 6),
                )
    all_id = np.broadcast_to(np.arange(144)[:, None], meta["reward"].shape)
    phase = meta["clock"] + 1 >= 1265
    diff = {}
    for b in names[1:]:
        for group, take in [("late", phase), ("awake", phase & ~meta["sleep"]), ("asleep", phase & meta["sleep"])]:
            comparisons = diff[b, group] = {}
            for key, value in raw["new"][group].items():
                other = raw[b][group][key]
                r = {k: v - other[k] for k, v in value.items()}
                if key == "change":
                    for mode in ("native", "bias", "both"):
                        r["full_" + mode] = r[mode] + r["magnitude_given_change"]
                comparisons[key] = dict(zip(r, estimate(list(r.values()), all_id[take])))
    report["new_minus"] = {b: {g: diff[b, g] for g in ("late", "awake", "asleep")} for b in names[1:]}
    save(f"odds_{k}", report)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        compare(int(sys.argv[2]))
    else:
        collect(sys.argv[1], *map(int, sys.argv[2:]))
