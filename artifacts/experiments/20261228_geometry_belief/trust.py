"""Read the previous reliability of spatial evidence. No flag saying which movement to trust."""
from collections import defaultdict

import json, sys, math, time
from pathlib import Path
import numpy as np
import torch
import reliability as R
from reliability import E, L, ROOT, SIGNALS, CONDITIONS, CE, W_old
import walk_data as W
from cohort import RAY
from survey import turn

RHO = json.load(open(ROOT / "attribution.json"))["fade"] ** 8
MODES = dict(instant=3, history=4, comparison=10)


def mag(x):
    return 0.5 * torch.log(x.square().sum(-1).clamp_min(1e-12))


def trace(prior, signals, accept, beta):
    # One log statistic for the present field, then quality and consistency of evidence.
    a = mag(prior.flatten(-2))
    raw = mag(signals).clamp_min(-7)
    combined = mag((signals * accept[..., None]).sum(2)).clamp_min(-7)
    align = (signals[:, :, 0] * signals[:, :, 1]).sum(-1) / (signals.norm(dim=-1).prod(-1) + 0.001)
    q = torch.stack([a, raw.mean(2), raw.amax(2), combined, align, accept.mean(2), beta.mean(2)], -1)
    v, total = 0.0, 0.0
    out = []
    for t in range(q.shape[1]):
        v = RHO * v + q[:, t]
        total = RHO * total + 1.0
        out.append(v / total)
    return torch.stack(out, 1)


def features(at, proposal, pop):
    return torch.cat([R.design(proposal, pop), at], -1)


@torch.no_grad()
def build(net, data, i):
    x = []
    r = []
    y = []
    for b in range(3):
        for c in range(2):
            for j in torch.arange(len(data["cue"])).split(32):
                z = L.sample(data, j, b, c, i)
                seen = net.codes(z["cue"], z["old"])
                query = net.codes(z["cue"], z["question"])
                accept, beta = net.weight(z["signal"], z["feat"], z["extra"])
                pop = net.learn(z["native"], z["rho"], seen, z["signal"], accept, beta)
                p = query @ pop.mT
                start = (z["native"][:, 0] * net.head.softmax(0)[None, :, None, None]).sum(1) * 0.5
                old = torch.cat([start[:, None], pop[:, :-1]], 1)
                stamps = trace(old, z["signal"], accept, beta)
                f = features(stamps[:, :, None].expand(-1, -1, query.shape[2], -1), p, pop[:, :, None])
                x.append(f.flatten(0, -2))
                r.append(p.flatten(0, -2))
                y.append(z["target"].flatten(0, -2))
    return [torch.cat(vals).reshape(3, -1, vals[0].shape[-1]) for vals in [x, r, y]]


def report(guess, label):
    score = lambda x: x.norm(dim=-1).mean(1).tolist()
    return dict(original=score(label), full=score(label - guess))


def fit_one(data, check):
    allx, p, y = [t.flatten(0, 1) for t in data]
    mu = allx.mean(0)
    mu[0] = 0
    sd = allx.std(0).clamp_min(0.0001)
    sd[0] = 1
    v = report(check[1], check[2])
    ref = np.array(v["original"])
    budget = ref[:2].mean() - np.mean(v["full"][:2])
    assert budget > 0
    fits = {}
    for k, n in MODES.items():
        tx = ((allx - mu) / sd)[:, :n].contiguous()
        for metric in ["log", "absolute"]:
            name = k + "_" + metric
            w = torch.zeros(n, requires_grad=True)
            opt = torch.optim.LBFGS([w], lr=1.0, max_iter=32, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad(set_to_none=True)
                estimate = (tx @ w).sigmoid()[:, None] * p
                d = (estimate - y).square().sum(-1)
                loss = (
                    torch.log1p(d / 0.3**2) if metric == "log" else (d + 1.0e-10).sqrt()
                ).mean() + 2e-6 * w.square().sum()
                loss.backward()
                return loss

            opt.step(closure)
            param = w.detach() / sd[:n]
            param[0] -= param @ mu[:n]
            pred = (check[0][:, :, :n] @ param).sigmoid()
            cost = (pred[..., None] * check[1] - check[2]).norm(dim=-1).mean(1).numpy()
            retain = (ref[:2].mean() - cost[:2].mean()) / budget
            fits[name] = dict(
                coefficients=param.tolist(),
                errors=cost.tolist(),
                retain=retain,
                risk=float(cost.mean()),
                weights=pred.mean(1).tolist(),
            )
            print(name, round(retain, 4), np.round(cost, 4), np.round(pred.mean(1).numpy(), 2), flush=True)
    opts = [k for k, z in fits.items() if z["retain"] >= 0.9]
    best = min(opts, key=lambda k: fits[k]["risk"])
    if fits[best]["risk"] >= np.mean(v["full"]):
        best = "full"
    return dict(**v, candidates=fits, best=best)


def fit():
    train, early = L.bank(E.FIT), L.bank(E.EARLY)
    doc = {}
    for i, seed in enumerate(E.SEEDS):
        model, ck = L.restore("time", seed)
        xx = build(model, train, i)
        test = build(model, early, i)
        doc[str(seed)] = fit_one(xx, test)
        print("TRAIN decision", seed, doc[str(seed)]["best"], flush=True)
        del xx, test
    (ROOT / "trust_fit.json").write_text(json.dumps(doc, indent=1) + "\n")


def selected():
    return json.loads((ROOT / "trust_fit.json").read_text())


def readout(feat, summary):
    params = summary["candidates"]
    w = summary["best"]
    coeffs = {
        k: (feat[:, : len(v["coefficients"])] @ feat.new_tensor(v["coefficients"])).sigmoid()
        for k, v in params.items()
    }
    coeffs["selected"] = coeffs[w] if w != "full" else torch.ones(len(feat))
    return coeffs


def output_at(net, p, active, rows, data, truth, g, source):
    m, base, h, q, predict = R.promoted(data, truth, rows, g, source, p[0], active)
    j, s, k, t, c = rows[rows[:, 0] == g, 1:].T
    update = W.TIMES[::8]
    at = (t - 130) // 8
    hist = trace(active[:, update], *p[2:])
    feat = features(hist[j, at.clip(min=0)], q, h)
    return m, base, h, q, predict, feat, at >= 0


@torch.no_grad()
def grade(name):
    groups = {"dev": E.DEV, "turns": (130, 131), "probe": (140, 141)}[name]
    cases = R.labels(groups)
    result = {}
    models = [L.restore("time", seed)[0] for seed in E.SEEDS]
    selection = selected()
    for condition in CONDITIONS:
        grids = defaultdict(list)
        for g in groups:
            truth = E.sensor(g)
            pop, steps = CE.static(RUN / f"population{g}.npz")
            data = CE.supplied(g, condition)
            for source in SIGNALS:
                for i, seed in enumerate(E.SEEDS):
                    net = models[i]
                    p = CE.params(net, data, source, i, TIMES[::8])
                    h = CE.sequence(p, net.head.softmax(0).view(1, 4, 1, 1), (pop[i], steps))
                    m, b, active, where, predict, feat, present = output_at(
                        net, p, h, cases, data, truth, g, source
                    )
                    out = dict(maze=m, base=b.astype(float), raw=predict(where).astype(float))
                    for mode, a in readout(feat, selection[str(seed)]).items():
                        a[~torch.as_tensor(present)] = 0.0
                        out[mode] = predict(a[:, None] * where).astype(float)
                        out[mode + "_weight"] = a.numpy()
                    grids[source, seed].append(out)
        for source in SIGNALS:
            z = aggregate(grids, condition, source)
            result[condition + "-" + source] = z
            expect = json.load(
                open(ROOT / ("confidence.json" if name == "dev" else "test_" + name + ".json"))
            )
            assert (
                abs(expect["arms"][condition]["time-" + source]["panel"]["all"]["after"][0] - z["raw"][0])
                < 1e-7
            )
            print(
                name,
                condition,
                source,
                "base",
                round(z["control"][0], 4),
                "before",
                round(z["raw"][0], 4),
                "after",
                np.round(z["selected"]["score"], 4),
                "weight",
                round(z["selected"]["weight"], 3),
                flush=True,
            )
    (ROOT / f"trust_{name}.json").write_text(json.dumps(result, indent=1) + "\n")


def aggregate(grids, condition, source):
    def merged(k):
        return np.stack([np.concatenate([v[k] for v in grids[source, s]]) for s in E.SEEDS])

    m = merged("maze")[0]
    raw = merged("raw").mean(0)
    control = merged("base").mean(0)
    scores = dict(n=len(m), control=E.interval(control, m), raw=E.interval(raw, m))
    for k in grids[source, E.SEEDS[0]][0]:
        if k.endswith("_weight"):
            mode = k[:-7]
            v = merged(mode)
            new = v.mean(0)
            scores[mode] = dict(
                score=E.interval(new, m),
                vs_raw=E.interval(new - raw, m),
                vs_count=E.interval(new - control, m),
                weight=float(merged(k).mean()),
                fits=(v - control).mean(1).tolist(),
            )
    return scores


RUN = W.RUN
TIMES = W.TIMES
if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "fit":
            fit()
        else:
            grade(task)
