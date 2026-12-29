"""Test whether a very small readout can defer to its original evidence on trusted walks."""

import time, json, sys
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
import confidence as L, confidence_eval as CE
from walk_data import E, RUN, ROOT, SIGNALS, CONDITIONS, TIMES, addresses
import walk
from survey import turn
from cohort import RAY

METHODS = ["constant", "local", "state"]


def design(proposal, latent):
    # Same expression during optimization, online play and retrospective camera scoring.
    log_norm = lambda x: x.square().sum(-1).clamp_min(1e-12).log() * 0.5
    return torch.stack(
        [
            torch.ones_like(proposal[..., 0]),
            log_norm(proposal),
            log_norm(latent.flatten(-2)).expand(proposal.shape[:-1]),
        ],
        -1,
    )


def gain(w, proposal, latent):
    x = design(proposal, latent)
    return (x[..., : len(w)] @ torch.as_tensor(w, dtype=x.dtype, device=x.device)).sigmoid()[..., None]


@torch.no_grad()
def examples(net, data, seed):
    each = [[], [], []]
    for b in range(3):
        for c in range(2):
            for j in torch.arange(len(data["cue"])).split(32):
                v = L.sample(data, j, b, c, E.SEEDS.index(seed))
                k = net.codes(v["cue"], v["old"])
                ask = net.codes(v["cue"], v["question"])
                a, beta = net.weight(v["signal"], v["feat"], v["extra"])
                active = net.learn(v["native"], v["rho"], k, v["signal"], a, beta)
                q = ask @ active.mT
                x = design(q, active[:, :, None])
                for column, value in zip(each, (x, q, v["target"])):
                    column.append(value.flatten(0, -2))
    return [torch.cat(v) for v in each]


def loss(w, data):
    x, r, goal = data
    val = (x[:, : len(w)] @ w).sigmoid()
    return L.loss(val[:, None] * r - goal).mean()


def fit():
    train, early = L.bank(E.FIT), L.bank(E.EARLY)
    result = {}
    for seed in E.SEEDS:
        model, ck = L.restore("time", seed)
        data = examples(model, train, seed)
        check = examples(model, early, seed)
        scores = {}
        for i, name in enumerate(METHODS):
            w = torch.zeros(i + 1, requires_grad=True)
            opt = torch.optim.LBFGS(
                [w], lr=1.0, max_iter=50, line_search_fn="strong_wolfe", tolerance_change=3e-8
            )

            def closure(data=data):
                opt.zero_grad(set_to_none=True)
                f = loss(w, data)
                f.backward()
                return f

            opt.step(closure)
            v = w.detach()
            scores[name] = dict(
                coefficients=v.tolist(), train=float(loss(v, data)), early=float(loss(v, check))
            )
            print(seed, name, scores[name], flush=True)
        best = min(METHODS, key=lambda k: scores[k]["early"])
        result[str(seed)] = dict(fits=scores, selection=best, exposure=len(data[0]))
        del data, check
    (ROOT / "calibration.json").write_text(json.dumps(result, indent=1) + "\n")


def weights(seed, mode="picked"):
    r = json.load(open(ROOT / "calibration.json"))[str(seed)]
    return r["fits"][r["selection"] if mode == "picked" else mode]["coefficients"]


def labels(groups):
    if tuple(groups) == tuple(E.DEV):
        return W_old()
    from transfer import panel

    return panel(groups)[0]


from walk_data import old_queries as W_old


def promoted(data, truth, rows, g, source, keys, active):
    j, s, k, t, c = rows[rows[:, 0] == g, 1:].T
    offset = RAY[k] * truth[source][j, s, k, None]
    pose = data["pose"]
    xy = turn(pose[j, s, 2], offset[:, :2]) + pose[j, s, :2]
    end = pose[j, t]
    base = walk.project(xy, offset[:, 2], end, c)
    query = keys[j, s]
    h = active[j, t]
    proposed = (h @ query[:, :, None]).squeeze(-1)
    return 24 * g + j, base, h, proposed, lambda v: walk.project(xy + v.numpy(), offset[:, 2], end, c)


@torch.no_grad()
def grade(name):
    groups = {"dev": E.DEV, "turns": (130, 131), "probe": (140, 141)}[name]
    cases = labels(groups)
    result = {}
    models = [L.restore("time", seed)[0] for seed in E.SEEDS]
    for condition in CONDITIONS:
        pools = defaultdict(list)
        for g in groups:
            truth = E.sensor(g)
            pop, steps = CE.static(RUN / f"population{g}.npz")
            data = CE.supplied(g, condition)
            for source in SIGNALS:
                for i, seed in enumerate(E.SEEDS):
                    net = models[i]
                    p = CE.params(net, data, source, i, TIMES[::8])
                    h = CE.sequence(p, net.head.softmax(0).view(1, 4, 1, 1), (pop[i], steps))
                    m, b, active, where, predict = promoted(data, truth, cases, g, source, p[0], h)
                    store = dict(maze=m, base=b.astype(float), raw=predict(where).astype(float))
                    for mode in METHODS + ["picked"]:
                        a = gain(weights(seed, mode), where, active)
                        store[mode] = predict(a * where).astype(float)
                        store[mode + "_weight"] = a.numpy()[:, 0]
                    pools[source, seed].append(store)
        for source in SIGNALS:
            merged = lambda k: np.stack([np.concatenate([v[k] for v in pools[source, s]]) for s in E.SEEDS])
            m = merged("maze")[0]
            raw = merged("raw").mean(0)
            control = merged("base").mean(0)
            if name in ["dev", "probe"]:
                p = json.load(open(ROOT / ("confidence.json" if name == "dev" else "test_probe.json")))
                assert (
                    abs(p["arms"][condition]["time-" + source]["panel"]["all"]["after"][0] - raw.mean())
                    < 1e-8
                )
            d = result[condition + "-" + source] = dict(
                n=len(m), control=E.interval(control, m), raw=E.interval(raw, m)
            )
            for mode in METHODS + ["picked"]:
                v = merged(mode)
                new = v.mean(0)
                d[mode] = dict(
                    score=E.interval(new, m),
                    vs_raw=E.interval(new - raw, m),
                    vs_count=E.interval(new - control, m),
                    weight=float(merged(mode + "_weight").mean()),
                    fits=(v - control).mean(1).tolist(),
                )
            print(
                condition,
                source,
                "base",
                round(control.mean(), 4),
                "before",
                round(raw.mean(), 4),
                "after",
                np.round(d["picked"]["score"], 5),
                "weight",
                round(d["picked"]["weight"], 3),
                flush=True,
            )
    (ROOT / f"reliability_{name}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "fit":
            fit()
        else:
            grade(task)
