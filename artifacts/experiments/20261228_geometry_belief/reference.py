"""Change origins and rotate an otherwise identical registration problem."""

import math, sys, json
import numpy as np
import torch
import walk_data as W, confidence_eval as V, confidence as L, trust as T, attribution as A
from walk_data import E, ROOT, RUN, TIMES, turn, addresses, RAY


def waves(net, advance):
    time = torch.arange(1001, dtype=torch.float64) + advance
    a = time[:, None] * 2.0 * math.pi * (-net.period.double()).exp()
    w = net.mix.double().softmax(0).sqrt()
    return torch.cat(
        [w[0].expand(len(time), 1), a.cos() * w[1:], a.sin() * w[1:], torch.zeros_like(a[:, :1])], 1
    ).float()


def chronology(net):
    t = torch.arange(4001, dtype=torch.float64)
    a = t[:, None] * 2 * math.pi * (-net.period.double()).exp()
    w = net.mix.double().softmax(0)
    k = w[0] + a.cos() @ w[1:]
    return dict(
        select={str(i): float(k[i]) for i in (0, 8, 16, 64, 128, 256, 512, 1000, 2000, 3000, 4000)},
        peak_outside=float(k[1001:].max()),
        when=int(k[1001:].argmax()) + 1001,
    )


@torch.no_grad()
def run():
    mu = json.load(open(ROOT / "attribution.json"))["fade"]
    rows = W.old_queries()
    results = {}
    kernels = {}
    for i, seed in enumerate(E.SEEDS):
        net = L.restore("time", seed)[0]
        kernels[str(seed)] = chronology(net)
        pairs = {}
        for g in E.DEV:
            d = V.supplied(g, "poor")
            cl = E.sensor(g)
            pop, decay = V.static(RUN / f"population{g}.npz")
            lane, s, cell, t, w = rows[rows[:, 0] == g, 1:].T
            src = RAY[cell] * cl["estimated"][lane, s, cell, None]
            old = d["pose"][lane, s]
            view = d["pose"][lane, t]
            point = turn(old[:, 2], src[:, :2]) + old[:, :2]
            hit = lambda v: addresses.project(np.c_[point + v, src[:, 2]], view, w)
            origin = {}
            for label, rad, advance in [("base", 0.0, 0), ("rotate", 1.13, 0), ("clock", 0.0, 2867)]:
                q = dict(d)
                if rad != 0:
                    q["pose"] = d["pose"].copy()
                    q["pose"][..., :2] = turn(rad, d["pose"][..., :2]) + np.array([13.0, -7.0])
                    q["pose"][..., 2] += rad
                    q["estimated"] = turn(rad, d["estimated"]).astype("float32")
                p = V.params(net, q, "estimated", i, TIMES[::8])
                p = (waves(net, advance)[None].expand_as(p[0]), *p[1:])
                if label == "base":
                    first = p
                else:
                    assert torch.equal(p[1], first[1])
                    assert max((p[k] - first[k]).abs().max().item() for k in (3, 4)) < 0.001
                gain = net.head.softmax(0)[None, :, None, None]
                for how in ("current", "no_other_writes", "separate"):
                    if how == "separate":
                        state = A.standalone(p, mu)
                    else:
                        use = pop[i] if how == "current" else pop[i] * 0.0
                        state = V.sequence(p, gain, (use, decay))
                    proposal = (state[lane, t] @ p[0][lane, s, :, None]).squeeze(-1)
                    raw = turn(-rad, proposal.numpy())
                    _, _, _, _, _, f, valid = T.output_at(net, p, state, rows, d, cl, g, "estimated")
                    alpha = T.readout(f, T.selected()[str(seed)])["selected"].numpy()
                    alpha[~valid] = 0.0
                    guarded = raw * alpha[:, None]
                    for name, x in [("raw", raw), ("guarded", guarded)]:
                        key = how + "-" + name
                        if label == "base":
                            origin[key] = x
                            continue
                        v = origin[key]
                        distance = np.linalg.norm(x - v, axis=1)
                        delta = np.stack([distance, (hit(x) != hit(v)).astype(float)], 1)
                        pairs.setdefault(key + "-" + label, []).append(delta)
        result = results[str(seed)] = {}
        for k, p in pairs.items():
            v = np.concatenate(p)
            result[k] = dict(
                n=len(v),
                mean=float(v[:, 0].mean()),
                p95=float(np.quantile(v[:, 0], 0.95)),
                peak=float(v[:, 0].max()),
                flips=int(v[:, 1].sum()),
            )
        print(seed, result, flush=True)
    (ROOT / "reference.json").write_text(json.dumps(dict(kernels=kernels, outputs=results), indent=1) + "\n")


if __name__ == "__main__":
    run()
