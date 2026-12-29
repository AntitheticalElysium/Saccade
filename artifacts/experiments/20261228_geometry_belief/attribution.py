"""Time-only location adjustment. Check whether this needs anything of Mamba except its decay."""

import time, json, sys
from collections import defaultdict
import torch, numpy as np
import confidence as L, confidence_eval as CE
import walk, walk_data as W
from walk_data import TIMES, RUN, CONDITIONS, SIGNALS, E, ROOT

ORDER = ("native", "no_native", "tiny", "permanent", "shuffled", "initial")


def rate():
    total = []
    for g in E.FIT:
        q = torch.load(L.BASE / f"train{g}.pt", map_location="cpu", mmap=True, weights_only=True)
        total.append(q["rho"])
    return float(torch.cat(total)[..., 1].mean().pow(1 / 8))


def standalone(p, fade):
    cue, ids, change, a, b = p
    x = torch.zeros(len(cue), 2, 24)
    out = torch.empty(len(cue), 1001, 2, 24)
    old = cue[torch.arange(len(cue))[:, None, None], ids]
    for t in range(1001):
        out[:, t] = x
        if t >= 129 and (t - 129) % 8 == 0:
            j = (t - 129) // 8
            r = old[:, j]
            obs = change[:, j] * a[:, j, :, None]
            x = x + (obs - b[:, j, :, None] * (r @ x.mT)).mT @ r
        x = x * fade
    return out


def compare(model, data, seed_idx, g, kind, native, scheme, mu):
    index = seed_idx
    p = CE.params(model, data, kind, index, TIMES[::8])
    gain = model.head.softmax(0).view(1, 4, 1, 1)
    if scheme == "initial":
        k = torch.zeros(1001, 24)
        x = (
            torch.arange(1001)[:, None].float()
            * 2
            * torch.pi
            / torch.logspace(np.log10(16.0), np.log10(4096.0), 11)
        )
        k[:, 0] = 1.0
        k[:, 1:12] = x.cos()
        k[:, 12:23] = x.sin()
        k = k * (12**-0.5)
        p = (k[None].expand(len(p[0]), -1, -1), *p[1:])
    if scheme == "shuffled":
        order = torch.randperm(1001, generator=torch.Generator().manual_seed(712 + g))
        p = (p[0][:, order], *p[1:])
    if scheme in ("tiny", "permanent"):
        value = standalone(p, 1.0 if scheme == "permanent" else mu)
    else:
        if scheme == "no_native":
            native = (torch.zeros_like(native[0]), native[1])
        value = CE.sequence(p, gain, native)
    return value.numpy(), p[0].numpy()


@torch.no_grad()
def run():
    measured = json.load(open(ROOT / "confidence.json"))["arms"]
    models = [L.restore("time", k)[0] for k in E.SEEDS]
    results = {}
    rows = W.old_queries()
    mu = rate()
    tic = time.monotonic()
    for condition in CONDITIONS:
        acc = defaultdict(list)
        answers = results[condition] = {}
        for g in E.DEV:
            data = CE.supplied(g, condition)
            truth = E.sensor(g)
            proj, fade = CE.static(RUN / f"population{g}.npz")
            for i, net in enumerate(models):
                for src in SIGNALS:
                    for scheme in ORDER:
                        v, code = compare(net, data, i, g, src, (proj[i], fade), scheme, mu)
                        ask = walk.measure(g, rows, truth, {**data, "cue": code}, src, 8, v)
                        acc[scheme, src, i].append(ask)
            print(condition, g, round(time.monotonic() - tic, 1), flush=True)
        for src in SIGNALS:
            out = answers[src] = {}
            expected = measured[condition]["time-" + src]["panel"]["all"]["after"][0]
            reader = lambda key: walk.lines([acc[key, src, i] for i in range(len(E.SEEDS))])
            get = lambda line, k: np.concatenate([v[k] for v, j in line])
            native = reader("native")
            m = get(native, "maze")
            ref = get(native, "now")
            assert abs(ref.mean() - expected) < 1e-9
            for key in ORDER:
                result = reader(key)
                value = get(result, "now")
                out[key] = dict(
                    n=len(value),
                    placement=E.interval(value, m),
                    vs_native=E.interval(value - ref, m),
                    vs_count=E.interval(value - get(result, "old"), m),
                    effect_on_chosen=float(np.mean([op["gain"].mean() for pan, op in result])),
                )
                print(src, key, round(value.mean(), 4), np.round(out[key]["vs_native"], 4), flush=True)
    (ROOT / "attribution.json").write_text(json.dumps(dict(fade=mu, data=results), indent=1) + "\n")


if __name__ == "__main__":
    run()
