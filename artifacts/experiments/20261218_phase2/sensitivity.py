"""Frozen validation-only sensitivity on CPU. No changes to any trained parameter or held-out output."""

import sys
import numpy as np
import torch
import reader as R
import score as S
from cohorts import train_rows
from encode import CK
from saccade.eval.s1 import load_reader
from fit import packs

CPU = torch.device("cpu")
R.DEV = S.DEV = CPU
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def init():
    ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
    model = R.M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    decoder = load_reader(S.READER, CK, CPU)
    nets = [S.get_nets(seed)["refine"] for seed in R.SEEDS]
    return model.requires_grad_(False).eval(), decoder, nets


def screen(p, v, read):
    return read(torch.cat([p[:, :63], v[:, None].expand(-1, 63, -1)], -1))["terr"].argmax(-1)


def loss(x, net, i, small):
    seed = R.SEEDS[i]
    rows, order, _ = train_rows(x.z, x.d, x.raw["p"], 183650 + x.world + (seed - 1812) * 11335)
    ts = rows[order]
    out = []
    blocks = 1 if small else 6
    for j in range(blocks):
        for role, (begin, end) in enumerate(((0, 8), (8, 12), (12, 16))):
            ids = ts[j * 16 + begin : j * 16 + end]
            for k, b in enumerate(packs(x, ids, role == 2)):
                f = R.memory(x, b, role == 2)
                r = 7149002 + x.world * 500 + j * 60 + role * 10 + k
                ctx = R.context(x.model, x, f.t, role == 0, r)
                eps = R.random_noise(len(b), r + 102283)
                mask = torch.as_tensor(x.allowed[b]).float()
                net.inputs(f)
                base = f.match
                values = []
                slope = None
                for a in [0.0, 1.0, 2.0, 4.0, 16.0]:
                    factor = torch.tensor(a, requires_grad=(a == 1.0))
                    f.match = base * factor
                    p, _ = R.predict(x.model, ctx, f, net, eps)
                    y = ((p - x.p[f.t].float()).square().mean(-1) * mask).sum(1) / mask.sum(1)
                    if a == 1.0:
                        slope = torch.autograd.grad(y.sum(), factor)[0].item()
                    values.append(float(y.detach().sum()))
                    f.blend = []
                    f.start = None
                out.append([x.world, i, role, len(b), slope, *values])
    return out


@torch.no_grad()
def focus(x, read, net, i, bind):
    sets = S.selection(x)
    q = sets["matched" if bind else "change"]
    if not len(q):
        return []
    t = q[:, ::2].flatten()
    c = q[:, 1::2].flatten()
    f = R.memory(x, t, bind)
    ix = torch.arange(len(t))
    sel = ix * len(R.SLOT) + torch.as_tensor(np.searchsorted(R.SLOT, c))
    truth = x.z["packed"][t, c]
    ctx = R.context(x.model, x, f.t, not bind, 1224000 + x.world)
    eps = S.randoms(ix.numpy() // 2 if bind else t, x.world, 1)
    net.inputs(f)
    match = f.match
    best = torch.segment_reduce(match, "max", lengths=f.count, initial=-torch.inf)
    exact = f.evt == f.t[f.col // len(R.SLOT)]
    if bind:
        assert int(exact.sum()) == f.b * len(R.SLOT)
        rank = S.stable_sum(f, ((match == best[f.col]) & exact).float())[sel]
    else:
        rank = torch.zeros(f.b)
        exact = f.evt >= torch.as_tensor(x.truth["boundary"][t, c])[f.col // len(R.SLOT)]
    rec = []
    for gain, demean in [(1, 0), (4, 0), (16, 0), (4, 1), (16, 1)]:
        f.match = match * gain if not demean else match + (gain - 1) * (match - best[f.col])
        p, v = R.predict(x.model, ctx, f, net, eps, steps=4)
        pred = screen(p, v, read)[ix, c]
        mass = torch.stack([S.stable_sum(f, w * exact)[sel] for w, _ in f.blend]).mean(0)
        null = torch.stack([nu[sel] for _, nu in f.blend]).mean(0)
        max_hit = torch.stack(
            [
                S.stable_sum(
                    f,
                    (
                        (w == torch.segment_reduce(w, "max", lengths=f.count, initial=-torch.inf)[f.col])
                        & exact
                    ).float(),
                )[sel]
                for w, _ in f.blend
            ]
        ).mean(0)
        for j in range(len(t)):
            rec.append(
                [
                    x.world,
                    i,
                    int(bind),
                    gain,
                    demean,
                    j,
                    t[j],
                    c[j],
                    truth[j],
                    pred[j],
                    rank[j],
                    mass[j],
                    null[j],
                    max_hit[j],
                    f.count[sel[j]],
                ]
            )
    return rec


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    mdl, read, nets = init()
    for w in range(96, 97 if smoke else 120):
        if ("--even" in sys.argv and w % 2) or ("--odd" in sys.argv and not w % 2):
            continue
        file = R.RUN / f"sens_{w}.npz"
        if file.exists() and not smoke:
            continue
        x = R.device(R.data(w))
        x.model = mdl
        losses = []
        scores = []
        for i, h in enumerate(nets):
            losses.extend(loss(x, h, i, smoke))
            for typ in [False, True]:
                scores.extend(focus(x, read, h, i, typ))
        print(w, np.array(losses)[:, 4:].sum(0), np.array(scores).shape, flush=True)
        if not smoke:
            np.savez_compressed(file, loss=losses, score=np.array(scores, dtype=float))
        del x
