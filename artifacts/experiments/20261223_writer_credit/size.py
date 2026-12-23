"""Can the run see an effect, and at which rate? (PLAN.md, 4) The small readers of 20261223_mamba_write_depth, given the data the joint run will give the writer:
per update eight persistent streams of 256 steps, about half of them in a world's second half: 1,024 late steps. Near credit reaches 128 steps back, the
average within a chunk of 256.        python size.py    # from the repository root, GPU -> size.json (rates chosen on the monitor worlds)"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.getcwd(), "artifacts/experiments/20261223_mamba_write_depth"]
from fit import BLOCKS, CUT, DEPTH, FIT, MON, START, STOP, WINDOW, Head, OWN, load

dev, NEAR, SEEDS = "cuda", 128, (41, 42, 43, 44, 45)


def main():
    x = load("bp", START, STOP).unflatten(1, (BLOCKS, WINDOW))
    lp = load("lp", START, STOP).float()
    base = torch.cat([lp, (1 - lp.exp().sum(-1, keepdim=True)).clamp(min=1e-15).log()], -1).unflatten(1, (BLOCKS, WINDOW))
    y = ((load("reward", START, STOP) * 10).round().long() + 9).unflatten(1, (BLOCKS, WINDOW))
    z = load("post3", 0, DEPTH)
    for a in range(0, len(z), 24):
        z[a:a + 24] = F.layer_norm(z[a:a + 24].float(), (256,)).half()
    nll = lambda a, i, b: F.cross_entropy(a.flatten(0, 2), y[i[:, None], b].flatten(), reduction="none").view(*b.shape, WINDOW)

    def fit(credit, rate, updates, seed):
        torch.manual_seed(seed)
        head, w = Head().to(dev), nn.Linear(256, 256).to(dev)            # from AP1.5's own writer, as the run is
        w.weight.data.copy_(OWN["weight"] * OWN["gain"]), w.bias.data.copy_(OWN["bias"] + OWN["weight"] @ OWN["shift"])
        opt = torch.optim.AdamW([{"params": head.parameters()}, {"params": w.parameters(), "weight_decay": 0.}], lr=rate, weight_decay=0.01)
        every = torch.arange(BLOCKS, device=dev)

        def past(i, b):
            v = w(z[i].float()).softmax(-1)
            full = v.cumsum(1)[torch.arange(len(i), device=dev)[:, None], CUT[b] - 1] / CUT[b][..., None]
            if credit == "near" and torch.is_grad_enabled():             # at its true share, as training within a chunk gives
                at = CUT[b][..., None] - NEAR + torch.arange(NEAR, device=dev)
                near = v[torch.arange(len(i), device=dev)[:, None, None], at].sum(2) / CUT[b][..., None]
                full = full.detach() + near - near.detach()
            return 16 * (full + 1e-9).sqrt() * (credit != "none")
        with torch.no_grad():
            s, m = torch.std_mean(torch.cat([past(i, every.expand(len(i), -1)) for i in torch.arange(FIT, device=dev).split(12)]), (0, 1))
        put = lambda c: (c - m) / s.clamp_min(1e-4)                      # fixed units: the canonical read has none either
        for u in range(updates):
            f = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * u / updates))      # the trainer's cosine, to a tenth
            for g in opt.param_groups:
                g["lr"] = rate * f
            i, b = torch.randint(FIT, (8,), device=dev), torch.randint(BLOCKS, (8, 2), device=dev)
            loss = nll(head(x[i[:, None], b], base[i[:, None], b], put(past(i, b))), i, b).mean()
            opt.zero_grad(set_to_none=True), loss.backward()
            torch.nn.utils.clip_grad_norm_([*head.parameters(), *w.parameters()], 1.0), opt.step()
        with torch.no_grad():
            sc = lambda a, b: torch.cat([nll(head(x[i], base[i], put(past(i, every.expand(len(i), -1)))), i, every.expand(len(i), -1)) for i in torch.arange(a, b, device=dev).split(12)])
            return float(sc(FIT, MON).mean()), sc(MON, len(x)).mean((1, 2)).cpu().numpy()

    res, tic = {}, time.time()
    draw = np.random.default_rng(0).integers(144, size=(4000, 144))
    for updates in (625, 1250, 2500):
        best = {}
        for credit in ("none", "near", "whole"):
            tried = {r: fit(credit, r, updates, SEEDS[0]) for r in (3e-4, 1e-3, 3e-3)}
            r = min(tried, key=lambda q: tried[q][0])
            best[credit] = np.stack([tried[r][1]] + [fit(credit, r, updates, s)[1] for s in SEEDS[1:]])
            res[f"{updates} updates, {credit}"] = {"rate": r, "monitor by rate": {str(q): t[0] for q, t in tried.items()}, "per fit": best[credit].mean(1).tolist()}
        for name, a, b in (("near credit against no memory", "none", "near"), ("whole-past credit against no memory", "none", "whole"), ("whole past against near", "near", "whole")):
            d = best[a] - best[b]
            res[f"{updates} updates: {name}"] = q = {"saved": float(d.mean()), "95%": np.percentile(d.mean(0)[draw].mean(1), [2.5, 97.5]).tolist(), "per fit": d.mean(1).tolist()}
            print(updates, name, f"{1000 * q['saved']:+.2f} [{1000 * q['95%'][0]:+.2f}, {1000 * q['95%'][1]:+.2f}]", "per fit", [round(1000 * v, 2) for v in q["per fit"]], "rate", res[f"{updates} updates, {b}"]["rate"], round(time.time() - tic), flush=True)
    Path(__file__).with_name("size.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
