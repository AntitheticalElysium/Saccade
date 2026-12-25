"""Does the order of experience decide whether the memory learns? (PLAN.md, second part) The same late steps of the same persistent worlds, met as the stream gives them
(eight worlds side by side, chunk after chunk) or shuffled; the same small reader, the same writer started from AP1.5's, the whole past written by the present
writer and credited. AP1.5's own forecasts are the base, frozen.
    python order.py states | fits        # from the repository root, GPU -> OUT/order.npz; order.json"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.getcwd(), "artifacts/experiments/20261223_writer_credit", "artifacts/experiments/20261223_mamba_write_depth"]
import rate as Q
import walk as K
from saccade import train as T

HERE, dev, P, LEN = Path(__file__).parent, Q.dev, Q.P, 2512
WORLDS, LATE, BLOCK = "worlds", slice(1264, 2512), 208                   # six blocks of 208 late steps: each reads the average of what is readable at its start


@torch.no_grad()
def states():
    """The persistent worlds that the 1,250 chunks hold whole: percept states after layer 3, AP1.5's predicted beliefs and next-reward logits."""
    rig, lanes = K.Rig(), list(range(1, Q.B, 2))
    carry, cache, seen, out, told = rig.begin(), rig.ck["cache"].to(dev)[:, -1:], {s: None for s in lanes}, [], None
    with T.autocast(dev, rig.cfg):
        for u in range(Q.N):
            x, _, c = rig.chunk(u)
            first = c["first"][:, P:]
            nxt, _, carry, _, _ = K.step(rig.model, None, x.to(torch.bfloat16), carry, first, c["fresh"])
            bp = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~first)[..., None]
            cache = nxt[:, -1:]
            q, told = torch.cat([x[:, 1:2] * 0 if told is None else told, x[:, 1::2][:, :-1]], 1), x[:, -1:]             # the command that led to each frame
            z = {"p": x[:, ::2], "q": q, "bp": bp.half(), "r": c["reward"][:, P:], "first": first}
            for s in lanes:
                cuts = [0, *c["fresh"][s].nonzero()[:, 0].tolist(), Q.S]
                for a, b in zip(cuts, cuts[1:]):
                    if a and seen[s] is not None or a == 0 and bool(c["fresh"][s, 0]) and seen[s] is not None:
                        out.append({k: torch.cat(v) for k, v in seen[s].items()})
                    if a or bool(c["fresh"][s, 0]):
                        seen[s] = {k: [] for k in z}
                    if seen[s] is not None:
                        for k in z:
                            seen[s][k].append(z[k][s, a:b].cpu())
    keep = [{k: v[~w["first"]][:LEN] for k, v in w.items()} for w in out if int((~w["first"]).sum()) >= LEN]    # one row per action, in the order they were lived
    np.savez(Q.OUT / "order.npz", **{k: torch.stack([w[k] for w in keep]).numpy() for k in ("p", "q", "bp", "r")})
    held = [w for w in rig.held if w["world"]]
    rows = []
    with T.autocast(dev, rig.cfg):
        for w in held:
            c = {k: v.to(dev) for k, v in w.items() if torch.is_tensor(v)}
            nxt, *_ = K.step(rig.model, None, c["x"].to(torch.bfloat16), rig.model.belief.initial(1, dev)[3:], c["first"], c["fresh"])
            bp, k = torch.cat([torch.zeros_like(nxt[:, :1]), nxt[:, :-1]], 1), ~c["first"][0]
            rows.append({"p": c["x"][0, ::2][k][:LEN].half().cpu(), "q": c["x"][0, 1::2].roll(1, 0)[k][:LEN].half().cpu(), "bp": bp[0][k][:LEN].half().cpu(), "r": c["reward"][0][k][:LEN].cpu()})
    np.savez(Q.OUT / "order-held.npz", **{k: torch.stack([w[k] for w in rows]).numpy() for k in rows[0]})
    print("worlds", len(keep), "held", len(rows))


def main():
    rig, z, h = K.Rig(), dict(np.load(Q.OUT / "order.npz")), dict(np.load(Q.OUT / "order-held.npz"))
    head, bin_of, a = rig.model.outcome, rig.model.outcome.bin_of, rig.a
    n, H = len(z["p"]), len(h["p"])
    cut = torch.arange(LATE.start, LATE.stop, BLOCK, device=dev) - 5
    put = lambda q, i: torch.from_numpy(q[i]).to(dev)
    print("worlds", n, "held", H, flush=True)

    def fit(shuffled, seed, rate, memory=True):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        norm, w = nn.LayerNorm(256).to(dev), nn.Linear(256, 256).to(dev)
        norm.load_state_dict(a.value[0].state_dict()), w.load_state_dict(a.value[1].state_dict())
        now, past, out = nn.Linear(256, 64).to(dev), nn.Linear(256, 64, bias=False).to(dev), nn.Linear(64, 256).to(dev)
        nn.init.zeros_(out.weight), nn.init.zeros_(out.bias)
        parts = nn.ModuleList([norm, w, now, past, out])
        opt = torch.optim.AdamW(parts.parameters(), lr=rate, weight_decay=0.01)

        def told(p):                                                     # [worlds, blocks, 256]: the average of each block's past
            v = w(norm(p[:, :int(cut[-1])].float())).softmax(-1)
            return 16 * (v.cumsum(1)[:, cut - 1] / cut[None, :, None] + 1e-9).sqrt()
        with torch.no_grad():
            s, m = torch.std_mean(torch.cat([told(put(z["p"], np.arange(j, min(j + 16, n)))) for j in range(0, n, 16)]), (0, 1))

        def loss(q, i, blocks):
            """blocks [worlds, any]: -> next-reward loss [worlds, blocks, BLOCK]."""
            e = (told(put(q["p"], i)) - m) / s.clamp_min(1e-4) * memory
            at = LATE.start + BLOCK * blocks[..., None] + torch.arange(BLOCK, device=dev)
            g = torch.arange(len(i), device=dev)[:, None, None]
            bp, r = put(q["bp"], i)[g, at].float(), put(q["r"], i)[g, at]
            with torch.no_grad(), T.autocast(dev, rig.cfg):
                base = head.reward(head.features(bp.to(torch.bfloat16), None)).float()
            lp = (base + out(F.silu(now(bp) + past(e)[g[..., 0], blocks][:, :, None]))).log_softmax(-1)
            return -lp.gather(-1, bin_of(r)[..., None])[..., 0]
        # an update: 8 (world, block) pairs, 1,664 late steps. In the stream's order the same 8 worlds stay for their six late blocks; shuffled, every pair is drawn from the whole corpus
        turns = n // 8 * 6
        order = [(np.arange(8) + 8 * (u // 6), np.full(8, u % 6)) for u in range(turns)]
        if shuffled:
            pairs = rng.permutation(np.stack([np.concatenate([x[0] for x in order]), np.concatenate([x[1] for x in order])], 1)).reshape(turns, 8, 2)
            order = [(x[:, 0], x[:, 1]) for x in pairs]
        for u, (i, b) in enumerate(order):
            for g in opt.param_groups:
                g["lr"] = rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * u / turns)))
            opt.zero_grad(set_to_none=True)
            loss(z, i, torch.from_numpy(b).to(dev)[:, None]).mean().backward()
            torch.nn.utils.clip_grad_norm_(parts.parameters(), 1.0), opt.step()
        with torch.no_grad():
            every = torch.arange(6, device=dev).expand(8, -1)
            return torch.cat([loss(h, np.arange(j, min(j + 8, H)), every[:min(8, H - j)]).mean((1, 2)) for j in range(0, H, 8)]).cpu().numpy(), turns
    res, tic = {}, time.time()
    draw = np.random.default_rng(0).integers(H, size=(4000, H))
    say = lambda d: [round(float(1000 * q), 2) for q in (d.mean(), *np.percentile(d.mean(0)[draw].mean(1), [2.5, 97.5]))]
    for rate in (1e-3, 3e-4):
        arms = {}
        for name, shuffled, memory in (("stream's order", False, True), ("shuffled", True, True), ("stream's order, no memory", False, False), ("shuffled, no memory", True, False)):
            got = [fit(shuffled, s, rate, memory) for s in range(3)]
            arms[name] = np.stack([g[0] for g in got])
        for name in ("stream's order", "shuffled"):
            d = arms[name + ", no memory"] - arms[name]
            res[f"{name}, {rate:g}"] = {"saved by the memory": say(d), "per fit": (1000 * d.mean(1)).round(2).tolist(), "updates": got[0][1]}
            print(f"rate {rate:g}  {name:16s} the memory saves {say(d)}  per fit {res[f'{name}, {rate:g}']['per fit']}   {got[0][1]} updates  {time.time() - tic:.0f} s", flush=True)
    (HERE / "order.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"states": states, "fits": main}[sys.argv[1]]()
