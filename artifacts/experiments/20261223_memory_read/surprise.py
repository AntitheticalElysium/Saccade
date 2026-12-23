"""Must the memory learn what to store, or is it enough to store what the agent failed to predict? (PLAN.md, second part) The small reader of order.py, the same worlds in the
same two orders, but no writer to train: each step stores a fixed vector, and the reader gets its plain average over the world's past.
    python surprise.py        # from the repository root, GPU; needs order.py states -> surprise.json"""
import json, math, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from order import BLOCK, HERE, K, LATE, LEN, Q, T, dev


def main():
    rig = K.Rig()
    head, a = rig.model.outcome, rig.a
    z, h = ({k: torch.from_numpy(v) for k, v in np.load(Q.OUT / f).items()} for f in ("order.npz", "order-held.npz"))
    n, H, tic = len(z["r"]), len(h["r"]), time.time()
    n = n // 8 * 8
    cut = torch.arange(LATE.start, LATE.stop, BLOCK, device=dev) - 5

    def logits(bp):
        with T.autocast(dev, rig.cfg):
            return head.reward(head.features(bp.to(torch.bfloat16), None)).float()

    # ---- one-step predictors, taught by what happens next: their lessons need no memory and no delay ----
    def net(out):
        return nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, out)).to(dev)
    torch.manual_seed(0)
    foresee, guess = net(256), net(256)                                  # from the command's state after layer 3: the next percept's state; the next reward
    opt = torch.optim.AdamW([*foresee.parameters(), *guess.parameters()], lr=1e-3)
    unit = z["p"][:64].float().std((0, 1)).to(dev)
    for u in range(2000):
        i, t = torch.randint(n, (4096,)), torch.randint(LEN, (4096,))
        p, q, r = z["p"][i, t].to(dev).float(), z["q"][i, t].to(dev).float(), z["r"][i, t].to(dev)
        loss = ((foresee(q) - p) / unit).square().mean() + F.cross_entropy(guess(q), head.bin_of(r))
        opt.zero_grad(), loss.backward(), opt.step()
    print("one-step predictors: share of the next state left unexplained %.3f" % float(((foresee(q) - p) / unit).square().mean()), "next reward %.4f" % float(F.cross_entropy(guess(q), head.bin_of(r))), flush=True)

    def vectors(d, i):
        """What each step would store [worlds, LEN, 256]."""
        p, q, bp, r = (d[k][i].to(dev).float() for k in ("p", "q", "bp", "r"))
        y = head.bin_of(r)
        with torch.enable_grad():
            b, c = bp.clone().requires_grad_(), q.clone().requires_grad_()
            late, = torch.autograd.grad(F.cross_entropy(logits(b).flatten(0, 1), y.flatten(), reduction="sum"), b)
            early, = torch.autograd.grad(F.cross_entropy(guess(c).flatten(0, 1), y.flatten(), reduction="sum"), c)
        f = foresee(q)
        return {"the state": F.layer_norm(p, (256,)), "what was expected": f, "surprise about the state": p - f,
                "surprise about the outcome, layer 3": early, "surprise about the outcome, own forecast": late}
    past = {}
    with torch.no_grad():
        for name, d, m in (("train", z, n), ("held", h, H)):
            rows = []
            for j in range(0, m, 8):
                rows.append({k: v[:, :int(cut[-1])].double().cumsum(1)[:, cut - 1].float() / cut[None, :, None] for k, v in vectors(d, torch.arange(j, min(j + 8, m))).items()})
            past[name] = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}

    def fit(store, shuffled, seed, rate=1e-3):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        now, read, out = nn.Linear(256, 64).to(dev), nn.Linear(256, 64, bias=False).to(dev), nn.Linear(64, 256).to(dev)
        nn.init.zeros_(out.weight), nn.init.zeros_(out.bias)
        parts = nn.ModuleList([now, read, out])
        opt = torch.optim.AdamW(parts.parameters(), lr=rate, weight_decay=0.01)
        if store:
            s, m = torch.std_mean(past["train"][store], (0, 1))
        e = {k: (past[k][store] - m) / s.clamp_min(1e-12) if store else torch.zeros(len(d["r"]), 6, 256, device=dev) for k, d in (("train", z), ("held", h))}

        def loss(k, d, i, b):
            at = LATE.start + BLOCK * b[:, None] + torch.arange(BLOCK)
            bp, r = d["bp"][i[:, None], at].to(dev).float(), d["r"][i[:, None], at].to(dev)
            with torch.no_grad():
                base = logits(bp)
            lp = (base + out(F.silu(now(bp) + read(e[k][i.to(dev), b.to(dev)])[:, None]))).log_softmax(-1)
            return -lp.gather(-1, head.bin_of(r)[..., None])[..., 0]
        turns = n // 8 * 6
        pairs = np.stack([np.repeat(np.arange(n).reshape(-1, 8), 6, 0), np.tile(np.arange(6), n // 8)[:, None].repeat(8, 1)], -1)
        pairs = torch.from_numpy(rng.permutation(pairs.reshape(-1, 2)).reshape(turns, 8, 2) if shuffled else pairs)
        for u in range(turns):
            for g in opt.param_groups:
                g["lr"] = rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * u / turns)))
            opt.zero_grad(set_to_none=True)
            loss("train", z, pairs[u, :, 0], pairs[u, :, 1]).mean().backward()
            torch.nn.utils.clip_grad_norm_(parts.parameters(), 1.0), opt.step()
        with torch.no_grad():
            i, b = torch.arange(H).repeat_interleave(6), torch.arange(6).repeat(H)
            return torch.cat([loss("held", h, i[j:j + 48], b[j:j + 48]).mean(1) for j in range(0, len(i), 48)]).view(H, 6).mean(1).cpu().numpy()
    res, draw = {}, np.random.default_rng(0).integers(H, size=(4000, H))
    say = lambda d: [round(float(1000 * q), 2) for q in (d.mean(), *np.percentile(d.mean(0)[draw].mean(1), [2.5, 97.5]))]
    for order in ("stream's order", "shuffled"):
        none = np.stack([fit(None, order == "shuffled", s) for s in range(3)])
        for store in past["train"]:
            d = none - np.stack([fit(store, order == "shuffled", s) for s in range(3)])
            res[f"{store}, {order}"] = {"saved by the memory": say(d), "per fit": (1000 * d.mean(1)).round(2).tolist()}
            print(f"{order:15s} {store:42s} the memory saves {say(d)}  per fit {res[f'{store}, {order}']['per fit']}  {time.time() - tic:.0f} s", flush=True)
    (HERE / "surprise.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
