"""What each source and writer saves on the next reward (PLAN.md, 1 and 2). own: AP1.5's writer, frozen; diluted: recent, at
each write's true share of the average, which is what training within a chunk gives. Task, worlds, blocks and head: 20261223_replay_credit/training.py (Codex).
    python fit.py        # GPU -> OUT/fit-SOURCE-WRITER-SEED.npz; then python read.py"""
import copy, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from extract import BATCHES, OUT

dev, BLOCKS, WINDOW, START = "cuda", 19, 64, 1265
CUT = torch.arange(BLOCKS, device=dev) * WINDOW + START - 5              # each block's past ends five steps before it
FIT, MON, DEPTH, STOP = 576, 648, int(CUT[-1]), START + BLOCKS * WINDOW
SOURCES, WRITERS, SEEDS, RATES = ("post3", "post6", "cmd3", "cmd6", "quiet post6", "quiet cmd6"), ("plain", "random", "own", "recent", "diluted", "trained"), (41, 42, 43, 44, 45), (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


LEARNS = ("trained", "recent", "diluted")
CK = torch.load("artifacts/saccade_ap15/p1_world1/ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)["model"]
OWN = {k: CK[f"belief.association.value.{n}"].to(dev) for k, n in (("gain", "0.weight"), ("shift", "0.bias"), ("weight", "1.weight"), ("bias", "1.bias"))}


def load(key, a, b):
    out = None
    for j, g in enumerate(BATCHES):
        x = torch.from_numpy(np.load(OUT / f"{'q' if key.startswith('quiet') else 'x'}{g}.npz")[key][:, a:b]).to(dev)
        out = torch.empty(len(BATCHES) * 24, *x.shape[1:], dtype=x.dtype, device=dev) if out is None else out
        out[j * 24:(j + 1) * 24] = x
    return out


class Head(nn.Module):
    """The checkpoint's own forecast, corrected by what the past says (from zero)."""

    def __init__(self):
        super().__init__()
        self.now, self.past, self.out = nn.Linear(256, 64), nn.Linear(256, 64, bias=False), nn.Linear(64, 21)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x, base, past):
        return base + F.pad(self.out(F.silu(self.now(x.float()) + self.past(past)[:, :, None])), (0, 1))


def main():
    x = load("bp", START, STOP).unflatten(1, (BLOCKS, WINDOW))
    lp = load("lp", START, STOP).float()
    base = torch.cat([lp, (1 - lp.exp().sum(-1, keepdim=True)).clamp(min=1e-15).log()], -1).unflatten(1, (BLOCKS, WINDOW))
    y = ((load("reward", START, STOP) * 10).round().long() + 9).unflatten(1, (BLOCKS, WINDOW))
    life = load("life", 0, STOP)
    after = (life[:, START:STOP] > life[:, START - 6, None]).unflatten(1, (BLOCKS, WINDOW))
    np.savez(OUT / "targets.npz", y=y[MON:].cpu().numpy(), after=after[MON:].cpu().numpy(), base=-base[MON:].gather(-1, y[MON:, ..., None])[..., 0].cpu().numpy())
    nll = lambda a, i: F.cross_entropy(a.flatten(0, 2), y[i].flatten(), reduction="none").view(len(i), BLOCKS, WINDOW)

    def fit(z, writer, seed, rate):
        """z [worlds, DEPTH, 256]: the source, normalised per state (None: no past at all)."""
        torch.manual_seed(seed)
        head, w = Head().to(dev), nn.Linear(256, 256).to(dev)            # every writer starts from the same draw
        if writer == "own":                                              # AP1.5's, as its own training left it
            w.weight.data.copy_(OWN["weight"] * OWN["gain"]), w.bias.data.copy_(OWN["bias"] + OWN["weight"] @ OWN["shift"])
        w.requires_grad_(writer in LEARNS)
        opt = torch.optim.AdamW([{"params": head.parameters(), "lr": 3e-3}, {"params": w.parameters(), "lr": rate, "weight_decay": 0.}], weight_decay=0.01)
        mean = lambda v: v.cumsum(1)[:, CUT - 1] / CUT[None, :, None]

        def past(i):
            if z is None:
                return torch.zeros(len(i), BLOCKS, 256, device=dev)
            v = z[i].float()
            if writer == "plain":
                return mean(v)
            v = w(v).softmax(-1)
            full = mean(v)
            if writer in ("recent", "diluted") and torch.is_grad_enabled():   # the whole past is read; only the last 64 writes are credited:
                near = v[:, (CUT[:, None] - WINDOW + torch.arange(WINDOW, device=dev))].mean(2)       # in full, as Codex's test,
                near = near * (WINDOW / CUT[None, :, None] if writer == "diluted" else 1)            # or for their true share of the average
                full = full.detach() + near - near.detach()
            return 16 * (full + 1e-9).sqrt()
        scale = lambda c: tuple(q.clamp_min(1e-4) if k == 0 else q for k, q in enumerate(torch.std_mean(c, 0, unbiased=False, keepdim=True)))
        put = lambda c, s: ((c - s[1]) / s[0]).clamp(-6, 6)

        @torch.no_grad()
        def score(a, b, s, roll=0):
            i = torch.arange(a, b, device=dev)
            return torch.cat([nll(head(x[p], base[p], put(past(q), s)), p) for p, q in zip(i.split(12), i.roll(roll).split(12))])
        best = None
        for epoch in range(12):
            head.train()
            for i in torch.randperm(FIT, device=dev).split(12):
                c = past(i)
                loss = nll(head(x[i], base[i], F.dropout(put(c, scale(c.detach())), 0.15, True)), i).mean()
                opt.zero_grad(set_to_none=True), loss.backward(), opt.step()
            head.eval()
            with torch.no_grad():
                s = scale(torch.cat([past(i) for i in torch.arange(FIT, device=dev).split(12)]))
            val = float(score(FIT, MON, s).mean())
        return val, score(MON, len(x), s).cpu().numpy(), score(MON, len(x), s, 25).cpu().numpy()

    tic = time.time()
    for seed in SEEDS:
        path = OUT / f"fit-none-none-{seed}.npz"
        if not path.exists():
            v, d, _ = fit(None, "plain", seed, 0.)
            np.savez(path, monitor=v, dev=d)
            print("no past", seed, round(v, 5), round(float(d.mean()), 5), flush=True)
    for source in SOURCES:
        z = load(source, 0, DEPTH)
        for a in range(0, len(z), 24):                                   # each state normalised, as the value's own layer norm does
            z[a:a + 24] = F.layer_norm(z[a:a + 24].float(), (256,)).half()
        for writer in WRITERS:
            if writer == "own" and source != "post3":
                continue
            rates = RATES if writer in LEARNS else (0.,)
            tried = {}
            for r in rates:                                              # the writer's rate: chosen on the monitor worlds, one seed
                if (OUT / f"fit-{source}-{writer}-{SEEDS[0]}.npz").exists():
                    break
                tried[r] = fit(z, writer, SEEDS[0], r)
            if tried:
                r = min(tried, key=lambda q: tried[q][0])
                v, d, sh = tried[r]
                np.savez(OUT / f"fit-{source}-{writer}-{SEEDS[0]}.npz", monitor=v, dev=d, shuffled=sh, rate=r, tried=np.array([[q, t[0], t[1].mean()] for q, t in tried.items()]))
                print(source, writer, "rate", r, {q: round(t[0], 5) for q, t in tried.items()}, "dev", round(float(d.mean()), 5), round(time.time() - tic), flush=True)
            r = float(np.load(OUT / f"fit-{source}-{writer}-{SEEDS[0]}.npz")["rate"])
            for seed in SEEDS[1:]:
                path = OUT / f"fit-{source}-{writer}-{seed}.npz"
                if not path.exists():
                    v, d, sh = fit(z, writer, seed, r)
                    np.savez(path, monitor=v, dev=d, shuffled=sh, rate=r)
                    print(source, writer, seed, round(v, 5), "dev", round(float(d.mean()), 5), round(time.time() - tic), flush=True)


if __name__ == "__main__":
    main()
