"""Which part of an experience does each learned question fill in? Shuffle one part between the stored patches (what they showed, where they are, how old),
and see how much of the question's attention moves. 0: it doesn't care about that part; 1: all of it moves. Nobody told a question what to ask by.

    python parts.py ARM-SEED [...]"""
import sys

import numpy as np
import torch

import motor as Q

z = Q.Mazes("judge")
plain, part = z.entries, None


def shuffled(m, t, n, every=None, since=None):
    what, where, ok, at = plain(m, t, n, every, since)
    if part:
        key = torch.rand(ok.shape, device=Q.DEV, generator=torch.Generator(Q.DEV).manual_seed(1)).masked_fill(~ok, 2.)   # the valid patches change places among themselves
        src, to = key.argsort(1), (~ok).float().add(torch.arange(ok.shape[1], device=Q.DEV) / ok.shape[1] / 2).argsort(1)
        mix = torch.empty_like(src).scatter_(1, to, src)
        where = where.clone()
        if part == "what":
            what = what.gather(1, mix[..., None].expand_as(what))
        k = {"what": [], "where": [0, 1, 2], "when": [4]}[part]
        for i in k:
            where[..., i] = where[..., i].gather(1, mix)
    return what, where, ok, at


z.entries = shuffled
for name in sys.argv[1:]:
    ck = torch.load(Q.OUT / f"{name}.pt")
    net = Q.Motor(ck["arm"]).to(Q.DEV).eval()
    net.load_state_dict(ck["model"])
    moved = {}
    with torch.no_grad():
        for t0 in range(205, 1000, 100):
            m = torch.arange(0, 120, 2, device=Q.DEV)
            t, goal = torch.full_like(m, t0), torch.randint(6, m.shape, device=Q.DEV, generator=torch.Generator(Q.DEV).manual_seed(t0))
            part = None
            base = torch.stack(Q.run(net, z, m, t, goal, every=True, look=True)[1])
            for part in ("what", "where", "when"):
                w = torch.stack(Q.run(net, z, m, t, goal, every=True, look=True)[1])
                moved.setdefault(part, []).append((0.5 * (w - base).abs().sum(-1)).mean(1).cpu())       # [rounds, heads, tokens]
    v = {k: torch.stack(x).mean(0).numpy() for k, x in moved.items()}
    print(name, "| how much each part steers the 32 questions of a round (median, and the most)")
    for r in range(4):
        q = {k: x[r].ravel() for k, x in v.items()}
        first = np.array([q["what"], q["where"], q["when"]]).argmax(0)
        print(f"  round {r + 1}: " + "; ".join(f"{k} {np.median(x):.2f}, {x.max():.2f}" for k, x in q.items()) + f" | led by what: {(first == 0).sum()}, by where: {(first == 1).sum()}, by when: {(first == 2).sum()}")
