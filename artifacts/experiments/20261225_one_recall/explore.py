"""Two explorations on Craftax's monitor worlds that shaped the askers before the judged worlds were read (they judge nothing).

    PYTHONPATH=../20261225_recall_panel:. ../../../.venv/bin/python -P explore.py stale | keys

stale: why does the motor miss? For each thing wanted: is the memory recalled of such a thing; is it still there; and is one still near the last place where that need was met?
keys:  can one plain key serve every asker, each reshaping its own question? What stands in a cell, recalled from other lights only; and a thing wanted, imagined.
"""
import sys

import torch

import askers as A
import gather as G

DEV, W = A.DEV, "craftax"


def stale(pasts, tools):
    count, names = torch.zeros(6, 6), list(A.THINGS)
    for x in pasts[:40]:
        p = A.Past(x, tools, W)
        t, show = A.moments(p, 96), A.named(p)
        seen, past = torch.stack([(show == i).any(1) for i in range(6)], 1), p.t < t[:, None] - A.WINDOW
        known = (past[..., None] & seen).any(1) & ~((p.t <= t[:, None]) & ~past)[..., None].logical_and(seen).any(1)
        q, k = torch.nonzero(known, as_tuple=True)
        flat, now = p.spot[..., :2].flatten(0, 1), t[q]
        cell, when = (flat[:, 0].clamp(0, 63) * 64 + flat[:, 1].clamp(0, 63)).long(), torch.arange(p.T * p.N, device=DEV)
        like = [torch.einsum("tnc,kc->ktn", z, tools.pictures[n])[k] for n, z in (("look", p.look), ("thing", p.thing))]
        share, _ = A.recall([*like, (p.light @ tools.day)[None, :, None], -(now[:, None] - p.t).clamp(min=1).float().log()[..., None]], (100, 100, 10, 3), past[q][..., None] & p.real)
        top = share.argmax(1)
        for i in range(len(q)):
            n = int(now[i]) * p.N
            last = torch.full((4096,), -1, device=DEV).scatter_reduce(0, cell[:n], when[:n], "amax")
            here = (torch.where(last >= 0, show.flatten()[last.clamp(min=0)], -1) == k[i]).view(64, 64)
            near = lambda y, z: bool(here[max(0, y - 2):y + 3, max(0, z - 2):z + 3].any())
            met = torch.nonzero((p.met[:, k[i]] > 0) & past[q[i]])[:, 0]
            count[k[i]] += torch.tensor([1., show.flatten()[top[i]] == k[i], here.flatten()[cell[top[i]]], near(*divmod(int(cell[top[i]]), 64)), len(met) > 0, len(met) > 0 and near(*map(int, p.here[met[-1]]))])
    for i in [*range(6), None]:
        c = count.sum(0) if i is None else count[i]
        print(f"{'all' if i is None else names[i]:8s} {int(c[0]):5d} questions: such a thing {100 * c[1] / c[0]:.0f}%, still there {100 * c[2] / c[0]:.0f}%, one within 2 cells {100 * c[3] / c[0]:.0f}%; "
              f"that need met before {100 * c[4] / c[0]:.0f}%, and then one still near that place {100 * c[5] / c[4].clamp(min=1):.0f}%")


def keys(pasts, tools):
    dice, M = torch.Generator(DEV).manual_seed(0), tools.view @ tools.view.T
    a, b, spread = [], [], []
    for x in pasts[36:]:                                                 # how a look goes over into the look of the same spot at another visit
        p = A.Past(x, tools, W)
        t = torch.randint(400, p.T - 1, (12,), device=DEV, generator=dice).sort().values
        for i, w in enumerate(p.views(t)):
            s = torch.nonzero((w >= 0).any(1) & (p.t < t[i] - A.LAG))[:, 0]
            for s in s[torch.randint(len(s), (6,), device=DEV, generator=dice)] if len(s) else ():
                j = torch.nonzero(w[s] >= 0)[:, 0]
                a.append(p.look[t[i], j]), b.append(p.look[s, w[s][j]])
        spread.append(p.look[::9].flatten(0, 1))
    a, b, spread = torch.cat(a), torch.cat(b), torch.cat(spread)
    ridge = 10 * torch.eye(16, device=DEV)
    Q, mean = torch.linalg.solve(a.T @ a + ridge, a.T @ b) @ torch.linalg.inv(torch.cov(spread.T) + 1e-3 * torch.eye(16, device=DEV)), spread.mean(0)
    forms = {"a look as it was, both sides": (lambda c: c, "look"), "freed from the light, both sides": (lambda c: A.unit(c @ tools.view), "thing"),
             "the question freed, the key as it was": (lambda c: A.unit(c @ M), "look"), "a question learned from returns, the key as it was": (lambda c: A.unit((c - mean) @ Q), "look")}
    across, wanted = {f: torch.zeros(2) for f in forms}, {f: torch.zeros(2, 2) for f in forms}
    for x in pasts[:36]:
        p = A.Past(x, tools, W)
        t, light, show, lit = A.moments(p, 24), p.x["light"], A.named(p), (p.light @ tools.day)[:, None]
        other = ((light[t][:, None] - light).abs() > .4) & (p.t < t[:, None] - A.LAG)
        t, other = t[other.any(1)].repeat_interleave(2), other[other.any(1)].repeat_interleave(2, 0)
        j = torch.randint(p.N, (len(t),), device=DEV, generator=dice)
        for f, (q, key) in forms.items():
            z = getattr(p, key)
            if len(t):
                top = torch.einsum("nc,tmc->ntm", q(p.look[t, j]), z).masked_fill(~other[..., None], -9).flatten(1).argmax(1)
                across[f] += torch.tensor([float((p.x["kind"].flatten()[top] == p.x["kind"][t, j]).sum()), len(t)])
            for k in range(6):
                if (show == k).any():
                    picture = tools.pictures["thing"][k] if key == "thing" else q(tools.pictures["look"][k][None])[0]
                    for i, by_day in enumerate((0, .3)):
                        wanted[f][i] += torch.tensor([float(show.flatten()[(z @ picture + by_day * lit).flatten().argmax()] == k), 1.])
    for f in forms:
        print(f"{f:52s} what stands there, from another light {100 * across[f][0] / across[f][1]:.0f}%; a thing wanted {100 * wanted[f][0, 0] / wanted[f][0, 1]:.0f}%, imagined by day {100 * wanted[f][1, 0] / wanted[f][1, 1]:.0f}%")


if __name__ == "__main__":
    with torch.no_grad():
        pasts = G.load(W, "trained", "monitor")
        {"stale": stale, "keys": keys}[sys.argv[1]](pasts, A.Tools(W, pasts))
