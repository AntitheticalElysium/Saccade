"""What a motor learned to use, on 120 large mazes it never saw (PLAN.md). Every sixth step, every stored patch, one of the six things drawn at random as the goal.

    python judge.py ARM-SEED [ARM-SEED ...]      # -> OUT/ARM-SEED-judge.npz and a printed table
The lessons that need a memory: where a teacher that forgets the things (or the layout) after 64 steps gives another command than the full one.
"""
import sys

import numpy as np
import torch

import motor as Q

KINDS = "needs the thing", "needs the layout", "both seen lately", "explores"


@torch.no_grad()
def rows(net, z):
    out, looks, swapped, even = [], [], [], []
    draw = torch.Generator(Q.DEV).manual_seed(0)
    m = torch.arange(len(z.name), device=Q.DEV)
    for t0 in range(1, 1000, 6):
        t = torch.full_like(m, t0)
        goal = torch.randint(6, m.shape, generator=draw, device=Q.DEV)
        other = (goal + torch.randint(1, 6, m.shape, generator=draw, device=Q.DEV)) % 6
        say = lambda g, **k: torch.cat([Q.run(net, z, *q, every=True, **k)[0] for q in zip(m.split(40), t.split(40), g.split(40))])
        a, b, c = say(goal), say(other), say(goal, since=64)
        full, things, layout = (z.any[m, t, goal + 6 * k] for k in range(3))
        logp = a.log_softmax(-1).gather(1, full.clamp(max=5)[:, None])[:, 0]
        out.append(torch.stack([m, t, goal, z.seen[m, t, goal], full, things, layout, z.any[m, t, other], z.seen[m, t, other], a.argmax(-1), b.argmax(-1), c.argmax(-1), logp], 1).float().cpu())
        if t0 % 60 == 1 and t0 > 100 and net.arm in ("name", "experience", "parts", "every"):
            for part in m[:, None].chunk(6):
                i = part[:, 0]
                for kept, asked in ((looks, goal), (swapped, other)):
                    _, seen, where, ok, (f, cell) = Q.run(net, z, i, t[i], asked[i], every=True, look=True)
                    on, first, second = z.on[i[:, None], f, cell].long(), goal[i, None], other[i, None]
                    recent = (on == first + 1) & (t[i, None] - f < 64)
                    use = (z.seen[i, t[i], goal[i]] == 1) & (z.seen[i, t[i], other[i]] == 1) & ~recent.any(1)    # both things noticed before, the first not in the last 64 steps
                    far = where[..., :2].norm(dim=-1)
                    facts = torch.stack([ok.float(), (on == first + 1).float(), (on == second + 1).float(), (on > 0).float(), far, where[..., 0], where[..., 1],
                                         where[..., 4], where[..., 2], (far < 4).float()], -1)
                    kept.append(torch.stack([torch.einsum("bhme,bef->bhmf", w[..., 1:], facts) for w in seen], 1)[use].cpu())   # [decisions, rounds, heads, tokens, facts]
                even.append(((facts * ok[..., None]).sum(1) / ok.sum(1, keepdim=True))[use].cpu())       # the same facts, had it looked at every patch equally
    return torch.cat(out).numpy(), looks, swapped, even


def table(x):
    m, t, goal, seen, full, things, layout, new, seen_new, a, b, c, logp = x.T
    ok, known = full < 6, seen == 1
    sets = dict(zip(KINDS, (ok & known & (things != full) & (things < 6), ok & known & (layout != full) & (layout < 6), ok & known & (things == full) & (layout == full), ok & ~known)))
    boot = np.random.default_rng(0).integers(120, size=(2000, 120))

    def share(hit, on):
        n, s = np.bincount(m[on].astype(int), minlength=120), np.bincount(m[on].astype(int), hit[on] * 1., minlength=120)
        lo, hi = np.percentile(s[boot].sum(1) / n[boot].sum(1), [2.5, 97.5])
        return f"{100 * s.sum() / n.sum():5.1f} [{100 * lo:.0f}, {100 * hi:.0f}]"
    print(f"  {'':18s} {'decisions':>9s} {'like the full teacher':>22s} {'like the forgetful one':>23s} {'memory cut to 64 steps':>23s}")
    for k, on in sets.items():
        print(f"  {k:18s} {on.sum():9.0f} {share(a == full, on):>22s} {share(a == (things if 'thing' in k else layout), on) if 'needs' in k else '':>23s} {share(c == full, on):>23s}")
    swap = sets["needs the thing"] & (seen_new == 1) & (new < 6) & (new != full)
    print(f"  the same moments, asked for another thing it has noticed ({swap.sum():.0f}): goes for the new one {share(b == new, swap)}, still for the first {share(b == full, swap)}")
    print(f"  nats per command {-logp[ok].mean():.3f}")


if __name__ == "__main__":
    z = Q.Mazes("judge")
    for name in sys.argv[1:]:
        ck = torch.load(Q.OUT / f"{name}.pt")
        net = Q.Motor(ck["arm"]).to(Q.DEV).eval()
        net.load_state_dict(ck["model"])
        x, looks, swapped, even = rows(net, z)
        print(name, "trained to", round(ck["log"][-1][1], 3))
        table(x)
        np.savez(Q.OUT / f"{name}-judge.npz", rows=x, **({"asked": torch.cat(looks).numpy(), "swapped": torch.cat(swapped).numpy(), "even": torch.cat(even).numpy()} if looks else {}))
