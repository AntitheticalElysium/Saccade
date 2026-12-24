"""Codex's test: a blended answer can point metres away from the thing though the best match is right. Where does the learned question's own blended answer point?

    python place.py ARM-SEED      # moments where the thing was noticed before and hasn't been in view for 64 steps; the question with most attention on the thing, chosen on half
                                  # of the mazes and read on the other half"""
import sys

import torch

import motor as Q

z, name = Q.Mazes("judge"), sys.argv[1]
ck = torch.load(Q.OUT / f"{name}.pt")
net = Q.Motor(ck["arm"]).to(Q.DEV).eval()
net.load_state_dict(ck["model"])
rows = []
with torch.no_grad():
    for t0 in range(105, 1000, 40):
        for m in torch.arange(120, device=Q.DEV).split(20):
            t, goal = torch.full_like(m, t0), torch.randint(6, m.shape, device=Q.DEV, generator=torch.Generator(Q.DEV).manual_seed(t0 + int(m[0])))
            _, seen, where, ok, (f, cell) = Q.run(net, z, m, t, goal, every=True, look=True)
            on = z.on[m[:, None], f, cell].long() == goal[:, None] + 1
            use = (z.seen[m, t, goal] == 1) & ~(on & (t[:, None] - f < 64)).any(1)
            true = z.turn(m, t, z.objects[m, goal][:, None])[:, 0]
            w = torch.stack(seen, 1)[..., 1:]                            # [mazes, rounds, heads, tokens, patches]
            mass = w.sum(-1)
            place = torch.einsum("brhme,bed->brhmd", w, where[..., :2]) / mass.clamp(min=1e-9)[..., None]
            share = torch.einsum("brhme,be->brhm", w, (on & ok).float())
            gap = (place - true[:, None, None, None]).norm(dim=-1)
            rows += [(int(a), s, g, k, d) for a, s, g, k, d in zip(m[use], share[use].cpu(), gap[use].cpu(), mass[use].cpu(), true[use].norm(dim=-1).cpu())]
maze = torch.tensor([r[0] for r in rows])
share, gap, mass, far = (torch.stack([r[i] for r in rows]) for i in range(1, 5))
half = maze % 2 == 0
best = int(share[half].mean(0).flatten().argmax())
s, g, k, far = share[~half].flatten(1)[:, best], gap[~half].flatten(1)[:, best], mass[~half].flatten(1)[:, best], far[~half]
r, h, q = best // 32, best % 32 // 8, best % 8
print(f"{name}: round {r + 1}, head {h + 1}, token {q + 1}; {len(s)} moments, the thing {far.median():.1f} m away (median)")
print(f"  its attention on the thing: mean {100 * s.mean():.0f}%, more than half of it in {100 * (s > .5).float().mean():.0f}% of the moments")
print(f"  its blended answer points {g.median():.2f} m from the thing (median); within 1 m in {100 * (g < 1).float().mean():.0f}%, within 2 m in {100 * (g < 2).float().mean():.0f}%; worst tenth beyond {g.quantile(.9):.1f} m")
