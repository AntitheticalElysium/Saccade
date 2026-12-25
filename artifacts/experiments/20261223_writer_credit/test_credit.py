"""Chunks with far credit give the writer the gradient of one long pass, exactly, with its weights changing from chunk to chunk as training changes them;
and the past recomputed from what is kept is the memory the agent holds. Worlds of several lives, starting and ending anywhere.
    python test_credit.py  # CPU, from the repository root"""
import os, sys

import torch
import yaml

sys.path.insert(0, os.getcwd())
from saccade import model as M

from credit import Past, forward, write


def run(seed, cuts, drift, B=3, T=160, W=32):
    torch.manual_seed(seed)
    cfg = yaml.safe_load(open("saccade/m0.yaml"))
    a = M.Association(W, cfg).double()
    for q in a.parameters():
        q.data.add_(0.3 * torch.randn_like(q))                           # the read opens at zero: move it off
    x, y = torch.randn(B, 2 * T, W).half().double(), torch.randn(B, 2 * T, W).double()   # exactly what a half can keep
    first, fresh = torch.rand(B, T) < 0.03, torch.zeros(B, T, dtype=torch.bool)
    fresh |= first & (torch.rand(B, T) < 0.35)
    first[0], fresh[0] = False, False                                    # one stream in one life throughout
    double = lambda c: M.AssociationCarry(*(getattr(c, f).double() for f in ("base", "pending", "key")))
    keep = torch.Tensor.float
    torch.Tensor.float = torch.Tensor.double                             # the association works in fp32: here in fp64
    try:
        weights = [{n: p.detach().clone() for n, p in a.named_parameters()}]
        for _ in cuts[2:]:                                               # what each chunk's optimizer step leaves
            weights.append({n: p + drift * p.std() * torch.randn_like(p) for n, p in weights[-1].items()})
        lo, hi = cuts[-2], cuts[-1]                                      # the lesson: only the last chunk's error
        leaves = [{n: p.clone().requires_grad_() for n, p in w.items()} for w in weights]          # truth: every write by its own weights, one graph
        k, v = (torch.cat(z, 1) for z in zip(*(write(x[:, 2 * s:2 * e].unflatten(1, (-1, 2)), w) for s, e, w in zip(cuts, cuts[1:], leaves))))
        table = a.scan(double(a.initial(B, "cpu")), k, v, first, fresh)[0]
        whole = lambda out: ((out - y[:, 2 * lo:2 * hi]).square() * (1 + torch.arange(2 * (hi - lo))[None, :, None] % 3)).sum()
        a.scan = lambda c, *_: (table[:, lo:hi], c)                      # the last chunk's read, of that table, with the last weights
        whole(torch.func.functional_call(a, leaves[-1], (x[:, 2 * lo:2 * hi], None))[0]).backward()
        del a.scan
        truth = {n: sum(w[n].grad for w in leaves if w[n].grad is not None) for n in leaves[0]}
        past, carry, rows = Past(B, T, W, a.lag, "cpu"), double(a.initial(B, "cpu")), list(range(B))
        for u, (s, e) in enumerate(zip(cuts, cuts[1:])):
            a.load_state_dict(weights[u])
            c = M.AssociationCarry(*(getattr(carry, f).detach().requires_grad_() for f in ("base", "pending", "key")))
            out, carry = a(x[:, 2 * s:2 * e], c, first[:, s:e], fresh[:, s:e])
            if e == hi:
                whole(out).backward()
                near = {n: q.grad.clone() for n, q in a.named_parameters()}
                k, v = torch.zeros(B, T, c.base.shape[1]).double(), torch.zeros(B, T, c.base.shape[2]).double()
                for q, w in past.weights.items():                        # what is kept gives back the agent's memory
                    m = past.by == q
                    k[m], v[m] = write(past.x[m].double(), w)
                back = torch.stack([(torch.cat([0 * k[b, :1], k[b, :-1]])[:past.read[b]] * past.row[b, :past.read[b], None]).T @ v[b, :past.read[b]] for b in rows])
                memory = float((back - c.base.detach()).abs().max() / c.base.detach().abs().max())
                past.teach(rows, a, c.base.grad, c.pending.grad, c.key.grad)
            past.add(rows, x[:, 2 * s:2 * e], first[:, s:e], fresh[:, s:e], a, u)
    finally:
        torch.Tensor.float = keep
    err = lambda g: {n: float((g[n] - t).norm() / t.norm().clamp_min(1e-30)) for n, t in truth.items()}
    return memory, err(near), err({n: q.grad for n, q in a.named_parameters()})


if __name__ == "__main__":
    for seed in range(12):
        for drift in (0., 0.1):                                          # fixed weights; then a tenth of their spread per step, far more than training
            memory, near, far = run(seed, ((0, 96, 160), (0, 40, 100, 160), (0, 5, 12, 160), (0, 20, 40, 60, 80, 100, 120, 140, 160))[seed % 4], drift)
            w = max(near[n] for n in far if n.startswith(("key", "value", "norm")))
            print(f"seed {seed}, weights {'changing' if drift else 'fixed'}: memory recomputed to {memory:.0e}; writer's gradient off by {w:.0%} without far credit, {max(far.values()):.0e} with")
            assert memory < 1e-12 and max(far.values()) < 1e-9
    print("exact, with fixed and with changing weights")
