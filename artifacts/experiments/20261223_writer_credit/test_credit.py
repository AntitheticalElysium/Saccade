"""Two or three chunks with far credit give the writer the gradient of one long chunk, exactly; and the past recomputed from what is kept is the
memory the agent holds. Worlds of several lives, starting and ending anywhere. The read is empty.py's: in fp64 the canonical one leaves
rounding noise where the memory is empty (up to 5% here, under 0.1% in real training).        python test_credit.py  # CPU, from the repository root"""
import os, sys

import torch
import yaml

sys.path.insert(0, os.getcwd())
from saccade import model as M

from credit import Past
from empty import fixed


def run(seed, cuts, B=3, T=160, W=32):
    torch.manual_seed(seed)
    cfg = yaml.safe_load(open("saccade/m0.yaml"))
    a = M.Association(W, cfg).double()
    M.Association.forward = fixed
    for q in a.parameters():
        q.data.add_(0.3 * torch.randn_like(q))                           # the read opens at zero: move it off
    x, y = torch.randn(B, 2 * T, W).half().double(), torch.randn(B, 2 * T, W).double()   # exactly what a half can keep
    first, fresh = torch.rand(B, T) < 0.03, torch.zeros(B, T, dtype=torch.bool)
    fresh |= first & (torch.rand(B, T) < 0.35)
    first[0], fresh[0] = False, False                                    # one stream in one life throughout
    double = lambda c: M.AssociationCarry(*(getattr(c, f).double() for f in ("base", "pending", "key")))
    whole = lambda c, s: a(x[:, 2 * s.start:2 * s.stop], c, first[:, s], fresh[:, s])
    M.Tensor.float, keep = torch.Tensor.double, torch.Tensor.float       # the association works in fp32: here in fp64
    try:
        weight = torch.rand(B, 2 * T, 1).double()
        last = slice(cuts[-2], cuts[-1])                                 # the lesson: only the last chunk's error
        out, _ = whole(double(a.initial(B, "cpu")), slice(0, T))
        s = slice(2 * last.start, 2 * last.stop)
        ((out[:, s] - y[:, s]).square() * weight[:, s]).sum().backward()
        names = [n for n, _ in a.named_parameters()]
        truth = [q.grad.clone() for q in a.parameters()]
        a.zero_grad()
        past, carry, rows, near = Past(B, T, W, a.lag, "cpu"), double(a.initial(B, "cpu")), list(range(B)), None
        for lo, hi in zip(cuts, cuts[1:]):
            c = M.AssociationCarry(*(getattr(carry, f).detach().requires_grad_() for f in ("base", "pending", "key")))
            out, carry = whole(c, slice(lo, hi))
            if hi == cuts[-1]:
                s = slice(2 * lo, 2 * hi)
                ((out - y[:, s]).square() * weight[:, s]).sum().backward()
                near = [q.grad.clone() for q in a.parameters()]
                n = past.n                                               # what is kept gives back the agent's memory
                k, v = a.key(a.norm(past.x[:, :, 1].double())).softmax(-1), a.value(past.x[:, :, 0].double()).softmax(-1)
                back = torch.stack([(torch.cat([0 * k[b, :1], k[b, :-1]])[:past.read[b]] * past.row[b, :past.read[b], None]).T @ v[b, :past.read[b]] for b in rows])
                memory = float((back - c.base).detach().abs().max() / c.base.abs().max())
                past.teach(rows, a, c.base.grad, c.pending.grad, c.key.grad)
            past.add(rows, x[:, 2 * lo:2 * hi], first[:, lo:hi], fresh[:, lo:hi])
    finally:
        torch.Tensor.float = keep
    err = lambda g: {n: float((q - t).norm() / t.norm().clamp_min(1e-30)) for n, q, t in zip(names, g, truth)}
    return memory, err(near), err([q.grad for q in a.parameters()])


if __name__ == "__main__":
    for seed in range(12):
        memory, near, far = run(seed, ((0, 96, 160), (0, 40, 100, 160), (0, 5, 12, 160))[seed % 3])
        w = [n for n in far if n.startswith(("key", "value", "norm"))]
        print(f"seed {seed}: memory recomputed to {memory:.1e}; writer's gradient against one long chunk: off by {max(near[n] for n in w):.0%} without far credit, {max(far.values()):.1e} with")
        assert memory < 1e-12 and max(far.values()) < 1e-9
    print("exact")
