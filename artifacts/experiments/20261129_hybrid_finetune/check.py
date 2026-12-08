"""Dense ridge reference for the compiled hybrid value path."""

import json
from types import SimpleNamespace

import torch

from .ridge import Geometry, Values
from .train import HERE, T3


def main():
    dev = T3.DEV
    shape = SimpleNamespace(Nh=64, nW=4, eps2=1.e-4)
    B, L, K, C = 2, 14, shape.nW, 16
    gen = torch.Generator(device=dev).manual_seed(291126)
    dense = torch.rand(6, K, shape.Nh, device=dev, generator=gen)
    weights, ids = dense.topk(5, -1)
    dense = torch.zeros_like(dense).scatter_(-1, ids, weights).double()
    index = torch.tensor([[0, 0, 0, 1, 1, 0, 0, 5, 5, 3, 3, 3, 1, 1],
                          [1, 1, 2, 3, 3, 3, 3, 2, 2, 1, 1, 5, 4, 4]], device=dev)
    query = index.roll(-2, 1)
    pos = torch.stack((index, torch.zeros_like(index)), -1)
    t = torch.arange(L, device=dev).expand(B, -1)
    reset = (t == torch.tensor([7, 10], device=dev)[:, None]) | (t == 0)
    uid = reset.cumsum(1)
    valid = (t != 0) | (torch.arange(B, device=dev) == 1)[:, None]
    # The first real observation on an initially padded lane starts an occurrence.
    reset[:, 1:] |= valid[:, 1:] & ~valid[:, :-1]
    wrote = (t != 0) & ~reset & valid
    eye = torch.eye(shape.Nh, device=dev, dtype=torch.float64).expand(B, -1, -1).contiguous()
    initial = {'P': eye / shape.eps2, 'uid': torch.full((B,), -1, device=dev, dtype=torch.long),
               'mapping': torch.full((B, shape.Nh), -1, device=dev, dtype=torch.long),
               'n_features': torch.zeros(B, device=dev, dtype=torch.long)}
    a = eye * shape.eps2
    rhs = torch.zeros(B, shape.Nh, C, device=dev, dtype=torch.float64)
    v = torch.randn(B, L, K, C, device=dev, generator=gen).requires_grad_()
    ref = []
    for step in range(L):
        rr = reset[:, step, None, None]
        h = dense[index[:, step]] * wrote[:, step, None, None]
        a = torch.where(rr, eye * shape.eps2, a) + h.mT @ h
        rhs = torch.where(rr, 0, rhs) + h.mT @ v[:, step].double()
        w_ref = torch.linalg.solve(a, rhs)
        ref.append(dense[query[:, step]] @ w_ref * valid[:, step, None, None])
    expected = torch.stack(ref, 1).float()
    scan, final = Geometry(shape, initial, inplace=False).compile(pos, ids, weights, index, query, wrote, uid, valid, valid)
    actual, carried = Values.apply(v, torch.zeros(B, shape.Nh, C, device=dev), scan)
    noise = torch.randn(actual.shape, device=dev, generator=gen)
    actual_grad, = torch.autograd.grad((actual * noise).sum(), v)
    expected_grad, = torch.autograd.grad((expected * noise).sum(), v)
    w_reordered = torch.zeros_like(carried)
    for b in range(B):
        old = (final['mapping'][b] >= 0).nonzero(as_tuple=True)[0]
        w_reordered[b, old] = carried[b, final['mapping'][b, old]]
    def rel(a, b):
        return float(((a - b).norm() / b.norm()).detach())
    metrics = {'read_rel': rel(actual, expected), 'gradient_rel': rel(actual_grad, expected_grad),
               'carry_rel': rel(w_reordered, w_ref.float())}
    assert max(metrics.values()) < 3e-4, metrics
    (HERE / 'check.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(metrics, flush=True)


if __name__ == '__main__':
    main()
