"""recall.py's kernels against the same in plain PyTorch, in full precision: what is told, and every gradient.

    PYTHONPATH=.:../20261222_maze_3d python -P -m pytest -q -c /dev/null --rootdir . test_recall.py
"""
import math

import pytest
import torch
import torch.nn.functional as F

import recall as R

DEV = "cuda"


def plain(idx, table, geometry, weights, rounds):
    """rounds: [(q, empty)] -> what each round is told."""
    point, pose, now, wave = geometry
    w1, b1, w2, b2, gain, shift, wk, wv = weights
    at = idx.clamp(min=0).long()
    here = (point[at][..., :3] - pose[:, None, 9:]) @ pose[:, :9].view(-1, 3, 3).transpose(1, 2)
    angle = (here[..., None] * wave).flatten(-2)
    x = torch.cat([angle.sin(), angle.cos(), here / 10, point[at][..., 3:].clamp(min=.05).log(), ((now[:, None] - at // R.S).clamp(min=0) + 1.).log()[..., None]], -1)
    e = F.layer_norm(table[at][..., :R.C] + F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2), (R.C,), gain, shift)
    heads = lambda z: z.unflatten(-1, (-1, R.D)).transpose(1, 2)
    k, v = heads(F.linear(e, wk)), heads(F.linear(e, wv))
    k = torch.cat([k, table[at][:, None, :, R.C:].expand(-1, k.shape[1], -1, -1)], -1)
    out = []
    for q, empty in rounds:
        z = (q @ k.transpose(-1, -2)).masked_fill(idx[:, None, None] < 0, -torch.inf)
        out.append(torch.cat([empty[..., None], z], -1).softmax(-1)[..., 1:] @ v)
    return out


def case(frames, n, rows, seed, sharp):
    g = torch.Generator(DEV).manual_seed(seed)
    rand = lambda *s: torch.randn(s, device=DEV, generator=g)
    idx = torch.randint(-rows * 8, rows * R.S, (frames, n), device=DEV, generator=g).clamp(min=-1).int()                       # a tenth or so are shut out
    axes = torch.linalg.qr(rand(frames, 3, 3))[0].flatten(1)
    point = torch.cat([rand(rows * R.S, 3) * 12, rand(rows * R.S, 1).abs() * 20], 1)
    geometry = point, torch.cat([axes, rand(frames, 3) * 5], 1), torch.randint(rows // 2, 2 * rows, (frames,), device=DEV, generator=g).int(), \
        2 * math.pi / torch.tensor([1.5, 3, 6, 12, 24, 48], device=DEV)
    linear = lambda o, i: rand(o, i) / i ** .5
    weights = [linear(R.C, 41), rand(R.C) * .3, linear(R.C, R.C), rand(R.C) * .3, 1 + .2 * rand(R.C), .1 * rand(R.C), linear(4 * R.D, R.C), linear(4 * R.D, R.C)]
    rounds = [(rand(frames, 4, 16, R.D + R.A) * sharp, rand(frames, 4, 16) * 2) for _ in range(4)]
    return idx, rand(rows * R.S, R.ROW), geometry, weights, rounds, [rand(frames, 4, 16, R.D) for _ in range(4)]


def off(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


@pytest.mark.parametrize("frames,n,rows,sharp,small", [(6, 5120, 300, .2, 1.), (300, 77, 5, 1., 1.), (5, 641, 40, .6, 1e-9), (2, 1, 1, .5, 1.), (300, 640, 40, .5, 1e-9)])
def test_kernels_are_the_plain_computation(frames, n, rows, sharp, small):
    """small: gradients as small as a long batch's; frames: few of them share their memories out over several programs."""
    idx, table, geometry, weights, rounds, want = case(frames, n, rows, 0, sharp)
    want, rounds = [w * small for w in want], rounds[:4 if n > 77 else 3]                      # (three rounds: 48 questions, filled up to 64 for the way back)
    for t in (table, *weights, *(z for r in rounds for z in r)):
        t.requires_grad_()
    a = plain(idx, table, geometry, weights, rounds)
    ga = torch.autograd.grad(sum((o * w).sum() for o, w in zip(a, want)), leaves := [table, *weights, *(z for r in rounds for z in r)])
    mem = R.Memories(idx, geometry)
    token = R.Write.apply(mem, table, *weights)
    b = [R.Ask.apply(token, mem, q, e) for q, e in rounds]
    gb = torch.autograd.grad(sum((o * w).sum() for o, w in zip(b, want)), leaves)
    names = ["table", "w1", "b1", "w2", "b2", "gain", "shift", "wk", "wv"] + [f"{k}{i}" for i in range(len(rounds)) for k in ("question", "empty")]
    told = max(off(y, x) for x, y in zip(a, b))
    ga = [ga[0] * (torch.arange(R.ROW, device=DEV) // 16 != R.C // 16), *ga[1:]]                                                # (a look is given, not learned)
    errors = {k: off(y, x) for k, x, y in zip(names, ga, gb)}
    print(told, errors)
    assert told < 0.01 and max(errors.values()) < 0.02, (told, errors)
    assert not mem.tape and mem.key is None
