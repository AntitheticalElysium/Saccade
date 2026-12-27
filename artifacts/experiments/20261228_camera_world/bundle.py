"""Prepare the periphery and local optical supervision once per chunk.
No context transition, optical ray, loss or frame is omitted. The original
per-64 means are preserved when resets land inside a block.
"""

import contextlib
from unittest.mock import patch
import torch
import triton
import triton.language as tl
import local
import chronology
from view_model import error


@triton.jit
def _cell(X, Y, COUNT, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    q = i % 27
    r = i // 27 % 27
    c = i // 729 % 3
    f = i // (729 * 3)
    z = f * 63 * 63 * 3 + ((r // 3) * 7 + 2 * (r % 3)) * 63 * 3 + ((q // 3) * 7 + 2 * (q % 3)) * 3 + c
    total = tl.full((B,), 0, tl.int32)
    for j in tl.static_range(9):
        total += tl.load(X + z + 3 * (63 * (j // 3) + (j % 3)), i < COUNT, 0).to(tl.int32)
    # Nine integer samples, so there are no exact half-way cases.
    tl.store(Y + i, ((total + 4) // 9).to(tl.float32), i < COUNT)


def pack(frame):
    assert frame.dtype == torch.uint8 and frame.shape[-3:] == (63, 63, 3)
    x = frame.contiguous()
    out = x.new_empty((*frame.shape[:-3], 3, 27, 27), dtype=torch.float32)
    _cell[(triton.cdiv(out.numel(), 256),)](x, out, out.numel(), 256)
    return out


def optical(net, tape, step, skip_loss=False):
    n, t = step.shape[:2]
    assert t % 64 == 0
    rgb = pack(tape["frames"][:, local.PRE - 1 :]) / 255
    depth = net.dnn(rgb.flatten(0, 1)).reshape(n, t + 1, 27, 27)
    sampled = depth[:, 1:, 1::3, 1::3].detach().flatten(2)
    if skip_loss:
        return sampled, depth.new_zeros((t // 64,))
    q = local.PRE
    ok = (~tape["first"][:, q:]) & tape["valid"][:, q:] & tape["valid"][:, q - 1 : -1]
    a = torch.stack((rgb[:, :-1], rgb[:, 1:]), 2).flatten(0, 2)
    b = torch.stack((rgb[:, 1:], rgb[:, :-1]), 2).flatten(0, 2)
    ranges = torch.stack((depth[:, :-1], depth[:, 1:]), 2).flatten(0, 2)
    u = torch.stack((local.O.inverse(step), step), 2).flatten(0, 2)
    warped, vis = local.O.warp(b, ranges, u)
    costs = error(a, warped, vis)
    log = ranges.log()
    for dim in (-2, -1):
        colour = a.diff(dim=dim).abs().mean(1)
        s = (log.diff(dim=dim).abs() * (-8 * colour).exp()).mean((-1, -2))
        costs = costs + 0.035 * s
    loss = costs.reshape(n, t // 64, 64, 2).mean(-1)
    legal = ok.reshape(n, t // 64, 64)
    return sampled, (loss * legal).sum((0, 2)) / legal.sum((0, 2)).clamp(min=1)


def whole(init, start, skip_loss):
    def begin(self, model, tape, h, step, *a, **kw):
        for k, v in tape.items():
            if not isinstance(v, torch.Tensor):
                tape[k] = torch.as_tensor(v, device=step.device)
        init(self, model, tape, h, step, *a, **kw)
        self.ranges, self.photo = optical(model.sensor, tape, step, skip_loss)

    def at(self):
        j = len(self.blocks)

        def local_views(*a):
            return self.ranges[:, j * 64 : (j + 1) * 64], self.photo[j]

        with patch.object(self.model.sensor, "observe", local_views):
            return start(self)

    return begin, at


@contextlib.contextmanager
def use(skip_loss=False):
    cls = chronology.Publication
    init, start = whole(cls.__init__, cls.start, skip_loss)
    with patch.object(cls, "__init__", init), patch.object(cls, "start", start):
        yield
