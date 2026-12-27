"""Full differentiable CPU support for a small staged AP1.6 test, including fresh writes."""

import sys
import inspect
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F

import data_view as DV

STAGED = DV.HOME.parent / "20261227_ap16_mazes"
sys.path[:0] = [str(STAGED), str(DV.HOME.parent / "20261223_writer_review")]
import base as B  # noqa: F401, E402
from base import M, AS, TR  # noqa: F401, E402

assert M.__file__ == str(STAGED / "arm/maze/saccade/model.py")


def analytic(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
    """Small cases only. Literal equations of the staged multi-head address.
    Use the newly written values with the exact storage dtype so the gradient can reach the writer.
    """
    assert key.device.type == "cpu" and pair.ndim == 2
    Q, H, P = count.shape
    cells = Q // len(where)
    feature, w = pair.shape[-1], lie.shape[-1]
    if new:
        k1, m1, v1 = new
        size, times, slots = k1.shape[:3]
        rows = where.reshape(size, length)[:, -times:].flatten().long()
        at = (rows[:, None] * slots + torch.arange(slots)[None]).flatten()
        for a, b, s in ((key, k1, at), (kin, m1, rows), (val, v1, at)):
            torch.testing.assert_close(a[s], b.reshape(len(s), -1).to(a.dtype), rtol=0, atol=0)
        key = key.index_copy(0, at, k1.flatten(0, 2).to(key.dtype))
        kin = kin.index_copy(0, rows, m1.flatten(0, 1).to(kin.dtype))
        val = val.index_copy(0, at, v1.flatten(0, 2).to(val.dtype))
    n = spans[:, 1].long()
    idx = torch.arange(Q).repeat_interleave(n)
    k = spans[:, 0].long()[idx] + torch.arange(len(idx)) - (n.cumsum(0) - n)[idx]
    v = src.long()[k]
    row = v // cells
    mem = pair[k].float()
    diff = (where[idx // cells] - row).float().clamp(min=1).log()
    soon = torch.full((Q,), torch.inf).scatter_reduce(0, idx, diff, "amin")
    a = key.shape[-1]
    n1 = (y[idx, :a] * key[v].float()).view(len(idx), nt, a // nt).sum(-1)
    n2 = (y[idx, a:] * kin[row].float()).view(len(idx), P - nt, kin.shape[-1] // (P - nt)).sum(-1)
    sim = torch.cat((n1, n2), 1)
    z = (sim[:, None] * count[idx]).sum(-1) + (mem[:, None] * lie[idx, :, :feature]).sum(-1)
    z = z - (diff - soon[idx])[:, None] * fresh[idx] + quality[row, None]
    ar = idx[:, None].expand_as(z)
    peak = none.detach().float().scatter_reduce(0, ar, z.detach().float(), "amax")
    p = (z - peak[idx]).exp()
    den = (none.float() - peak).exp().index_add(0, idx, p)
    p = p / den[idx]
    x = torch.cat(
        [
            val[v].float(),
            F.pad(torch.cat([mem, torch.ones(len(idx), 1), diff[:, None]], 1), (0, w - feature - 2)),
        ],
        1,
    )
    got = z.new_zeros(Q, H, x.shape[-1]).index_add(0, idx, p[..., None] * x[:, None])
    return got[..., : val.shape[-1]], got[..., val.shape[-1] :]


@contextmanager
def slow():
    from cpu import cpu

    src = inspect.getsource(cpu)
    old = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
    assert src.count(old) == 1
    ns = dict(cpu.__globals__)
    exec(src.replace(old, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), ns)
    with (
        patch.object(M.FunctionalMamba3, "forward", ns["cpu"]),
        patch.object(AS.Recall, "apply", staticmethod(analytic)),
    ):
        yield
