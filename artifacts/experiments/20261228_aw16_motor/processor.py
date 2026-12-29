"""The card's two kernels by their formulas, so that all of AW1.6 runs on the processor (test_aw16.py): Mamba's recurrence (Codex, 20261223_writer_review/cpu.py) and the denoiser's asking of its
memory (asking.Recall), with its gradient. Slow, and in 32 bits throughout, so that what must be equal can be held to be equal.

    import processor        # before anything is computed: it puts them in the package's place
"""
import inspect, types

from aw16 import HERE, M, MO, sys, torch
import torch.nn.functional as F

sys.path.append(str(HERE.parent / "20261223_writer_review"))
from cpu import cpu


def mamba():
    """Codex's recurrence without its imitation of the kernel's rounding, and with a small cancellation written so that nothing of a later input leaks into an earlier output."""
    text = inspect.getsource(cpu)
    for old, new in ((".bfloat16().float()", ".float()"), ("(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))")):
        assert old in text
        text = text.replace(old, new)
    space = dict(cpu.__globals__)
    exec(text, space)
    return space["cpu"]


def recall(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
    """asking.Recall, written out: each asking cell weighs the sightings of its own spot, beside "nothing", and is told what they hold, how their views lie, 1 and their log age."""
    (Q, H, P), T, src = count.shape, key.shape[1], src.long()
    S, i = Q // len(where), torch.arange(Q).repeat_interleave(spans[:, 1].long())
    row, cell, frame = src // S, src % S, i // S
    k, m, v = key[src].float(), kin[row].float(), val[src].float()
    if new:                                                              # the chunk's own rows are attached: what they are owed goes back to them
        n = new[0].shape[1]
        col = frame % length - (length - n)
        at = row - where[frame] + col
        own = ((at >= 0) & (at < n) & (col >= 0)).nonzero()[:, 0]
        a, b = (frame // length)[own], at[own]
        k, m, v = (x.index_put((own,), z.float()) for x, z in ((k, new[0][a, b, cell[own]]), (m, new[1][a, b]), (v, new[2][a, b, cell[own]])))
    age = (where[frame] - row).clamp(min=1).float().log()
    newest = torch.full((Q,), torch.inf).scatter_reduce(0, i, age, "amin")
    way = pair[cell, i % S] if pair.ndim == 3 else pair
    said = F.pad(torch.cat([way.float(), torch.ones(len(i), 1), age[:, None]], 1), (0, lie.shape[2] - way.shape[1] - 2))
    like = lambda a, b, parts: (a * b).unflatten(-1, (parts, -1)).sum(-1)
    z = (torch.cat([like(y[i, :T].float(), k, nt), like(y[i, T:].float(), m, P - nt)], 1)[:, None] * count[i]).sum(-1) + (lie[i] * said[:, None]).sum(-1)
    z = z - (age - newest[i])[:, None] * fresh[i] + quality[row][:, None]
    top = none.detach().float().scatter_reduce(0, i[:, None].expand_as(z), z.detach(), "amax")
    w, zero = (z - top[i]).exp(), torch.zeros(Q, H)
    whole = (none - top).exp() + zero.index_add(0, i, w)
    added = lambda x: torch.zeros(Q, H, x.shape[1]).index_add(0, i, w[..., None] * x[:, None]) / whole[..., None]
    return added(v), added(said)


class Unrounded(types.ModuleType):
    """torch, for the motor alone: where it writes its memories in 16 bits, as the card's autocast wants them, here it keeps all 32."""
    bfloat16 = torch.float32

    def __getattr__(self, name):
        return getattr(torch, name)


M.FunctionalMamba3.forward = mamba()
torch.random.fork_rng = lambda *_, fork=torch.random.fork_rng, **__: fork(devices=[])                                 # (there is no card's generator to spare)
M.AS.Recall.apply = staticmethod(recall)
MO.torch = Unrounded("torch")
