"""Far credit for Mamba's writer (PLAN.md, 2). The association's table is a sum over past writes, carried between chunks as a plain tensor. Its
gradient at a chunk's start is therefore the lesson of every earlier write of that world, and one product over what those writes were computed from
passes it on, each through the weights it was written with (Codex, 20261223_writer_review: today's weights are off by 22% at a rate of 1e-3). What
the agent stores and reads does not change. Memformer (Wu et al., arXiv 2010.06891, 3.5) recomputes old writes in the backward pass step by step,
because its memory is recurrent; a sum needs a single step."""
import math

import torch
import torch.nn.functional as F

from saccade import model as M

WRITER = ("norm.", "key.", "value.")


def forward(self, x, c, first=None, fresh=None):
    """Association.forward, but an empty memory sends no gradient: there the canonical read divides by its floor of 1e-10, and its huge gradient
    cancels itself, to under 0.1% on CUDA (empty.py) and not at all on a CPU (Codex, the same review). Same forward. Used by both arms."""
    with torch.autocast(x.device.type, enabled=False):
        p, a = x[:, ::2].float(), x[:, 1::2].float()
        h = self.norm(p)
        table, c = self.scan(c, self.key(self.norm(a)).softmax(-1), self.value(p).softmax(-1), first, fresh)
        r = (table * self.query(h).softmax(-1)[..., None]).sum(2)
        n = r.sum(-1, keepdim=True)
        r = torch.where(n > 1e-10, r / n.clamp_min(1e-10), 0.)
        p = p + self.read(torch.cat([h, math.sqrt(r.shape[-1]) * ((r + 1e-9).sqrt() - math.sqrt(1e-9))], -1))
        return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype), c


M.Association.forward = forward


def write(x, w):
    """States (percept t, command t) [.., 2, W] -> the address of command t and the value of percept t, under the weights w."""
    half = lambda z, norm, to: F.linear(F.layer_norm(z, z.shape[-1:], w[norm + ".weight"], w[norm + ".bias"]), w[to + ".weight"], w[to + ".bias"]).softmax(-1)
    return half(x[..., 1, :], "norm", "key"), half(x[..., 0, :], "value.0", "value.1")


class Past:
    """Per stream, the layer-3 states (percept t, command t) of every frame of its present world, as they were when written, and by which weights."""

    def __init__(self, streams, room, width, lag, device):
        self.x = torch.zeros(streams, room, 2, width, dtype=torch.float16, device=device)
        self.row = torch.zeros(streams, room, dtype=torch.bool, device=device)   # the frame completes a transition (it starts no life)
        self.by, self.weights = torch.zeros(streams, room, dtype=torch.long, device=device), {}   # the update that wrote it; its weights
        self.n, self.read, self.lag = [0] * streams, [0] * streams, lag          # frames kept; of them, readable when the next chunk starts

    def add(self, rows, x, first, fresh, association, update):
        """A chunk's states x [B, 2 T, W]; first / fresh [B, T]: the frames that start a life / a world. Before the optimizer's step."""
        if update not in self.weights:
            self.weights[update] = {n: p.detach().clone() for n, p in association.named_parameters() if n.startswith(WRITER)}
        x = x.detach().unflatten(1, (-1, 2)).to(self.x.dtype)
        for b, s in enumerate(rows):
            new = fresh[b].nonzero()[:, 0].tolist()
            start, at = (new[-1], 0) if new else (0, self.n[s])          # a new world forgets the last one
            n = at + x.shape[1] - start
            self.x[s, at:n], self.row[s, at:n], self.by[s, at:n] = x[b, start:], ~first[b, start:], update
            lives = [at + t - start for t in first[b].nonzero()[:, 0].tolist() if t >= start]
            self.read[s] = max(n - self.lag, lives[-1] if lives else 0 if new else self.read[s])  # Association.scan: a row is readable
            self.n[s] = n                                                                         # after lag frames, or with its life
        oldest = min(int(self.by[s, 0]) for s in range(len(self.n)) if self.n[s])
        self.weights = {u: w for u, w in self.weights.items() if u >= oldest}

    def teach(self, rows, association, base, pending, key):
        """The gradients of the chunk's losses at its starting table [B, K, V], waiting rows [B, lag, K, V] and last address [B, K], sent to the
        writer's weights through every write they came from. (A stream's first kept frame has no address: a world starts there, or the run did.)"""
        n = max(self.n[s] for s in rows)
        if not n:
            return
        dev = base.device
        i, at = torch.arange(n, device=dev), torch.as_tensor(rows, device=dev)
        count, read = (torch.tensor([v[s] for s in rows], device=dev)[:, None] for v in (self.n, self.read))
        x, by, kept = self.x[at, :n].float(), self.by[at, :n], i < count
        k, v = (base.new_zeros(*kept.shape, z) for z in base.shape[1:])
        live = {n: p for n, p in association.named_parameters() if n.startswith(WRITER)}
        with torch.autocast(dev.type, enabled=False):
            for u in by[kept].unique().tolist():                         # the value of the old weights, the gradient of the present ones
                mine = kept & (by == u)
                k[mine], v[mine] = write(x[mine], {n: self.weights[u][n] + (p - p.detach()) for n, p in live.items()})
            row = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1) * (self.row[at, :n] & kept)[..., None]   # its address: the last command's
            pick = lambda z, j: z.gather(1, j.clamp(min=0)[..., None].expand(-1, -1, z.shape[-1]))
            wait = count - self.lag + torch.arange(self.lag, device=dev)
            ok = ((wait >= 0) & (wait >= read)).float()
            loss = (((row * (i < read)[..., None]).mT @ v) * base).sum() + (pick(k, count - 1)[:, 0] * key * (count > 0)).sum() \
                + torch.einsum("bik,biv,bikv,bi->", pick(row, wait), pick(v, wait), pending, ok)
        loss.backward()
