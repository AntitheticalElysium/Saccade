"""Far credit for Mamba's writer (PLAN.md, 2). The association's table is a sum over past writes, carried between chunks as a plain tensor. Its
gradient at a chunk's start is therefore the exact lesson of every earlier write of that world, and one product over what those writes were computed
from passes it on. The model, what it stores and what it reads do not change. Memformer (Wu et al., arXiv 2010.06891, 3.5) recomputes old
writes in the backward pass step by step, because its memory is recurrent; a sum needs a single step."""
import torch


class Past:
    """Per stream, the layer-3 states (percept t, command t) of every frame of its present world, as they were when written."""

    def __init__(self, streams, room, width, lag, device):
        self.x = torch.zeros(streams, room, 2, width, dtype=torch.float16, device=device)
        self.row = torch.zeros(streams, room, dtype=torch.bool, device=device)   # the frame completes a transition (it starts no life)
        self.n, self.read, self.lag = [0] * streams, [0] * streams, lag          # frames kept; of them, readable when the next chunk starts

    def add(self, rows, x, first, fresh):
        """A chunk's states x [B, 2 T, W]; first / fresh [B, T]: the frames that start a life / a world."""
        x = x.detach().unflatten(1, (-1, 2)).to(self.x.dtype)
        for b, s in enumerate(rows):
            new = fresh[b].nonzero()[:, 0].tolist()
            start, at = (new[-1], 0) if new else (0, self.n[s])          # a new world forgets the last one
            n = at + x.shape[1] - start
            self.x[s, at:n], self.row[s, at:n] = x[b, start:], ~first[b, start:]
            lives = [at + t - start for t in first[b].nonzero()[:, 0].tolist() if t >= start]
            self.read[s] = max(n - self.lag, lives[-1] if lives else 0 if new else self.read[s])  # Association.scan: a row is readable
            self.n[s] = n                                                                         # after lag frames, or with its life

    def teach(self, rows, association, base, pending, key):
        """The gradients of the chunk's losses at its starting table [B, K, V], waiting rows [B, lag, K, V] and last address [B, K], sent to the
        writer's weights through every write they came from."""
        n = max(self.n[s] for s in rows)
        if not n:
            return
        dev = base.device
        i, at = torch.arange(n, device=dev), torch.as_tensor(rows, device=dev)
        count, read = (torch.tensor([v[s] for s in rows], device=dev)[:, None] for v in (self.n, self.read))
        with torch.autocast(dev.type, enabled=False):
            p, a = self.x[at, :n].float().unbind(2)
            k, v = association.key(association.norm(a)).softmax(-1), association.value(p).softmax(-1)
            row = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1) * (self.row[at, :n] & (i < count))[..., None]   # its address: the last command's
            pick = lambda z, j: z.gather(1, j.clamp(min=0)[..., None].expand(-1, -1, z.shape[-1]))
            wait = count - self.lag + torch.arange(self.lag, device=dev)
            ok = ((wait >= 0) & (wait >= read)).float()
            loss = (((row * (i < read)[..., None]).mT @ v) * base).sum() + (pick(k, count - 1)[:, 0] * key * (count > 0)).sum() \
                + torch.einsum("bik,biv,bikv,bi->", pick(row, wait), pick(v, wait), pending, ok)
        loss.backward()
