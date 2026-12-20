"""Capture the student pass once. Earlier temporal K/V, optional present sharp keys and an always legal policy self."""

from net import torch, nn, np, M, F, DEV, cast, tensor


class Tap:
    def __init__(self, m):
        self.m = m
        self.den = m.denoiser
        self.hooks = []
        self.ctx = {}
        self.cached = {}
        self.out = None
        self.condition = None

    def __enter__(self):
        def belief(module, args, out):
            if self.out is None:
                self.out = out[0].detach()

        self.hooks.append(self.m.belief.register_forward_hook(belief))
        for i, blk in enumerate(self.den.blocks):

            def begin(module, args, j=i):
                if j in self.cached:
                    return
                if self.condition is None:
                    self.condition = tuple(u.detach() for u in args[1])
                self.ctx[j] = args[2].detach()

            @torch.no_grad()
            def projections(module, args, z, j=i, a=blk.attn):
                if j in self.cached:
                    return
                _, key, val = z.detach().unflatten(-1, (3, a.H, a.hd)).unbind(-3)
                key = key.transpose(-3, -2)
                pos = self.ctx.pop(j)
                key = M.rope(a.kn(key), pos.unsqueeze(2))
                # A view of qkv would retain the entire student projection.
                self.cached[j] = (key.contiguous(), val.transpose(-3, -2).contiguous(), pos[:, :, -1].clone())

            self.hooks.append(blk.register_forward_pre_hook(begin))
            self.hooks.append(blk.attn.qkv.register_forward_hook(projections))
        return self

    def __exit__(self, *args):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def packet(self, chunk, prior, start=8):
        assert len(self.cached) == 8 and self.out is not None
        obs = self.out[:, ::2]
        st = self.out[:, 1::2]
        bp = torch.cat([prior[:, -1:], st[:, :-1]], 1).float()
        first = tensor(chunk["first"][:, start:])
        bp = bp.masked_fill(first[..., None], 0.0)
        return WorldPacket(
            self.den,
            self.cached,
            self.condition,
            tensor(chunk["episode"]),
            tensor(chunk["valid"]),
            bp,
            obs,
            start,
        )


class WorldPacket:
    def __init__(self, den, cache, c, episode, valid, bp, bc, prefix=0):
        self.den, self.cache, self.cond = den, cache, c
        self.bp, self.bc = bp, bc
        self.episode, self.valid, self.prefix = episode, valid, prefix

    def get(self, row, which, step):
        # row and time are paired indices into the target region.
        den = self.den
        t = which + self.prefix
        ans = []
        for i, blk in enumerate(den.blocks):
            k, v, phase = self.cache[i]
            if not blk.temporal:
                fn = lambda z: z[row, t] if step == "post" else z[row, t].index_select(2, den.phys)
                ans.append((fn(k), fn(v), None))
            else:
                history = t[:, None] + torch.arange(-den.window, 1, device=t.device)
                j = history.clamp_min(0)
                ok = (
                    (history >= 0)
                    & self.valid[row[:, None], j]
                    & (self.episode[row[:, None], j] == self.episode[row, t, None])
                )
                allowed = ok[..., None].expand(-1, -1, k.size(3)).clone()
                if step == "pre":
                    allowed[:, -1, M.N : M.N + M.G] = False
                fn = lambda z: z[row[:, None], j].transpose(1, 2).flatten(2, 3)
                ans.append((fn(k), fn(v), allowed.flatten(1)[:, None, None], phase[row, t, None, None]))
        return ans

    def select(self, row, which):
        t = which + self.prefix
        return self.cond[0][row, t], self.cond[1][row, t], self.bp[row, which], self.bc[row, which]

    def subset(self, indices):
        r, t = indices
        return self.get(r, t, "pre"), self.get(r, t, "post"), *self.select(r, t)


def targets_at(tabs, heads, target, ok, denom, train):
    # All arms use identical student histories. No policy backprop reaches the denoiser or Mamba.
    sums = {name: [] for name in heads}
    batch, length = ok.shape[:2]
    for ix in torch.arange(batch * length, device=DEV).split(128):
        r, t = ix // length, ix % length
        args = tabs.subset((r, t))
        for name, motor in heads.items():
            with torch.set_grad_enabled(train), cast():
                _, z = motor(*args)
                nll = F.cross_entropy(z.flatten(0, 1), target[r, t].flatten(), reduction="none").view(-1, 8)
                ce = (nll * ok[r, t]).sum(0)
                if train:
                    (ce / denom.clamp_min(1)).sum().backward()
                sums[name].append(
                    torch.cat([ce, (((z.argmax(2) == target[r, t]) & ok[r, t]).sum(0)).float()]).detach()
                )
            del z, ce, nll
        del args
    return {k: torch.stack(x).sum(0) for k, x in sums.items()}
