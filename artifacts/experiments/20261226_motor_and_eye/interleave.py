"""A pre-crop motor can share physical computation with the post-crop state.

The first pass runs once on a dummy fine patch. All paths from this
patch to the physical states and to preparation are masked. Only the
nine actual fine tokens are computed after fixation. Commit the real
fine coordinates and all four sets of learned values. Nothing with the
placeholder gets committed. This is an inference experiment.
"""

from context import M, torch, F
from online import Agent


class Capture(M.PlaceRun):
    def __call__(self, i, x):
        s = i // self.mem.share
        if s not in self.reads:
            self.coarse[s] = x[:, :, : M.N]
        return super().__call__(i, x)


class Interleaved(Agent):
    initial = None

    def _world(self, c, values, fix, mem, run):
        if run.key is None:
            cap = Capture.__new__(Capture)
            cap.__dict__.update(run.__dict__)
            cap.coarse = {}
            out = super()._world(c, values, fix, mem, cap)
            self.initial = out, cap.coarse
            return out
        return super()._world(c, values, fix, mem, run)

    def finish_world(self, sense, c, body, sr, parts, fix, mem):
        if self.initial is None:
            return super().finish_world(sense, c, body, sr, parts, fix, mem)
        (context, old, cond), coarse = self.initial
        self.initial = None
        den = self.model.denoiser
        ledger = self.st
        row = slice(ledger.t, ledger.t + 1)
        codes, valid = self.memory.organs(sense, c, 0, body, sr)
        ledger.append(
            row,
            sense,
            c["position"],
            c["world"],
            c["episode"],
            torch.cat(list(codes.values()), -1),
            torch.stack(list(valid.values()), -1),
        )
        # The store is re-keyed in the next step before any new spatial query.
        # The motor was offered precisely the pre-existing entries.
        ledger.quality[:, row] = self.memory.context
        cells = M.window(fix)
        angle = torch.cat([(cells % 9)[..., None] * den.f_space, (cells // 9)[..., None] * den.f_space], -1)
        time = den.time_angles(torch.tensor(float(self.clock), device=self.device), c["position"], fix, glimpse=True).unsqueeze(
            -3
        )
        pos = den.tokens_at(c["position"], fix)
        g = den.inp[1](parts[1]) + den.pos[cells] + den.kind[1]
        layers, cache = [], []
        mod = F.silu(cond)
        for i, (block, (wk, wv, ok)) in enumerate(zip(den.blocks, context, strict=True)):
            a, b, gain, d, e, ff = block.mod(mod).unsqueeze(2).chunk(6, -1)
            h = block.n1(g) * (1 + b) + a

            def put(x, v):
                first = x.size(-2) - (M.NT + den.K) + M.N
                return torch.cat([x[..., :first, :], v, x[..., first + M.G :, :]], -2)

            if block.temporal:
                q, raw, v = block.attn.heads(h)
                ok0, ov0, _ = old[len(cache)]
                cache.append((put(ok0, raw), put(ov0, v), pos))
                q, k = M.rope(q, time), M.rope(raw, time)
            else:
                q, k, v = block.attn.project(h, angle)
            k, v = put(wk, k), put(wv, v)
            layers.append((k, v, ok))
            # Match both of the physical pass's SDPA layouts.
            if block.temporal:
                shape = q.shape
                att = F.scaled_dot_product_attention(*(x.transpose(1, 2).flatten(0, 1) for x in (q, k, v)))
                out = block.attn.out(att.unflatten(0, (shape[0], shape[2])).permute(0, 2, 3, 1, 4).flatten(-2))
            else:
                out = block.attn.attend(q, k, v)
            g = g + gain * out
            s = i // self.memory.share
            if i % self.memory.share == 0:
                states = torch.cat([coarse[s], g], 2)
                ledger.value[s, :, row] = self.memory.value(s, states, fix, ledger.slots).to(ledger.value.dtype)
            g = g + ff * block.mlp(block.n2(g) * (1 + e) + d)
        assert len(cache) == len(old)
        return layers, cache, cond
