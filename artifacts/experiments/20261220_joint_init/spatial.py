"""Spatial path used by both the sensory prediction and the paired teacher."""

from access import torch, M, DEV, nn, NS, np, F, H, D, R, checkpoint, MM, tensor, cut_fine
from saccade.model import PlaceReads


class Spatial:
    scale = None

    def __init__(self, bank, rows, times, fix, before=None):
        self.bank = bank
        self.agent = bank.agent
        self.reads = {}
        self.rows = rows
        self.mem = bank.agent.m.denoiser.place
        self.fix = fix
        B, L = times.shape
        self.hw = B, L
        rowscpu = rows.cpu().numpy()
        self.slots = tensor(R.SLOT).long()
        self.t = tensor(times).clamp_min(0).long()
        self.table = []
        limit = bank.filled
        self.limit = limit
        # One ordered segment per screen cell. R.memory enforces the five-frame and world boundaries.
        for lane, (row, ts) in enumerate(zip(rowscpu, times)):
            valid = np.where(ts >= 0)[0]
            x = bank.x[row]
            seen = R.memory(x, ts[valid])
            if not len(seen.evt):
                continue
            starts = np.r_[0, x.d["amount"][ts[valid]][:, R.SLOT].sum(1).cumsum()]
            assert starts[-1] == len(seen.evt)
            c = len(self.slots)
            i = 0
            while i < len(valid):
                j = i + 1
                while j < len(valid) and starts[j + 1] - starts[i] <= 145000:
                    j += 1
                if starts[i] < starts[j]:
                    ij = slice(starts[i], starts[j])
                    cf = slice(c * i, c * j)
                    idx = tensor(valid[i:j]).long()
                    self.table.append(
                        NS(
                            row=int(row),
                            lane=lane,
                            idx=idx,
                            evt=seen.evt[ij],
                            slot=seen.slot[ij],
                            age=seen.age[ij],
                            count=seen.count[cf],
                            scale=seen.scale[ij],
                            col=seen.col[ij] - i * c,
                        )
                    )
                i = j
        old = bank.t[rows, :limit]
        src = bank.fields(rows[:, None], old)
        q = bank.fields(rows[:, None], self.t)
        if before is not None:
            q = (q[0], q[1], before)
        self.extra = self.agent.family.score("physical", src, q)
        if "physical" in self.agent.disable:
            self.extra = self.extra * 0

    def unit(self, hid, extra, info, s):
        b = self.bank
        h = self.agent.h
        w = info
        i = w.row
        e = w.evt
        a = w.slot
        c = w.col
        inputs = torch.cat([b.p[i, e, a], b.cond[i, e], b.look[i, e, a, None], h.where(a)], 1)
        time = torch.stack((w.age.log(), (w.scale - 0.8) * 5), 1)
        k = h.key(inputs) + h.clock(time)
        q = h.query(hid.float()).flatten(0, 1)
        z = (q.reshape(-1, H, h.d)[c].float() * k.float().reshape(-1, H, h.d)).sum(-1) / h.d**0.5
        src = e
        if "rotate" in self.agent.disable:
            # Evaluation only. Rotate just the added score among legal old rows for that address.
            counts = w.count
            count_old = torch.segment_reduce((w.age > 8).float(), "sum", lengths=counts).long()
            start = (counts.cumsum(0) - counts)[c]
            n = count_old[c].clamp_min(1)
            idx = torch.arange(len(e), device=e.device)
            perm = torch.where(w.age > 8, start + (idx - start + n // 2) % n, idx)
            if self.agent.check:
                assert torch.equal(c, c[perm]) and torch.equal(w.age > 8, w.age[perm] > 8)
            src = e[perm]
        z = z + extra[c // len(self.slots), src]
        null = h.miss(q).float()[:, : h.soft]

        def reduce(x, how="sum"):
            return torch.segment_reduce(x, how, lengths=w.count)

        zz = z[:, : h.soft]
        top = torch.maximum(reduce(zz.detach(), "max"), null.detach())
        u = (zz - top[c]).exp()
        att = u / (reduce(u) + (null - top).exp())[c].clamp_min(1e-24)
        zz = z[:, h.soft :].double()
        prefix = F.pad(F.softplus(zz).cumsum(0), (0, 0, 1, 0))
        after = prefix[w.count.cumsum(0)][c] - prefix[1:]
        ordered = (F.logsigmoid(zz) - after).exp()
        W = torch.cat([att, ordered.float()], -1)
        values = b.val[i, e, a, s].float()
        mem = reduce((W[:, :, None] * values[:, None]).flatten(1)).view(-1, H, 16)
        return torch.einsum("chj,hkj->ck", mem, h.output[s]).float()

    def __call__(self, i, x):
        s = i // 2
        if s not in self.reads:
            B, L = self.hw
            result = x.new_zeros(B, L, 82, 16, dtype=torch.float32)
            for info in self.table:
                u = x[info.lane, info.idx][:, self.slots]
                ex = self.extra[info.lane, info.idx]
                if torch.is_grad_enabled():
                    val = checkpoint(self.unit, u, ex, info, s, use_reentrant=False, preserve_rng_state=False)
                else:
                    val = self.unit(u, ex, info, s)
                result[info.lane, info.idx[:, None], self.slots[None]] = val.view(len(info.idx), -1, 16)
            self.reads[s] = self.mem.tokens(result.flatten(2), self.fix)
        return self.mem.inject(i, x, self.reads[s])

    def teacher(self, rows):
        return PlaceReads(self.mem, {s: r[rows].detach() for s, r in self.reads.items()})

    def next_state(self):
        return None
