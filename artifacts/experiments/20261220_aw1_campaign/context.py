"""Exact causal sensory split in evaluation and live acquisition. No writes except for the committed look."""

from net import torch, nn, M, F, DEV, GR, C, cast
from types import SimpleNamespace as NS
import math


def gather_cells(table, ids):
    return table.gather(1, ids[..., None].expand(-1, -1, table.size(-1)))


def join(physical, g):
    return torch.cat([physical[..., : M.N, :], g, physical[..., M.N :, :]], -2)


class Split:
    """History is stored in local time. Only the time bands are shifted, preserving the sensed spatial phases."""

    def __init__(self, m, device):
        self.m = m
        self.d = d = m.denoiser
        self.device = device
        self.window = d.window
        self.s = d.spatial
        self.w = C.WIN.to(device)
        self.centres = C.CENTRES.to(device)
        self.slot = torch.arange(81, device=device)
        space = torch.cat([(self.slot % 9)[:, None] * d.f_space, (self.slot // 9)[:, None] * d.f_space], 1)
        self.spatial = torch.cat([space, space.new_zeros((d.K + 1, space.shape[-1]))], 0)
        self.relative = (torch.arange(-d.window, 0, device=device)[:, None] * d.f_time).clone()
        if d.spatial:
            self.relative[:, -d.spatial :] = 0
        self.relative = self.relative[None, None, :, None]
        self.phys = 81 + 1 + d.K
        self.length = self.phys + 9

    def blank(self, n, dtype):
        d = self.d
        return torch.zeros((n, 2, 2, 4, d.window, self.length, 64), device=self.device, dtype=dtype)

    def prefix(self, history, previous, episode):
        mask = (previous == episode[:, None]) & (previous >= 0)
        ok = mask[:, :, None].expand(-1, -1, self.length).flatten(1)
        result = []
        for group in history.unbind(1):
            key, val = group.unbind(1)
            result.append((M.rope(key, self.relative).flatten(2, 3), val.flatten(2, 3), ok[:, None, None]))
        return result

    def current(self, past, key, val):
        a, b, mask = past
        return torch.cat([a, key], 2), torch.cat([b, val], 2), F.pad(mask, (0, key.shape[2]), value=True)

    def end(self, blk, state, q, kv, gates):
        value = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=kv[2])
        return state + gates[2] * blk.attn.out(value.transpose(-2, -3).flatten(-2))

    def before(self, p, v, r, bp, pos, prev, place, past, code):
        m, d = self.m, self.d
        coarse = d.inp[0](p) + d.pos + d.kind[0]
        if r is not None:
            coarse = coarse + d.record_read(r).to(coarse.dtype)
        light = d.inp[2](v) + d.kind[2]
        x = torch.cat([coarse, light[:, None], m.belief.memory(bp) + d.kind[3]], 1)
        c = d.cond(code, prev)
        tag = d.time_angles(torch.zeros((), device=pos.device), pos[:, None])[:, 0]
        raw = []
        reads = []
        writes = []
        tt = 0
        for i, block in enumerate(d.blocks):
            g = block.mod(F.silu(c))[:, None].chunk(6, -1)
            h = block.n1(x) * (1 + g[1]) + g[0]
            q, k, val = block.attn.project(h, tag if block.temporal else self.spatial[None])
            raw.append((k, val))
            pair = (k, val, None)
            if block.temporal:
                pair = self.current(past[tt], k, val)
                tt += 1
            reads.append(pair)
            x = self.end(block, x, q, pair, g)
            if i % d.place.share == 0:
                writes.append(x[:, :82])
            if place is not None:
                add = d.place.read_in[i](place[:, i // d.place.share].to(x.dtype))
                x = torch.cat([x[:, :82] + (d.place.gate[i] * add).to(x.dtype), x[:, 82:]], 1)
            x = x + g[5] * block.mlp(block.n2(x) * (1 + g[4]) + g[3])
        feat = GR.take_windows(d.final_norm(x)[:, : M.N], self.w)
        return NS(raw=raw, reads=reads, writes=writes, feat=feat, c=c)

    def after(self, pre, g0, where, pos, prev, place, past, code):
        d = self.d
        cells = M.window(where)
        x = d.inp[1](g0) + d.pos[cells] + d.kind[1]
        c = d.cond(code, prev)
        angle = self.spatial[cells]
        tag = d.time_angles(torch.zeros((), device=pos.device), pos[:, None], where[:, None], glimpse=True)[:, 0]
        pairs = []
        writes = []
        current = []
        tt = 0
        for i, block in enumerate(d.blocks):
            g = block.mod(F.silu(c))[:, None].chunk(6, -1)
            q, k, val = block.attn.project(block.n1(x) * (1 + g[1]) + g[0], tag if block.temporal else angle)
            k = join(pre.raw[i][0], k)
            val = join(pre.raw[i][1], val)
            pair = (k, val, None)
            if block.temporal:
                current.append(torch.stack((k, val), 1))
                pair = self.current(past[tt], k, val)
                tt += 1
            pairs.append(pair)
            x = self.end(block, x, q, pair, g)
            s = i // d.place.share
            if i % d.place.share == 0 and hasattr(pre, "writes"):
                writes.append(join(pre.writes[s], x))
            if place is not None:
                add = d.place.read_in[i](gather_cells(place[:, s], cells).to(x.dtype))
                x = x + (d.place.gate[i] * add).to(x.dtype)
            x = x + g[5] * block.mlp(block.n2(x) * (1 + g[4]) + g[3])
        shift, scale = d.final_mod(F.silu(c))[:, None].chunk(2, -1)
        pred = d.out[1](d.final_norm(x) * (1 + scale) + shift)
        return NS(reads=pairs, writes=writes, new=torch.stack(current, 1), out=pred, c=c)

    def next(self, hist, new):
        return torch.cat([hist[:, :, :, :, 1:], new.unsqueeze(4)], 4)


def place_table(bank):
    return torch.stack([s[:, 0].unflatten(-1, (82, -1)) for s in bank.values], 1)


def update(bank, fix, after):
    bank.fix = fix[:, None]
    bank.capture = [v[:, None] for v in after.writes]
    bank.commit()


def retire(bank):
    # A previous body's observations cannot be used after a reset in standard (nonpersistent) AP1.
    cur = bank.seen[..., 0] == bank.uid[:, None]
    num = int(cur.sum(1).max())
    col = torch.argsort((~cur).int(), dim=1, stable=True)[:, :num]
    bank.seen = bank.seen.gather(1, col[..., None].expand(-1, -1, 4)).masked_fill(
        ~cur.gather(1, col)[..., None], -1
    )


def pieces(b, obs, rst, reward, death, act, carry):
    em = b.percept_embed(obs, rst)
    tok = b.tokens(em[:, None], reward[:, None], death[:, None], act[:, None])
    y, state = b(tok, carry, backend="contiguous")
    return y[:, 0], y[:, 1], state
