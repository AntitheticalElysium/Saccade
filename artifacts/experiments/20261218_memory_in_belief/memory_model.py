"""Phase 3 on AP1 world 1: Mamba's read of the experience store (one block before mixer 4, output projection from zero) and the world's
learned place read inside AP1's own chunked denoiser pass. Candidates are arms: saccade/ is patched here, not edited."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261218_request_context"))
import request_heads as RH  # noqa: E402  Phase 2's data folder (worlds 0-311), reader and the mixed heads
from reader import torch, nn, F  # noqa: E402
from saccade import model as M  # noqa: E402

R, OLD = RH.R, RH.OLD
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
C = CFG["mamba_read"]
OBS = 81 * 16 + 9 * 64 + 49 + 8          # periphery, glimpse, glimpse window, lighting
EVIDENCE = 2 * OBS + 17 + 2              # two observations, the action, the reward and termination that followed


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def sensory(belief, P):
    """Mamba's percept embedding without the S4D record (Codex: equal to percept_embed minus record_in)."""
    loc = M.window(P.fix)
    g = belief.spatial_fusion(P, loc)
    canvas = g.new_zeros(*g.shape[:-2], 81, g.shape[-1]).scatter(-2, loc[..., None].expand_as(g), g)
    mask = g.new_zeros(*g.shape[:-2], 81).scatter(-1, loc, 1.0)
    return belief.percept_in(torch.cat([P.p.flatten(-2).to(g.dtype), canvas.flatten(-2), mask, P.v.to(g.dtype)], -1))


class Read(nn.Module):
    """Queries at percept tokens from [state before the mixer, percept token]; keys from the two observations' sensory
    embeddings and the action; values from the transition's raw evidence. Softmax heads have a learned empty answer,
    stick-breaking heads keep their leftover mass as the empty answer. The output projection starts at zero (LoRA's
    B = 0; ControlNet's zero convolutions): AP1 exactly at the start, and a full-size gradient on the projection."""

    def __init__(self, width=256):
        super().__init__()
        self.H, self.dk, self.dv, self.soft = C["heads"], C["key_dim"], C["value_dim"], C["softmax_heads"]
        self.q = nn.Linear(2 * width, self.H * self.dk)
        self.k = nn.Linear(2 * width + 17, self.H * self.dk)
        self.v = nn.Linear(EVIDENCE, self.H * self.dv)
        self.null = nn.Linear(self.H * self.dk, self.soft)
        self.out = nn.Linear(self.H * self.dv, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, x0, s):
        q = self.q(torch.cat([h[:, ::2], x0[:, ::2]], -1)).float().unflatten(-1, (self.H, self.dk))
        k = self.k(s.key_in).float().unflatten(-1, (self.H, self.dk))
        v = self.v(s.val_in).float().unflatten(-1, (self.H, self.dv))
        z = torch.einsum("bshd,behd->bhse", q, k) / math.sqrt(self.dk)
        ok = s.mask[:, None]
        if s.force is not None:                                              # evaluation: one entry takes all weight
            z = z.masked_fill(s.force[:, None], 30.0)
        zs = z[:, : self.soft].masked_fill(~ok, -torch.inf)
        empty = self.null(q.flatten(-2)).float().permute(0, 2, 1)[..., None]  # [B, soft, S, 1]
        soft = torch.cat([zs, empty], -1).softmax(-1)
        zb = z[:, self.soft:].double()
        sp = F.softplus(zb).masked_fill(~ok, 0.0)                            # -log(1 - sigmoid(z)) per entry
        later = sp.flip(-1).cumsum(-1).flip(-1) - sp                         # entries more recent than this one
        stick = (F.logsigmoid(zb) - later).exp().masked_fill(~ok, 0.0)
        w = torch.cat([soft[..., :-1], stick.float()], 1)
        s.stats = {"empty_soft": soft[..., -1].detach(), "empty_stick": (1 - stick.sum(-1)).float().detach(),
                   "earlier_life": (w * s.earlier[:, None]).sum(-1).detach()}
        ans = torch.einsum("bhse,behd->bshd", w, v).flatten(-2)
        res = self.out(ans.to(h.dtype)).to(h.dtype)
        s.stats["residual"] = (res.float().norm(dim=-1) / h[:, ::2].float().norm(dim=-1).clamp(min=1e-6))[:, None].detach()
        return torch.stack([res, torch.zeros_like(res)], 2).flatten(1, 2)


def belief_forward(self, x, carry, seq_idx=None, backend=None):
    """M.Belief.forward with the read before mixer C['before_mixer'] when a store is attached (self.store)."""
    x0, out = x, []
    for i, (norm, mixer, c) in enumerate(zip(self.norms, self.mixers, carry)):
        if i == C["before_mixer"] and getattr(self, "store", None) is not None:
            x = x + self.read(x, x0, self.store)
        y, c = mixer(norm(x), c, seq_idx, backend)
        x = x + y
        out.append(c)
    return self.final_norm(x), tuple(out)


M.Belief.forward = belief_forward


class Experience:
    """One world's transitions (i, i + 1) for Mamba's read: raw evidence kept, keys rebuilt from current weights."""

    def __init__(self, xw, z):
        n, dev = xw.n, xw.p.device
        to = lambda a: torch.as_tensor(np.asarray(a[:n]), device=dev)
        act, rew, done = to(z["act"]).long(), to(z["reward"]).float(), to(z["done"]).float()
        valid, first, self.lives = to(z["valid"]), to(z["first"]), to(z["life"])
        win = (xw.fix[:, 0] - 1) * 7 + (xw.fix[:, 1] - 1)
        obs = torch.cat([xw.p.flatten(1).float(), xw.g.flatten(1).float(), F.one_hot(win, 49).float(), xw.v.float()], 1)
        self.act = F.one_hot(act[:-1].clamp(0, 16), 17).float()
        self.val = torch.cat([obs[:-1], obs[1:], self.act, symlog(rew[1:])[:, None], done[1:, None]], 1).to(torch.bfloat16)
        self.ok = valid[:-1] & valid[1:] & ~first[1:]
        self.life = self.lives[:-1]
        self.stamp = torch.arange(1, n, device=dev)
        self.P = M.Percept(xw.p, xw.g, xw.v, xw.fix)
        self.n = n


def store_context(belief, exps, qt, qvalid, lag=C["lag"], force=None):
    """Microbatch store for Mamba's read. exps: Experience per stream (None = no world); qt [B, S] the new frames'
    indices in their world; qvalid [B, S]. Entries with stamp <= t - lag, or from an earlier life, are readable."""
    B, S = qt.shape
    dev = qt.device
    sizes = [0 if e is None or not bool(qvalid[b].any()) else min(e.n - 1, int(qt[b][qvalid[b]].max())) for b, e in enumerate(exps)]
    E = max(1, max(sizes))
    key_in = torch.zeros(B, E, 2 * 256 + 17, device=dev, dtype=torch.bfloat16)
    val_in = torch.zeros(B, E, EVIDENCE, device=dev, dtype=torch.bfloat16)
    mask = torch.zeros(B, S, E, dtype=torch.bool, device=dev)
    earlier = torch.zeros(B, S, E, device=dev)
    for b, e in enumerate(exps):
        n = sizes[b]
        if n == 0:
            continue
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            sens = sensory(belief, M.Percept(e.P.p[: n + 1].float(), e.P.g[: n + 1].float(), e.P.v[: n + 1].float(),
                                             e.P.fix[: n + 1])).float()
        key_in[b, :n] = torch.cat([sens[:-1], sens[1:], e.act[:n]], 1).to(torch.bfloat16)
        val_in[b, :n] = e.val[:n]
        t = qt[b].clamp(0, e.n - 1)
        ql = e.lives[t]
        prior = e.life[:n][None] < ql[:, None]
        mask[b, :, :n] = e.ok[:n][None] & ((e.stamp[:n][None] <= t[:, None] - lag) | prior) & qvalid[b][:, None]
        earlier[b, :, :n] = prior.float()
    return SimpleNamespace(key_in=key_in, val_in=val_in, mask=mask, earlier=earlier, force=force, stats=None)


class WorldReads:
    """The world's learned place read (Phase 2's mixed no-belief reader, unchanged code) for every frame of AP1's
    chunked pass: computed once per store at its first layer, forward only, in slices of frames; the bootstrap teacher
    passes reuse it, as PlaceRun's. The reader trains separately on its own task (train.world_step)."""

    scale = None
    CAP = 262144                                                         # candidate pairs per slice

    def __init__(self, head, den, worlds, fix, state=None):
        self.head, self.den, self.fix, self.state = head, den, fix, state
        self.reads, self.streams = {}, []
        for item in worlds:                                              # (Phase 2 world, frame index per chunk frame)
            if item is None:
                self.streams.append(None)
                continue
            xw, ts = item
            rows = np.flatnonzero(ts >= 0)
            if not len(rows):
                self.streams.append(None)
                continue
            f = R.memory(xw, ts[rows])
            ptr = torch.cat([f.count.new_zeros(1), f.count.cumsum(0)])[:: len(R.SLOT)].tolist()
            self.streams.append((xw, rows, f, ptr))

    def compute(self, s, x):
        B, L = x.shape[:2]
        buf = torch.zeros(B, L, 82, 16, device=x.device)
        for b, item in enumerate(self.streams):
            if item is None:
                continue
            xw, rows, f, ptr = item
            outs, r0 = [], 0
            while r0 < len(rows):
                r1 = r0 + 1
                while r1 < len(rows) and ptr[r1 + 1] - ptr[r0] <= self.CAP:
                    r1 += 1
                a, c = ptr[r0], ptr[r1]
                c0, c1 = r0 * len(R.SLOT), r1 * len(R.SLOT)
                sub = SimpleNamespace(x=xw, t=f.t[r0:r1], b=r1 - r0, size=c1 - c0, count=f.count[c0:c1], col=f.col[a:c] - c0,
                                      evt=f.evt[a:c], slot=f.slot[a:c], age=f.age[a:c], scale=f.scale[a:c])
                sub.missing = sub.count == 0
                self.head.inputs(sub)
                outs.append(self.head.retrieve(sub, x[b, torch.as_tensor(rows[r0:r1], device=x.device)][:, None], s))
                r0 = r1
            out = torch.cat(outs).view(len(rows), len(R.SLOT), 16)
            buf[b, torch.as_tensor(rows, device=x.device)[:, None], xw.slots[None]] = out
        return self.den.place.tokens(buf.flatten(2), self.fix)

    def __call__(self, i, x):
        s = i // self.den.place.share
        if s not in self.reads:
            with torch.no_grad():
                self.reads[s] = self.compute(s, x[:, :, : M.NT].detach())
        return self.den.place.inject(i, x, self.reads[s])

    def teacher(self, rows):
        out = WorldReads.__new__(WorldReads)
        out.den, out.reads = self.den, {s: r[rows] for s, r in self.reads.items()}
        return out

    def next_state(self):
        return self.state
