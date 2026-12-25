"""The one history. Stream columns share one append cursor. A link means a real predecessor command.
The historical spatial scope uses a simulator-derived reset agreement flag. See the METHOD.md correction.
No terrain type, law, reward class or hindsight target enters the indexing score.
"""

from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np, sys, math, json
from types import SimpleNamespace as NS
from saccade import model as M, train as T

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
D = RUN / "data"
sys.path.insert(0, str(ROOT.parent / "20261218_capability_reader"))
from heads import Capable
import reader as R, layout, encode

S = layout.SLOT
N = len(S)
P = 8
dev = torch.device("cuda")


def guard():
    if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 5 * 1024**2:
        raise MemoryError("host pressure")


def gpu(x):
    return torch.as_tensor(np.ascontiguousarray(x), device=dev)


def index(z):
    # Inverse index of the previously verified frozen camera. The sorting shortcut has no future-dependent weighting.
    pos = z["position"].astype(int)
    addr = pos[:, None] + layout.OFF[None]
    scope = np.where(z["anchor"], 0, z["life"])
    key = (scope[:, None] * 256 + addr[:, :, 0] + 105) * 256 + addr[:, :, 1] + 105
    assert np.abs(addr).max() < 105
    src = np.argsort(key.ravel(), kind="stable")
    k = key.ravel()[src]
    t = src // N
    first = np.maximum.accumulate(np.where(z["first"], np.arange(len(pos)), 0))
    low = np.maximum.accumulate(np.where(np.r_[True, k[1:] != k[:-1]], np.arange(len(k)), 0))
    end = np.searchsorted(k * 10000 + t, k * 10000 + np.maximum(t - 4, first[t]))
    assert np.all(end >= low)
    start = np.empty_like(src)
    count = np.empty_like(src)
    start[src] = low
    count[src] = end - low
    return NS(src=src, start=start.reshape(-1, N), count=count.reshape(-1, N), first=first)


def lane(g, j, d=D, n=None):
    with np.load(d / f"meta{g}.npz") as f:
        ln = int(f["length"][j])
        ln = min(n or ln, ln)
        z = {
            k: f[k][j, :ln]
            for k in ["act", "position", "life", "done", "reward", "anchor", "first", "delta", "valid"]
        }
    assert z["valid"].all()
    x = NS(g=g, j=j, z=z, n=ln, ix=index(z))
    x.prev = np.where(z["first"], -1, np.roll(z["act"], 1))
    for key in ["p", "g", "v", "fix", "crop"]:
        file = d / f"{g}_{key}.npy"
        if file.exists():
            setattr(x, "a_" + key, np.load(file, mmap_mode="r")[j, :ln])
    return x


def batch(lanes, t, L, p=P):
    ti = np.arange(t - p, t + L)
    b = len(lanes)
    assert all(t + L <= x.n for x in lanes)
    valid = np.broadcast_to(ti >= 0, (b, len(ti))).copy()

    def gather(fn, fill=0):
        v = np.stack([fn(x)[ti.clip(0)] for x in lanes])
        v[~valid] = fill
        return gpu(v)

    def get(k):
        return gather(lambda x: x.z[k])

    f = gather(lambda x: x.a_fix, 1).long()
    first = get("first")
    a = get("act").long()
    c = dict(
        action=a,
        prev_action=gather(lambda x: x.prev, -1).long(),
        reward=get("reward").float(),
        terminated=get("done"),
        first=first,
        episode=get("life").long(),
        valid=gpu(valid),
        fixation=f,
        ts=gather(lambda x: np.arange(x.n) - x.ix.first).long(),
        position=get("position").long(),
        motion=get("delta").long(),
    )
    c["frames"] = torch.zeros((b, len(ti), 63, 63, 3), device=dev, dtype=torch.uint8)
    if hasattr(lanes[0], "a_crop"):
        im = gather(lambda x: x.a_crop)
        offset = torch.arange(21, device=dev)
        rr, cc = ((f.flatten(0, 1) - 1) * 7).unbind(1)
        c["frames"].flatten(0, 1)[
            torch.arange(f.numel() // 2, device=dev)[:, None, None],
            rr[:, None, None] + offset[:, None],
            cc[:, None, None] + offset,
        ] = im.flatten(0, 1)
    per = M.Percept(*(gather(lambda x: getattr(x, "a_" + k)).float() for k in ("p", "g", "v")), f)
    return c, per


class History:
    def __init__(self, ids):
        self.ids = tuple(ids)
        self.rows = {}
        self.t = 0

    def append(self, fields):
        assert not self.rows or self.rows.keys() == fields.keys()
        s = fields["life"].shape[1]
        for k, a in fields.items():
            assert a.shape[:2] == (len(self.ids), s)
            self.rows[k] = torch.cat((self.rows[k], a), 1) if k in self.rows else a
        self.t += s

    def seal(self):
        self.rows = {k: x.detach() for k, x in self.rows.items()}

    def overlay(self):
        v = History(self.ids)
        v.t = self.t
        v.rows = dict(self.rows)
        return v

    def cut(self, i):
        v = History([self.ids[i]])
        v.t = self.t
        v.rows = {k: a[i : i + 1] for k, a in self.rows.items()}
        return v


def eligibility(life, t):
    n = life.size(1)
    i = torch.arange(t, n, device=life.device)[None, :, None]
    j = torch.arange(n, device=life.device)[None, None]
    old = life[:, t:, None] > life[:, None, :]
    return (j <= i - 5) | old, old, i - j


class Association(nn.Module):
    def __init__(self, extra=False):
        super().__init__()
        self.n = nn.LayerNorm(256)
        self.query = nn.Linear(256, 8)
        self.key = nn.Linear(256, 8)
        self.value = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
        self.read = nn.Sequential(nn.Linear(512, 96), nn.SiLU(), nn.Linear(96, 256))
        self.age = nn.Parameter(torch.zeros(1))
        self.extra = nn.Linear(257, 96, bias=False) if extra else None
        if extra:
            nn.init.zeros_(self.extra.weight)

    def write(self, p, a):
        return self.key(self.n(a.float())).softmax(-1), self.value(p.float()).softmax(-1)

    def forward(self, p, store, mode="on"):
        h = self.n(p.float())
        q = self.query(h).softmax(-1)
        r = store.rows
        t = store.t - p.size(1)
        # Row j completes the transition from j-1. No first observation is a transition target.
        ok, old, age = eligibility(r["life"], t)
        ok = ok & ~r["first"][:, None, :]
        if mode == "cut":
            ok = ok & ~old
        if mode == "deny":
            ok = ok & False
        keys = F.pad(r["key"][:, :-1], (0, 0, 1, 0))
        w = (q @ keys.transpose(1, 2)) * (self.age * age.clamp_min(1).float().log()).clamp(-20, 20).exp()
        w = w.masked_fill(~ok, 0.0)
        w = w / w.sum(2, keepdim=True).clamp_min(1.0e-10)
        values = r["value"]
        if self.extra is not None:
            lab = torch.cat([F.one_hot(r["cat"], 256).float(), r["terminal"][:, :, None].float()], 2)
            values = torch.cat([values, lab], 2)
        y = w @ values
        if mode == "wrong":
            # Reassign consequences only among the prior completed lives. Within-life entries remain factual.
            # Per-query ordering cannot touch the current life even for a mid-chunk death.
            cut = r["first"].long().cumsum(1)
            full = F.pad(torch.arange(cut.size(1), device=p.device).expand_as(cut)[:, :-1], (1, 0))
            last = torch.cummax(
                torch.where(r["first"], torch.arange(cut.size(1), device=p.device), 0), 1
            ).values
            end = torch.where(r["first"], full, cut.size(1) - 1).flip(1).cummin(1).values.flip(1)
            # Each non-reset outcome goes to the previous outcome except at the start of a life.
            stop = F.pad(end[:, 1:], (0, 1), value=cut.size(1) - 1)
            perm = torch.where(full == last, stop, full)
            mist = values.gather(1, perm[..., None].expand_as(values))
            y = y + (w * old) @ (mist - values)
        v = 16 * ((y.clamp_min(0) + 1.0e-9).sqrt() - math.sqrt(1.0e-9))
        u = self.read[0](torch.cat([h, v[:, :, :256]], 2))
        if self.extra is not None:
            u = u + self.extra(v[:, :, 256:])
        return self.read[2](self.read[1](u))


def segment(q, miss, key, val, clock, idx, col, starts, ends, soft):
    # float64 for the differences of running sums over long segmented histories.
    n = q.size(0)
    h = 4
    with torch.autocast("cuda", enabled=False):
        z = ((key[idx].float() + clock.float()).reshape(-1, h, 16) * q[col].float().reshape(-1, h, 16)).sum(
            -1
        ) * 0.25
        zs = z[:, :soft].contiguous()
        null = miss[:, :soft].float().contiguous()
        peak = null.detach().scatter_reduce(0, col[:, None].expand_as(zs), zs.detach(), "amax")
        v = (null - peak).exp()
        u = (zs - peak[col]).exp()
        lens = torch.diff(ends, prepend=ends.new_zeros(1))
        den = v + torch.segment_reduce(u.contiguous(), "sum", lengths=lens, unsafe=True)
        w = u / den[col]
        if soft < h:
            zt = z[:, soft:].double()
            cum = F.pad(F.softplus(zt).T.contiguous().cumsum(-1).T, (0, 0, 1, 0))
            residual = cum[ends][col] - cum[1:]
            w = torch.cat([w, (F.logsigmoid(zt) - residual).exp().float()], 1)
        return torch.segment_reduce(
            (w[:, :, None] * val[idx, None, :].float()).flatten(1).contiguous(),
            "sum",
            lengths=lens,
            unsafe=True,
        ).view(n, h, 16)


def pairs(xs, ts, n, wrong=False):
    # Ragged source IDs address the exact same store entries as the belief read. No top-k or age cap.
    counts = []
    src = []
    relative = []
    dest = []
    for i, (x, ti) in enumerate(zip(xs, ts)):
        count = x.ix.count[ti.clip(0)].copy()
        count[ti < 0] = 0
        lengths = count.ravel()
        start = x.ix.start[ti.clip(0)].ravel()
        cols = np.repeat(np.arange(len(lengths)), lengths)
        flat = x.ix.src[np.arange(len(cols)) + np.repeat(start + lengths - np.cumsum(lengths), lengths)]
        j, s = np.divmod(flat, N)
        t = ti[cols // N]
        age = t - j
        assert (j < n).all() and ((age >= 5) | (x.z["life"][j] < x.z["life"][t])).all()
        delta = (x.z["position"][j] - x.z["position"][t]).astype(np.int32) + 63
        sim = R.CAL[delta[:, 0], delta[:, 1], cols % N]
        assert (sim > 0.7047).all()
        if wrong:
            flat = j * N + (s + N // 2) % N
        src.append(flat + i * n * N)
        relative.append(np.stack([np.log(age.astype("f")), 5 * (sim - 0.8)], 1).astype("f"))
        counts.append(lengths)
        dest.append(cols + i * len(lengths))
    return [np.concatenate(v) for v in (counts, src, relative, dest)]


class Vision(Capable):
    def __init__(self, soft):
        super().__init__(soft, False)
        self.register_buffer("slots", torch.tensor(S, dtype=torch.long), persistent=False)

    def key_at(self, per, c):
        p = per.p[:, :, self.slots]
        look = p.new_zeros((*p.shape[:2], 81)).scatter(-1, M.window(per.fix), 1.0)[:, :, self.slots]
        # Preserve the shape of the Phase 2 interface. No direct outcome columns in the visual key.
        cond = torch.cat(
            [
                per.v.float(),
                c["motion"].float(),
                torch.zeros_like(c["motion"]).float(),
                F.one_hot(c["prev_action"] + 1, 18).float(),
            ],
            -1,
        )
        b, t = p.shape[:2]
        local = torch.cat(
            [
                p.float(),
                cond[:, :, None, :].expand(-1, -1, N, -1),
                look[..., None],
                self.where(self.slots)[None, None].expand(b, t, -1, -1),
            ],
            3,
        )
        return self.key(local)


class SpatialRun(M.PlaceReads):
    def __init__(self, m, db, xs, ts, fix, how="on"):
        super().__init__(m.denoiser.place, {})
        self.head = m.visual
        self.fix = fix
        self.how = how
        self.parts = []
        if how == "deny":
            return
        vals = db.rows["sensory"].reshape(-1, 4, 16)
        keys = db.rows["visual_key"].reshape(-1, 64)
        self.val = vals
        self.key = keys
        count, idx, clock, col = pairs(xs, ts, db.t, how == "wrong")
        end = count.cumsum()
        # No observation is dropped. Split the backward working set only.
        a = 0
        while a < len(count):
            lo = int(end[a - 1]) if a else 0
            b = max(a + 1, int(np.searchsorted(end, lo + 131072, side="right")))
            hi = int(end[b - 1])
            self.parts.append(
                (a, b, gpu(idx[lo:hi]), gpu(col[lo:hi] - a), gpu(clock[lo:hi]), gpu(end[a:b] - lo))
            )
            a = b

    def part(self, q, null, kv, vv, idx, col, clock, end):
        clock = self.head.clock(clock)
        return segment(q, null, kv, vv, clock, idx, col, None, end, self.head.soft)

    def compute(self, x, s):
        h = self.head
        a = x[:, :, h.slots].float().flatten(0, 2)
        q = h.query(a)
        null = h.miss(q)
        out = []
        for i, j, idx, col, age, end in self.parts:
            if idx.numel() == 0:
                out.append(q.new_zeros((j - i, 4, 16)).float())
                continue
            args = (q[i:j], null[i:j], self.key, self.val[:, s], idx, col, age, end)
            z = (
                checkpoint(self.part, *args, use_reentrant=False, preserve_rng_state=False)
                if torch.is_grad_enabled()
                else self.part(*args)
            )
            out.append(z)
        z = torch.einsum("chj,hkj->ck", torch.cat(out), h.output[s])
        buf = z.new_zeros((*self.fix.shape[:2], M.NT, 16))
        buf[:, :, h.slots] = z.view(*self.fix.shape[:2], N, 16)
        return buf

    def __call__(self, i, x):
        if self.how == "deny":
            return x
        s = i // 2
        if s not in self.reads:
            # Capture the graph once outside the block's rematerialization, as in Saccade's PlaceRun.
            with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda v: v):
                self.reads[s] = self.compute(x, s)
        return self.mem.inject(i, x, self.reads[s])

    def teacher(self, rows):
        if self.how == "deny":
            return None
        return super().teacher(rows)

    def next_state(self):
        return None
