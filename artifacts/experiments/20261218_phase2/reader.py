"""Query the independent evidence inside the trained denoiser. No labels enter these operations."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from types import SimpleNamespace
from layout import ROOT, RUN, SLOT, lane, inventory
from encode import M, T, CK, DEV, guard
from cohorts import eligible

SEEDS = (1812, 1813)
CAL = np.load(ROOT / "calibration.npz")["score"]


def base():
    torch.cuda.set_per_process_memory_fraction(0.70)
    ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
    m = M.M0(ck["cfg"]).eval().to(DEV)
    m.load_state_dict(ck["model"])
    return m.requires_grad_(False)


def data(world):
    guard()
    b, j = divmod(world, 24)
    z = lane(b, j)
    d, k = inventory(z)
    x = SimpleNamespace(z=z, d=d, truth=k, world=world, n=int(z["n"]))
    x.allowed = eligible(z, d)
    x.total = np.bincount(d["a"][:, SLOT].ravel(), minlength=len(d["src"]))[d["a"][:, SLOT]]
    x.raw = {}
    for key in ("p", "v", "g", "fix", "val", "strength", "bp"):
        buf = np.load(RUN / f"{b}_{key}.npy", mmap_mode="r")[j, : x.n]
        x.raw[key] = buf
    return x


def device(x):
    d, z = x.d, x.z

    def to(a):
        return torch.tensor(np.asarray(a), device=DEV)

    for key, v in x.raw.items():
        setattr(x, key, to(v))
    x.fix = x.fix.long()
    x.slots = to(SLOT).long()
    n = x.n
    x.pos = to(z["position"]).long()
    x.prev = to(z["prev"]).long()
    x.first = to(d["first"]).long()
    x.bp = x.bp.float()
    x.val = x.val.permute(0, 2, 1, 3).contiguous()
    x.exposed = x.p.flatten(1).roll(1, 0)
    x.exposed[to(z["first"])] = 0
    look = torch.zeros((n, 81), device=DEV)
    look.scatter_(1, M.window(x.fix), 1.0)
    x.look = look
    # Local sensor measurement and incoming transition context. No place read in this value.
    record = torch.cat(
        [
            to(z["delta"]).float(),
            to(z["reward"])[:, None],
            to(z["done"])[:, None].float(),
            F.one_hot(x.prev + 1, 18).float(),
        ],
        1,
    )
    x.cond = torch.cat([x.v.float(), record], 1)
    x.source = to(d["src"]).long()
    return x


def recall_count(x, ts, replay):
    d = x.d
    if replay:
        return x.total[ts]
    return d["amount"][ts][:, SLOT]


def memory(x, t, replay=False):
    t = np.asarray(t, dtype=np.int64)
    count = recall_count(x, t, replay)
    start = x.d["a"][t][:, SLOT]
    lengths = count.flatten()
    col = np.repeat(np.arange(len(lengths)), lengths)
    source = np.arange(len(col)) + np.repeat(start.ravel() + lengths - np.cumsum(lengths), lengths)
    flat = x.d["src"][source]
    ts, slot = flat // 81, flat % 81
    dest = col % len(SLOT)
    batch = col // len(SLOT)
    when = t[batch]
    clock = np.full(len(t), x.n + 5) if replay else t.copy()
    ages = clock[batch] - ts
    assert (ages > 0).all()
    if not replay:
        assert ((ages >= 5) | (x.z["life"][ts] < x.z["life"][when])).all()
    assert np.array_equal(x.z["scope"][ts], x.z["scope"][when])
    y = (x.z["position"][ts] - x.z["position"][when]).astype(np.int32) + 63
    weight = CAL[y[:, 0], y[:, 1], dest]
    assert (weight > 0.7047).all()

    def to(a):
        return torch.tensor(a, device=DEV)

    f = SimpleNamespace(
        x=x,
        t=to(t),
        rows=t,
        b=len(t),
        size=len(SLOT) * len(t),
        count=to(lengths),
        col=to(col),
        evt=to(ts.astype("int64")),
        slot=to(slot.astype("int64")),
        age=to(ages).float(),
        scale=to(weight),
        replay=replay,
        flat=to(flat.astype("int64")),
    )
    f.missing = f.count == 0
    return f


def softmax(f, logit, na):
    z = logit.float()
    blank = na.float()
    peak = blank.detach().scatter_reduce(0, f.col, z.detach(), "amax")
    u = torch.exp(z - peak[f.col])
    v = torch.exp(blank - peak)
    den = v.scatter_add(0, f.col, u)
    return u / den[f.col], v / den


def add(f, vals):
    return torch.zeros(f.size, vals.shape[-1], device=DEV, dtype=vals.dtype).index_add(0, f.col, vals)


class Head(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.key = nn.Sequential(nn.Linear(16 + 30 + 1, 40), nn.SiLU(), nn.Linear(40, 24))
        self.clock = nn.Sequential(nn.Linear(2, 24), nn.SiLU(), nn.Linear(24, 24))
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 24))
        self.content = nn.Sequential(nn.LayerNorm(1296), nn.Linear(1296, 64, bias=False))
        self.act = nn.Embedding(18, 64)
        nn.init.normal_(self.act.weight, std=0.015)
        self.strength = nn.Parameter(torch.tensor(1.8))
        self.miss = nn.Linear(24, 1)
        self.output = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(4)])
        for h in self.output:
            nn.init.eye_(h.weight)

    def inputs(self, f, cue=None, history=None, off=False):
        x = f.x
        evt, slot = (f.evt, f.slot) if history is None else history
        local = torch.cat([x.p[evt, slot].float(), x.cond[evt], x.look[evt, slot, None]], 1)
        relative = torch.stack([f.age.log(), (f.scale - 0.8) * 5], 1)
        f.keys = (self.key(local) + self.clock(relative)).float()
        f.event = evt
        f.origin = slot
        f.null_context = off
        # No one-hot row ID. Query and source features use the same observed antecedent.
        raw = x.exposed.float()
        context = F.normalize(self.content(raw).float() + self.act(x.prev + 1).float(), dim=-1)
        choice = f.t if cue is None else cue
        sim = context[choice] @ context.T
        f.match = sim[f.col // len(SLOT), evt] * self.strength.clamp(max=3.8).exp()
        if off:
            f.match = f.match * 0
        f.blend = []
        f.start = None

    def retrieve(self, f, x, i):
        layer = x[:, 0, f.x.slots]
        if i == 0:
            f.start = layer
        h = f.start if self.mode == "parallel" else layer
        if hasattr(f, "blind_queries"):
            h = f.blind_queries[i]
        q = self.query(h.float()).flatten(0, 1)
        z = (f.keys * q[f.col]).sum(-1) * 0.204124145 + f.match
        if hasattr(f, "deny"):
            z = z.masked_fill(f.deny, -torch.inf)
        w, n = softmax(f, z, self.miss(q).flatten())
        f.blend.append((w, n))
        vec = f.x.val[f.event, f.origin, i].float()
        out = self.output[i](add(f, w[:, None] * vec))
        return out.float()


def place_tokens(f, value, fix):
    buf = value.new_zeros(f.b, 82, 16)
    buf[:, f.x.slots] = value.reshape(f.b, -1, 16)
    return f.x.model.denoiser.place.tokens(buf.flatten(1)[:, None], fix)


class Hooks:
    def __init__(self, f, head, fix, override=None, mode=None):
        self.f, self.head, self.fix, self.override = f, head, fix, override
        self.mode = mode

    def __call__(self, i, x):
        f = self.f
        j = i // 2
        if i % 2 == 0:
            if self.override is None:
                y = self.head.retrieve(f, x, j)
                if self.mode == "cut" and j > 0:
                    raise ValueError("Use parallel forward override")
            else:
                y = self.override[:, j]
            self.buf = place_tokens(f, y, self.fix)
        return f.x.model.denoiser.place.inject(i, x, self.buf)


@torch.no_grad()
def records(x, model, t):
    # Closed form of the fixed S4D scan, excluding the frame being predicted.
    m = model.record
    if not hasattr(x, "power"):
        i = torch.arange(x.n, device=DEV)
        x.power = m.b.to(torch.complex128)[None] * m.a.to(torch.complex128)[None] ** i[:, None]
        x.power = torch.cat([x.power.real, x.power.imag], -1).float()
    age = t[:, None] - torch.arange(x.n, device=DEV)[None]
    valid = (age >= 1) & (age <= (t - x.first[t])[:, None])
    # zero for the previous life or future before the reduction.
    power = x.power[(age - 1).clamp(min=0)] * valid[..., None]
    vals = power.transpose(1, 2).reshape(-1, 64, x.n) @ x.p.float().view(x.n, -1)
    return vals.reshape(len(t), 2, 32, 81, 16).permute(0, 3, 1, 4, 2).flatten(-3)


@torch.no_grad()
def context(model, x, t, live, seed):
    den = model.denoiser
    b = len(t)
    fix = torch.ones(b, 1, 2, dtype=torch.long, device=DEV)
    cmd = x.prev[t, None]
    pos = x.pos[t, None]
    if not live:
        return dict(
            cache=den.new_cache(),
            cmd=cmd,
            bp=torch.zeros(b, 1, 256, device=DEV),
            record=model.record.zero(b, DEV)[:, None],
            fix=fix,
            pos=pos,
        )
    times = t[:, None] + torch.arange(-8, 1, device=DEV)
    assert (times[:, 0] >= x.first[t]).all()
    rec = records(x, model, times.flatten()).reshape(b, 9, 81, -1)
    p = times[:, :8]
    code = torch.full_like(p, M.shortcut_code(7, 2, den.k_max))
    gen = torch.Generator(device=DEV).manual_seed(int(seed))
    hist = M.context_noise(tuple(a[p].float() for a in [x.p, x.g, x.v]), 0.875, gen)
    with T.autocast(DEV, model.cfg):
        tok, ang = den.embed(hist, (model.belief.memory(x.bp[p]), rec[:, :8]), x.fix[p])
        condition = den.conds(code, x.prev[p])
        win = den._window(8, torch.zeros_like(p), torch.ones_like(p, dtype=torch.bool), DEV)
        phase = den.time_angles(torch.arange(8, device=DEV), x.pos[p], x.fix[p])
        cache = den.new_cache()
        cache["kv"] = []
        cache["t"] = 8
        for j, blk in enumerate(den.blocks):
            args = (phase, win, None, den.phys) if blk.temporal else (ang, None, None, den.phys)
            tok, new = blk(tok, condition, *args)
            if blk.temporal:
                cache["kv"].append(tuple(v[:, -4:].contiguous() for v in new))
    return dict(cache=cache, cmd=cmd, bp=x.bp[t, None], record=rec[:, 8:9], fix=fix, pos=pos)


def predict(model, ctx, f, head, noise, override=None, steps=1, cut=False, blind=False):
    den = model.denoiser
    p, v = noise
    b = len(p)
    g = p.new_zeros(b, 1, M.G, 64)
    ladder, level, dt = M.shortcut_ladder(model.cfg)
    ctr = (model.belief.memory(ctx["bp"]), ctx["record"])
    orig = head.mode if head is not None else None
    if cut:
        head.mode = "parallel"
    for tick, (k, tau) in enumerate(ladder):
        hook = Hooks(f, head, ctx["fix"], override)
        if head is not None:
            f.blend = []
        code = torch.full((b, 1), M.shortcut_code(k, level, den.k_max), device=DEV)
        if blind:
            # Same current noisy sample, same layer depth and context. Only the queries come
            # from the pass which has not received the earlier answers at this sampler step.
            saved = []

            def capture(i, x):
                if i % 2 == 0:
                    saved.append(x[:, 0, f.x.slots])
                return x

            den.step((p, g, v), code, ctx["cmd"], ctr, ctx["fix"], ctx["cache"], place=capture, pos=ctx["pos"])
            assert len(saved) == 4
            f.blind_queries = saved
        y = den.step((p, g, v), code, ctx["cmd"], ctr, ctx["fix"], ctx["cache"], place=hook, pos=ctx["pos"])[0]
        if blind:
            del f.blind_queries
        yp = y[0].float().clamp(-3, 3)
        yv = y[2].float().clamp(-3, 3)
        if tick + 1 == steps:
            if cut:
                head.mode = orig
            return yp[:, 0], yv[:, 0]
        p = p + (yp - p) / (1 - tau) * dt
        v = v + (yv - v) / (1 - tau) * dt
    raise ValueError(steps)


def random_noise(n, seed):
    gen = torch.Generator(device=DEV).manual_seed(int(seed))
    return tuple(torch.randn((n, 1, *s), device=DEV, generator=gen) for s in [(81, 16), (8,)])
