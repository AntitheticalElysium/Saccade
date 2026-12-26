"""One way of asking (saccade/design/EYE_AND_MEMORY.md): what every asker shares, and what is its own. The same file serves both worlds (build.py).

    a memory, a question and an answer are the same kind of thing: an experience, some of whose parts are filled
    score(memory) = sharpness . sum over the parts of share(part) . likeness(question's part, memory's part)  -  recency . log(age)
    what comes back = the memories, each counting for softmax(score), beside "nothing", which has a score of its own

Shared by all askers:
    Fields      the key of a memory. A part is a field, and a field is whatever one of the agent's organs delivers: each code is centred, scaled, and seen through a few
                learned views, each of unit length, so that a likeness is a cosine. A field that isn't there leaves its place empty, and an empty place is like nothing.
Each asker's own:
    Question    what it puts in each part, how much each part counts (the shares add up to 1), how sharp the choice is, how much recency matters: all from its own state.
    contents    what it reads of the memories that come back (its own module's affair).

Recall is the denoiser's way of asking many short lists at once: each cell of a frame asks the few sightings of its own spot. Mamba asks the moments of its world
(Recollection, in model.py), written out as above. The motor asks everything, in motor.py, with PyTorch's own attention. The trials hold all three against the plainest form.
"""
import contextlib, functools, itertools, math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

EPS = 1e-2                                                               # a part shorter than about .1 is as good as empty


def unit(x):
    """Unit length, and nothing where there is nothing."""
    return x / (x.square().sum(-1, keepdim=True) + EPS).sqrt()


def spread(low, high, n):
    """n values from low to high, each the same number of times the one before (ALiBi's way of giving each head its own slope, arXiv 2108.12409)."""
    return torch.logspace(math.log10(low), math.log10(high), n) if n > 1 else torch.tensor([math.sqrt(low * high)])


class Fields(nn.Module):
    """The key of a memory, field by field. things: {field: size} of what is seen, one code per cell; moments: {field: size} of the whole moment. Every field takes
    `views` views of view_thing or view_moment numbers in the key. The moments' part has room for `slots` fields: a new organ takes a free one. NEXT: the fields that arrive
    with the next frame: what comes of a moment isn't known in it."""
    NEXT = ("came", "surprised")

    def __init__(self, things, moments, a):
        super().__init__()
        self.things, self.moments, self.views, self.rate, self.floor = dict(things), dict(moments), a["views"], a["rate"], a["floor"]
        self.kt, self.km, self.slots = a["view_thing"], a["view_moment"], a["slots"]
        assert len(moments) <= self.slots, "no room in the key for another organ"
        self.view = nn.ModuleDict({n: nn.Linear(s + 1, self.views * k, bias=False) for f, k in ((things, self.kt), (moments, self.km)) for n, s in f.items()})
        for n, l in self.view.items():                                   # each view begins as the code itself, turned (a small code keeps its likenesses exactly)
            with torch.no_grad():
                l.weight.copy_(torch.cat([nn.init.orthogonal_(torch.empty(len(l.weight) // self.views, l.weight.shape[1])) for _ in range(self.views)]))
        for n, s in {**things, **moments}.items():
            self.register_buffer(f"mean_{n}", torch.zeros(s)), self.register_buffer(f"var_{n}", torch.full((s,), torch.nan))
        self.register_buffer("on", torch.tensor([n not in a["late"] for n in moments] + [False] * (self.slots - len(moments))))     # the organs that have joined
        self.late, self.watching = dict(a["late"]), False                # watching: the trainer's own pass, the only one that learns how codes are spread
        self.asker, self.felt = None, {}                                 # for whom the key is being made, and what each asker's loss asks of each view

    @property
    def T(self):
        """Numbers of the key that belong to a thing; M: to a moment."""
        return len(self.things) * self.views * self.kt

    @property
    def M(self):
        return self.slots * self.views * self.km

    def sizes(self):
        """The parts' sizes, in the key's order."""
        return [self.kt] * (len(self.things) * self.views) + [self.km] * (self.slots * self.views)

    def there(self):
        """Which parts the world has at all."""
        return torch.cat([self.on.new_ones(len(self.things) * self.views), self.on.repeat_interleave(self.views)])

    def join(self, frames):
        """The late organs whose time has come join."""
        for i, n in enumerate(self.moments):
            if n in self.late and frames >= self.late[n]:
                self.on[i] = True

    @torch.no_grad()
    def observe(self, name, x, there=None):
        """How a code is spread, as a running mean."""
        x = x.float().flatten(0, -2) if there is None else x.float()[there]
        if not (self.watching and len(x)):
            return
        mean, var = getattr(self, f"mean_{name}"), getattr(self, f"var_{name}")
        rate = 1. if bool(var.isnan().any()) else self.rate
        m = x.mean(0)
        v = (x - (m if rate == 1 else mean)).square().mean(0)
        mean.lerp_(m, rate)
        var.copy_(v if rate == 1 else var.lerp(v, rate))

    def standard(self, name, x):
        std = getattr(self, f"var_{name}").nan_to_num(1.).sqrt().clamp(min=self.floor)
        return ((x.float() - getattr(self, f"mean_{name}")) / std).clamp(-10, 10)

    def part(self, name, x, there=None):
        """A field's place in the key [.., views * k]. there [..]: whether the memory has it."""
        there = x.new_ones(x.shape[:-1], dtype=torch.bool) if there is None else there
        return self.seen(name, self.standard(name, x) * there[..., None], there)

    def seen(self, name, z, there):
        """A field's place in the key, from its code as it stands in its own spread (nothing where it isn't there)."""
        view = self.view[name].weight
        if self.asker and torch.is_grad_enabled():
            view = view.view_as(view)                                    # (this asker's own use of the view: its gradient is told apart)
            view.register_hook(functools.partial(self.feel, (self.asker, name)))
        there = there.to(z.dtype)[..., None]                             # (a copy: the store goes on being written)
        return unit((F.linear(z, view[:, :-1]) + there * view[:, -1]).unflatten(-1, (self.views, -1))).flatten(-2)

    def feel(self, who, g):
        self.felt[who] = self.felt.get(who, 0) + g.detach()

    @contextlib.contextmanager
    def asked_by(self, who):
        self.asker = who
        try:
            yield
        finally:
            self.asker = None

    def whole(self, codes, there):
        """All that the organs delivered of whole moments, side by side, each in its own spread: what an asker can read of them. (A field that hasn't joined isn't `there` in any
        stored moment.)"""
        with torch.autocast("cuda", enabled=False):
            return torch.cat([self.standard(n, codes[n]) * there[n][..., None] for n in self.moments], -1)

    def moment(self, codes, there, whole=None):
        """The moments' part of the key [.., M]. codes: {field: [.., size]}, there: {field: [..]}; a field that isn't given, or hasn't joined, is empty. whole: the codes as whole()
        has laid them out, all of them, if that is done already."""
        with torch.autocast("cuda", enabled=False):
            if whole is None:
                out = [self.part(n, codes[n], there[n] & self.on[i]) if n in codes else None for i, n in enumerate(self.moments)]
            else:
                out = [self.seen(n, z, there[n]) for n, z in zip(self.moments, whole.split(list(self.moments.values()), -1), strict=True)]
        like = next(o for o in out if o is not None)
        return torch.cat([like.new_zeros(like.shape) if o is None else o for o in out] + [like.new_zeros(*like.shape[:-1], self.M - len(out) * like.shape[-1])], -1)

    def thing(self, look, sharp, at):
        """The things' part [.., cells, T]: the look of each cell, and the sharp look of the few the eye covered: sharp [.., G, size], at [.., G]: which cell (-1: none
        of the world's)."""
        with torch.autocast("cuda", enabled=False):
            a = self.part("look", look)
            b = self.part("sharp", sharp, at >= 0)
            full = a.new_zeros(*a.shape[:-1], b.shape[-1]).scatter_add(-2, at.clamp(min=0)[..., None].expand_as(b), b)      # (a -1 is empty and adds nothing)
        return torch.cat([a, full], -1)


class Question(nn.Module):
    """How an asker with a state of width W asks: `heads` questions from each state, over parts of the given sizes. begin: {"sharp": (low, high), "fresh": (low, high), "lean":
    how far apart the shares are}. tokens: states that begin different from each other. one: the questions of a state hold the same contents and weigh them differently.
    empty: the contents begin as what is given (what is present), and change as the asker learns; otherwise they are the state's own from the start."""

    def __init__(self, W, sizes, heads, begin, tokens=1, one=False, empty=True):
        super().__init__()
        self.H, self.D, self.P, self.one = heads, sum(sizes), len(sizes), one
        self.register_buffer("part", torch.arange(self.P).repeat_interleave(torch.tensor(sizes)), persistent=False)
        self.runs = [(n, len(list(g))) for n, g in itertools.groupby(sizes)]          # parts of one size, side by side: (size, how many)
        self.norm = nn.RMSNorm(W, eps=1e-5)
        self.wish = nn.Linear(W, self.D * (1 if one else heads), bias=False)
        self.lean, self.sharp, self.fresh, self.none = nn.Linear(W, heads * self.P, bias=False), *(nn.Linear(W, heads, bias=False) for _ in range(3))
        for l in (self.lean, self.sharp, self.fresh, self.none) + ((self.wish,) if empty else ()):
            nn.init.zeros_(l.weight)
        n = tokens * heads
        mix = lambda v: v[torch.randperm(n)].view(tokens, heads) if tokens > 1 else v.view(tokens, heads)
        self.lean0 = nn.Parameter(torch.randn(tokens, heads, self.P) * begin["lean"])
        self.sharp0, self.fresh0 = nn.Parameter(mix(spread(*begin["sharp"], n)).log()), nn.Parameter(mix(spread(*begin["fresh"], n)).log())
        self.none0 = nn.Parameter(torch.zeros(tokens, heads))

    def forward(self, h, there, given=None):
        """h [.., tokens, W]; there [P]: the parts that the world has; given [.., tokens, D]. -> contents [.., tokens, (heads,) D], each part of unit length; counts
        [.., tokens, heads, P]: sharpness times share; fresh, none [.., tokens, heads]."""
        with torch.autocast("cuda", enabled=False):
            s = self.norm(h.float())
            y = self.wish(s)
            y = y if self.one else y.unflatten(-1, (self.H, self.D))
            if given is not None:
                y = y + (given if self.one else given.unsqueeze(-2)).float()
            y = torch.cat([unit(z.unflatten(-1, (c, n))).flatten(-2) for z, (n, c) in zip(y.split([n * c for n, c in self.runs], -1), self.runs)], -1)
            lean = (self.lean0 + self.lean(s).unflatten(-1, (self.H, self.P))).masked_fill(~there, -torch.inf)
            count = lean.softmax(-1) * (self.sharp0 + self.sharp(s)).clamp(max=6.).exp()[..., None]
            return y, count, (self.fresh0 + self.fresh(s)).clamp(max=5.).exp(), self.none0 + self.none(s)


# ---- the world's asking: every cell of a frame asks the sightings of its own spot, a short list each

@triton.jit
def held(x):
    return tl.maximum(x, -float("inf"))


@triton.jit
def _recall(Y, C, Fresh, None_, W, KT, KM, V, Src, Where, Spans, Pair, Quality, O, Seen, Stats, GO, GS, DY, DC, DF, DE, DW, Edge, Dest,
            TLEN: tl.constexpr, NEW: tl.constexpr, NS: tl.constexpr, H: tl.constexpr, T: tl.constexpr, NT: tl.constexpr, M: tl.constexpr, NM: tl.constexpr,
            D: tl.constexpr, PAIR: tl.constexpr, WIDE: tl.constexpr, TABLE: tl.constexpr, BACK: tl.constexpr, BLOCK: tl.constexpr):
    """One cell's questions, all its heads together. KT [sightings, T] in NT parts, KM [rows, M] in NM parts: the two halves of the key."""
    i = tl.program_id(0)
    h, a, u, p, r = tl.arange(0, H), tl.arange(0, D), tl.arange(0, NT), tl.arange(0, WIDE), tl.arange(0, BLOCK)
    w = tl.arange(0, NM)
    idx, cell = i // NS, i % NS
    now = tl.load(Where + idx)
    base, count = tl.load(Spans + i * 2), tl.load(Spans + i * 2 + 1)
    yt, ym = tl.load(Y + i * (T + M) + tl.arange(0, T)).to(tl.float32), tl.load(Y + i * (T + M) + T + tl.arange(0, M)).to(tl.float32)
    ct = tl.load(C + (i * H + h[:, None]) * (NT + NM) + u[None, :]).to(tl.float32)
    cm = tl.load(C + (i * H + h[:, None]) * (NT + NM) + NT + w[None, :]).to(tl.float32)
    fresh, empty = tl.load(Fresh + i * H + h).to(tl.float32), tl.load(None_ + i * H + h).to(tl.float32)
    lie = tl.load(W + (i * H + h[:, None]) * WIDE + p[None, :]).to(tl.float32)      # (zero after the PAIR first)
    newest = tl.log(tl.maximum(now - tl.load(Src + base + tl.maximum(count, 1) - 1, count > 0, other=0) // NS, 1).to(tl.float32))
    peak, denom = empty, tl.full((H,), 1., tl.float32)
    acc, seen = tl.full((H, D), 0., tl.float32), tl.full((H, WIDE), 0., tl.float32)
    if BACK:
        go, gs = tl.load(GO + (i * H + h[:, None]) * D + a[None, :]), tl.load(GS + (i * H + h[:, None]) * WIDE + p[None, :])
        total = tl.sum(go * tl.load(O + (i * H + h[:, None]) * D + a[None, :]), 1) + tl.sum(gs * tl.load(Seen + (i * H + h[:, None]) * WIDE + p[None, :]), 1)
        logz = tl.load(Stats + i * H + h)
        dyt, dym, df = tl.full((NT, T // NT), 0., tl.float32), tl.full((NM, M // NM), 0., tl.float32), tl.full((H,), 0., tl.float32)      # what the contents are owed,
        dct, dcm = tl.full((H, NT), 0., tl.float32), tl.full((H, NM), 0., tl.float32)                                                   # and each question's counts
    for start in range(0, count, BLOCK):                                 # the newest sighting first
        ok = start + r < count
        at = base + count - 1 - start - r
        off = tl.load(Src + at, ok, other=0)
        frame = off // NS
        age = tl.log(tl.maximum(now - frame, 1).to(tl.float32))
        kt = tl.load(KT + off[:, None] * T + tl.arange(0, T)[None, :], ok[:, None], other=0.).to(tl.float32)
        km = tl.load(KM + frame[:, None] * M + tl.arange(0, M)[None, :], ok[:, None], other=0.).to(tl.float32)
        val = tl.load(V + off[:, None] * D + a[None, :], ok[:, None], other=0.).to(tl.float32)
        if TABLE:                                                        # how the two views lie: by the two cells, or sighting by sighting
            lay = ((off % NS) * NS + cell) * PAIR
        else:
            lay = at * PAIR
        said = tl.load(Pair + lay[:, None] + p[None, :], ok[:, None] & (p[None, :] < PAIR), other=0.)
        said = tl.where(p[None, :] == PAIR, 1., tl.where(p[None, :] == PAIR + 1, age[:, None], said))      # ... then 1, and the age: what the asker is told
        lt = tl.sum(tl.reshape(kt * yt[None, :], (BLOCK, NT, T // NT)), 2)                   # the likeness of each part [BLOCK, parts]
        lm = tl.sum(tl.reshape(km * ym[None, :], (BLOCK, NM, M // NM)), 2)
        z = tl.sum(lt[:, None, :] * ct[None, :, :], 2) + tl.sum(lm[:, None, :] * cm[None, :, :], 2) + tl.sum(said[:, None, :] * lie[None, :, :], 2)
        z = z - (age - newest)[:, None] * fresh[None, :] + tl.load(Quality + frame, ok, other=0.)[:, None]
        z = tl.where(ok[:, None], z, -float("inf"))                      # [BLOCK, H]
        if BACK:
            q = tl.exp(z - logz[None, :])
            dz = q * (tl.sum(go[None, :, :] * val[:, None, :], 2) + tl.sum(gs[None, :, :] * said[:, None, :], 2) - total[None, :])
            dz = tl.where(ok[:, None], dz, 0.)
            # (a sum over few heads or rows of a plain product is turned by Triton 3.7.1 into a matrix product, and counted twice when it runs over 4 values: `held`, which
            # changes nothing, keeps it a sum)
            wt, wm = tl.sum(held(dz[:, :, None] * ct[None, :, :]), 1), tl.sum(held(dz[:, :, None] * cm[None, :, :]), 1)      # how much each part of each sighting moves
            dyt += tl.sum(tl.reshape(kt, (BLOCK, NT, T // NT)) * wt[:, :, None], 0)
            dym += tl.sum(tl.reshape(km, (BLOCK, NM, M // NM)) * wm[:, :, None], 0)
            dct += tl.sum(held(dz[:, :, None] * lt[:, None, :]), 0)
            dcm += tl.sum(held(dz[:, :, None] * lm[:, None, :]), 0)
            df -= tl.sum(dz * (age - newest)[:, None], 0)
            seen += tl.sum(dz[:, :, None] * said[:, None, :], 0)
            if NEW > 0:                                                  # the chunk's own rows: their gradient's edges, at most one per cell and asking frame
                lane, col = idx // TLEN, idx % TLEN - (TLEN - NEW)
                v = frame - now + col
                use = ok & (v >= 0) & (v < NEW) & (col >= 0)
                edge = ((lane * NEW + v) * NS + off % NS) * NEW + col
                tl.store(Dest + edge, i, use)
                tl.store(Edge + edge[:, None] * 2 * H + h[None, :], dz, use[:, None])
                tl.store(Edge + edge[:, None] * 2 * H + H + h[None, :], q, use[:, None])
        else:
            top = tl.maximum(peak, tl.max(z, 0))
            fall = tl.exp(peak - top)
            q = tl.exp(z - top[None, :])
            denom = denom * fall + tl.sum(q, 0)
            acc = acc * fall[:, None] + tl.sum(q[:, :, None] * val[:, None, :], 0)
            seen = seen * fall[:, None] + tl.sum(q[:, :, None] * said[:, None, :], 0)
            peak = top
    if BACK:
        tl.store(DY + i * (T + M) + tl.arange(0, T), tl.reshape(dyt, (T,)))
        tl.store(DY + i * (T + M) + T + tl.arange(0, M), tl.reshape(dym, (M,)))
        tl.store(DC + (i * H + h[:, None]) * (NT + NM) + u[None, :], dct)
        tl.store(DC + (i * H + h[:, None]) * (NT + NM) + NT + w[None, :], dcm)
        tl.store(DF + i * H + h, df)
        tl.store(DE + i * H + h, -tl.exp(empty - logz) * total)
        tl.store(DW + (i * H + h[:, None]) * WIDE + p[None, :], tl.where(p[None, :] < PAIR, seen, 0.))
    else:
        tl.store(O + (i * H + h[:, None]) * D + a[None, :], acc / denom[:, None])
        tl.store(Seen + (i * H + h[:, None]) * WIDE + p[None, :], seen / denom[:, None])
        tl.store(Stats + i * H + h, peak + tl.log(denom))


@triton.jit
def _sources(Y, C, GO, Edge, Dest, DT, DM, DV, NEW: tl.constexpr, NS: tl.constexpr, H: tl.constexpr, T: tl.constexpr, NT: tl.constexpr, M: tl.constexpr,
             NM: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    """What a sighting of the chunk's own is owed by the frames that asked it: the gradient of its key and of its contents."""
    i = tl.program_id(0)
    h, a, u, w, r, t, m = tl.arange(0, H), tl.arange(0, D), tl.arange(0, NT), tl.arange(0, NM), tl.arange(0, BLOCK), tl.arange(0, T), tl.arange(0, M)
    dt, dm, dv = tl.full((T,), 0., tl.float32), tl.full((M,), 0., tl.float32), tl.full((D,), 0., tl.float32)
    for start in range((i // NS) % NEW + 1, NEW, BLOCK):                 # a row comes before every frame that asks it
        e = i * NEW + start + r
        d = tl.load(Dest + e, start + r < NEW, other=-1)
        ok = d >= 0
        dz, q = tl.load(Edge + e[:, None] * 2 * H + h[None, :], ok[:, None], other=0.), tl.load(Edge + e[:, None] * 2 * H + H + h[None, :], ok[:, None], other=0.)
        ask = d[:, None, None] * H + h[None, :, None]
        ct = tl.load(C + ask * (NT + NM) + u[None, None, :], ok[:, None, None], other=0.).to(tl.float32)
        cm = tl.load(C + ask * (NT + NM) + NT + w[None, None, :], ok[:, None, None], other=0.).to(tl.float32)
        yt = tl.load(Y + d[:, None] * (T + M) + t[None, :], ok[:, None], other=0.).to(tl.float32)
        ym = tl.load(Y + d[:, None] * (T + M) + T + m[None, :], ok[:, None], other=0.).to(tl.float32)
        dlt, dlm = tl.sum(dz[:, :, None] * ct, 1), tl.sum(dz[:, :, None] * cm, 1)
        dt += tl.reshape(tl.sum(dlt[:, :, None] * tl.reshape(yt, (BLOCK, NT, T // NT)), 0), (T,))
        dm += tl.reshape(tl.sum(dlm[:, :, None] * tl.reshape(ym, (BLOCK, NM, M // NM)), 0), (M,))
        dv += tl.sum(tl.sum(q[:, :, None] * tl.load(GO + ask * D + a[None, None, :], ok[:, None, None], other=0.), 1), 0)
    tl.store(DT + i * T + t, dt)
    tl.store(DM + i * M + m, dm)
    tl.store(DV + i * D + a, dv)


class Recall(torch.autograd.Function):
    """y [Q, T + M]: what each asking cell's questions hold; count [Q, H, parts]: how much each part counts in each; fresh, none [Q, H]; lie [Q, H, wide]: how much it
    matters how the two views lie to each other (zero after the first `pair`). key [sightings, T], kin [rows, M], val [sightings, D]: the store, without gradient. src: the
    sightings' ids, sorted by spot, then time; where [frames]: each asking frame's row; spans [Q, 2]: each question's (start, count) in src; pair: how two views lie [NS, NS, n],
    by the two cells, or [len(src), n]; quality [rows]. fresh rows (key [B, new, NS, T], kin [B, new, M], values [B, new, NS, D]): the last `new` rows that the frames
    [B, length] can ask, attached. -> what each question is told [Q, H, D], and the average of `pair`, of 1 and of the log age under the same weights [Q, H, wide]."""

    @staticmethod
    def forward(ctx, y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
        tensors = tuple(x.contiguous() for x in (y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality))
        (Q, H, P), T, wide = count.shape, key.shape[1], lie.shape[2]
        out, seen = torch.empty((Q, H, val.shape[1]), device=y.device), torch.empty((Q, H, wide), device=y.device)
        stats = torch.empty((Q, H), device=y.device)
        ctx.n = new[0].shape[1] if new else 0
        ctx.args = dict(TLEN=length if new else 1, NEW=ctx.n, NS=Q // len(where), H=H, T=T, NT=nt, M=kin.shape[1], NM=P - nt, D=val.shape[1], PAIR=pair.shape[-1], WIDE=wide,
                        TABLE=pair.ndim == 3)
        if Q:
            _recall[(Q,)](*tensors, out, seen, stats, *([None] * 9), BACK=False, BLOCK=16, num_warps=4, enable_fp_fusion=False, **ctx.args)
        ctx.save_for_backward(*tensors, out, seen, stats)
        ctx.like = [f.dtype for f in new]
        return out, seen

    @staticmethod
    def backward(ctx, go, gs):
        y, count, fresh, none, lie, *_ = tensors = ctx.saved_tensors
        a, new, go, gs, dev = ctx.args, ctx.n, go.contiguous(), gs.contiguous(), y.device
        (Q, H, P), NS = count.shape, a["NS"]
        dy, dc, df, de, dw = (torch.empty(x.shape, device=dev) for x in (y, count, fresh, none, lie))
        edge = dest = None
        if new:
            cells = Q // a["TLEN"] * new                                 # the fresh rows' cells
            dest = torch.full((cells, new), -1, device=dev, dtype=torch.int32)
            edge = torch.empty((cells, new, 2 * H), device=dev)
        _recall[(Q,)](*tensors, go, gs, dy, dc, df, de, dw, edge, dest, BACK=True, BLOCK=16, num_warps=4, enable_fp_fusion=False, **a)
        owed = ()
        if new:
            dt, dm, dv = (torch.empty((cells, n), device=dev) for n in (a["T"], a["M"], a["D"]))
            _sources[(cells,)](y, count, go, edge, dest, dt, dm, dv, *(a[k] for k in ("NEW", "NS", "H", "T", "NT", "M", "NM", "D")), 16, num_warps=4, enable_fp_fusion=False)
            B = cells // (new * NS)
            owed = dt.view(B, new, NS, -1).to(ctx.like[0]), dm.view(B, new, NS, -1).sum(2).to(ctx.like[1]), dv.view(B, new, NS, -1).to(ctx.like[2])
        return (dy.to(y.dtype), dc.to(count.dtype), df.to(fresh.dtype), de.to(none.dtype), dw.to(lie.dtype), *([None] * 10), *owed)
