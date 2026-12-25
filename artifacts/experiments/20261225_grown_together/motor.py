"""The motor that grows beside the world (PLAN.md): a few tokens next to the world's layers. They read what the world computes of the present and of the last frames, and four
times they ask the whole memory, in the way every asker does (asking.py). Nothing says what they ask, and nothing pictures for them what they should want.

    a question holds, to begin with, what is present: the light, its motion, its last command, what the display or the instruction says, what it believes, here
    what it wishes for instead (a look, a place, something good) it learns to put there; what is missing stays empty

What comes back is the whole of each memory, in the motor's own contents: the look and the sharp look, the moment, where it is from here, how long ago.

It decides twice with the same weights: before the look, from the coarse frame and the belief that Mamba predicted; and after it, from the glimpse and the corrected belief.
The second adds a correction that starts at zero (20261220_aw1_campaign: +6.6% over deciding only after the look).

It watches: it learns the next command of whoever is good in that world (watch.py), and nothing else. The world learns nothing from it. The one thing they share is the key.
From 20261224_maze_motor (motor.py, world.py), whose motor stood beside a finished world and asked in a way of its own.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from saccade import asking as AS, model as M

try:
    from saccade import space as SP                                      # the mazes: places are points in space
except ImportError:
    SP = None                                                            # Craftax: rows and columns

AXES, WIDTH, FAR = 3, 256, 95.                                           # a memory's key and contents as the motor asks them (flash attention's widest); beyond: the sky
ASKERS = ("denoiser", "mamba", "motor")                                  # who pulls on the shared key


class Listen(TorchFunctionMode):
    """Keeps the keys and values of every attention made inside it."""

    def __init__(self):
        super().__init__()
        self.heard = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            self.heard.append(args[1:3])
        return func(*args, **(kwargs or {}))


def body(pose):
    """The camera's own axes in the world: ahead, left, up [..., 3, 3]. No floor and no upright body is assumed."""
    v = SP.view(pose)[..., :3]
    ahead = F.normalize(v[..., 2, :], dim=-1)
    right = F.normalize(v[..., 0, :] - (v[..., 0, :] * ahead).sum(-1, keepdim=True) * ahead, dim=-1)
    return torch.stack([ahead, -right, torch.linalg.cross(right, ahead, dim=-1)], -2)


def standing(store):
    """Craftax: from a frame's position to the spot where the body stands, view cell 31: between its neighbours (its own cell shows the body, never the world)."""
    return store.offset[store.slot[[30, 32]].long()].float().mean(0)


def places(store, stop):
    """Where each stored cell's spot is [n, stop, S, 3] and whether it is one (not the sky); where the body stood [n, stop, 3], and which way it faced."""
    if SP is not None:
        return store.point[:, :stop, :, :3], store.point[:, :stop, :, 3] < FAR, store.eye[:, :stop], store.ahead[:, :stop]
    pos, flat = store.pos[:, :stop].float(), lambda x: F.pad(x, (0, 1))
    spot = flat(pos[:, :, None] + store.offset.float())
    ahead = torch.tensor([1., 0., 0.], device=pos.device).expand(*pos.shape[:2], 3)
    return spot, torch.ones(spot.shape[:-1], dtype=torch.bool, device=pos.device), flat(pos + standing(store)), ahead


def here(pos, store):
    """Where the body stands at the asking frames [B, S, 3], and its own axes [B, S, 3, 3]."""
    if SP is not None:
        return SP.eye(pos), body(pos)
    p = F.pad(pos.float() + standing(store), (0, 1))
    return p, torch.eye(3, device=pos.device).expand(*p.shape[:-1], 3, 3)


class Take(torch.autograd.Function):
    """Rows of a table, in bf16; what each row is owed is added up in full precision, a piece at a time."""

    @staticmethod
    def forward(ctx, table, i):
        ctx.save_for_backward(i)
        ctx.like = table.shape, table.dtype
        return table.to(torch.bfloat16)[i]

    @staticmethod
    def backward(ctx, g):
        (shape, dtype), i = ctx.like, ctx.saved_tensors[0]
        owed = g.new_zeros(shape, dtype=torch.float32)
        for a, b in zip(i.flatten().split(1 << 17), g.flatten(0, -2).split(1 << 17)):
            owed.index_add_(0, a, b.float())
        return owed.to(dtype), None


class Seen:
    """What the motor is given of S frames of B streams. layers: per world layer (keys, values [B, S, H, m, 64], allowed [B, S, m] or None), the frame's own tokens last;
    cond: that pass's conditioning; turn, turns: the angles of a token without a place, now and in the window's earlier frames; window [B, S, w + 1]: which of those are of this
    life; before, after: the belief predicted before the frame, and the one corrected by it; codes, there: what each organ delivers now; row, start [B, S]: the frame's row
    in the store, and the first of its world; pos: its geometry; tokens: how many the frame itself has."""

    def __init__(self, **k):
        self.__dict__.update(k)

    def streams(self, s):
        """The same, for the streams s alone."""
        return Seen(**each(self.__dict__, lambda x: x[s]))


def each(x, f):
    """f of every tensor in x, whatever holds them."""
    if torch.is_tensor(x):
        return f(x)
    if isinstance(x, dict):
        return {k: each(v, f) for k, v in x.items()}
    return type(x)(each(v, f) for v in x) if isinstance(x, (tuple, list)) else x


@torch.no_grad()
def look_on(model, cfg, a, store, dice):
    """The world's pass in its context role over frames it has just lived, asking its memory as in life. a: what p1_losses put aside (x: the percepts, memory: its belief
    tokens and record, before, after: the beliefs, c: the chunk's fields; context frames first). The new frames' rows are in `store` already."""
    den, P, c = model.denoiser, cfg["data"]["context_prefix"], a["c"]
    (B, L), w = c["valid"].shape, den.window
    row = torch.arange(store.t - P, store.t + L - P, device=c["ts"].device).expand(B, -1)
    lane = torch.arange(B, device=row.device)[:, None].expand(B, L)
    world = c["world"].masked_fill(~c["valid"], -1)
    run = M.PlaceRun(den.place, store, lane, row, c["position"], world, c["episode"], store.t + L - P)
    with Listen() as heard:
        M.place_context(den, a["x"], c["prev_action"], a["memory"], c["fixation"], c["episode"], c["valid"], c["position"], run, cfg, dice)
    allowed, layers, n = den._window(L, c["episode"], c["valid"], row.device)[1][:, P:], [], M.NT + den.K
    for blk, kv in zip(den.blocks, heard.heard[1::2], strict=True):      # each layer attends twice, the coarse tokens, then the glimpse's: the second time to every token
        k, v = (z.unflatten(0, (B, -1)) for z in kv)                     # [B, L, H, n, 64]; temporal: [B, H, L, (w + 1) n, 64]
        layers.append((*(z.transpose(1, 2)[:, P:] for z in (k, v)), allowed.repeat_interleave(n, -1)) if blk.temporal else (k[:, P:], v[:, P:], None))
    s, time = slice(P, None), torch.arange(L, device=row.device)[P:].expand(B, -1).float()
    code = torch.full((B, L - P), M.shortcut_code(cfg["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max), device=row.device)
    turn = lambda t: F.pad((t[..., None] * den.f_time)[..., :-den.spatial], (0, den.spatial)).unsqueeze(-2)      # [.., 1, 32]
    at = slice(store.t, store.t + L - P)
    codes, there = store.split(den.place.fields, at)
    for name in den.place.fields.NEXT:                                   # what comes of a moment is in its row by now, but nobody knows it at that moment
        there[name] = torch.zeros_like(there[name])
    start = (store.world[:, None, :at.stop] == world[:, s, None]).int().argmax(-1)
    return Seen(layers=layers, cond=den.cond(code, c["prev_action"][:, s]), turn=turn(time), turns=turn(time[..., None] + torch.arange(-w, 0, device=row.device)), window=allowed,
                before=a["before"], after=a["after"], codes=codes, there=there, row=row[:, s], start=start, pos=c["position"][:, s], tokens=n)


class Ask(nn.Module):
    """One round of questions: every token asks a few."""

    def __init__(self, W, sizes, tokens, begin):
        super().__init__()
        self.question = AS.Question(W, sizes, begin["heads"], begin, tokens=tokens)
        self.back = nn.Linear(begin["heads"] * WIDTH, W)

    def pose(self, h, there, given, bulk):
        """h [F, 2, T, W] -> the questions as one vector each [F, 2 T heads, WIDTH], to be compared with the memories' (Motor.remember)."""
        y, count, fresh, none = self.question(h, there, given)
        q = y * count[..., self.question.part]
        end = torch.stack([fresh, torch.ones_like(fresh), none + bulk[:, None, None, None]], -1)     # against: minus the log age; not a memory at all; "nothing"
        return F.pad(torch.cat([q, end], -1), (0, WIDTH - q.shape[-1] - 3)).flatten(1, 3)

    def forward(self, h, there, given, bulk, key, contents, asked=None):
        q = self.pose(h, there, given, bulk).to(key.dtype)
        if asked is not None:
            asked.append(q)
        told = F.scaled_dot_product_attention(q[:, None], key[:, None], contents[:, None], scale=1.)[:, 0]
        return self.back(told.unflatten(1, (*h.shape[1:3], -1)).flatten(-2))


class Motor(nn.Module):
    def __init__(self, cfg, codes):
        """codes: how many numbers the organs deliver of a whole moment."""
        super().__init__()
        m, d, a = cfg["motor"], cfg["denoiser"], cfg["memory"]["asking"]
        W, self.T, self.entries, self.window = d["width"], m["tokens"], m["entries"], d["temporal_window"]
        self.start = nn.Parameter(torch.randn(self.T, W) * 0.5)
        self.layers = nn.ModuleList([M.Block(W, d["heads"], m["mlp_hidden"], (i + 1) % d["temporal_every"] == 0) for i in range(d["layers"])])
        for b in self.layers:
            b.mod.bias.data.view(6, W)[[2, 5]] = m["gate"]
        self.near = len(a["motor"]["periods"]) // 2 * AXES * 2           # numbers of one view of a place: the near waves, or the far ones
        things, moments = 2 * a["views"], a["slots"] * a["views"]
        sizes = [a["view_thing"]] * things + [a["view_moment"]] * moments + [self.near] * 4 + [AXES]     # ... where it is, near and far; where I stood, near and far; facing
        self.asks = nn.ModuleDict({str(i): Ask(W, sizes, self.T, a["motor"]) for i in range(0, d["layers"], d["layers"] // cfg["memory"]["stores"])})
        kin, belief = a["slots"] * a["views"] * a["view_moment"], cfg["belief"]["width"]
        self.moment, self.belief = nn.Linear(kin, W * self.T), nn.Linear(belief, W * self.T)      # a view of the present of its own for each token
        self.whole = nn.Linear(codes, m["moment"])                  # the whole moment, among its contents
        self.correct, self.norm, self.out = nn.Linear(W, W, bias=False), nn.RMSNorm(W, eps=1e-5), nn.Linear(W, cfg["data"]["actions"])
        for l in (self.correct, self.out):
            nn.init.zeros_(l.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("periods", 2 * math.pi / torch.tensor(a["motor"]["periods"], dtype=torch.float), persistent=False)

    # ---- memories

    def waves(self, x):
        """A place from here x [.., 3], in the body's axes and the world's units, as two codes of unit length: its near waves, then its far ones."""
        w = x[..., None] * self.periods                                  # [.., axes, periods]
        near, far = w.chunk(2, -1)
        return torch.cat([torch.cat([z.sin().flatten(-2), z.cos().flatten(-2)], -1) for z in (near, far)], -1) * (2 / self.near) ** .5

    def present(self, fields, seen):
        """What the questions hold to begin with [F, 2, 1, D]: nothing seen, the present moment (before the look: as it was believed), here and facing ahead."""
        kin = torch.stack([fields.moment({**seen.codes, "belief": b}, seen.there) for b in (seen.before, seen.after)], 2).flatten(0, 1)        # [F, 2, M]
        now = self.waves(kin.new_zeros(3))
        rest = torch.cat([now, now, kin.new_tensor([1., 0., 0.])])
        return torch.cat([kin.new_zeros(*kin.shape[:2], fields.T), kin, rest.expand(*kin.shape[:2], -1)], -1)[:, :, None], kin

    def remember(self, fields, store, seen, every=False, whose=None, draw=None):
        """The memories of each asking frame: `entries` drawn from all that its world has shown before it, or all (every); whose [B]: the streams whose memories they are
        (None: their own; another's are asked from where they were made). draw: the generator of the drawing. -> their keys and contents [F, 1 + E, WIDTH], "nothing"
        first; and bulk [F]: log of how many there are over how many a lesson draws."""
        (B, S), dev = seen.row.shape, seen.row.device
        whose = torch.arange(B, device=dev) if whose is None else whose
        lane, now = whose.repeat_interleave(S), seen.row.flatten()
        start, stop = seen.start.flatten(), max(int(now.max()), 1)
        codes, there = store.split(fields, slice(0, stop))
        key = fields.thing(store.look[:, :stop], store.sharp[:, :stop], store.at[:, :stop].long())      # attached: the views learn from what the motor recalls
        kin = fields.moment(codes, there)
        N = key.shape[2]
        half = lambda z: z.to(torch.bfloat16)
        with torch.autocast("cuda", enabled=False), torch.no_grad():
            look = half(fields.standard("look", store.look[:, :stop]))
            at = store.at[:, :stop].long()
            fine = half(fields.standard("sharp", store.sharp[:, :stop]) * (at >= 0)[..., None])
            sharp = look.new_zeros(*look.shape[:3], fine.shape[-1]).scatter_add_(2, at.clamp(min=0)[..., None].expand_as(fine), fine)
            spot, real, stood, ahead = places(store, stop)
            me, axes = (z.flatten(0, 1) for z in here(seen.pos, store))
        whole = self.whole(fields.whole(codes, there))
        n = (now - start).clamp(min=0) * N                               # how many there are: the rows of its world before the frame's own
        if every:
            r = torch.arange(max(int(n.max()), 1), device=dev).expand(len(n), -1)
        else:
            r = (torch.rand(len(n), self.entries, device=dev, generator=draw) * n[:, None]).long()
        row, cell = start[:, None] + r // N, r % N
        ok = r < n[:, None]
        row = torch.where(ok, row, 0)
        i = lane[:, None] * stop + row                                   # the row's place in the tables, and the thing's
        j = i * N + cell
        ok = ok & real.flatten()[j] & (store.world[:, :stop].flatten()[i] >= 0)              # (another world's past may be shorter than this one's)
        with torch.autocast("cuda", enabled=False):
            from_me = lambda z: torch.einsum("fex,fax->fea", z - me[:, None], axes)
            a, b = from_me(spot.reshape(-1, 3)[j]), from_me(stood.reshape(-1, 3)[i])
            face = torch.einsum("fex,fax->fea", ahead.reshape(-1, 3)[i], axes)
            age = (now[:, None] - row).clamp(min=1).float().log()[..., None]
            wa, wb = half(self.waves(a)), half(self.waves(b))
            tail = half(torch.cat([-age, torch.where(ok, 0., -1e4)[..., None], torch.zeros_like(age)], -1))      # (what isn't a memory is out of reach)
            k = torch.cat([Take.apply(key.flatten(0, 2), j), Take.apply(kin.flatten(0, 1), i), wa, wb, half(face), tail], -1)
            v = torch.cat([look.flatten(0, 2)[j], sharp.flatten(0, 2)[j], Take.apply(whole.flatten(0, 1), i), wa, half(a / 10), half((a.norm(dim=-1, keepdim=True) + .05).log()),
                           half(b / 10), half(face), half(age / 8), torch.ones_like(tail[..., :1])], -1)
        k, v = (F.pad(z, (0, WIDTH - z.shape[-1], 1, 0)) for z in (k, v))                                       # "nothing" comes first, and says nothing
        k[:, 0, self.D + 2] = 1
        self.drawn = lane, row, cell, ok                                 # which memories these are, for whoever looks into them [F], [F, E] each
        return k, v, (n.clamp(min=1) / self.entries).log() if every else torch.zeros_like(n, dtype=torch.float)

    @property
    def D(self):
        """How many numbers of a question are its contents."""
        return self.asks["0"].question.D

    # ---- deciding

    def think(self, h, seen, there, given, memories, past, asked=None):
        """The tokens h [B, S, 2, T, W] through the eight layers: T that have not seen the frame's glimpse, then T that have. Neither half sees the other. past: their own keys
        and values in the window before these frames, per temporal layer. Returns h, and `past` for the next frames."""
        (B, S, _, T, _), w, c, new = h.shape, self.window, F.silu(seen.cond.float()), []
        h, late = h.flatten(2, 3), torch.arange(2 * T, device=h.device) >= T
        for i, (b, (wk, wv, ok)) in enumerate(zip(self.layers, seen.layers)):
            shift, scale, gate, shift2, scale2, gate2 = b.mod(c).unsqueeze(2).chunk(6, -1)
            q, k, v = (z.transpose(-3, -2) for z in b.attn.qkv(b.n1(h) * (1 + scale) + shift).unflatten(-1, (3, b.attn.H, b.attn.hd)).unbind(-3))      # [B, S, H, 2 T, 64]
            q, k = b.attn.qn(q), b.attn.kn(k)
            if b.temporal:                                               # its own last thoughts, too: an intention lasts
                old = past[len(new)] if past is not None else tuple(z.new_zeros(B, w, *z.shape[2:]) for z in (k, v))
                k, v = (torch.cat([o.to(z.dtype), z], 1) for o, z in zip(old, (k, v)))
                new.append(tuple(z[:, -w:].detach() for z in (k, v)))
                back = torch.arange(S, device=h.device)[:, None] + torch.arange(w + 1, device=h.device)
                turns = torch.cat([seen.turns, seen.turn[:, :, None]], 2)                                           # [B, S, w + 1, 1, 32]
                k, v = M.rope(k[:, back], turns[:, :, :, None]).transpose(2, 3).flatten(3, 4), v[:, back].transpose(2, 3).flatten(3, 4)
                q, mine = M.rope(q, seen.turn[:, :, None]), seen.window.repeat_interleave(2 * T, -1)
            else:
                mine = seen.window.new_ones(B, S, 2 * T)
            m, own = wk.shape[3], wk.shape[3] - seen.tokens              # (the frame's own tokens are the last of the world's)
            glimpse = torch.zeros(m, dtype=torch.bool, device=h.device)
            glimpse[own + M.N:own + M.N + M.G] = True
            ok = (seen.window.new_ones(B, S, m) if ok is None else ok)[:, :, None] & (late[:, None] | ~glimpse)     # [B, S, 2 T, m]
            mine = mine[:, :, None] & (late[:, None] == late.repeat(mine.shape[-1] // (2 * T)))
            h = h + gate * b.attn.attend(q, torch.cat([wk.to(k.dtype), k], 3), torch.cat([wv.to(v.dtype), v], 3), torch.cat([ok, mine], -1)[:, :, None])
            if str(i) in self.asks:
                h = h + self.asks[str(i)](h.view(B * S, 2, T, -1), there, given, memories[2], *memories[:2], asked).view_as(h)
            h = h + gate2 * b.mlp(b.n2(h) * (1 + scale2) + shift2)
        return h.unflatten(2, (2, T)), new

    def forward(self, fields, store, seen, past=None, asked=None, given=None, **how):
        """-> the logits of the next command [B, S, actions], those of the first guess, and `past` for the next frames. how: remember's. asked: a list that receives every
        round's questions, then the memories' keys. given: a function that changes what the questions hold to begin with (the exam's)."""
        B, S = seen.row.shape
        memories = self.remember(fields, store, seen, **how)
        begin, kin = self.present(fields, seen)
        begin = begin if given is None else given(begin)
        b = torch.stack([fields.standard("belief", z) for z in (seen.before, seen.after)], 2)
        h = self.start + (self.moment(kin.unflatten(0, (B, S))) + self.belief(b)).unflatten(-1, self.start.shape)          # [B, S, 2, T, W]
        there = torch.cat([fields.there(), fields.on.new_ones(5)])
        h, past = self.think(h, seen, there, begin, memories, past, asked)
        guess, looked, last = h[:, :, 0, 0], h[:, :, 1, 0], h[:, :, 1].detach().float()
        self.apart = ((last - last.mean(2, keepdim=True)).norm(dim=-1) / last.norm(dim=-1)).mean()                        # how much its tokens differ; copies: 0
        if asked is not None:
            asked.append(memories[0])
        return self.out(self.norm(guess + self.correct(looked))).float(), self.out(self.norm(guess)).float(), past


# ---- how it grows beside the world

class Watcher:
    """The motor beside the world's training: its passes, its optimizer, and the meeting of the two in the shared key. Its random draws are its own: the world's noise, looks
    and games stay those of the run it is compared with."""

    def __init__(self, model, cfg, device, seed):
        m, self.model, self.cfg, self.fields, self.none = cfg["motor"], model, cfg, model.denoiser.place.fields, cfg["data"]["actions"]
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(cfg["memory"]["asking"]["seed"] + 1)
            self.motor = Motor(cfg, sum(self.fields.moments.values())).to(device)
        self.dice = torch.Generator(device).manual_seed(seed * 1_000_003 + 17)
        self.views, self.params, o = list(self.fields.view.parameters()), list(self.motor.parameters()), m
        self.opt = torch.optim.AdamW(self.params, lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"])
        self.balance = M.Harmoniser(["motor"], cfg["losses"]["harmoniser_rate"]).to(device)      # its loss on the scale of the world's groups, by the same rule
        self.past, self.log, self.met = None, [], torch.zeros(len(self.views), len(ASKERS), len(ASKERS), device=device, dtype=torch.float64)

    def begin(self, lr):
        """Before an update's microbatches."""
        for g in self.opt.param_groups:
            g["lr"] = self.cfg["motor"]["lr"] * lr
        self.grads, self.pulls = [torch.zeros_like(p) for p in self.params + self.views], {who: [] for who in ASKERS}       # pulls: each microbatch's, on the shared key

    def world(self, loss):
        """The world's own step back, and how its two askers pull on the shared key."""
        self.fields.felt.clear()
        loss.backward()
        for who in ASKERS[:2]:
            self.pulls[who].append([self.fields.felt.get((who, n), torch.zeros_like(p)) for n, p in zip(self.fields.view, self.views)])

    def lose(self, seen, store, past, **how):
        """One microbatch's lessons: -> the mean loss, whether each was right, which frames are lessons, and what the tokens keep."""
        teach = seen.teach
        logits, _, past = self.motor(self.fields, store, seen, past, draw=self.dice, **how)
        on = teach < self.none
        loss = F.cross_entropy(logits.flatten(0, 1), teach.flatten().clamp(max=self.none - 1), reduction="none").view_as(teach)
        return (loss * on).sum() / on.sum().clamp(min=1), (logits.argmax(-1) == teach) & on, on, past

    def learn(self, a, store, rows):
        """What the world has just lived, watched: a (p1_losses' aside), the streams `rows` and their store. The gradient waits for step()."""
        cfg, m = self.cfg, self.cfg["motor"]
        n, micro, few = cfg["data"]["streams"], round(cfg["data"]["streams"] / len(rows)), m["rows_at_once"]
        rows = rows[:max(1, round(len(rows) * m["watches"]))]            # (always the same streams: its own last thoughts go on from chunk to chunk)
        if self.past is None:
            d, H = cfg["denoiser"], cfg["denoiser"]["heads"]
            z = lambda: torch.zeros(n, d["temporal_window"], H, 2 * m["tokens"], d["width"] // H, device=self.motor.start.device, dtype=torch.bfloat16)
            self.past = [(z(), z()) for b in self.motor.layers if b.temporal]
        P = cfg["data"]["context_prefix"]
        total = int((a["c"]["teach"][:len(rows), P:] < self.none).sum())
        got, mean = [torch.zeros_like(g) for g in self.grads], 0.
        self.pulls["motor"].append(got[len(self.params):])
        if not total:
            return
        with torch.autocast("cuda", torch.bfloat16):
            every = slice(0, len(rows))
            seen = look_on(self.model, cfg, each(a, lambda x: x[every]), store.lanes(every), self.dice)
            seen.teach = a["c"]["teach"][every, P:]
            for i in range(0, len(rows), few):
                at = slice(int(rows[0]) + i, int(rows[0]) + min(i + few, len(rows)))
                loss, right, on, past = self.lose(seen.streams(slice(i, i + few)), store.lanes(slice(i, i + few)), [tuple(z[at] for z in kv) for kv in self.past])
                share = on.sum() / total
                mean = mean + loss.detach() * share
                for g, new in zip(got, torch.autograd.grad(loss * share, self.params + self.views, allow_unused=True)):
                    if new is not None:
                        g += new
                for kv, new in zip(self.past, past):
                    for z, q in zip(kv, new):
                        z[at] = q.to(z.dtype)
                self.log.append((float(loss.detach() * on.sum()), int(right.sum()), int(on.sum()), float(self.motor.apart)))
        self.balance({"motor": mean})
        for g, new in zip(self.grads, got):                              # on the scale of the world's groups, by the same rule
            new /= micro * self.balance.log_sigma.exp()[0]
            g += new

    def step(self, opt):
        """The motor's own step; and its share of the key's gradient joins the world's, each clipped apart. opt: the world's optimizer, which will take the key's step."""
        self.norm = torch.nn.utils.get_total_norm(self.grads, error_if_nonfinite=True)
        by = (self.cfg["motor"]["grad_clip"] / (self.norm + 1e-6)).clamp(max=1.)
        for p, g in zip(self.params, self.grads):
            p.grad = g * by
        size, mine = torch.nn.utils.get_total_norm, [g * by for g in self.grads[len(self.params):]]
        cut = size([p.grad for p in self.views]) / size([sum(z) for z in zip(*self.pulls["denoiser"], *self.pulls["mamba"])]).clamp(min=1e-20)      # (how much the trainer has clipped)
        for i, (p, g) in enumerate(zip(self.views, mine)):
            p.grad, s, b2 = p.grad + g, opt.state.get(p) or {"step": 0, "exp_avg_sq": 0}, opt.param_groups[0]["betas"][1]
            adam = ((b2 * s["exp_avg_sq"] + (1 - b2) * p.grad.square()) / (1 - b2 ** (int(s["step"]) + 1))).sqrt() + 1e-12                  # what the coming step divides by
            self.met[i] += meeting([torch.stack([z[i] for z in self.pulls[who]]) * (by if who == "motor" else cut) for who in ASKERS], adam)
        self.opt.step()
        self.grads = self.pulls = None

    # ---- what is told of it

    def news(self):
        """Since the last time: its loss (nats per lesson), how often it does as whoever it watches, how different its tokens are."""
        if not self.log:
            return {}
        nats, right, n, apart = (sum(z) for z in zip(*self.log))
        out = {"motor": nats / max(n, 1), "motor_right": right / max(n, 1), "motor_lessons": n, "motor_tokens_apart": apart / len(self.log), "motor_grad_norm": float(self.norm),
               "key_met": dict(zip(self.fields.view, self.met.tolist()))}
        self.log = []
        self.met.zero_()
        return out

    def state(self):
        return dict(motor=self.motor.state_dict(), opt=self.opt.state_dict(), balance=self.balance.state_dict(), past=self.past, dice=self.dice.get_state().cpu())

    def load_state(self, s):
        self.motor.load_state_dict(s["motor"]), self.opt.load_state_dict(s["opt"]), self.balance.load_state_dict(s["balance"])
        self.past = s["past"] and [tuple(z.to(self.motor.start.device) for z in kv) for kv in s["past"]]
        self.dice.set_state(s["dice"].cpu())


def meeting(pulls, scale):
    """Do the askers disturb each other in the key? (PLAN.md, claim 4.) What the steps that they take on one view do to their losses, to first order: a step along -g / scale (Adam's)
    changes a loss of gradient h by -h . g / scale (the small-step form of the affinity of Fifty et al. 2021, arXiv 2109.04617, eq. 1). pulls, asker by asker [microbatches, ..]: what
    each microbatch gives of its gradient. Only products of different microbatches count: a step always seems to help the very streams that it was taken on. -> [askers, askers]: what
    the step of one gains the other; on the diagonal, what its own gains itself. Less than nothing: it undoes."""
    g = torch.stack([(z / scale.sqrt()).flatten(1).double() for z in pulls])                      # [askers, microbatches, numbers]
    n, all_ = g.shape[1], g.sum(1)
    if n < 2:
        return g.new_zeros(len(g), len(g))
    return n / (n - 1) * (all_ @ all_.T - torch.einsum("abn,cbn->ac", g, g))
