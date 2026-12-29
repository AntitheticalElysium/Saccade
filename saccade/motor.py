"""The motor (AGENT.md, decision 1): a few tokens beside the world's layers, which decide once, around the look.

    think      layers 1 to 4, before the look: from the coarse frame, the belief that Mamba predicted for it, and what the whole memory gives back
    look       the eye chooses, the sharp crop comes in, and Mamba takes the frame in
    decide     layers 5 to 8: the same tokens, moved by what the look has changed in their inputs, read the whole frame, ask again, and answer

They attend to every token that the world's own layers attend to, and to their own last thoughts; nothing attends to them. Every second layer they ask the whole memory, in the way
every asker does (asking.py): nothing says what they ask, and nothing pictures for them what they should want.

    a question holds, to begin with, what is present: the light, its motion, its last command, what the display says, what it believes, here
    what it wishes for instead (a look, a place, something good) it learns to put there; what is missing stays empty

What comes back is the whole of each memory, in the motor's own contents: the look and the sharp look, the moment, where it is from here, how long ago.

One set of tokens, one stack of layers: as good in real games as two sets that start afresh before and after the look, for half their computation (20261227_aw1_refinement: 9.68 and 9.65
rewards; carrying the thoughts through two whole passes: 8.92). What it means to do isn't told to the eye: it moved 88% of the looks, and gained nothing (same place).

It joins in AW1 (Watcher): it learns the next command of whoever it watches, and nothing else. The world's training goes on beside it and learns nothing from it, the memory's key included.
From 20261224_maze_motor and 20261225_grown_together; around the look by Codex, 20261226_motor_and_eye/stream.py and 20261227_aw1_refinement/policy.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from saccade import asking as AS, model as M

AXES, WIDTH = 3, 256                                                     # a place has a height too; a memory's key and contents as the motor asks them (flash attention's widest)


def each(x, f):
    """f of every tensor in x, whatever holds them."""
    if torch.is_tensor(x):
        return f(x)
    if isinstance(x, dict):
        return {k: each(v, f) for k, v in x.items()}
    return type(x)(each(v, f) for v in x) if isinstance(x, (tuple, list)) else x


def standing(store):
    """From a frame's position to the spot where the body stands, view cell 31: between its neighbours (its own cell shows the body, never the world)."""
    return store.offset[store.slot[[30, 32]].long()].float().mean(0)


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
    in the store, and the first of its world; pos: its position; tokens: how many the frame itself has."""

    def __init__(self, **k):
        self.__dict__.update(k)

    def streams(self, s):
        """The same, for the streams s alone."""
        return Seen(**each(self.__dict__, lambda x: x[s]))


@torch.no_grad()
def overhear(model, cfg, a, store, dice):
    """What the world computes of the frames that it has just been trained on, in one more pass, in its context role, asking its memory as in life. a: p1_losses' aside (x: the
    percepts, memory: its recall, before, after: the beliefs, c: the chunk's fields; context frames first). The new frames' rows are in `store` already."""
    den, P, c, heard = model.denoiser, cfg["data"]["context_prefix"], a["c"], []
    (B, L), w = c["valid"].shape, den.window
    row = torch.arange(store.t - P, store.t + L - P, device=c["ts"].device).expand(B, -1)
    lane = torch.arange(B, device=row.device)[:, None].expand(B, L)
    world = c["world"].masked_fill(~c["valid"], -1)
    run = M.PlaceRun(den.place, store, lane, row, c["position"], world, c["episode"], store.t + L - P)
    M.place_context(den, a["x"], c["prev_action"], a["memory"], c["fixation"], c["episode"], c["valid"], c["position"], run, cfg, dice, heard)
    allowed, layers, n = den._window(L, c["episode"], c["valid"], row.device)[1][:, P:], [], M.NT + den.K
    for blk, kv in zip(den.blocks, heard, strict=True):
        k, v = (z.unflatten(0, (B, -1)) if blk.temporal else z for z in kv)                                  # [B, L, H, n, 64]; temporal: [B, H, L, (w + 1) n, 64]
        layers.append((*(z.transpose(1, 2)[:, P:] for z in (k, v)), allowed.repeat_interleave(n, -1)) if blk.temporal else (k[:, P:], v[:, P:], None))
    s, time = slice(P, None), torch.arange(L, device=row.device)[P:].expand(B, -1)
    code = torch.full((B, L - P), M.shortcut_code(cfg["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max), device=row.device)
    at = slice(store.t, store.t + L - P)
    codes, there = store.split(den.place.fields, at)
    for name in den.place.fields.NEXT:                                   # what comes of a moment is in its row by now, but nobody knows it at that moment
        there[name] = torch.zeros_like(there[name])
    start = (store.world[:, None, :at.stop] == world[:, s, None]).int().argmax(-1)
    return Seen(layers=layers, cond=den.cond(code, c["prev_action"][:, s]), turn=turning(den, time), turns=turning(den, time[..., None] + torch.arange(-w, 0, device=row.device)), window=allowed,
                before=a["before"], after=a["after"], codes=codes, there=there, row=row[:, s], start=start, pos=c["position"][:, s], tokens=n)


def turning(den, t):
    """The temporal layers' rotary angles [.., 1, 32] of a token without a place, at the frames t."""
    return F.pad((t.float()[..., None] * den.f_time)[..., :-den.spatial], (0, den.spatial)).unsqueeze(-2)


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
        W, self.T, self.entries, self.window, self.half = d["width"], m["tokens"], m["entries"], d["temporal_window"], m["layers_before_look"]
        self.start = nn.Parameter(torch.randn(self.T, W) * 0.5)
        self.layers = nn.ModuleList([M.Block(W, d["heads"], m["mlp_hidden"], (i + 1) % d["temporal_every"] == 0) for i in range(d["layers"])])
        for b in self.layers:
            b.mod.bias.data.view(6, W)[[2, 5]] = m["gate"]
        self.near = len(m["periods"]) // 2 * AXES * 2                    # numbers of one view of a place: the near waves, or the far ones
        things, moments = 2 * a["views"], a["slots"] * a["views"]
        sizes = [a["view_thing"]] * things + [a["view_moment"]] * moments + [self.near] * 4 + [AXES]     # ... where it is, near and far; where I stood, near and far; facing
        self.asks = nn.ModuleDict({str(i): Ask(W, sizes, self.T, m) for i in range(0, d["layers"], d["layers"] // cfg["memory"]["stores"])})
        kin, belief = a["slots"] * a["views"] * a["view_moment"], cfg["belief"]["width"]
        self.moment, self.belief = nn.Linear(kin, W * self.T), nn.Linear(belief, W * self.T)      # a view of the present of its own for each token
        self.whole = nn.Linear(codes, m["moment"])                       # the whole moment, among its contents
        self.correct, self.norm, self.out = nn.Linear(W, W, bias=False), nn.RMSNorm(W, eps=1e-5), nn.Linear(W, cfg["data"]["actions"])
        for l in (self.correct, self.out):
            nn.init.zeros_(l.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("periods", 2 * math.pi / torch.tensor(m["periods"], dtype=torch.float), persistent=False)

    # ---- memories

    def waves(self, x):
        """A place from here x [.., 3], in the body's axes and the world's units, as two codes of unit length: its near waves, then its far ones."""
        w = x[..., None] * self.periods                                  # [.., axes, periods]
        near, far = w.chunk(2, -1)
        return torch.cat([torch.cat([z.sin().flatten(-2), z.cos().flatten(-2)], -1) for z in (near, far)], -1) * (2 / self.near) ** .5

    def present(self, fields, seen, belief):
        """With this belief about the frames [B, S, W]: what the questions hold to begin with [F, 1, 1, D] (nothing seen, the present moment, here and facing ahead), and what the
        tokens begin with [B, S, T, W]."""
        with torch.no_grad():                                            # (the key belongs to the world's askers)
            kin = fields.moment({**seen.codes, "belief": belief}, seen.there)
        now = self.waves(kin.new_zeros(AXES))
        rest = torch.cat([now, now, kin.new_tensor([1., 0., 0.])])
        given = torch.cat([kin.new_zeros(*kin.shape[:2], fields.T), kin, rest.expand(*kin.shape[:2], -1)], -1).flatten(0, 1)[:, None, None]
        return given, self.start + (self.moment(kin) + self.belief(fields.standard("belief", belief))).unflatten(-1, self.start.shape)

    def remember(self, fields, store, seen, every=False, draw=None, entries=None):
        """The memories of each asking frame: `entries` (as many as in a lesson, unless told) drawn from all that its world has shown before it, or all (every). draw: the generator
        of the drawing. The memory's key is the one its other askers use, as it stands (store.key, store.kin): the motor doesn't train it. -> their keys and contents
        [F, 1 + E, WIDTH], "nothing" first; and bulk [F]: log of how many are offered over how many a lesson offers, so that "nothing" weighs what it weighed there."""
        (B, S), dev, half, entries = seen.row.shape, seen.row.device, lambda z: z.to(torch.bfloat16), entries or self.entries
        lane, now, start = torch.arange(B, device=dev).repeat_interleave(S), seen.row.flatten(), seen.start.flatten()
        stop, N = max(int(now.max()), 1), len(store.slots)
        with torch.autocast("cuda", enabled=False), torch.no_grad():
            codes, there = store.split(fields, slice(0, stop))
            at = store.at[:, :stop].long()
            look, fine = half(fields.standard("look", store.look[:, :stop])), half(fields.standard("sharp", store.sharp[:, :stop]) * (at >= 0)[..., None])
            sharp = look.new_zeros(*look.shape[:3], fine.shape[-1]).scatter_add_(2, at.clamp(min=0)[..., None].expand_as(fine), fine)
        whole = self.whole(fields.whole(codes, there))
        n = (now - start).clamp(min=0) * N                               # how many there are: the rows of its world before the frame's own
        if every:
            r = torch.arange(max(int(n.max()), 1), device=dev).expand(len(n), -1)
        else:
            r = (torch.rand(len(n), entries, device=dev, generator=draw) * n[:, None]).long()
        row, cell, ok = start[:, None] + r // N, r % N, r < n[:, None]
        row = torch.where(ok, row, 0)
        i = lane[:, None] * stop + row                                   # the row's place in the tables, and the thing's
        j = i * N + cell
        with torch.autocast("cuda", enabled=False):
            flat = lambda x: F.pad(x, (0, AXES - 2))                     # (no heights in a grid seen from above; and the body faces one way)
            b = store.pos[:, :stop].flatten(0, 1)[i].float() - seen.pos.flatten(0, 1)[:, None].float()
            a, b = flat(b + store.offset.float()[cell] - standing(store)), flat(b)                              # where it is from here, and where I stood
            age, face = (now[:, None] - row).clamp(min=1).float().log()[..., None], a.new_tensor([1., 0., 0.]).expand_as(a)
            wa, wb = half(self.waves(a)), half(self.waves(b))
            tail = half(torch.cat([-age, torch.where(ok, 0., -1e4)[..., None], torch.zeros_like(age)], -1))      # (what isn't a memory is out of reach)
            k = torch.cat([half(store.key[:, :stop].flatten(0, 2)[j]), half(store.kin[:, :stop].flatten(0, 1)[i]), wa, wb, half(face), tail], -1)
            v = torch.cat([look.flatten(0, 2)[j], sharp.flatten(0, 2)[j], Take.apply(whole.flatten(0, 1), i), wa, half(a / 10), half((a.norm(dim=-1, keepdim=True) + .05).log()),
                           half(b / 10), half(face), half(age / 8), torch.ones_like(tail[..., :1])], -1)
        k, v = (F.pad(z, (0, WIDTH - z.shape[-1], 1, 0)) for z in (k, v))                                       # "nothing" comes first, and says nothing
        k[:, 0, self.asks["0"].question.D + 2] = 1
        self.drawn = lane, row, cell, ok                                 # which memories these are, for whoever looks into them [F], [F, E] each
        return k, v, ((n.clamp(min=1) if every else torch.full_like(n, entries)) / self.entries).log()

    # ---- deciding

    def through(self, h, layers, late, seen, there, given, memories, past, asked):
        """The tokens h [B, S, T, W] through these layers, before the look, or after it (late). past: {layer: their own keys and values in the window before these frames}."""
        (B, S, T, _), w, c, new = h.shape, self.window, F.silu(seen.cond.float()), {}
        for i in layers:
            (wk, wv, ok), b = seen.layers[i], self.layers[i]
            shift, scale, gate, shift2, scale2, gate2 = b.mod(c).unsqueeze(2).chunk(6, -1)
            q, k, v = (z.transpose(-3, -2) for z in b.attn.qkv(b.n1(h) * (1 + scale) + shift).unflatten(-1, (3, b.attn.H, b.attn.hd)).unbind(-3))      # [B, S, H, T, 64]
            q, k, mine = b.attn.qn(q), b.attn.kn(k), seen.window.new_ones(B, S, T)
            if b.temporal:                                               # its own last thoughts, too: an intention lasts
                old = past[i] if past else tuple(z.new_zeros(B, w, *z.shape[2:]) for z in (k, v))
                k, v = (torch.cat([o.to(z.dtype), z], 1) for o, z in zip(old, (k, v)))
                new[i] = tuple(z[:, -w:].detach().clone() for z in (k, v))
                back = torch.arange(S, device=h.device)[:, None] + torch.arange(w + 1, device=h.device)
                turns = torch.cat([seen.turns, seen.turn[:, :, None]], 2)                                           # [B, S, w + 1, 1, 32]
                k, v = M.rope(k[:, back], turns[:, :, :, None]).transpose(2, 3).flatten(3, 4), v[:, back].transpose(2, 3).flatten(3, 4)
                q, mine = M.rope(q, seen.turn[:, :, None]), seen.window.repeat_interleave(T, -1)
            m = wk.shape[3]
            ok = seen.window.new_ones(B, S, m) if ok is None else ok
            if not late:                                                 # of the world's tokens, the frame's own are the last; their glimpse hasn't come yet
                ok = ok.clone()
                ok[:, :, m - seen.tokens + M.N:m - seen.tokens + M.N + M.G] = False
            h = h + gate * b.attn.attend(q, torch.cat([wk.to(k.dtype), k], 3), torch.cat([wv.to(v.dtype), v], 3), torch.cat([ok, mine], 2)[:, :, None, None])
            if str(i) in self.asks:
                h = h + self.asks[str(i)](h.reshape(B * S, 1, T, -1), there, given, memories[2], *memories[:2], asked).reshape_as(h)
            h = h + gate2 * b.mlp(b.n2(h) * (1 + scale2) + shift2)
        return h, new

    def think(self, fields, seen, memories, past=None, asked=None):
        """Before the look, from the belief predicted for the frame -> the thought: the tokens half-way [B, S, T, W], what they began with, and what they keep for the next frames."""
        there, (given, start) = torch.cat([fields.there(), fields.on.new_ones(5)]), self.present(fields, seen, seen.before)
        h, new = self.through(start, range(self.half), False, seen, there, given, memories, past, asked)
        return h, start, new

    def decide(self, fields, seen, memories, thought, past=None, asked=None):
        """After it, from the corrected belief: the thought goes on, moved by what the look has changed in what the tokens begin with. -> the logits of the next command
        [B, S, actions], and `past` for the next frames."""
        (h, start, new), there, (given, now) = thought, torch.cat([fields.there(), fields.on.new_ones(5)]), self.present(fields, seen, seen.after)
        h, more = self.through(h + (now - start), range(self.half, len(self.layers)), True, seen, there, given, memories, past, asked)
        return self.out(self.norm(h[:, :, 0] + self.correct(h[:, :, 0]))).float(), {**new, **more}

    def forward(self, fields, store, seen, past=None, asked=None, **how):
        """Frames already lived, thought and decision at once. how: remember's. asked: a list that receives every round's questions."""
        memories = self.remember(fields, store, seen, **how)
        return self.decide(fields, seen, memories, self.think(fields, seen, memories, past, asked), past, asked)


# ---- watching

class Watcher:
    """AW1 (AGENT.md, decision 3 item 8): beside the world's own training, which goes on unchanged, the motor watches some of its streams, always the same ones, and learns to do as
    whoever plays there (the chunk's `teach`, -1: no lesson; data.own). The world learns nothing from it. Its random draws are its own: the world's noise, looks and games stay those of a world
    that nobody watches."""

    def __init__(self, model, cfg, device, seed):
        m = cfg["motor"]
        self.model, self.cfg, self.m, self.fields = model, cfg, m, model.denoiser.place.fields
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(seed)
            self.motor = Motor(cfg, sum(self.fields.moments.values())).to(device)
        self.dice = torch.Generator(device).manual_seed(seed * 1_000_003 + 17)
        self.opt = torch.optim.AdamW(self.motor.parameters(), lr=m["lr"], betas=tuple(m["betas"]), weight_decay=m["weight_decay"])
        self.past, self.lessons = {}, 0                                  # past: {stream: what the motor keeps of its last frames}

    def begin(self, chunk, frames):
        """Before an update's microbatches; frames: how many the world has been given since AW1 began."""
        u, up = frames / self.m["frames"], self.m["warmup_fraction"]
        low, cos = self.m["min_lr_ratio"], 0.5 * (1 + math.cos(math.pi * min(1., max(0., u - up) / (1 - up))))
        for g in self.opt.param_groups:
            g["lr"] = self.m["lr"] * min(1., u / up) * (low + (1 - low) * cos)
        self.opt.zero_grad(set_to_none=True)
        self.n, self.log = int((chunk["teach"][:self.m["watches"], self.cfg["data"]["context_prefix"]:] >= 0).sum()), []

    def learn(self, a, store, rows):
        """What the world has just lived in its streams `rows`, watched: a (p1_losses' aside) and their store, whose key is made."""
        rows = [int(r) for r in rows if r < self.m["watches"]]
        if not rows:
            return
        some, on = slice(0, len(rows)), torch.is_autocast_enabled("cuda")
        with torch.autocast("cuda", torch.bfloat16, enabled=on or self.cfg["p1"]["precision"] == "bf16_autocast"):
            seen = overhear(self.model, self.cfg, each(a, lambda x: x[some]), store.lanes(some), self.dice)
        teach = a["c"]["teach"][some, self.cfg["data"]["context_prefix"]:]
        for i, r in enumerate(rows):                                     # a stream at a time (6 GB card); autocast opened anew: inside one, weights keep their first bf16 copy
            one = slice(i, i + 1)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["p1"]["precision"] == "bf16_autocast"):
                logits, self.past[r] = self.motor(self.fields, store.lanes(one), seen.streams(one), self.past.get(r), draw=self.dice)
                y = teach[one].flatten()
                loss = F.cross_entropy(logits.flatten(0, 1), y.clamp(min=0), reduction="none") * (y >= 0)
            (loss.sum() / max(1, self.n)).backward()
            self.log.append(torch.stack([loss.sum().detach(), (logits.argmax(-1).flatten() == y).sum()]))

    def step(self):
        """-> its loss (nats per lesson), how often it does as whoever it watches, and how many lessons there were."""
        norm = torch.nn.utils.clip_grad_norm_(self.motor.parameters(), self.m["grad_clip"], error_if_nonfinite=True)
        self.opt.step()
        self.lessons += self.n
        nats, right = torch.stack(self.log).sum(0).tolist()
        return {"motor": nats / max(1, self.n), "motor_right": right / max(1, self.n), "motor_lessons": self.lessons, "motor_grad_norm": float(norm)}

    def state(self):
        return dict(motor=self.motor.state_dict(), opt=self.opt.state_dict(), past=self.past, dice=self.dice.get_state().cpu(), lessons=self.lessons)

    def load_state(self, s):
        self.motor.load_state_dict(s["motor"]), self.opt.load_state_dict(s["opt"]), self.dice.set_state(s["dice"].cpu())
        self.past, self.lessons = each(s["past"], lambda z: z.to(self.motor.start.device)), s["lessons"]
