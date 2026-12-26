"""The finished maze world as the motor sees it: frozen, with the eye it released. One pass serves lessons and life: a chunk of frames [B, P + S] whose
first P are context (data.gather's form), S = 64 in lessons and 1 in life. It is the world's own pass in its context role, the one that writes its memory
(model.place_context); the motor reads the keys and values which that pass computes anyway, so it costs the world nothing and can't change it.

Nothing here learns. Nothing the motor does enters the world but the command that is really given.
"""
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.overrides import TorchFunctionMode

from saccade import gaze_rollout as GR, model as M, space as SP, train as TR

DEV = torch.device("cuda")
ROOT = Path(__file__).resolve().parents[3]


@triton.jit
def _in_view(Point, World_, Life, View, Lane, Row, InWorld, InLife, Slot, Out, stop, cap, window, NEAR: tl.constexpr, S: tl.constexpr, GRID: tl.constexpr, E: tl.constexpr):
    """For each asking frame and every stored cell before `stop`: the asking cell its world point falls in, if the frame may read it; else -1."""
    f, i = tl.program_id(0), tl.program_id(1) * E + tl.arange(0, E)
    ok, r = i < stop * S, i // S
    lane, row, world, v = tl.load(Lane + f), tl.load(Row + f), tl.load(InWorld + f), View + f * 12
    at = lane * cap + r
    ok = ok & (r < row) & (tl.load(World_ + at, ok, other=-2) == world) & (world >= 0)
    ok = ok & ((tl.load(Life + at, ok, other=0) != tl.load(InLife + f)) | (r < row - window))
    p = Point + ((lane * cap) * S + i) * 4
    x, y, z = tl.load(p, ok, other=0.), tl.load(p + 1, ok, other=0.), tl.load(p + 2, ok, other=0.)
    w = x * tl.load(v + 8) + y * tl.load(v + 9) + z * tl.load(v + 10) + tl.load(v + 11)
    far = tl.maximum(w, NEAR)
    a = tl.floor((x * tl.load(v) + y * tl.load(v + 1) + z * tl.load(v + 2) + tl.load(v + 3)) / far)
    b = tl.floor((x * tl.load(v + 4) + y * tl.load(v + 5) + z * tl.load(v + 6) + tl.load(v + 7)) / far)
    ok = ok & (w > NEAR) & (a >= 0) & (a < GRID) & (b >= 0) & (b < GRID)
    cell = tl.where(ok, (b * GRID + a).to(tl.int32), 0)
    tl.store(Out + f * stop * S + i, tl.where(ok, tl.load(Slot + cell), -1).to(tl.int8), i < stop * S)


@triton.jit
def _terms(Point, Eye, View, Now, Mean, Std, Frame, Of, Out, count, NEAR: tl.constexpr, S: tl.constexpr, GRID: tl.constexpr, PAIR: tl.constexpr, E: tl.constexpr):
    """space.terms of each sighting, scaled: what two views of a place say of each other."""
    n = tl.program_id(0) * E + tl.arange(0, E)
    ok = n < count
    f, at = tl.load(Frame + n, ok, other=0), tl.load(Of + n, ok, other=0)
    v, now, then, p = View + f * 12, Now + f * 3, Eye + at // S * 3, Point + at * 4
    x, y, z, d = tl.load(p), tl.load(p + 1), tl.load(p + 2), tl.load(p + 3)
    w = x * tl.load(v + 8) + y * tl.load(v + 9) + z * tl.load(v + 10) + tl.load(v + 11)
    far = tl.maximum(w, NEAR)
    a = (x * tl.load(v) + y * tl.load(v + 1) + z * tl.load(v + 2) + tl.load(v + 3)) / far
    b = (x * tl.load(v + 4) + y * tl.load(v + 5) + z * tl.load(v + 6) + tl.load(v + 7)) / far
    a, b = a - tl.floor(a) - 0.5, b - tl.floor(b) - 0.5                  # its place in the asking cell, from the centre
    ax, ay, az = x - tl.load(now), y - tl.load(now + 1), z - tl.load(now + 2)
    bx, by, bz = x - tl.load(then), y - tl.load(then + 1), z - tl.load(then + 2)
    an, bn = tl.rsqrt(tl.maximum(ax * ax + ay * ay + az * az, 1e-24)), tl.rsqrt(tl.maximum(bx * bx + by * by + bz * bz, 1e-24))
    ax, ay, az, bx, by, bz = ax * an, ay * an, az * an, bx * bn, by * bn, bz * bn
    depth, near, off = tl.log(w), tl.log(d / w), a * a + b * b
    c = tl.arange(0, 16)[None, :]
    t = tl.where(c == 0, depth[:, None], tl.where(c == 1, (depth * depth)[:, None], tl.where(c == 2, near[:, None], tl.where(c == 3, (near * near)[:, None], off[:, None]))))
    t = tl.where(c == 5, (near * depth)[:, None], tl.where(c == 6, (ax * bx + ay * by + az * bz)[:, None], tl.where(c == 7, (ax * by - ay * bx)[:, None], t)))
    t = tl.where(c == 8, a[:, None], tl.where(c == 9, b[:, None], t))
    t = (t - tl.load(Mean + c, c < PAIR, other=0.)) / tl.load(Std + c, c < PAIR, other=1.)
    tl.store(Out + n[:, None] * PAIR + c, t, ok[:, None] & (c < PAIR))


class Store(M.PlaceStore):
    """The world's one store, a row per frame, with the fields that the motor compares: each cell's look, the glimpse and where it fell, and the situation
    (Mamba's state once it has taken the frame in: what was asked, done, sensed and paid so far)."""
    ROWS = {**M.PlaceStore.ROWS, "look": 0, "fine": 0, "fix": 1, "belief": 0}   # (1: the corner look, inside the picture)

    def __init__(self, world, n, capacity, blank=0):
        pc, half = world.cfg["perception"], dict(device=DEV, dtype=torch.float16)
        super().__init__(world.m.denoiser.place, n, capacity, DEV, blank)
        self.look = torch.zeros(n, capacity, M.N, pc["periphery"]["token_dim"], **half)
        self.fine = torch.zeros(n, capacity, M.G, pc["fovea"]["token_dim"], **half)
        self.fix = torch.ones(n, capacity, 2, dtype=torch.long, device=DEV)
        self.belief = torch.zeros(n, capacity, world.cfg["belief"]["width"], **half)

    @torch.no_grad()
    def candidates(self, lane, row, pos, world, life, stop):
        """PlaceStore.candidates, whose search is one kernel here: the same sightings in the same order."""
        cap, S, (mean, std), v, eye = self.world.shape[1], len(self.slots), self.scale, SP.view(pos).reshape(-1, 12).contiguous(), SP.eye(pos)
        marks = torch.empty(len(row), stop * S, dtype=torch.int8, device=DEV)
        if stop:
            _in_view[(len(row), triton.cdiv(stop * S, 512))](self.point, self.world, self.life, v, lane.contiguous(), row.contiguous(), world.contiguous(),
                                                             life.contiguous(), self.slot, marks, stop, cap, self.window, NEAR=SP.NEAR, S=S, GRID=M.GRID, E=512)
        i, at = (marks >= 0).nonzero(as_tuple=True)                      # by asking frame, then stored row and cell
        key = i * S + marks[i, at]
        order = (key.short() if len(row) * S < 2 ** 15 else key).sort(stable=True)[1]                                                    # by asking cell, then time
        frame = i[order]
        of = lane[frame] * cap * S + at[order]
        count, pair = torch.bincount(key, minlength=len(row) * S), torch.empty(len(of), SP.PAIR, device=DEV)
        if len(of):
            _terms[(triton.cdiv(len(of), 128),)](self.point, self.eye, v, eye.contiguous(), mean, std, frame, of, pair, len(of), NEAR=SP.NEAR, S=S, GRID=M.GRID, PAIR=SP.PAIR, E=128)
        return of.int(), (lane * cap + row).int(), torch.stack([count.cumsum(0) - count, count], -1).int().contiguous(), pair


@dataclass
class State:
    """What each stream carries from chunk to chunk, as in the world's training (train.p1): Mamba's state, its predicted beliefs of the P context frames and
    of the next one, the spatial record before the context, and the store."""
    carry: tuple
    cache: torch.Tensor
    record: torch.Tensor
    store: Store

    def lanes(self, a, b):
        rows = torch.arange(a, b, device=DEV)
        return State(M.carry_rows(self.carry, rows), self.cache[a:b], self.record[a:b], self.store.lanes(slice(a, b)))

    def put(self, a, b, part):
        M.carry_put(self.carry, torch.arange(a, b, device=DEV), part.carry)
        self.cache[a:b], self.record[a:b] = part.cache, part.record


@dataclass
class Seen:
    """What the motor reads of the S new frames. The frame's own tokens are the last `tokens` of the keys; its glimpse is at `glimpse` among those."""
    layers: list                                                         # per world layer (keys, values [B, S, H, m, 64], allowed [B, S, m] or None)
    cond: torch.Tensor                                                   # the pass's conditioning: its noise level and the last command [B, S, W]
    turn: torch.Tensor                                                   # the angles of a token without a place, now [B, S, 1, 32] and
    turns: torch.Tensor                                                  # in the window's earlier frames [B, S, w, 1, 32]
    window: torch.Tensor                                                 # which frames of the window are of this life [B, S, w + 1], oldest first
    before: torch.Tensor                                                 # the belief predicted before the frame, and
    after: torch.Tensor                                                  # the one corrected by it [B, S, W]
    row: torch.Tensor                                                    # the frame's row in the store [B, S],
    start: torch.Tensor                                                  # the first row of its world, and
    pose: torch.Tensor                                                   # its geometry [B, S, SIZE]
    tokens: int
    glimpse = slice(M.N, M.N + M.G)

    def lanes(self, a, b):
        cut = lambda v: v[a:b] if torch.is_tensor(v) else [tuple(None if z is None else z[a:b] for z in q) for q in v] if isinstance(v, list) else v
        return Seen(**{f.name: cut(getattr(self, f.name)) for f in fields(self)})


class Listen(TorchFunctionMode):
    """Keeps the keys and values of every attention made inside it."""

    def __init__(self):
        super().__init__()
        self.heard = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            self.heard.append(args[1:3])
        return func(*args, **(kwargs or {}))


class Quiet:
    """The look pass's audit, when nobody audits."""
    before = after = lambda self, *a: None


class World:
    def __init__(self, checkpoint, seed):
        ck = torch.load(ROOT / checkpoint, weights_only=False, map_location="cpu", mmap=True)
        eye, self.cfg = ck["fixation_controller"], ck["cfg"]
        assert eye["served_version"], "this world never released its eye"
        TR.pin_kernels()
        self.m = M.M0(self.cfg)
        self.m.load_state_dict(ck["model"])
        self.m.to(DEV).eval().requires_grad_(False)
        r = self.cfg["fixation"]["predictive_eye"]
        self.head = GR.LookHead(2 * self.m.denoiser.W, r["hidden"]).to(DEV).eval().requires_grad_(False)
        self.head.load_state_dict(eye["published"])
        self.look = [self.head, eye["mean"].to(DEV), eye["std"].to(DEV), torch.tensor(r["temperature"], device=DEV), torch.tensor(r["inference_share"], device=DEV),
                     r["record_tile"], True]
        self.P, self.W, self.context = self.cfg["data"]["context_prefix"], self.cfg["belief"]["width"], self.cfg["shortcut"]["context_signal"]
        self.gen, self.looks, self.seed, self.rollouts = torch.Generator(DEV).manual_seed(seed), 0, seed, {}

    def begin(self, n, steps):
        """The state of n streams before their first frame, with room for `steps` rows."""
        return State(self.m.belief.initial(n, DEV), torch.zeros(n, self.P + 1, self.W, device=DEV), self.m.record.zero(n, DEV), Store(self, n, steps + self.P, self.P))

    @torch.no_grad()
    def choose(self, c, s, P=None):
        """The released eye's looks for the frames after the first P (its context), drawn from its own distribution, each from the belief its earlier looks
        left: -> [B, S, 2]. s: a State, or a Life with P = 0."""
        P, belief = self.P if P is None else P, s.cache if P is None else s.ahead
        n, self.looks = len(c["first"]), self.looks + 1
        if n not in self.rollouts:                                       # (each keeps a compiled graph for its number of streams)
            self.rollouts[n] = GR.Rollout(self.m, *self.look)
        eye = self.rollouts[n]
        u = torch.rand((n, c["first"].shape[1] - P), dtype=torch.float64, device=DEV, generator=self.gen)
        pick, _ = eye(c, P, s.carry, belief, s.record, u, self.context, self.seed * 1_000_003 + self.looks, Quiet())
        return eye.centres[pick]

    def believe(self, c, embed, s):
        """Mamba over the new frames: the belief after each percept, the one predicted before each frame (context included), and what is carried on."""
        P, first = self.P, c["first"]
        new = lambda k: c[k][:, P:]
        fresh = new("first") & (new("world") != c["world"][:, P - 1:-1])
        x = self.m.belief.tokens(embed, *(new(k) for k in ("reward", "terminated", "action", "felt")))
        y, carry = self.m.belief(x, s.carry, new("first").long().cumsum(1).repeat_interleave(2, 1), fresh=fresh)
        ahead = y[:, 1::2]
        before = torch.cat([s.cache.to(y.dtype), ahead[:, :-1]], 1) * (~first)[..., None]
        return y[:, ::2], before, carry, torch.cat([before[:, -P:], ahead[:, -1:]], 1).float()

    @torch.no_grad()
    def __call__(self, c, s, gen=None):
        """The new frames of chunk c (tensors; its looks chosen) through the world: they are written into s.store, whose cursor moves past them. A frame's own
        command reaches nothing that is returned for it: only the frames after it."""
        P, den, store, gen = self.P, self.m.denoiser, s.store, gen or self.gen
        L, first, fix, pos = c["first"].shape[1], c["first"], c["fixation"], c["position"]
        with torch.autocast("cuda", torch.bfloat16):
            x = self.m.perception(c["frames"], fix)
            reads, record = self.m.record.scan(x.p, first, s.record)
            after, before, s.carry, s.cache = self.believe(c, self.m.belief.percept_embed(M.Percept(*(z[:, P:] for z in (*x.parts(), fix))), record[:, P:]), s)
            s.record = record[:, L - P - 1].clone()
            memory, place = (self.m.belief.memory(before), reads.bfloat16()), {k: c[k] for k in ("position", "episode", "world", "first", "prev_action", "fixation", "valid")}
            run = den.place.run(store, M.Percept(*(z[:, P:] for z in (*x.parts(), fix))), place, P)
            with Listen() as pass_:
                M.place_context(den, x.parts(), c["prev_action"], memory, fix, c["episode"], c["valid"], pos, run, self.cfg, gen)
            at = slice(store.t, store.t + L - P)
            for k, v in (("look", x.p[:, P:]), ("fine", x.g[:, P:]), ("fix", fix[:, P:]), ("belief", after)):
                getattr(store, k)[:, at] = v.to(getattr(store, k).dtype)
            seen = self.keys(pass_.heard, c)
        row = torch.arange(at.start, at.stop, device=DEV).expand(len(first), -1)
        start = (store.world[:, None, :at.stop] == c["world"][:, P:, None]).int().argmax(-1)
        store.t = at.stop
        return Seen(*seen, before[:, P:].float(), after.float(), row, start, pos[:, P:], M.NT + den.K)

    def keys(self, heard, c):
        """The pass's keys and values, turned as its own tokens met them: in the spatial layers by the cell, in the temporal ones by the time and by where a past
        token's point is on the asking frame's screen. Each layer attends twice, the coarse tokens, then the glimpse's: the second time to every token."""
        den, P, (B, L), out = self.m.denoiser, self.P, c["first"].shape, []
        t, w = torch.arange(L, device=DEV), den.window
        allowed = den._window(L, c["episode"], c["valid"], DEV)[1][:, P:]
        for blk, kv in zip(den.blocks, heard[1::2], strict=True):
            k, v = (z.unflatten(0, (B, -1)) for z in kv)                 # [B, L, H, n, 64]; temporal: [B, H, L, (w + 1) n, 64]
            out.append((*(z.transpose(1, 2)[:, P:] for z in (k, v)), allowed.repeat_interleave(M.NT + den.K, -1)) if blk.temporal else (k[:, P:], v[:, P:], None))
        return out, *self.turns(c, t[P:].expand(B, -1), P), allowed

    def turns(self, c, t, P):
        """The conditioning of the new frames' pass, and a token without a place turned by the time: now, and in the window's earlier frames."""
        den = self.m.denoiser
        code = torch.full(t.shape, M.shortcut_code(self.context, den.k_max.bit_length() - 1, den.k_max), device=DEV)
        turn = lambda t: den._rotary(t, torch.zeros(*t.shape, 1, 2, device=DEV))
        return den.cond(code, c["prev_action"][:, P:]), turn(t), turn(t[..., None] + torch.arange(-den.window, 0, device=DEV))

    def lessons(self, c, s, at_once):
        """A recorded chunk of many streams, looked at together and then lived a few streams at a time (6 GB card): yields the first of them, their part of c,
        what is seen and their store. s is moved past the chunk."""
        steps = c["first"].shape[1] - self.P
        s.store.room(steps, self.P)
        c["fixation"][:, self.P:] = self.choose(c, s)
        for a in range(0, len(c["first"]), at_once):
            part, few = s.lanes(a, a + at_once), {k: v[a:a + at_once] for k, v in c.items()}
            seen = self(few, part)
            s.put(a, a + at_once, part)
            yield a, few, seen, part.store
        s.store.t += steps

    @torch.no_grad()
    def picture(self, colours, depths):
        """A thing known only by its colour, as the eye would code it: that plain colour filling the view, at a few distances (depth codes) [n, 3] -> [n, 16]."""
        f = torch.zeros(len(colours), len(depths), 63, 63, 4, dtype=torch.uint8, device=DEV)
        f[..., :3] = (colours * 255).round().clamp(0, 255).to(torch.uint8)[:, None, None, None]
        f[..., 3] = torch.tensor(depths, dtype=torch.uint8, device=DEV)[:, None, None]
        return self.m.perception.periphery(f)[0].float().mean((1, 2))


class Life:
    """n games lived one frame at a time, all begun together: World's pass as the world streams it (one frame, against the last four's kept keys). The same
    numbers as a chunk's, but for the pass's noise (test_motor.py)."""

    def __init__(self, world, n, steps):
        m = world.m
        self.world, self.n, self.carry, self.ahead, self.record = world, n, m.belief.initial(n, DEV), torch.zeros(n, 1, world.W, device=DEV), m.record.zero(n, DEV)
        self.cache, self.place = m.denoiser.new_cache(), M.PlaceStream(m.denoiser.place, n, DEV, 1)
        self.place.rows = Store(world, n, steps)

    @property
    def store(self):
        return self.place.rows

    def believe(self):
        """Mamba takes the frame in, then each command it could be followed by: -> the belief after the frame. `act` keeps the one that was given."""
        m, C = self.world.m.belief, self.world.cfg["data"]["actions"]
        wide = lambda z: z.repeat_interleave(C, 0)
        x = m.tokens(wide(self.embed), *(wide(self.c[k]) for k in ("reward", "terminated")), torch.arange(C, device=DEV).repeat(self.n)[:, None], wide(self.c["felt"]))
        y, self.after = m(x, M.carry_rows(self.carry, torch.arange(self.n, device=DEV).repeat_interleave(C)), backend="contiguous")
        self.then = y[:, 1:].float()
        return y[::C, :1]

    @torch.no_grad()
    def see(self, c, gen=None):
        """c: the new frame's facts [n, 1, ..], but its look, which is chosen here (if it isn't given), and its command."""
        w, den, t, self.c = self.world, self.world.m.denoiser, self.store.t, c
        still = dict(c, action=torch.zeros_like(c["prev_action"]), valid=torch.ones_like(c["first"]))
        fix = c["fixation"] if "fixation" in c else w.choose(still, self, 0)
        with torch.autocast("cuda", torch.bfloat16):
            x = w.m.perception(c["frames"], fix)
            reads, record = w.m.record.scan(x.p, c["first"], self.record)
            self.record, self.embed, before = record[:, -1], w.m.belief.percept_embed(x, record), self.ahead
            after = self.believe()
            self.place.read(c["position"], c["episode"], c["world"])
            with Listen() as pass_:
                self.cache = M.context_pass(den, x.parts(), c["prev_action"], (w.m.belief.memory(before), reads.bfloat16()), fix, self.cache, c["position"], w.cfg, gen or w.gen, self.place)
            for k, v in (("look", x.p), ("fine", x.g), ("fix", fix), ("belief", after)):
                getattr(self.store, k)[:, t] = v[:, 0].to(getattr(self.store, k).dtype)
            window = (torch.arange(den.window, -1, -1, device=DEV) <= t).expand(self.n, 1, -1)
            kv = [tuple(z.unflatten(0, (self.n, -1)) for z in q) for q in pass_.heard[1::2]]
            layers = [(*(z.transpose(1, 2) for z in q), None) if b.temporal else (*q, None) for b, q in zip(den.blocks, kv, strict=True)]
            row = torch.full((self.n, 1), t, device=DEV)
            return Seen(layers, *w.turns(c, row, 0), window, before.float(), after.float(), row, torch.zeros_like(row), c["position"], M.NT + den.K)

    @torch.no_grad()
    def act(self, action):
        """The command [n] given at the frame just seen."""
        rows = torch.arange(self.n, device=DEV) * self.world.cfg["data"]["actions"] + action
        self.carry, self.ahead = M.carry_rows(self.after, rows), self.then[rows]


def body(pose):
    """The camera's own axes in the world: ahead, left, up [..., 3, 3]. No floor and no upright body is assumed."""
    v = SP.view(pose)[..., :3]
    ahead = F.normalize(v[..., 2, :], dim=-1)
    right = F.normalize(v[..., 0, :] - (v[..., 0, :] * ahead).sum(-1, keepdim=True) * ahead, dim=-1)
    return torch.stack([ahead, -right, torch.linalg.cross(right, ahead, dim=-1)], -2)
