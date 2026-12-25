"""The finished maze world as the motor sees it: frozen, with the eye it released. One pass serves lessons and life: a chunk of frames [B, P + S] whose
first P are context (data.gather's form), S = 64 in lessons and 1 in life. It is the world's own pass in its context role, the one that writes its memory
(model.place_context); the motor reads the keys and values which that pass computes anyway, so it costs the world nothing and can't change it.

Nothing here learns. Nothing the motor does enters the world but the command that is really given.
"""
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F

from saccade import gaze_rollout as GR, model as M, space as SP, train as TR

DEV = torch.device("cuda")
ROOT = Path(__file__).resolve().parents[3]


class Store(M.PlaceStore):
    """The world's one store, a row per frame, with the fields that the motor compares: each cell's look, the glimpse and where it fell, and the situation
    (Mamba's state once it has taken the frame in: what was asked, done, sensed and paid so far)."""
    ROWS = {**M.PlaceStore.ROWS, "look": 0, "fine": 0, "fix": 0, "belief": 0}

    def __init__(self, world, n, capacity, blank=0):
        pc, half = world.cfg["perception"], dict(device=DEV, dtype=torch.float16)
        super().__init__(world.m.denoiser.place, n, capacity, DEV, blank)
        self.look = torch.zeros(n, capacity, M.N, pc["periphery"]["token_dim"], **half)
        self.fine = torch.zeros(n, capacity, M.G, pc["fovea"]["token_dim"], **half)
        self.fix = torch.zeros(n, capacity, 2, dtype=torch.long, device=DEV)
        self.belief = torch.zeros(n, capacity, world.cfg["belief"]["width"], **half)


@dataclass
class State:
    """What each stream carries from chunk to chunk, as in the world's training (train.p1): Mamba's state, its predicted beliefs of the P context frames and
    of the next one, the spatial record before the context, and the store."""
    carry: tuple
    cache: torch.Tensor
    record: torch.Tensor
    store: Store
    embed = after = ahead = None                                         # of the chunk just seen: its percepts, and Mamba past it (World.act)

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
        self.gen, self.looks, self.seed, self.raw, self.rollouts = torch.Generator(DEV).manual_seed(seed), 0, seed, None, {}
        for i, b in enumerate(self.m.denoiser.blocks):
            b.attn.qkv.register_forward_hook(lambda m, x, y, i=i: self.raw.__setitem__(i, y) if self.raw is not None else None)

    def begin(self, n, steps):
        """The state of n streams before their first frame, with room for `steps` rows."""
        return State(self.m.belief.initial(n, DEV), torch.zeros(n, self.P + 1, self.W, device=DEV), self.m.record.zero(n, DEV), Store(self, n, steps + self.P, self.P))

    @torch.no_grad()
    def choose(self, c, s):
        """The released eye's looks for the new frames, drawn from its own distribution, each from the belief its earlier looks left: -> [B, S, 2]."""
        n, self.looks = len(c["first"]), self.looks + 1
        if n not in self.rollouts:                                       # (each keeps a compiled graph for its number of streams)
            self.rollouts[n] = GR.Rollout(self.m, *self.look)
        eye = self.rollouts[n]
        u = torch.rand((n, c["first"].shape[1] - self.P), dtype=torch.float64, device=DEV, generator=self.gen)
        pick, _ = eye(c, self.P, s.carry, s.cache, s.record, u, self.context, self.seed * 1_000_003 + self.looks, Quiet())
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
        """The new frames of chunk c (tensors; its looks chosen) through the world: they are written into s.store, whose cursor moves past them. In life c's
        last command isn't known yet: whatever stands there reaches nothing that is returned, and only `act` lets one into Mamba."""
        P, den, store, gen = self.P, self.m.denoiser, s.store, gen or self.gen
        L, first, fix, pos = c["first"].shape[1], c["first"], c["fixation"], c["position"]
        with torch.autocast("cuda", torch.bfloat16):
            x = self.m.perception(c["frames"], fix)
            reads, record = self.m.record.scan(x.p, first, s.record)
            s.embed = self.m.belief.percept_embed(M.Percept(*(z[:, P:] for z in (*x.parts(), fix))), record[:, P:])
            after, before, s.after, s.ahead = self.believe(c, s.embed, s)
            s.record = record[:, L - P - 1].clone()
            memory, place = (self.m.belief.memory(before), reads.bfloat16()), {k: c[k] for k in ("position", "episode", "world", "first", "prev_action", "fixation", "valid")}
            run, self.raw = den.place.run(store, M.Percept(*(z[:, P:] for z in (*x.parts(), fix))), place, P), {}
            M.place_context(den, x.parts(), c["prev_action"], memory, fix, c["episode"], c["valid"], pos, run, self.cfg, gen)
            raw, self.raw = self.raw, None
            at = slice(store.t, store.t + L - P)
            for k, v in (("look", x.p[:, P:]), ("fine", x.g[:, P:]), ("fix", fix[:, P:]), ("belief", after)):
                getattr(store, k)[:, at] = v.to(getattr(store, k).dtype)
            seen = self.keys(raw, c, x, memory)
        row = torch.arange(at.start, at.stop, device=DEV).expand(len(first), -1)
        start = (store.world[:, None, :at.stop] == c["world"][:, P:, None]).int().argmax(-1)
        store.t = at.stop
        return Seen(*seen, before[:, P:].float(), after.float(), row, start, pos[:, P:], M.NT + den.K)

    def keys(self, raw, c, x, memory):
        """The pass's keys and values, turned as its own tokens met them: in the spatial layers by the cell, in the temporal ones by the time and by where
        a past token's point is on the asking frame's screen (Denoiser.dense_time)."""
        den, P, (B, L), out = self.m.denoiser, self.P, c["first"].shape, []
        t, w, pos, fix = torch.arange(L, device=DEV), den.window, c["position"], c["fixation"]
        angle = den.embed(x.parts(), memory, fix)[1][:, P:, None]
        own, past, _ = den._places(t, pos, fix)
        allowed = den._window(L, c["episode"], c["valid"], DEV)[1][:, P:]
        back = t[P:, None] + torch.arange(-w, 0, device=DEV)
        for i, blk in enumerate(den.blocks):
            _, k, v = (z.transpose(-3, -2) for z in raw[i].unflatten(-1, (3, blk.attn.H, blk.attn.hd)).unbind(-3))
            k = blk.attn.kn(k)
            if not blk.temporal:
                out.append((M.rope(k[:, P:], angle), v[:, P:], None))
                continue
            old = M.rope(k[:, back], past[:, P:, :, None]).transpose(2, 3).flatten(3, 4)
            out.append((torch.cat([old, M.rope(k[:, P:], own[:, P:, None])], 3), torch.cat([v[:, back].transpose(2, 3).flatten(3, 4), v[:, P:]], 3),
                        allowed.repeat_interleave(k.shape[-2], -1)))
        code = torch.full((B, L - P), M.shortcut_code(self.context, den.k_max.bit_length() - 1, den.k_max), device=DEV)
        turn = lambda t: den._rotary(t.expand(B, *t.shape), torch.zeros(B, *t.shape, 1, 2, device=DEV))
        return out, den.cond(code, c["prev_action"][:, P:]), turn(t[P:]), turn(back), allowed

    @torch.no_grad()
    def act(self, c, s, action=None):
        """Mamba goes on past the chunk. In life the last frame's command is `action` [B], chosen since; in lessons c held what was done."""
        if action is not None:
            c["action"][:, -1] = action
            with torch.autocast("cuda", torch.bfloat16):
                *_, s.after, s.ahead = self.believe(c, s.embed, s)
        s.carry, s.cache = s.after, s.ahead

    def lessons(self, c, s, at_once):
        """A recorded chunk of many streams, looked at together and then lived a few streams at a time (6 GB card): yields the first of them, their part of c,
        what is seen and their store. s is moved past the chunk."""
        steps = c["first"].shape[1] - self.P
        s.store.room(steps, self.P)
        c["fixation"][:, self.P:] = self.choose(c, s)
        for a in range(0, len(c["first"]), at_once):
            part, few = s.lanes(a, a + at_once), {k: v[a:a + at_once] for k, v in c.items()}
            seen = self(few, part)
            self.act(few, part), s.put(a, a + at_once, part)
            yield a, few, seen, part.store
        s.store.t += steps

    @torch.no_grad()
    def picture(self, colours, depths):
        """A thing known only by its colour, as the eye would code it: that plain colour filling the view, at a few distances (depth codes) [n, 3] -> [n, 16]."""
        f = torch.zeros(len(colours), len(depths), 63, 63, 4, dtype=torch.uint8, device=DEV)
        f[..., :3] = (colours * 255).round().clamp(0, 255).to(torch.uint8)[:, None, None, None]
        f[..., 3] = torch.tensor(depths, dtype=torch.uint8, device=DEV)[:, None, None]
        return self.m.perception.periphery(f)[0].float().mean((1, 2))


def body(pose):
    """The camera's own axes in the world: ahead, left, up [..., 3, 3]. No floor and no upright body is assumed."""
    v = SP.view(pose)[..., :3]
    ahead = F.normalize(v[..., 2, :], dim=-1)
    right = F.normalize(v[..., 0, :] - (v[..., 0, :] * ahead).sum(-1, keepdim=True) * ahead, dim=-1)
    return torch.stack([ahead, -right, torch.linalg.cross(right, ahead, dim=-1)], -2)
