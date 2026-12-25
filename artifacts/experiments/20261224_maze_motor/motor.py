"""The motor (DESIGN.md section 3): a few tokens beside the world's eight layers. At each layer they read what the world computes of the present and the last
frames; at the first of each pair they also ask the store. Nothing says what they ask.

    a question is an experience with parts missing, and memory fills them in

An experience is written by `write`, the sum of its parts: what was seen (the coarse look, and the glimpse if it fell there), where from here, how long ago,
and the situation. A goal is written by the same function with the other parts left blank. A question is compared with a memory like with like, a look with a
look and a situation with a situation (mixing the parts first kills the start: 20261225_free_questions/start.txt), and through a learned key for the rest;
places and ages needed no comparison of their own there. What comes back is the whole of each memory.

It decides twice with the same weights: before the look, from the coarse frame and the predicted belief; and after it, from the glimpse and the corrected
belief. The second adds a correction that starts at zero (20261220_aw1_campaign: +6.6% over deciding only after the look). The first guess is what the eye
will be given once it learns from the motor. Until then nothing reads it.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import recall as R
from saccade import model as M, space as SP
from world import body

mlp = lambda a, b, c: nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class Ask(nn.Module):
    """One round of questions: every token asks once per head."""

    def __init__(self, W, a, look):
        super().__init__()
        self.H, S = a["heads"], a["situation"]
        self.norm, self.ask, self.back = nn.RMSNorm(W, eps=1e-5), nn.Linear(W, a["width"], bias=False), nn.Linear(a["width"], W)
        care = torch.tensor(a["care"])
        assert len(care) == self.H
        self.care = nn.Parameter(torch.stack([care, care.flip(0)]))      # for looks, for situations: a head that minds one starts free of the other
        self.enough = nn.Parameter(torch.full((2, self.H), a["enough"]))
        self.want = nn.Linear(W, (look + S) * self.H)                    # how a token changes what it looks for, from the goal's look and the present situation
        nn.init.zeros_(self.want.weight), nn.init.zeros_(self.want.bias)
        self.sizes = look, S

    def forward(self, h, token, mem, given, none, bulk, seen=None):
        """h [F, T, W]; given: the goal's look and the present situation [F, T, 16 + 16]; bulk [F]: log of how many memories there are over how many a lesson draws.
        A memory's score = key . ask / sqrt(d) + the sum over look and situation of 16 care (likeness - enough), the likeness a cosine. The empty answer's =
        its learned key . ask / sqrt(d) + bulk. What is the same for every memory is given to the empty answer instead."""
        x, heads = self.norm(h), lambda z: z.unflatten(-1, (self.H, -1)).transpose(1, 2)
        q, wish = heads(self.ask(x)), given[:, None] + heads(self.want(x))
        with torch.autocast("cuda", enabled=False):
            q = q.float() / q.shape[-1] ** 0.5
            gain = torch.cat([(16 * c / n)[:, None].expand(-1, n) for c, n in zip(self.care, self.sizes)], 1)       # [H, 16 + 16]
            empty = (q * none).sum(-1) + ((16 * self.care * self.enough).sum(0) + bulk[:, None])[..., None]
            q = torch.cat([q, wish.float() * gain[:, None]], -1)
            told = R.Ask.apply(token, mem, q, empty)
            if seen is not None:
                seen.append(R.attention(q, empty, mem))                  # [F, H, T, 1 + n], the empty answer first
        return self.back(told.transpose(1, 2).flatten(-2))


class Motor(nn.Module):
    def __init__(self, cfg, world):
        super().__init__()
        m, d, pc = cfg["motor"], world["denoiser"], world["perception"]
        a, W = m["ask"], m["width"]
        assert (W, m["heads"]) == (d["width"], d["heads"]), "it reads the world's own keys"
        self.a, self.entries, self.window = a, cfg["lessons"]["entries"], d["temporal_window"]
        look, fine, D = pc["periphery"]["token_dim"], pc["fovea"]["token_dim"], a["width"]
        self.start = nn.Parameter(torch.randn(m["tokens"], W) * 0.5)
        self.layers = nn.ModuleList([M.Block(W, m["heads"], m["mlp_hidden"], (i + 1) % d["temporal_every"] == 0) for i in range(d["layers"])])
        for b in self.layers:
            b.mod.bias.data.view(6, W)[[2, 5]] = m["gate"]
        pair = d["layers"] // world["memory"]["stores"]
        self.asks = nn.ModuleDict({str(i): Ask(W, a, look) for i in range(0, d["layers"], pair)})
        self.what, self.sharp, self.there, self.when = mlp(look, D, D), nn.Linear(fine, D), mlp(6 * len(a["waves"]) + 5, D, D), nn.Linear(world["belief"]["width"], D)
        self.entry, self.key, self.value = nn.LayerNorm(D), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.none = nn.Parameter(torch.zeros(a["heads"], 1, D // a["heads"]))
        self.alike = nn.Linear(world["belief"]["width"], a["situation"], bias=False)
        self.goal, self.belief = nn.Linear(D, W * m["tokens"]), nn.Linear(world["belief"]["width"], W * m["tokens"])     # a view of its own for each token:
                                                                         # given the same one, they became copies of each other (RESULTS.md)
        self.correct, self.norm, self.out = nn.Linear(W, W, bias=False), nn.RMSNorm(W, eps=1e-5), nn.Linear(W, world["data"]["actions"])
        for l in (self.correct, self.out):
            nn.init.zeros_(l.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("waves", 2 * math.pi / torch.tensor(a["waves"]), persistent=False)
        assert (D // a["heads"], look + a["situation"], D, len(a["waves"])) == (R.D, R.A, R.C, R.WAVES), "the kernels' sizes"
        for k, n in (("look", look), ("belief", world["belief"]["width"])):   # how looks and situations are spread (`spread`): what they all share says nothing
            self.register_buffer(f"{k}_mean", torch.zeros(n)), self.register_buffer(f"{k}_std", torch.ones(n))

    # ---- experiences

    def look(self, p):
        return F.normalize((p.float() - self.look_mean) / self.look_std, dim=-1) * p.shape[-1] ** 0.5

    def situation(self, b):
        s = self.alike(b)
        return F.normalize(s.float(), dim=-1) * s.shape[-1] ** 0.5

    def write(self, look=None, fine=None, when=None):
        """An experience, from the parts it has. (Where it is from here and how long ago are added for each asking frame, in recall.py.)"""
        return sum(f(x) for f, x in ((self.what, look), (self.sharp, fine), (self.when, when)) if x is not None)

    def contents(self, store, a, b):
        """The rows a to b of the store as experiences without a place: a table [streams, rows, 81, 128 + 16 + 16], with each one's look and situation beside it."""
        look, states = self.look(store.look[:, a:b]), (store.belief[:, a:b].float() - self.belief_mean) / self.belief_std
        with torch.autocast("cuda", torch.bfloat16):
            e = self.write(look, None, states[:, :, None]).float()
            fine = self.write(None, store.fine[:, a:b].float()).float()  # the glimpse, at the nine cells where it fell
            e = e.scatter_add(2, M.window(store.fix[:, a:b])[..., None].expand_as(fine), fine)
            return torch.cat([e, look, self.situation(states)[:, :, None].expand(-1, -1, M.N, -1)], -1)

    def remember(self, seen, store, every, since=None, whose=None, table=None):
        """The memories of each asking frame: `entries` drawn from all that its world has shown before it, or all (every); since: only the last so many steps;
        whose [B]: the streams whose memories they are (None: their own); table: `contents` of all the rows, if they are at hand."""
        B, S = seen.row.shape
        whose = torch.arange(B, device=seen.row.device) if whose is None else whose
        lane, now, start = whose.repeat_interleave(S), seen.row.flatten(), seen.start.flatten()
        start = start if since is None else torch.maximum(start, now - since)
        n = (now - start) * M.N                                          # how many there are: the rows before the frame's own
        if every:
            r = torch.arange(max(int(n.max()), 1), device=n.device).expand(B * S, -1)
        else:
            r = (torch.rand(B * S, self.entries, device=n.device) * n[:, None]).long()
        table = self.contents(store, 0, store.t) if table is None else table
        T = table.shape[1]
        at, point = ((lane * T + start) * M.N)[:, None] + r, store.point[:, :T].reshape(-1, 4)
        ok = r < n[:, None]
        ok = ok & (point[torch.where(ok, at, 0), 3] < self.a["far"])     # (beyond, a cell shows no surface)
        pose = seen.pose.flatten(0, 1)
        mem = R.Memories(torch.where(ok, at, -1).int(), (point, torch.cat([body(pose).flatten(1), SP.eye(pose)], 1).contiguous(), (lane * T + now).int(), self.waves))
        token = R.Write.apply(mem, table.flatten(0, 2), self.there[0].weight, self.there[0].bias, self.there[2].weight, self.there[2].bias, self.entry.weight, self.entry.bias,
                              self.key.weight, self.value.weight)
        return token, mem, (n.clamp(min=1) / self.entries).log() if every else torch.zeros_like(n, dtype=torch.float)

    # ---- deciding

    def think(self, h, seen, asking, given, past, asked=None):
        """The tokens h [B, S, 2 T, W] through the eight layers: T that have not seen the frame's glimpse, then T that have. Neither half sees the other. past:
        their own keys and values in the window before these frames, per temporal layer. Returns h, and `past` for the next frames."""
        (B, S, T, _), w, c, new, late = h.shape, self.window, F.silu(seen.cond.float()), [], torch.arange(h.shape[2], device=h.device) >= h.shape[2] // 2
        for i, (b, (wk, wv, ok)) in enumerate(zip(self.layers, seen.layers)):
            shift, scale, gate, shift2, scale2, gate2 = b.mod(c).unsqueeze(2).chunk(6, -1)
            q, k, v = b.attn.heads(b.n1(h) * (1 + scale) + shift)        # [B, S, H, 2 T, 64]
            if b.temporal:                                               # its own last thoughts, too: an intention lasts
                old = past[len(new)] if past is not None else tuple(z.new_zeros(B, w, *z.shape[2:]) for z in (k, v))
                k, v = (torch.cat([o.to(z.dtype), z], 1) for o, z in zip(old, (k, v)))
                new.append(tuple(z[:, -w:].detach() for z in (k, v)))
                back = torch.arange(S, device=h.device)[:, None] + torch.arange(w + 1, device=h.device)
                turns = torch.cat([seen.turns, seen.turn[:, :, None]], 2)                           # [B, S, w + 1, 1, 32]
                k, v = M.rope(k[:, back], turns[:, :, :, None]).transpose(2, 3).flatten(3, 4), v[:, back].transpose(2, 3).flatten(3, 4)
                q, mine = M.rope(q, seen.turn[:, :, None]), seen.window.repeat_interleave(T, -1)
            else:
                mine = seen.window.new_ones(B, S, T)
            m, own = wk.shape[3], wk.shape[3] - seen.tokens              # (the frame's own tokens are the last of the world's)
            glimpse = torch.zeros(m, dtype=torch.bool, device=h.device)
            glimpse[own + seen.glimpse.start:own + seen.glimpse.stop] = True
            ok = (seen.window.new_ones(B, S, m) if ok is None else ok)[:, :, None] & (late[:, None] | ~glimpse)     # [B, S, 2 T, m]
            mine = mine[:, :, None] & (late[:, None] == late.repeat(mine.shape[-1] // T))
            h = h + gate * b.attn.attend(q, torch.cat([wk.to(k.dtype), k], 3), torch.cat([wv.to(v.dtype), v], 3), torch.cat([ok, mine], -1)[:, :, None])
            if str(i) in self.asks:
                h = h + self.asks[str(i)](h.flatten(0, 1), *asking[:2], given, self.none, asking[2], asked).unflatten(0, (B, S))
            h = h + gate2 * b.mlp(b.n2(h) * (1 + scale2) + shift2)
        return h, new

    def forward(self, seen, store, goal, past=None, every=False, since=None, whose=None, table=None, asked=None):
        """goal [B, S, 16]: the look of the thing asked for at each frame. -> the logits of the next command [B, S, 6], those of the first guess, and `past` for
        the next frames. asked: a list that receives what the questions attended to, round by round, then the memories (R.Memories)."""
        with torch.autocast("cuda", torch.bfloat16):
            asking, look, T = self.remember(seen, store, every, since, whose, table), self.look(goal), len(self.start)
            b = (torch.stack([seen.before, seen.after], 2) - self.belief_mean) / self.belief_std                    # [B, S, 2, W]: before the look, after it
            h = self.start + (self.goal(self.write(look))[:, :, None] + self.belief(b)).unflatten(-1, self.start.shape)          # [B, S, 2, T, W]
            given = torch.cat([look[:, :, None].expand(-1, -1, 2, -1), self.situation(b)], -1).repeat_interleave(T, 2).flatten(0, 1)
            h, past = self.think(h.flatten(2, 3), seen, asking, given, past, asked)
            guess, looked, last = h[:, :, 0], h[:, :, T], h[:, :, T:].detach().float()
            self.apart = ((last - last.mean(2, keepdim=True)).norm(dim=-1) / last.norm(dim=-1)).mean()              # how much its tokens differ; copies: 0
            if asked is not None:
                asked.append(asking[1])
            return self.out(self.norm(guess + self.correct(looked))).float(), self.out(self.norm(guess)).float(), past
