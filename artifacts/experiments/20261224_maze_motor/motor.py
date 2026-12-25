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
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from saccade import model as M, space as SP
from world import body

mlp = lambda a, b, c: nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


@dataclass
class Memories:
    """The memories offered to each asking frame [F = B S frames, H heads, 1 + n]; the first is the empty answer. A question's score for a memory is one inner
    product, over channels that stand side by side: the learned key, the look, the situation, then the empty answer's two and the one that shuts out."""
    key: torch.Tensor                                                    # [F, H, 1 + n, d]
    value: torch.Tensor                                                  # [F, H, 1 + n, d], the first channels of which are used
    bulk: torch.Tensor                                                   # [F]: log of how many there are over how many a lesson draws
    at: tuple                                                            # (row, cell, place from here) of each


SHUT = 1e4                                                               # what isn't a memory (the sky, another game's) scores this much less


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

    def question(self, h, mem, given):
        """h [F, T, W], given: the goal's look and the present situation [F, 16 + 16] -> [F, H, T, d].
        Score = key . ask / sqrt(d) + the sum over looks and situations of 16 care (likeness - enough), the likeness a cosine; the empty answer's is
        key . ask / sqrt(d) + bulk."""
        x, heads = self.norm(h), lambda z: z.unflatten(-1, (self.H, -1)).transpose(1, 2)
        q, wish = heads(self.ask(x)), given[:, None, None] + heads(self.want(x))
        with torch.autocast("cuda", enabled=False):
            gain = torch.cat([(16 * c / n)[:, None].expand(-1, n) for c, n in zip(self.care, self.sizes)], 1)       # [H, 16 + 16]
            empty = (16 * self.care * self.enough).sum(0) + mem.bulk[:, None]                                       # [F, H]: the same for all, so given to the empty one
            whole = empty.detach().round()                               # (in two channels: half precision holds 45.3 to a quarter only)
            tail = torch.stack([whole, empty - whole, torch.full_like(empty, -SHUT)], -1)[:, :, None].expand(-1, -1, h.shape[1], -1)
            q = torch.cat([q.float() / q.shape[-1] ** 0.5, wish.float() * gain[:, None], tail], -1)
        return F.pad(q, (0, mem.key.shape[-1] - q.shape[-1])).to(mem.key.dtype)

    def forward(self, h, mem, given, seen=None):
        q = self.question(h, mem, given)
        if seen is not None:
            seen.append((q.float() @ mem.key.float().transpose(-1, -2)).softmax(-1))                                # [F, H, T, 1 + n]
        told = F.scaled_dot_product_attention(q.contiguous(), mem.key, mem.value, scale=1.)                         # the fused kernel: it keeps no scores for the gradient
        return self.back(told[..., :self.ask.out_features // self.H].transpose(1, 2).flatten(-2))


class Motor(nn.Module):
    def __init__(self, cfg, world):
        super().__init__()
        m, d, pc = cfg["motor"], world["denoiser"], world["perception"]
        a, W = m["ask"], m["width"]
        assert (W, m["heads"]) == (d["width"], d["heads"]), "it reads the world's own keys"
        self.a, self.entries, self.window = a, cfg["lessons"]["entries"], d["temporal_window"]
        look, fine, D = pc["periphery"]["token_dim"], pc["fovea"]["token_dim"], a["width"]
        self.start = nn.Parameter(torch.randn(m["tokens"], W) * 0.02)
        self.layers = nn.ModuleList([M.Block(W, m["heads"], m["mlp_hidden"], (i + 1) % d["temporal_every"] == 0) for i in range(d["layers"])])
        for b in self.layers:
            b.mod.bias.data.view(6, W)[[2, 5]] = m["gate"]
        pair = d["layers"] // world["memory"]["stores"]
        self.asks = nn.ModuleDict({str(i): Ask(W, a, look) for i in range(0, d["layers"], pair)})
        self.what, self.sharp, self.there, self.when = mlp(look, D, D), nn.Linear(fine, D), mlp(6 * len(a["waves"]) + 5, D, D), nn.Linear(world["belief"]["width"], D)
        self.entry, self.key, self.value = nn.LayerNorm(D), nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.none = nn.Parameter(torch.zeros(a["heads"], 1, D // a["heads"]))
        self.likes = look, a["situation"]
        self.alike = nn.Linear(world["belief"]["width"], a["situation"], bias=False)
        self.goal, self.belief = nn.Linear(D, W), nn.Linear(world["belief"]["width"], W)
        self.correct, self.norm, self.out = nn.Linear(W, W, bias=False), nn.RMSNorm(W, eps=1e-5), nn.Linear(W, world["data"]["actions"])
        for l in (self.correct, self.out):
            nn.init.zeros_(l.weight)
        nn.init.zeros_(self.out.bias)
        for k, n in (("look", look), ("belief", world["belief"]["width"])):   # how looks and situations are spread (`spread`): what they all share says nothing
            self.register_buffer(f"{k}_mean", torch.zeros(n)), self.register_buffer(f"{k}_std", torch.ones(n))

    # ---- experiences

    def look(self, p):
        return F.normalize((p.float() - self.look_mean) / self.look_std, dim=-1) * p.shape[-1] ** 0.5

    def situation(self, b):
        s = self.alike(b)
        return F.normalize(s.float(), dim=-1) * s.shape[-1] ** 0.5

    def write(self, look=None, fine=None, there=None, when=None):
        """An experience, from the parts it has."""
        return sum(f(x) for f, x in ((self.what, look), (self.sharp, fine), (self.there, there), (self.when, when)) if x is not None)

    def place(self, x, far, age):
        """A point from here (ahead, left, up; metres), how far away it was then and how many steps ago."""
        k = 2 * math.pi / torch.tensor(self.a["waves"], device=x.device)
        w = (x[..., None] * k).flatten(-2)
        return torch.cat([w.sin(), w.cos(), x / 10, far.clamp(min=.05).log()[..., None], (age + 1.).log()[..., None]], -1)

    def remember(self, seen, store, every, since=None, whose=None):
        """The memories of each asking frame: `entries` drawn from all that its world has shown before it, or all (every); since: only the last so many steps;
        whose [B]: the streams whose memories they are (None: their own)."""
        B, S = seen.row.shape
        whose = torch.arange(B, device=seen.row.device) if whose is None else whose
        lane, now, start = whose.repeat_interleave(S), seen.row.flatten(), seen.start.flatten()
        start = start if since is None else torch.maximum(start, now - since)
        n = (now - start) * M.N                                          # how many there are: the rows before the frame's own
        if every:
            r = torch.arange(max(int(n.max()), 1), device=n.device).expand(B * S, -1)
        else:
            r = (torch.rand(B * S, self.entries, device=n.device) * n[:, None]).long()
        ok, row, cell = r < n[:, None], (start[:, None] + r // M.N).clamp(max=store.t - 1), r % M.N
        x, age = store.point[lane[:, None], row, cell], (now[:, None] - row).clamp(min=0)
        ok = ok & (x[..., 3] < self.a["far"])
        pose, look = seen.pose.flatten(0, 1), self.look(store.look[lane[:, None], row, cell])
        with torch.autocast("cuda", enabled=False):                      # (half precision would round 20 m to 12 cm)
            here = (x[..., :3] - SP.eye(pose)[:, None]) @ body(pose).transpose(-1, -2)
        off = torch.stack([cell // M.GRID, cell % M.GRID], -1) - store.fix[lane[:, None], row] + 1  # its place in the glimpse of that frame, if it was in it
        inside = ((off >= 0) & (off < 3)).all(-1)
        fine = store.fine[lane[:, None], row, (off[..., 0] * 3 + off[..., 1]).clamp(0, M.G - 1)] * inside[..., None]
        states, H, bf = (store.belief[:, :store.t].float() - self.belief_mean) / self.belief_std, self.a["heads"], torch.bfloat16

        def written(look, fine, place):
            e = self.entry(self.write(look, fine, place) + self.when(states)[lane[:, None], row]).to(bf)
            c = self.none.shape[-1] + sum(self.likes)                    # the channels before the empty answer's two and the one that shuts out,
            d = -(c + 3) % 8 + 3                                         # and how many follow: the kernel wants a multiple of 8
            flags = torch.cat([torch.zeros_like(look[..., :2], dtype=bf), (~ok)[..., None].to(bf), torch.zeros_like(look[..., :d - 3], dtype=bf)], -1)
            alike = torch.cat([look.to(bf), self.situation(states)[lane[:, None], row].to(bf), flags], -1)
            heads = lambda z: z.unflatten(-1, (H, -1)).transpose(1, 2)
            k, v = torch.cat([heads(self.key(e)), alike[:, None].expand(-1, H, -1, -1)], -1), heads(self.value(e))
            empty = torch.cat([self.none, self.none.new_tensor([0.] * sum(self.likes) + [1., 1.] + [0.] * (d - 2)).expand(H, 1, -1)], -1)    # a learned key, nothing to say
            return torch.cat([empty.to(bf).expand(len(k), -1, -1, -1), k], 2), F.pad(v, (0, c + d - v.shape[-1], 1, 0))
        k, v = checkpoint(written, look, fine, self.place(here, x[..., 3], age), use_reentrant=False) if torch.is_grad_enabled() else written(look, fine, self.place(here, x[..., 3], age))
        bulk = (n.clamp(min=1) / self.entries).log() if every else torch.zeros_like(n, dtype=torch.float)
        return Memories(k, v, bulk, (row, cell, here))

    # ---- deciding

    def think(self, h, seen, mem, given, past, glimpse, asked=None):
        """The tokens h [B, S, T, W] through the eight layers. past: their own keys and values in the window before these frames, per temporal layer.
        glimpse: whether the frame's own may be read. Returns h, and `past` for the next frames."""
        (B, S, T, _), w, c, new = h.shape, self.window, F.silu(seen.cond.float()), []
        for i, (b, (wk, wv, ok)) in enumerate(zip(self.layers, seen.layers)):
            shift, scale, gate, shift2, scale2, gate2 = b.mod(c).unsqueeze(2).chunk(6, -1)
            q, k, v = b.attn.heads(b.n1(h) * (1 + scale) + shift)        # [B, S, H, T, 64]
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
            if not glimpse:                                              # (the frame's own tokens are the last of the world's)
                own = wk.shape[3] - seen.tokens
                cut = lambda z, d: torch.cat([z.narrow(d, 0, own + seen.glimpse.start), z.narrow(d, own + seen.glimpse.stop, z.shape[d] - own - seen.glimpse.stop)], d)
                wk, wv, ok = cut(wk, 3), cut(wv, 3), None if ok is None else cut(ok, 2)
            ok = seen.window.new_ones(B, S, wk.shape[3]) if ok is None else ok
            h = h + gate * b.attn.attend(q, torch.cat([wk.to(k.dtype), k], 3), torch.cat([wv.to(v.dtype), v], 3), torch.cat([ok, mine], -1)[:, :, None, None])
            if str(i) in self.asks:
                h = h + self.asks[str(i)](h.flatten(0, 1), mem, given, asked).unflatten(0, (B, S))
            h = h + gate2 * b.mlp(b.n2(h) * (1 + scale2) + shift2)
        return h, new

    def forward(self, seen, store, goal, past=(None, None), every=False, since=None, whose=None, asked=None):
        """goal [B, S, 16]: the look of the thing asked for at each frame. -> the logits of the next command [B, S, 6], those of the first guess, and `past` for
        the next frames. asked: a list that receives what the questions after the look attended to, round by round (then `Memories.at`)."""
        with torch.autocast("cuda", torch.bfloat16):
            mem, look, thoughts, carried = self.remember(seen, store, every, since, whose), self.look(goal), [], []
            wanted = self.goal(self.write(look))
            for belief, own, glimpse in ((seen.before, past[0], False), (seen.after, past[1], True)):
                b = (belief - self.belief_mean) / self.belief_std
                h = self.start + (wanted + self.belief(b))[:, :, None]
                h, new = self.think(h, seen, mem, torch.cat([look, self.situation(b)], -1).flatten(0, 1), own, glimpse, asked if glimpse else None)
                thoughts.append(h[:, :, 0]), carried.append(new)
            guess, looked = thoughts
            if asked is not None:
                asked.append(mem.at)
            return self.out(self.norm(guess + self.correct(looked))).float(), self.out(self.norm(guess)).float(), tuple(carried)
