"""Four small motors that learn the teacher's next command, and differ only in what they may ask the memory (PLAN.md).

    python motor.py ARM SEED [UPDATES]           # ARM: present | name | experience | parts | every | mine  -> OUT/ARM-SEED.pt
parts: like `experience`, but a question and a memory are also compared part by part, each in its own code: here what was seen with what is wanted. In
`experience` the parts are mixed before they are compared, and a goal known by its look starts with 0.7% of the attention on that thing (even: 0.6%); part by part, with
3.5 to 75% according to the gain (start.txt).
every: the same for every part. A question is a partly filled experience: a look, a place from the body, an age, and how much each counts. Each of the 128 questions
starts with these amounts drawn at random (none, little, some, much), the look wanted being the goal's, the place and the age random. All of it is learned, and a token
can change what, where and when it asks from what it has just been told. Where nothing is stored, the empty answer wins: "I don't know that place" needs no map.
"""
import json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path.home() / ".cache/saccade_runs/20261225_free_questions"
DEV, SCALE = "cuda", 3 / 127
C = dict(width=128, heads=4, tokens=8, rounds=4, batch=64, entries=5120, rate=1e-3, updates=16000, stride=4, waves=[1.5, 3, 6, 12, 24, 48])
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


class Mazes:
    """Every stored patch and every lesson, on the GPU. Entries: (what, where from the body now, height, how far it was, age)."""

    def __init__(self, which, last=999):
        z, files = torch.load(OUT / "patches.pt", mmap=True), {}
        pick = torch.tensor([i for i, n in enumerate(z["name"].tolist()) if (n // 100 >= 132) == (which == "judge") and n // 100 < last])
        for k, v in z.items():
            setattr(self, k, v[pick].to(DEV))
        self.mean, self.std = (torch.load(OUT / "scale.pt")[k].to(DEV) for k in ("mean", "std"))
        any_, seen = [], []
        for n in self.name.tolist():
            f = files[n // 100] = files.get(n // 100) or np.load(OUT / f"any/labels-{n // 100:05d}.npz")
            any_.append(f[f"{n % 100}_any"]), seen.append(f[f"{n % 100}_seen"])
        self.any = torch.from_numpy(np.stack(any_)).long().to(DEV)       # [mazes, 1000, 6 things (x 3 teachers for the judge's mazes)]; 6: no lesson
        self.seen = torch.from_numpy(np.stack(seen)).to(DEV)

    def white(self, p):
        return F.normalize((p.float() * SCALE - self.mean) / self.std, dim=-1) * 4

    def turn(self, m, t, x):
        """World points -> ahead and to the left of the body at time t."""
        a, d = self.ahead[m, t], x - self.cam[m, t].view(-1, *[1] * (x.dim() - 2), 2)
        a = a.view(-1, *[1] * (x.dim() - 2), 2)
        return torch.stack([(d * a).sum(-1), a[..., 0] * d[..., 1] - a[..., 1] * d[..., 0]], -1)

    def entries(self, m, t, n, every=None, since=None):
        """n patches drawn from the frames up to t (every: all of them, in order). -> what, (ahead, left, height, log how far, log age), valid, index."""
        K, s = t // C["stride"] + 1, C["stride"]
        r = torch.arange(n, device=DEV).expand(len(m), n) if every else (torch.rand(len(m), n, device=DEV) * (K * 81)[:, None]).long()
        ok = r < (K * 81)[:, None]
        back, cell = r // 81, r % 81
        f = (t[:, None] - s * back).clamp(min=0)
        x = self.x[m[:, None], f, cell].float()
        ok = ok & ~x[..., 0].isnan()
        if since is not None:
            ok = ok & (s * back <= since)
        where = torch.cat([self.turn(m, t, x[..., :2]), x[..., 2:], self.d[m[:, None], f, cell].float().clamp(min=.05).log()[..., None], (s * back + 1.).log()[..., None]], -1)
        return self.white(self.p[m[:, None], f, cell]), where.nan_to_num(), ok, (f, cell)

    def now(self, m, t):
        """The present view and the last movement and command."""
        last = (t - 1).clamp(min=0)
        move = self.turn(m, t, self.cam[m, last][:, None])[:, 0]
        a, b = self.ahead[m, last], self.ahead[m, t]
        spin = torch.atan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(-1))[:, None]
        did = F.one_hot(torch.where(t > 0, self.action[m, last].long(), 0), 6).float()
        return torch.cat([self.white(self.p[m, t]).flatten(1), self.d[m, t].float().clamp(.05, 100).log(), move, spin * 3, did], -1)


def waves(where):
    k = 2 * math.pi / torch.tensor(C["waves"], device=where.device)
    a = (where[..., :2, None] * k).flatten(-2)
    return torch.cat([a.sin(), a.cos(), where[..., :2] / 10, where[..., 2:]], -1)


mlp = lambda a, b, c: nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class Motor(nn.Module):
    """A few tokens that hold the present, ask, compare their answers, and ask again; the first one gives the command. Nothing says what a token asks.
    An experience is the sum of its parts (what, where and when); a goal known only by its look is an experience with one part."""

    def __init__(self, arm):
        super().__init__()
        W, H, R = C["width"], C["heads"], C["rounds"]
        self.arm, self.H = arm, H
        self.start = nn.Parameter(torch.randn(C["tokens"], W) * 0.5)
        self.present = mlp(81 * 17 + 9, 256, W * C["tokens"])
        self.what, self.where = mlp(16, W, W), mlp(4 * len(C["waves"]) + 5, W, W)
        self.key, self.value = nn.Linear(W, W, bias=False), nn.Linear(W, W, bias=False)
        self.ask = nn.ModuleList([nn.Linear(W, W, bias=False) for _ in range(R)])
        if arm != "name":
            for q in self.ask:
                q.load_state_dict(self.key.state_dict())
        self.none = nn.Parameter(torch.zeros(H, 1, W // H))
        self.back = nn.ModuleList([nn.Linear(W, W) for _ in range(R)])
        self.talk = nn.ModuleList([nn.MultiheadAttention(W, H, batch_first=True) for _ in range(R)])
        self.think = nn.ModuleList([mlp(W, 2 * W, W) for _ in range(R)])
        self.norm = nn.ModuleList([nn.LayerNorm(W) for _ in range(3 * R + 2)])
        self.name = mlp(3, W, W)
        self.out = nn.Linear(W, 6)
        if arm == "parts":                                               # how much the look counts in each head's match, and the match that is as good as nothing:
            self.like, self.least = nn.Parameter(torch.tensor([0., .25, 1., 4.]).repeat(R, 1)), nn.Parameter(torch.full((R, H), .7))     # started spread out (gains 0 to 64), learned
            self.want = nn.ModuleList([nn.Linear(W, 16 * H) for _ in range(R)])                                                          # a token may change what it wants, from the goal
            for l in self.want:
                nn.init.zeros_(l.weight), nn.init.zeros_(l.bias)
        if arm == "every":
            T = C["tokens"]
            some = lambda *v: nn.Parameter(torch.tensor(v)[torch.randint(4, (R, T, H))])
            self.like, self.least = some(0., .25, 1., 4.), nn.Parameter(torch.full((R, T, H), .7))
            self.near, self.there = some(0., .08, .25, .7), nn.Parameter(torch.randn(R, T, H, 3) * torch.tensor([1., 1., .05]))         # 1 / width (1 / m); the place, in 8 m
            self.about, self.then = some(0., .5, 1., 2.), nn.Parameter(torch.rand(R, T, H) * 6)                                         # 1 / width and centre, in log steps
            self.want = nn.ModuleList([nn.Linear(W, 20 * H) for _ in range(R)])                                                          # what a token changes: look 16, place 3, age 1
            for l in self.want:
                nn.init.zeros_(l.weight), nn.init.zeros_(l.bias)
        if arm == "mine":
            self.sharp, self.pool, self.square = nn.Parameter(torch.tensor(3.)), nn.Linear(W, 1), nn.Parameter(torch.randn(162, W) * 0.1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def heads(self, x):
        return x.unflatten(-1, (self.H, -1)).transpose(1, 2)

    def forward(self, now, colour, picture, what, where, ok, bulk, look=False):
        h = self.start + self.present(now).unflatten(-1, self.start.shape)
        seen = []
        if self.arm in ("name", "present"):
            h = h + self.name(colour)[:, None]
        else:
            h = h + self.what(picture)[:, None]
        if self.arm != "present":
            e = self.norm[-1](self.what(what) + self.where(waves(where)))
            if self.arm == "mine":
                e, ok = self.mine(e, picture, what, where, ok)
            k, v = self.heads(self.key(e)), self.heads(self.value(e))
            k = torch.cat([self.none.to(k.dtype).expand(len(k), -1, -1, -1), k], 2)      # the empty answer: a learned key, and nothing to say
            v = torch.cat([v.new_zeros(len(v), self.H, 1, v.shape[-1]), v], 2)
            k, v = k.flatten(0, 1), v.flatten(0, 1)
            ok = F.pad(ok, (1, 0), value=True).repeat_interleave(self.H, 0)[..., None]
        for r in range(C["rounds"]):
            if self.arm != "present":
                q = self.heads(self.ask[r](self.norm[3 * r](h)))
                w = torch.bmm(k, q.flatten(0, 1).transpose(1, 2)).float() / k.shape[-1] ** .5      # [B heads, 1 + entries, tokens]
                if self.arm == "parts":
                    wish = picture[:, None, None] + self.want[r](self.norm[3 * r](h)).unflatten(-1, (self.H, 16)).float()               # [B, tokens, heads, 16]
                    alike = torch.einsum("bed,bmhd->bhem", what.float(), wish) / 16
                    alike = 16 * self.like[r][:, None, None] * (alike - self.least[r][:, None, None])
                    w = w + F.pad(alike.flatten(0, 1), (0, 0, 1, 0))
                if self.arm == "every":
                    with torch.autocast("cuda", enabled=False):
                        d = self.want[r](self.norm[3 * r](h).float()).unflatten(-1, (self.H, 20))                                        # [B, tokens, heads, 20]
                        look_, place, age = picture[:, None, None] + d[..., :16], 8 * (self.there[r] + d[..., 16:19]), self.then[r] + d[..., 19]
                        x, B, T = where[..., :3].float(), len(h), h.shape[1]
                        flat = lambda v: v.flatten(1, 2).transpose(1, 2)
                        alike = 16 * self.like[r].flatten() * (torch.bmm(what.float(), flat(look_)) / 16 - self.least[r].flatten())       # [B, entries, tokens x heads]
                        far = x.square().sum(-1, keepdim=True) - 2 * torch.bmm(x, flat(place)) + place.square().sum(-1).flatten(1)[:, None]
                        late = (where[..., 4:5].float() - age.flatten(1)[:, None]) * self.about[r].flatten()
                        s = alike - 0.5 * far * self.near[r].flatten().square() - 0.5 * late.square()
                        s = s.unflatten(-1, (T, self.H)).permute(0, 3, 1, 2).flatten(0, 1)                                                # [B heads, entries, tokens]
                    w = w + F.pad(s, (0, 0, 1, 0))
                w = w + F.pad(bulk.repeat_interleave(self.H)[:, None, None], (0, 0, 0, w.shape[1] - 1))
                w = w.masked_fill(~ok, -torch.inf).softmax(1)
                if look:
                    seen.append(w.transpose(1, 2).unflatten(0, (-1, self.H)))
                h = h + self.back[r](torch.bmm(w.to(v.dtype).transpose(1, 2), v).unflatten(0, (-1, self.H)).transpose(1, 2).flatten(-2))
            n = self.norm[3 * r + 1](h)
            h = h + self.talk[r](n, n, n, need_weights=False)[0]
            h = h + self.think[r](self.norm[3 * r + 2](h))
        return self.out(self.norm[-2](h[:, 0])).float(), seen

    def mine(self, e, picture, what, where, ok):
        """The two questions of 24 December: the pictured thing, and what lies around, on two grids of 9 x 9 squares (2 m and 6 m)."""
        s = (what * picture[:, None]).sum(-1) / 16 * self.sharp.exp()
        thing = (s.masked_fill(~ok, -torch.inf).float().softmax(-1)[..., None] * e).sum(1, keepdim=True)
        mass, answers = self.pool(e)[..., 0].float().clamp(-10, 10).exp() * ok, []
        for size in (2., 6.):
            c = (where[..., :2] / size + 4.5).floor().long()
            inside = ((c >= 0) & (c < 9)).all(-1)
            i = torch.where(inside, c[..., 0] * 9 + c[..., 1], 81)
            total = torch.zeros(len(e), 82, device=DEV).scatter_add(1, i, mass)
            a = torch.zeros(len(e), 82, e.shape[-1], device=DEV).scatter_add(1, i[..., None].expand_as(e), (e * mass[..., None]).float()) / total[..., None].clamp(min=1e-6)
            answers.append(a[:, :81])
        return torch.cat([thing + 0., torch.cat(answers, 1) + self.square], 1).to(e.dtype), torch.ones(len(e), 163, dtype=torch.bool, device=DEV)


def run(net, z, m, t, goal, every=None, since=None, look=False):
    n = C["entries"] if not every else (int(t.max()) // C["stride"] + 1) * 81
    what, where, ok, at = z.entries(m, t, n, every, since)
    picture = z.picture[m, goal].float()
    drawn = torch.full(m.shape, float(C["entries"]), device=DEV) if not every else (t // C["stride"] + 1) * 81.
    bulk = (drawn / C["entries"]).log() if net.arm != "mine" else drawn * 0         # in training the empty answer always meets as many patches; in use it is weighed as if it did
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, seen = net(z.now(m, t), z.colours[m, goal], F.normalize((picture - z.mean) / z.std, dim=-1) * 4, what, where, ok, bulk, look)
    return logits, seen, where, ok, at


def main():
    arm, seed, updates = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else C["updates"]
    torch.manual_seed(seed)
    z, net = Mazes("train"), Motor(arm).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), C["rate"], weight_decay=1e-2, betas=(.9, .98))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, C["rate"], total_steps=updates, pct_start=.05)
    tic, tally, log = time.time(), [], []
    for u in range(updates):
        m, t = torch.randint(len(z.name), (C["batch"],), device=DEV), torch.randint(1000, (C["batch"],), device=DEV)
        goal = torch.randint(6, (C["batch"],), device=DEV)               # any of the six things: where the recorded player was heading, who knew the maze, tells nothing
        logits, *_ = run(net, z, m, t, goal)
        loss = F.cross_entropy(logits, z.any[m, t, goal], ignore_index=6)
        opt.zero_grad(set_to_none=True), loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(), plan.step()
        tally.append(loss.detach())
        if (u + 1) % (updates // 16) == 0:
            log.append((u + 1, float(torch.stack(tally).mean())))
            tally = []
            print(arm, seed, log[-1], round(time.time() - tic), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
    torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, log=log), OUT / f"{arm}-{seed}.pt")


if __name__ == "__main__":
    main()
