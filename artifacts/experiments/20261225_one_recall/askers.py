"""One operation, six askers, two worlds (PLAN.md). Nothing is trained.

    A question is an experience with parts missing. Each part it does hold, present or wished for, is compared with the same part of every memory, and counts as
    much as the asker says. Memory answers with the event, and with how strong the match was.

    score(memory) = sum over the given parts of  weight * likeness(part, the memory's part)  -  weight * log(age)
    what comes back = the memories, each counting for softmax(score);   strength = log(sum(exp(score)))

The likenesses are the same for every asker and for both worlds. An asker's own are its weights, a handful of numbers chosen on the monitor worlds.

    ./run.sh craftax|maze fit          # -> OUT/weights-WORLD.pt: every mix of the grids on the monitor worlds, the best of each kind kept
    ./run.sh craftax|maze read SPLIT   # -> OUT/askers-WORLD-SPLIT.pt: every asker with those weights; table.py prints them

A reading is kept world by world as (sum, count), so that whole worlds can be drawn again. Orders are counted in pairs of one world (or of one view).
"""
import itertools, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gather as G
import panel as P

DEV, OUT = "cuda", Path.home() / ".cache/saccade_runs/20261225_one_recall"
SIZES = (.5, 1., 2., 4., 8., 16., 32.)                                   # place cells, in cells of Craftax or metres of the mazes
WINDOW, LAG, CAP, CLOSE = 4, 64, 128, 2.                                 # the frames the world still holds; another visit; the longest wait told apart; found
EVERY = {"craftax": 48, "maze": 24}                                      # one moment in so many is asked
THINGS = {"water": (3, 2), "tree": (5, 4), "stone": (4, 5), "coal": (8, 6), "iron": (9, 7), "diamond": (10, 8)}     # Craftax: what it is, the need it meets (state)


# ---- one likeness for each part

def near(a, b):
    """Two points alike as place cells of several sizes would have it."""
    d = torch.cdist(a, b).square()
    return sum(torch.exp(-d / (4 * s * s)) for s in SIZES) / len(SIZES)


facing = lambda a, b: (1 + (a[:, None] - b).cos()) / 2
unit = lambda z: F.normalize(z, dim=-1)


class Past:
    """One world's past: the parts of its moments [T, ..], and of the things seen in them, a cell of a view each [T, N, ..]."""

    def __init__(self, x, tools, world):
        x = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in x.items()}
        x["kind"], self.x, self.world = x["kind"].long(), x, world
        z = {k: (x[k].float() - m) / s for k, (m, s) in tools.stats.items()}
        self.raw = z["belief"]
        self.T, self.N = x["kind"].shape
        self.code, self.look, self.thing = z["sight"], unit(z["sight"]), unit(z["sight"] @ tools.view)       # a look as it was, and freed from the light
        self.scene = unit(self.thing.flatten(1) @ tools.squeeze)
        self.belief, self.light, self.heading = unit(z["belief"]), unit(z["glow"]), x["heading"]
        self.real, self.t = x["point"][..., 3] < 95, torch.arange(self.T, device=DEV)
        if world == "craftax":                                           # rows and columns of the map
            i = torch.arange(self.N, device=DEV)
            self.here = x["xy"]
            self.spot = torch.cat([x["xy"][:, None] + torch.stack([i // 9 - 3, i % 9 - 4], 1), torch.zeros(self.T, self.N, 1, device=DEV)], 2)
            self.need, same = unit(z["felt"]), x["end"][:-1] != self.t[:-1]
            self.met = F.pad(torch.stack([(x["state"][1:, s] > x["state"][:-1, s]) & same for _, s in THINGS.values()], 1), (0, 0, 0, 1)).float()
        else:
            self.here, self.spot, goal = x["xy"], x["point"][..., :3], x["state"][:, :6]
            self.need = unit(goal - 1 / 6)
            self.met = goal * F.pad(x["gain"][1:] >= .5, (0, 1)).float()[:, None]
        good = torch.nonzero(x["gain"] >= .5)[:, 0]
        nxt = torch.cat([good, good.new_full((1,), 10 ** 9)])[torch.searchsorted(good, self.t, right=True)]
        wait = torch.where(nxt <= x["end"], nxt - self.t, CAP).clamp(max=CAP)
        known = (nxt <= x["end"]) | (self.t + CAP <= self.T - 1) | (x["end"] < self.T - 1)       # (at the recording's end, nobody knows)
        self.wait, self.told = torch.where(known, (1 + wait.float()).log2(), torch.nan), self.t + torch.minimum(wait, x["end"] - self.t + 1)     # and when it is known
        self.good, self.bad = P.followed(x)

    def views(self, t):
        """For the cells of the views at moments t: the cell of every earlier moment that showed the same spot [Q, T, N] (-1: none)."""
        spots = {"point": self.x["point"], "view": self.x["view"], "kind": torch.zeros_like(self.x["kind"])}
        w = P.cover(spots, t, where=True)
        return w.masked_fill((self.t >= t[:, None])[..., None], -1)


class Tools:
    """What an agent would have learned elsewhere, on the monitor worlds: how codes are spread; the view of looks that its own returns teach (panel.Views: pairs of the
    same spot, no label); what each thing it may want looks like; the best linear readings, to compare with."""

    def __init__(self, world, pasts):
        cat = lambda k: torch.cat([x[k][::7].float().flatten(0, -2) for x in pasts])
        self.stats = {k: (cat(k).mean(0).to(DEV), cat(k).std(0).clamp(min=1e-3).to(DEV)) for k in ("sight", "felt", "belief", "glow")}
        self.view = P.Views(pasts, P.Stats(pasts), world).m["sight"].T
        self.squeeze = torch.randn(pasts[0]["kind"].shape[1] * self.view.shape[1], 256, device=DEV, generator=torch.Generator(DEV).manual_seed(0))
        z, name, belief, wait, good, bad = [], [], [], [], [], []
        for x in pasts:
            p = Past(x, self, world)
            name.append(named(p)[::5].flatten()), z.append(p.code[::5].flatten(0, 1)), belief.append(p.raw[::2])
            wait.append(p.wait[::2]), good.append(p.good[::2]), bad.append(p.bad[::2])
        z, name, b, wait = torch.cat(z), torch.cat(name), torch.cat(belief), torch.cat(wait)
        self.pictures = {k: unit(torch.stack([v[name == i].mean(0) for i in range(6)])) for k, v in (("look", unit(z)), ("thing", unit(z @ self.view)))}
        glow = torch.cat([(x["glow"].float()[x["light"] > .9]) for x in pasts]).to(DEV)
        self.day = unit(((glow - self.stats["glow"][0]) / self.stats["glow"][1]).mean(0))       # daylight, as it senses it
        self.own = P.Views.classes(z, name + 1, 7)                       # the look as read by the one who wants the thing
        self.says = {}                                                   # the belief itself, read without any memory
        for k, y in (("good", torch.cat(good)), ("bad", torch.cat(bad))):
            if not y.isnan().all():
                w, c = P.Views.classes(b[~y.isnan()], y[~y.isnan()].long(), 2)
                self.says[k] = w[:, 1] - w[:, 0]
        ok = ~wait.isnan()
        m = wait[ok].mean()
        self.says["wait"] = torch.linalg.solve((b[ok].T @ b[ok]).double() + 10 * torch.eye(b.shape[1], device=DEV), (b[ok].T @ (wait[ok] - m)).double()).float()
        self.spread = {k: float((b @ w).std()) for k, w in self.says.items()}


def named(p):
    """Which of the things that may be wanted each cell shows [T, N] (-1: none of them)."""
    if p.world == "craftax":
        out = torch.full_like(p.x["kind"], -1)
        for i, (kind, _) in enumerate(THINGS.values()):
            out[p.x["kind"] == kind] = i
        return out
    d, i = torch.cdist(p.spot[..., :2].flatten(0, 1), things(p.x["name"])).view(p.T, p.N, -1).min(-1)
    return torch.where((d < .62) & (p.spot[..., 2] > .08) & p.real, i, -1)       # a ball of .6 m, seen above the floor


FACTS = {}


def things(name):
    """Mazes: where the things stand [3 or 6, 2]. Thing i has the same colour in every maze."""
    if not FACTS:
        FACTS.update(torch.load(Path.home() / ".cache/saccade_runs/20261224_maze_motor/facts.pt"))
    return FACTS[name.split(":", 1)[1]]["objects"][:, :2].to(DEV)


# ---- the operation

def recall(like, w, ok):
    """like: the likeness of each part given, each [Q, ..entries] or broadcasting to it; w: how much each counts. -> each memory's share [Q, entries], the strength [Q]."""
    s = sum(float(v) * l for v, l in zip(w, like) if v)
    s = (s if torch.is_tensor(s) else torch.zeros((), device=DEV)).expand(ok.shape).masked_fill(~ok, -torch.inf).flatten(1)
    return s.softmax(1), s.logsumexp(1)


def again(p, tools, now, k, score, m, K=32):
    """And what stands there now? The answer is asked again: the K best spots recalled for a thing wanted, each put as the world's question (this spot, lately, in the light
    wished for), and what comes back compared once more with the thing. How much that second answer counts beside the first is the asker's to say: 0 is not asking again.
    -> {how much: the spot kept for each question [n, 2]}."""
    look, thing, _, light, near_, _ = (float(v) for v in m)
    flat, codes, freed, out = p.spot.flatten(0, 1), p.look.flatten(0, 1), p.thing.flatten(0, 1), {b: [] for b in AGAIN}
    lit = (p.light @ tools.day)[:, None].expand(-1, p.N).flatten() * light
    for i in range(len(now)):
        top = score[i].topk(min(4000, score.shape[1]))
        top = top.indices[top.values > -torch.inf]
        cell, which = torch.unique(flat[top, :2].round(), dim=0, return_inverse=True)
        lead = torch.full((len(cell),), len(top), device=DEV).scatter_reduce(0, which, torch.arange(len(top), device=DEV), "amin").sort().values[:K]
        c = flat[top[lead]]                                              # the best sighting of each spot, best first
        age = (now[i] - p.t).clamp(min=1).float().log()[:, None].expand(-1, p.N).flatten()
        s = (3000 * near(c, flat) + lit - 30 * age).masked_fill(((p.t[:, None] >= now[i] - WINDOW) | ~p.real).flatten(), -torch.inf).softmax(1)
        still = look * unit(s @ codes) @ tools.pictures["look"][k[i]] + thing * unit(s @ freed) @ tools.pictures["thing"][k[i]]
        for b in AGAIN:
            out[b].append(c[(score[i][top[lead]] + b * still).argmax(), :2])
    return {b: torch.stack(v) for b, v in out.items()}


def first(share):
    """The one memory that counts most (equals share)."""
    top = (share >= share.amax(1, keepdim=True) * (1 - 1e-5)).float()
    return top / top.sum(1, keepdim=True)


def order(guess, truth, group=None):
    """How often two moments are put in the right order (sum, pairs): only pairs that truly differ, of one group if given; a tie is half right."""
    a, b = (truth[:, None] - truth).sign(), (guess[:, None] - guess).sign()
    use = a.triu(1) != 0
    use &= ~a.isnan() & ~b.isnan()
    if group is not None:
        use &= group[:, None] == group
    return torch.stack([((a * b + 1) / 2)[use].sum(), use.sum()]).float()


share_of = lambda right: torch.stack([right.float().sum(), torch.tensor(float(right.numel()), device=DEV)])
GRIDS = {                                                                # part: how much it may count
    "world": dict(spot=(100, 1000, 3000), place=(0, 3, 10, 30), light=(0, 3, 10, 30), recent=(0, .3, 1, 3, 10, 30, 100)),
    "motor": dict(look=(0, 100), thing=(0, 100), met=(0, 30, 100), light=(0, 10, 30), near=(0, 10, 30, 100), recent=(0, 1, 3)),
    "moment": dict(place=(0, 3, 10, 30, 100), scene=(0, 3, 10, 30), need=(0, 3, 10, 30), belief=(0, 3, 10, 30), recent=(0, .3, 1)),
}
MIXES = {k: torch.tensor(list(itertools.product(*g.values())), dtype=torch.float) for k, g in GRIDS.items()}
AGAIN = (.3, 1., 3., 10.)                                                # how much a second answer counts beside the first
TOLD = (.1, .3, 1.)                                                      # how much what is recalled may add to what the belief says by itself
INNER = {"motor": ("met",), "moment": ("need", "belief"), "world": ()}
OUTER = {"motor": ("look", "thing", "near"), "moment": ("place", "scene"), "world": ("spot", "place", "light")}


def arms(kind):
    """The mixes of a grid that give: every part, only what is outside, only what is inside, how recent alone."""
    names, m = list(GRIDS[kind]), MIXES[kind]
    out = m[:, [names.index(k) for k in OUTER[kind]]].any(1)
    inn = m[:, [names.index(k) for k in INNER[kind]]].any(1) if INNER[kind] else torch.zeros(len(m), dtype=torch.bool)
    return {"both": torch.ones(len(m), dtype=torch.bool), "outside": ~inn, "inside": ~out}


# ---- the askers: each gives, for one world, {reading: {arm or mix: (sum, count)}}

def moments(p, every, start=LAG * 2):
    return torch.arange(start, p.T - 1, every, device=DEV)


def world(p, tools, mixes, gen):
    """How does that spot look now? Cells of the present view whose spot the world has not had in view for its last frames, and that memory holds. what: the kind of thing
    recalled is the one that stands there; look: the share of the look's variance that is recalled; revised: spots that once looked different and were seen since.
    The eye: where will what I see surprise me? Every such cell, new ones too: is the more uncertain of two cells of one view the one where the world's guess is worse?"""
    t = moments(p, EVERY[p.world])
    w = p.views(t)                                                       # [Q, T, N]
    past = p.t < t[:, None] - WINDOW
    free = p.real[t] & ~((w >= 0) & ~past[..., None]).any(1) & ((p.x["kind"][t] > 1) | (p.world == "maze"))
    q, j = torch.nonzero(free, as_tuple=True)
    if len(q) > 320:
        i = torch.randperm(len(q), device=DEV, generator=gen)[:320].sort().values
        q, j = q[i], j[i]
    w = w[q, :, j]                                                       # [n, T]: where each earlier moment showed the spot
    old = (w >= 0) & past[q]
    back, now, at = old.any(1), t[q], p.code[t[q], j]
    newest = (old * (p.t + 1)).amax(1) - 1
    like = [near(p.spot[now, j], p.spot.flatten(0, 1)).view(len(q), p.T, p.N), (near(p.here[now], p.here) * facing(p.heading[now], p.heading))[..., None],
            (p.light[now] @ p.light.T)[..., None], -(now[:, None] - p.t).clamp(min=1).float().log()[..., None]]
    ok = past[q][..., None] & p.real
    codes, kinds, kind = p.code.flatten(0, 1), F.one_hot(p.x["kind"].flatten().clamp(min=0), 20).float(), p.x["kind"][now, j]
    var = at[back].square().sum()
    then = p.x["kind"][p.t[None].expand(len(q), -1), w.clamp(min=0)]    # what each earlier sighting of the spot showed
    last = p.x["kind"][newest.clamp(min=0), w.gather(1, newest.clamp(min=0)[:, None])[:, 0].clamp(min=0)]
    revised = back & (last == kind) & ((then != kind[:, None]) & old).any(1)
    out = {k: {} for k in ("what", "look", "revised", "surprise")}

    def note(name, guess, seen, share=None, strength=None):
        out["look"][name] = torch.stack([var - (guess - at)[back].square().sum(), var])
        if p.world == "craftax":
            out["what"][name], out["revised"][name] = share_of((seen == kind)[back]), share_of((seen == kind)[revised])
        if share is not None:
            spread = share @ codes.square().sum(1) - guess.square().sum(1)
            wrong = (guess - at).square().sum(1)
            for b in (0, .1, .3, 1, 3):
                out["surprise"][f"{name} + {b} spread"] = order(b * spread - strength, wrong, q)
            out["surprise"][f"{name}: spread"] = order(spread, wrong, q)
            if "how long ago" not in out["surprise"]:
                out["surprise"]["how long ago"] = order(torch.where(back, now - newest, 10 ** 6).float(), wrong, q)
    for m in mixes:
        share, strength = recall(like, m, ok)
        note(tuple(m.tolist()), share @ codes, (share @ kinds).argmax(1), share, strength)
    each = old / old.sum(1, keepdim=True).clamp(min=1)
    of = lambda z: torch.einsum("nt,ntc->nc", each.float(), z[p.t[None], w.clamp(min=0)])
    note("the newest sighting", p.code[newest.clamp(min=0), w.gather(1, newest.clamp(min=0)[:, None])[:, 0].clamp(min=0)], last)
    note("all sightings alike", of(p.code), of(F.one_hot(p.x["kind"].clamp(min=0), 20).float()).argmax(1))
    off = (p.code[p.t[None], w.clamp(min=0)] - at[:, None]).square().sum(-1).masked_fill(~old, torch.inf)
    b = off.argmin(1)
    note("the best sighting there is", p.code[b, w.gather(1, b[:, None])[:, 0].clamp(min=0)], torch.where(((then == kind[:, None]) & old).any(1), kind, -1))
    return out


def motor(p, tools, mixes, gen):
    """Where is what I want? Things it has seen and has not in view. found: there is one within CLOSE of the spot recalled; nearest: and it is at most 5 farther than the
    nearest it knows. The thing is imagined, in daylight. From inside: a moment at which that need was met, and where it stood then.
    wait, heard: the value's question answered with the motor's answer: how far away is the spot recalled, when the thing is the one asked for (mazes)."""
    t, show = moments(p, EVERY[p.world] * (2 if p.world == "craftax" else 1)), named(p)
    seen = torch.stack([(show == i).any(1) for i in range(6)], 1)        # [T, 6]
    past = p.t < t[:, None] - WINDOW
    known = (past[..., None] & seen).any(1) & ~((p.t <= t[:, None]) & ~past)[..., None].logical_and(seen).any(1)
    q, k = torch.nonzero(known, as_tuple=True)
    out = {"found": {}, "found, met before": {}, "nearest": {}, "nearest, met before": {}, "right": {}, "wait, heard": {}}
    if not len(q):
        return out
    flat, now = p.spot[..., :2].flatten(0, 1), t[q]
    if p.world == "craftax":                                             # the map as it was last seen, and the spots near each thing
        cell = (flat[:, 0].clamp(0, 63) * 64 + flat[:, 1].clamp(0, 63)).long()
        when = (p.t[:, None] * p.N + torch.arange(p.N, device=DEV)).flatten()
        good, dist = [], []
        for a in t:
            n = int(a) * p.N
            last = torch.full((4096,), -1, device=DEV).scatter_reduce(0, cell[:n], when[:n], "amax")
            thing = torch.where(last >= 0, show.flatten()[last.clamp(min=0)], -1).view(64, 64)
            is_ = torch.stack([thing == i for i in range(6)]).float()
            r = torch.arange(-2, 3, device=DEV)
            disk = (r[:, None].square() + r.square() <= CLOSE ** 2).float()[None, None]
            good.append(F.conv2d(is_[:, None], disk, padding=2)[:, 0].flatten(1) > 0)
            y, x_ = torch.meshgrid(torch.arange(64, device=DEV), torch.arange(64, device=DEV), indexing="ij")
            dist.append((torch.stack([y, x_], -1).float() - p.here[a]).norm(dim=-1).flatten().masked_fill(is_.flatten(1) == 0, torch.inf).amin(1))
        good, dist = torch.stack(good), torch.stack(dist)                # [Q, 6, map], [Q, 6]
        nearby, there = good[q, k][:, cell], good[q, k][:, (p.here[:, 0].clamp(0, 63) * 64 + p.here[:, 1].clamp(0, 63)).long()]
        closest = dist[q, k]
    else:
        o = things(p.x["name"])[k]
        nearby, there, closest = torch.cdist(o, flat) <= CLOSE, torch.cdist(o, p.here) <= CLOSE, (o - p.here[now]).norm(dim=1)
    ok, met = past[q][..., None] & p.real, p.met[:, k].T
    looks = {n: torch.einsum("tnc,kc->ktn", z, tools.pictures[n]) for n, z in (("look", p.look), ("thing", p.thing))}
    looks["own"] = (p.code @ tools.own[0] + tools.own[1]).log_softmax(-1)[..., 1:].permute(2, 0, 1) / 10
    like = [looks["look"][k], looks["thing"][k], met[..., None], (p.light @ tools.day)[None, :, None], near(p.here[now], flat).view(len(q), p.T, p.N),
            -(now[:, None] - p.t).clamp(min=1).float().log()[..., None]]
    before, is_it = (met * past[q]).any(1), show.flatten() == k[:, None]
    away = lambda z: ((p.here[now][:, None] - z).norm(dim=-1) <= closest[:, None] + 5).float()
    away_there, away = away(p.here), away(flat)

    def note(name, like, m):
        top = first(recall(like, m, ok)[0])
        inner = not m[0] and not m[1] and not m[4]                       # nothing given of the thing itself: where it stood when it went well
        share = top.view(len(q), p.T, p.N).sum(2) if inner else top
        near_, far = (there, away_there) if inner else (nearby, away)
        for r, hit in (("found", (share * near_).sum(1)), ("nearest", (share * near_ * far).sum(1))):
            out[r][name], out[r + ", met before"][name] = torch.stack([hit.sum(), hit.new_tensor(len(q))]), torch.stack([hit[before].sum(), before.sum()])
        if not inner:
            out["right"][name] = torch.stack([(top * is_it).sum(), top.new_tensor(len(q))])
        if asked.sum() > 1:
            far = (p.here[now] - (share @ (p.here if inner else flat))).norm(dim=1)[asked]
            out["wait, heard"][name] = order(far, p.wait[now][asked])
            for b in TOLD:
                out["wait, heard"][f"{name} + {b} with the belief"] = order(says + b * (far - far.mean()) / far.std().clamp(min=1e-3), p.wait[now][asked])
    asked = (p.x["state"][now, :6].argmax(1) == k) & ~p.wait[now].isnan() & (p.world == "maze")
    if asked.sum() > 1:
        says = p.raw[now[asked]] @ tools.says["wait"] / tools.spread["wait"]
        out["wait, heard"]["the belief itself"] = order(says, p.wait[now][asked])
    def judge(spot):
        """Is one within CLOSE of a spot [n, 2]; and is that spot not much farther than the nearest known?"""
        if p.world == "craftax":
            hit = good[q, k].gather(1, (spot[:, :1].clamp(0, 63) * 64 + spot[:, 1:].clamp(0, 63)).long())[:, 0].float()
        else:
            hit = ((o - spot).norm(dim=1) <= CLOSE).float()
        return hit, hit * ((p.here[now] - spot).norm(dim=1) <= closest + 5).float()
    for m in mixes:
        note(tuple(m.tolist()), like, m)
        if len(mixes) < 50 and (m[0] or m[1]):                           # (not while fitting: it is slow)
            score = sum(float(v) * l for v, l in zip(m, like) if v).expand(ok.shape).masked_fill(~ok, -torch.inf).flatten(1)
            for b, spot in again(p, tools, now, k, score, m).items():
                for r, hit in zip(("found", "nearest"), judge(spot)):
                    out[r][f"{tuple(m.tolist())}, asked again x{b}"] = share_of(hit > .5)
    for n in ("look", "thing", "own"):
        for light in (0, 30):
            note(f"{n} alone" + ", in daylight" * (light > 0), [100 * looks[n][k], 0, 0, *like[3:]], torch.tensor([1., 0, 0, light, 0, 0]))
    note("the newest look alike", like, torch.tensor([100., 0, 0, 0, 0, 3]))
    for r, y in (("found", nearby), ("nearest", nearby * away)):
        chance = (y * ok.flatten(1)).sum(1) / ok.flatten(1).sum(1)
        out[r]["chance"], out[r + ", met before"]["chance"] = torch.stack([chance.sum(), chance.new_tensor(len(q))]), torch.stack([chance[before].sum(), before.sum()])
    return out


def moment(p, tools, mixes, gen):
    """Three questions whose memories are whole moments of another visit. good, bad: does something good (harm) come within 8 steps? wait: how long until something good?
    Both told by the order of two moments. use: what is this place good for? When a need is being met: which one was met at the moment recalled."""
    t = moments(p, EVERY[p.world] // 3)
    t = t[p.x["command"][t] >= 0]
    out, w = {}, mixes.to(DEV)
    alike = lambda t: torch.stack([near(p.here[t], p.here) * facing(p.heading[t], p.heading), p.scene[t] @ p.scene.T, p.need[t] @ p.need.T, p.belief[t] @ p.belief.T,
                                   -(t[:, None] - p.t).clamp(min=1).float().log()])
    like, away = alike(t), p.t <= t[:, None] - LAG

    def ask(like, ok, value):
        """Every mix at once: what comes back [mixes, Q, ..]."""
        return torch.cat([torch.einsum("mp,pqt->mqt", c, like).masked_fill(~ok, -torch.inf).softmax(-1) @ value for c in w.split(48)])
    for k, y, known in (("good", p.good, away), ("bad", p.bad, away), ("wait", p.wait, away & (p.told <= t[:, None]))):
        if y.isnan().all():
            continue
        ok = known & ~y.isnan()
        keep = (ok.sum(1) >= LAG) & ~y[t].isnan()
        if keep.sum() < 2:
            continue
        got, truth = ask(like[:, keep], ok[keep], y.nan_to_num()[:, None])[..., 0], y[t[keep]]
        out[k] = {tuple(m.tolist()): order(g, truth) for m, g in zip(mixes, got)}
        says = p.raw[t[keep]] @ tools.says[k] / tools.spread[k]
        out[k]["the belief itself"] = order(says, truth)
        out[k + ", with the belief"] = {(*m.tolist(), b): order(says + b * (g - g.mean()) / y[~y.isnan()].std().clamp(min=1e-3), truth) for m, g in zip(mixes, got) for b in TOLD}
    some = p.met.any(1)
    t = torch.nonzero(some)[:, 0]
    t = t[t >= LAG * 2]
    t = t[torch.randperm(len(t), device=DEV, generator=gen)[:160].sort().values]
    ok = (p.t <= t[:, None] - LAG) & some
    t, ok = t[ok.any(1)], ok[ok.any(1)]
    if len(t):
        got = ask(alike(t), ok, p.met)                                   # [mixes, n, 6]
        right = p.met[t].gather(1, got.argmax(-1).T).T
        out["use"] = {tuple(m.tolist()): torch.stack([r.sum(), r.new_tensor(len(t))]) for m, r in zip(mixes, right)}
        same = (p.met[t] @ p.met.T > 0) & ok
        out["use"]["chance"] = torch.stack([(same.sum(1) / ok.sum(1)).sum(), ok.sum().new_tensor(len(t)).float()])
        out["use"]["the most there is"] = share_of(same.any(1))          # the same need was met before at all
    return out


ASKERS = {"world": world, "motor": motor, "moment": moment}


@torch.no_grad()
def ask_all(world_, pasts, tools, mixes):
    """Every world, every asker, with the mixes given for each: -> {reading: {mix or name: [worlds, 2]}} and which worlds are large."""
    rows = []
    for n, x in enumerate(pasts):
        p, row = Past(x, tools, world_), {}
        for k, m in mixes.items():
            row |= ASKERS[k](p, tools, m, torch.Generator(DEV).manual_seed(n))
        rows.append({r: {m: v.cpu() for m, v in d.items()} for r, d in row.items()})
    nothing = torch.zeros(2)
    return {r: {m: torch.stack([row.get(r, {}).get(m, nothing) for row in rows]) for m in {m: 0 for row in rows for m in row.get(r, {})}} for r in {r: 0 for row in rows for r in row}}


KIND = dict(what="world", look="world", found="motor", nearest="motor", good="moment", bad="moment", wait="moment", use="moment")         # the readings that a mix is chosen for


def fit(world_, *only):
    """The best mix for each reading, and for each way of giving parts, over the monitor worlds. only: the askers to fit again."""
    pasts = G.load(world_, "trained", "monitor")
    tools = Tools(world_, pasts)
    best = torch.load(OUT / f"weights-{world_}.pt")["best"] if only else {}
    got = ask_all(world_, pasts, tools, {k: m for k, m in MIXES.items() if not only or k in only})
    score = lambda r, m: float(got[r][m][:, 0].sum() / got[r][m][:, 1].sum().clamp(min=1))
    for r, kind in KIND.items():
        if r in got and got[r]:
            for arm, on in arms(kind).items():
                some = [tuple(m.tolist()) for m in MIXES[kind][on]]
                if some and (arm != "inside" or INNER[kind]):
                    best[r, arm] = max(some, key=lambda m: score(r, m))
                    print(f"{world_:8s}{r:8s}{arm:9s}{score(r, best[r, arm]):.3f}  ", dict(zip(GRIDS[kind], best[r, arm])), flush=True)
        if r + ", with the belief" in got:
            best[r, "with the belief"] = max(got[r + ", with the belief"], key=lambda m: score(r + ", with the belief", m))
            print(f"{world_:8s}{r:8s}the belief itself {score(r, 'the belief itself'):.3f}, with what is recalled {score(r + ', with the belief', best[r, 'with the belief']):.3f}", best[r, "with the belief"], flush=True)
    torch.save(dict(best=best), OUT / f"weights-{world_}.pt")


def read(world_, split):
    """Every asker with the weights that were chosen: what counts is read here."""
    tools = Tools(world_, G.load(world_, "trained", "monitor"))
    best = torch.load(OUT / f"weights-{world_}.pt")["best"]
    mixes = {k: torch.tensor(sorted({m[:len(GRIDS[k])] for (r, _), m in best.items() if KIND[r] == k and not isinstance(m, str)})) for k in ASKERS}
    pasts = G.load(world_, "trained", split)
    got = ask_all(world_, pasts, tools, mixes)
    if split == "monitor":                                               # how much a second answer should count is chosen here too: not at all, if once is as good
        for r in ("found", "nearest"):
            score = lambda n: float(got[r][n][:, 0].sum() / got[r][n][:, 1].sum())
            best[r, "asked again"] = max([best[r, "both"], *(f"{best[r, 'both']}, asked again x{b}" for b in AGAIN)], key=score)
        torch.save(dict(best=best), OUT / f"weights-{world_}.pt")
    got["large"] = torch.tensor([x["name"].startswith("15:") for x in pasts])
    torch.save(dict(best=best, got=got), OUT / f"askers-{world_}-{split}.pt")
    print(world_, split, len(pasts), "worlds")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"fit": fit, "read": read}[sys.argv[2]](sys.argv[1], *sys.argv[3:])
