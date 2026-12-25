"""Are the parts of a question simply the fields of a memory? (The user, 25 December.) In the second panel I named the parts by hand. Here nothing is named: a part is whatever one
of the agent's organs delivered at that moment, compared in one plain way. Nothing is trained, and no field comes from the simulator. What the motor wishes for (the picture of each
thing, daylight) is the second panel's, made with the simulator's names, and the same for every arm.

    ./run.sh craftax|maze fields.py 0|1 moment|world|motor      # -> OUT/fields-WORLD-ASKER-FOLD.pt, half a minute to two minutes each
    ./run.sh craftax|maze fields.py table                       # -> fields.txt

arms    picked   the parts I named in ../20261225_one_recall/askers.py. Some are made of others: a look freed from the light; a need that was met (in Craftax read from the simulator)
        fields   one part per organ: looks, where they are, the whole view, light, where I am, my motion, the command that led here, what my body or the instruction says, what came of
                 it, belief, when
        views    the same, each code compared twice: as it is, and through the view that the agent's own returns teach (what two visits to one place share: panel.Views' discriminant)

A part holds what is present or, for the motor, also what is wished for: the thing's look, daylight, the instruction that asks for it, something good coming of it.

How much each part counts is found by one search, the same for every arm: from nothing, the part and level that help most are added one at a time; then each level is tried again.
It is found on half of the monitor worlds and read on the other half, both ways round: every number is read on worlds that chose nothing.
"""
import math, sys
from pathlib import Path

import torch
import torch.nn.functional as F

import askers as A
import gather as G

DEV, OUT = A.DEV, Path.home() / ".cache/saccade_runs/20261225_grown_together"
unit, near = A.unit, A.near
LEVELS = {"when": (.1, .3, 1., 3., 10., 30.)}
MIDDLE = {"when": 1.}
ARMS = ("picked", "fields", "views")
CODE, EARN, STARTS = (.3, 1., 3., 10., 30., 100., 300.), .002, 3          # how much a part may count; what a new part must bring; how many first parts are tried


def discriminant(a, b, whole, size=32):
    """The view of a code that tells places apart: what changes between two visits to one place is made small (panel.Views)."""
    d = a - b
    within, total = d.T @ d / (2 * len(d)), torch.cov(whole.T)
    within = within + .05 * within.diagonal().mean() * torch.eye(len(within), device=DEV)
    low = torch.linalg.inv(torch.linalg.cholesky(within))
    e, u = torch.linalg.eigh(low @ total @ low.T)
    k = min(size, len(e))
    return ((u.flip(1)[:, :k] * (e.flip(0)[:k].clamp(min=1) - 1).sqrt()).T @ low).T


class Organs:
    """What each organ delivers of a whole moment, how it is spread, and what two visits to one place share of it: from the worlds that choose."""

    def __init__(self, world, pasts, tools):
        self.world, self.tools = world, tools
        raw = [self.raw(x) for x in pasts]
        self.stats = {k: (torch.cat([r[k][::5] for r in raw]).mean(0), torch.cat([r[k][::5] for r in raw]).std(0).clamp(min=1e-3)) for k in raw[0]}
        self.pay = float(torch.cat([x["gain"] for x in pasts]).std())
        a, b, whole, gen = {}, {}, {}, torch.Generator(DEV).manual_seed(0)
        for x, r in zip(pasts, raw):
            xy, h, T = x["xy"].to(DEV), x["heading"].to(DEV), len(x["xy"])
            t = torch.arange(200, T, 9, device=DEV)
            again = (torch.cdist(xy[t], xy) < 1.) & ((h[t][:, None] - h).cos() > .85) & (torch.arange(T, device=DEV) < t[:, None] - A.LAG)
            has = again.any(1)
            s = torch.multinomial(again[has].float(), 1, generator=gen)[:, 0]
            for k in r:
                z = self.standard(r, k)
                a.setdefault(k, []).append(z[t[has]]), b.setdefault(k, []).append(z[s]), whole.setdefault(k, []).append(z[::7])
        self.view = {k: discriminant(*(torch.cat(q[k]) for q in (a, b, whole))) for k in a}
        if world == "maze":                                              # the instruction that asks for each thing, as the agent feels it
            goal, says = torch.cat([x["state"][:, :6] for x in pasts]).argmax(1).to(DEV), torch.cat([self.standard(r, "says") for r in raw])
            self.asks = torch.stack([says[goal == k].mean(0) for k in range(6)])

    def raw(self, x):
        g = lambda k: x[k].to(DEV).float()
        if self.world == "maze":
            motion, says = g("felt")[:, :3], g("felt")[:, 3:]            # (says: the colour asked for)
        else:
            motion, says = F.pad(g("xy")[1:] - g("xy")[:-1], (0, 0, 1, 0)).clamp(-2, 2), g("felt")      # (the two rows of the display)
        return dict(light=g("glow"), motion=motion, says=says, belief=g("belief"))

    def standard(self, r, k):
        return (r[k] - self.stats[k][0]) / self.stats[k][1]

    def codes(self, p):
        """{field: a unit code of each moment [T, d]}, as they are and seen through their views; what came of each moment, in standard deviations [T]."""
        r = self.raw(p.x)
        z = {k: self.standard(r, k) for k in r}
        plain = {k: unit(v) for k, v in z.items()} | {"view": p.look.flatten(1) / p.N ** .5, "command": F.one_hot(F.pad(p.x["command"].clamp(min=0)[:-1], (1, 0)), 17).float()}
        seen = {k + "*": unit(v @ self.view[k]) for k, v in z.items()} | {"view*": p.thing.flatten(1) / p.N ** .5}
        return plain, seen, F.pad(p.x["gain"][1:], (0, 1)).float() / self.pay


def present(arm, p, o, t):
    """How alike each part of the present moments t [Q] is to that of every moment [Q, T]."""
    where = {"place": near(p.here[t], p.here) * A.facing(p.heading[t], p.heading), "when": -(t[:, None] - p.t).clamp(min=1).float().log()}
    if arm == "picked":
        return {"scene": p.scene[t] @ p.scene.T, "need": p.need[t] @ p.need.T, "belief": p.belief[t] @ p.belief.T, "light": p.light[t] @ p.light.T} | where
    plain, seen, _ = o.codes(p)
    return {k: v[t] @ v.T for k, v in (plain | (seen if arm == "views" else {})).items()} | where


# ---- the askers. For one world: {reading: (the parts {name: (rows [R, T, N or 1], the row of each question [Q])}, which memories count [Q, T] and [T, N], how an answer is judged)}

def world(arm, p, o, gen):
    """The world knows, before it sees a frame: where it is, the light, its motion, the command that led here. It asks among the sightings of that very spot, as it does today."""
    t = A.moments(p, A.EVERY[p.world])
    w, past = p.views(t), p.t < t[:, None] - A.WINDOW                    # w [Q, T, N]: which cell of each earlier moment showed the spot of each present cell
    q, j = torch.nonzero(p.real[t] & ~((w >= 0) & ~past[..., None]).any(1) & ((p.x["kind"][t] > 1) | (p.world == "maze")) & ((w >= 0) & past[..., None]).any(1), as_tuple=True)
    if not len(q):
        return {}
    i = torch.randperm(len(q), device=DEV, generator=gen)[:320].sort().values
    q, j = q[i], j[i]
    w, at = w[q, :, j], p.code[t[q], j]
    like = {k: (v[:, :, None], q) for k, v in present(arm, p, o, t).items() if k in ("place", "light", "light*", "motion", "motion*", "command", "when")}
    then, var, ok = p.code[p.t[None], w.clamp(min=0)].half(), at.square().sum(), (w >= 0) & past[q]      # what each sighting looked like [n, T, 16]
    every = torch.ones_like(p.real[:, :1])
    out = {"World: how does it look now?": (like, ok, every, lambda s: torch.stack([var - (torch.einsum("nt,ntc->nc", s.softmax(1), then.float()) - at).square().sum(), var]))}
    if p.world == "craftax":
        kind, shown = p.x["kind"][t[q], j], p.x["kind"][p.t[None], w.clamp(min=0)]
        last = shown.gather(1, (ok * (p.t + 1)).argmax(1)[:, None])[:, 0]
        votes = lambda s: torch.zeros(len(q), 20, device=DEV).scatter_add_(1, shown, s.softmax(1)).argmax(1)
        out["World: what stands there now?"] = (like, ok, every, lambda s: A.share_of(votes(s) == kind))
        was = (last == kind) & ((shown != kind[:, None]) & ok).any(1)    # it once was something else, and has been seen since
        if was.any():
            out["World: the same, where it changed"] = (like, ok, every, lambda s: A.share_of((votes(s) == kind)[was]))
    return out


def motor(arm, p, o, gen):
    t, show, tools = A.moments(p, A.EVERY[p.world] * (2 if p.world == "craftax" else 1)), A.named(p), o.tools
    seen, past = torch.stack([(show == i).any(1) for i in range(6)], 1), p.t < t[:, None] - A.WINDOW
    q, k = torch.nonzero((past[..., None] & seen).any(1) & ~((p.t <= t[:, None]) & ~past)[..., None].logical_and(seen).any(1), as_tuple=True)
    if not len(q):
        return {}
    flat, all_ = p.spot[..., :2].flatten(0, 1), torch.zeros_like(k)
    if p.world == "craftax":                                             # is there one within CLOSE of a spot, on the map as last seen?
        cell = (flat[:, 0].clamp(0, 63) * 64 + flat[:, 1].clamp(0, 63)).long()
        when, r = torch.arange(p.T * p.N, device=DEV), torch.arange(-2, 3, device=DEV)
        disk, good = (r[:, None].square() + r.square() <= A.CLOSE ** 2).float()[None, None], []
        for a in t:
            n = int(a) * p.N
            last = torch.full((4096,), -1, device=DEV).scatter_reduce(0, cell[:n], when[:n], "amax")
            thing = torch.where(last >= 0, show.flatten()[last.clamp(min=0)], -1).view(64, 64)
            good.append(F.conv2d(torch.stack([thing == i for i in range(6)]).float()[:, None], disk, padding=2)[:, 0].flatten(1) > 0)
        near_one = torch.stack(good)[q, k]
        hit = lambda i: near_one.gather(1, cell[i][:, None])[:, 0]
    else:
        o_, hit = A.things(p.x["name"])[k], lambda i: (flat[i] - o_).norm(dim=1) <= A.CLOSE
    looks = {n: torch.einsum("tnc,kc->ktn", z, tools.pictures[n]) for n, z in (("look", p.look), ("thing", p.thing))}
    here = present(arm, p, o, t)
    like = {"look, wished": (looks["look"], k), "daylight, wished": ((p.light @ tools.day)[None, :, None], all_), "beside me": (near(p.here[t], flat).view(len(t), p.T, p.N), q)}
    if arm == "picked":
        like |= {"thing, wished": (looks["thing"], k), "need met, wished": (p.met.T[..., None], k), "when": (here["when"][:, :, None], q)}
    else:
        like |= {n: (v[:, :, None], q) for n, v in here.items()}
        like["good came of it, wished"] = torch.exp(-(o.codes(p)[2] - 1 / o.pay).square() / 2)[None, :, None], all_
        if p.world == "maze":
            like["instruction, wished"] = (unit(o.asks) @ unit(o.standard(o.raw(p.x), "says")).T)[..., None], k
        if arm == "views":
            like["look*, wished"] = looks["thing"], k
    return {"Motor: where is one of what I want?": (like, past[q], p.real, lambda s: A.share_of(hit(s.argmax(1))))}


def moment(arm, p, o, gen):
    t = A.moments(p, A.EVERY[p.world] // 3)
    t, out = t[p.x["command"][t] >= 0], {}
    away = p.t <= t[:, None] - A.LAG
    for name, y, known in (("Belief: is something good coming?", p.good, away), ("Belief: is harm coming?", p.bad, away), ("Value: how long until it goes well?", p.wait, away & (p.told <= t[:, None]))):
        if y.isnan().all():
            continue
        ok = known & ~y.isnan()
        keep = (ok.sum(1) >= A.LAG) & ~y[t].isnan()
        if keep.sum() >= 2:
            every = torch.arange(int(keep.sum()), device=DEV)
            out[name] = ({k: (v[:, :, None], every) for k, v in present(arm, p, o, t[keep]).items()}, ok[keep], torch.ones_like(p.real[:, :1]),
                         lambda s, truth=y[t[keep]], value=y.nan_to_num(): A.order(s.softmax(1) @ value, truth))
    return out


def scores(problems, base, tries):
    """The sum and count of a reading for many mixes: the parts of `base` {part: how much}, and one more each, (part, how much) or None [worlds, tries, 2]."""
    rows = []
    for like, past, real, judge in problems:
        given = lambda k: like[k][0][like[k][1]].float()
        s = sum((v * given(k) for k, v in base.items()), torch.zeros((), device=DEV)).expand(*past.shape, real.shape[1]).masked_fill(~(past[..., None] & real), -torch.inf)
        got, name = [], None
        for one in tries:                                                # (a part's levels come together)
            if one is not None and one[0] != name:
                name, more = one[0], given(one[0])
            got.append(judge((s if one is None else s + one[1] * more).flatten(1)))
        rows.append(torch.stack(got))
    return torch.stack(rows)


def search(problems):
    """From each of the best first parts: the part and level that help most are added, one at a time, and after each the others' levels are tried again (a removal
    included). Levels that do as well as each other (where only the best memory counts, the first part's level is free): the middle one."""
    names = list(problems[0][0])

    def tried(base, tries):
        z = scores(problems, base, tries).sum(0)
        got = (z[:, 0] / z[:, 1].clamp(min=1e-6)).tolist()
        order = sorted(range(len(got)), key=lambda i: (-round(got[i], 6), 0 if tries[i] is None else 1 + abs(math.log(tries[i][1] / MIDDLE.get(tries[i][0], 30.)))))
        return [(got[i], base if tries[i] is None else {**base, tries[i][0]: tries[i][1]}) for i in order]
    level = lambda k: [(k, v) for v in LEVELS.get(k, CODE)]
    nothing, first = tried({}, [None])[0], []
    for now, best in tried({}, [one for k in names for one in level(k)]):
        if not any(best.keys() == f.keys() for _, f in first) and len(first) < STARTS:
            first.append((now, best))
    ends = [nothing]
    for now, best in first:
        while len(best) < len(names):
            got, more = tried(best, [one for k in names if k not in best for one in level(k)])[0]
            for k in list(more)[:-1]:
                other = tried({a: b for a, b in more.items() if a != k}, [None, *level(k)])[0]
                got, more = other if other[0] > got else (got, more)
            if got <= now + EARN:
                break
            now, best = got, more
        ends.append((now, best))
    now, best = max(ends, key=lambda e: e[0])
    return best, now


@torch.no_grad()
def main(w, fold, asker):
    OUT.mkdir(parents=True, exist_ok=True)
    raw, out, fold, ask = G.load(w, "trained", "monitor"), {}, int(fold), globals()[asker]
    tools = A.Tools(w, raw[fold::2])
    o = Organs(w, raw[fold::2], tools)
    ready = lambda arm, half: [ask(arm, A.Past(x, tools, w), o, torch.Generator(DEV).manual_seed(n)) for n, x in enumerate(raw[half::2])]
    for arm in ARMS:
        asked = ready(arm, fold)
        found = {name: search([a[name] for a in asked if name in a]) for name in dict.fromkeys(k for a in asked for k in a)}
        del asked
        asked = ready(arm, 1 - fold)                                     # (one half at a time: both don't fit on the card)
        for name, (best, there) in found.items():
            out[name, arm, fold] = best, scores([a[name] for a in asked if name in a], best, [None])[:, 0].cpu()
            z = out[name, arm, fold][1].sum(0)
            print(f"{w:8s}{name:38s}{arm:8s} chosen at {100 * there:5.1f}, read {100 * z[0] / z[1]:5.1f}   " + ", ".join(f"{k} {v:g}" for k, v in best.items()), flush=True)
        del asked
    torch.save(out, OUT / f"fields-{w}-{asker}-{fold}.pt")


def table(w):
    got, dice = {}, torch.Generator().manual_seed(0)
    for asker in ("moment", "world", "motor"):
        for fold in (0, 1):
            got |= torch.load(OUT / f"fields-{w}-{asker}-{fold}.pt")
    print(f"\n{w}: in %, on worlds that chose nothing\n{'':40s}{'picked by hand':>20s}{'the fields':>20s}{'fields, two views':>20s}{'fields - picked':>20s}{'views - picked':>20s}")
    for name in dict.fromkeys(k[0] for k in got):
        z = {arm: torch.cat([got[name, arm, f][1] for f in (0, 1)]) for arm in ARMS}
        draw = torch.randint(len(z["picked"]), (4000, len(z["picked"])), generator=dice)
        v = {arm: 100 * torch.cat([(a[:, 0].sum() / a[:, 1].sum())[None], a[draw, 0].sum(1) / a[draw, 1].sum(1)]) for arm, a in z.items()}
        show = lambda v, s="": f"{v[0]:{s}.0f} [{v[1:].quantile(.025):{s}.0f}, {v[1:].quantile(.975):{s}.0f}]"
        print(f"{name:40s}" + "".join(f"{show(a):>20s}" for a in v.values()) + "".join(f"{show(v[a] - v['picked'], '+'):>20s}" for a in ("fields", "views")))


if __name__ == "__main__":
    table(sys.argv[1]) if sys.argv[2:] == ["table"] else main(*sys.argv[1:])
