"""What can bring back what? One program for every world (gather.py puts them in one form). Nothing is trained.

    ./run.sh WORLD panel.py NET SPLIT [FORM] [NAME=VALUE ...]     # -> OUT/panel-WORLD-NET-SPLIT-FORM.pt: every question's readings; report.py turns them into tables
                                                                  # NAME=VALUE: one of the constants below changed, to attack a reading (kept in the file's name)

At a moment of its present, an agent asks its past with some parts of that moment, in its own codes. The past moment that is most alike is recalled, and
judged against what the simulator says, part by part: it is closer to the present than how much of the past?
"""
import itertools, sys

import numpy as np
import torch
import torch.nn.functional as F

import gather as G

DEV, SP = "cuda", G.SP
AWAY, LAG, FIELDS, SAME, NEAR = 4., 64, (1., 2., 4., 8., 16., 32.), 0.5, 2.             # units: cells of Craftax, metres of the mazes
ROUGH, FACING = 4., np.pi / 6                                            # the error of a place known only roughly, and of the way one faces (Craftax has none)
EVERY = {"craftax": 16, "maze": 8}                                       # one question every so many moments
PARTS = ("things", "place", "state", "hidden", "command", "path")        # what is judged, by closeness; path: where it went over the next 8 steps
HITS = ("same things", "same place")                                     # by a plain yes or no (%): it had SAME of this in view; it was within NEAR of here
EVENTS = ("good", "bad")                                                 # and what followed: a thing gained; health lost or a death
COLUMNS = PARTS + HITS + EVENTS
CUES = ("sight", "felt", "place", "command", "belief")                   # what can ask
SUBSETS = [c for n in range(1, 6) for c in itertools.combinations(CUES, n)]
MIXED = ("sight*", "rough", "felt", "command", "belief", "inner", "recent")      # what a mix of cues is made of
WANTS = ("things", "place", "state", "hidden", "good")                   # and what it may be after
BLENDS = (1., 2., 4., 8.)                                                # how sharply a blend counts the more alike moments: from nearly all of the past to a few
CARRIED = 2048                                                           # how many of the numbers that stand for what Mamba carries are used
SHARPER = (1., 3., 10.)                                                  # the choice is fitted at these sharpnesses, one after the other
STEPS = (0, 1, 2, 4, 8, 16, 32)


# ---- what is true

def cover(x, t, among=None, where=False):
    """The share of what is in view at moments t that each moment had in view too, unchanged [Q, T]: its surfaces fall inside that view, at the depth found there.
    where: instead, for each of the present's cells, the cell of that moment that shows the same thing [Q, T, N] (-1: none)."""
    y = x if among is None else among
    n, out = x["point"].shape[1], []
    for a in t.split(24):
        p, k = x["point"][a], x["kind"][a]                               # [q, N, 4]
        real = p[..., 3] < 95                                            # (the sky is nothing)
        uvw = torch.einsum("tij,qnj->qtni", y["view"][..., :3], p[..., :3]) + y["view"][None, :, None, :, 3]
        w = uvw[..., 2]
        uv = uvw[..., :2] / w.clamp(min=.05)[..., None]
        ok = (w > .05) & (uv >= 0).all(-1) & (uv[..., 0] < 9) & (uv[..., 1] < n // 9)
        cell = (uv[..., 1].clamp(0, n // 9 - 1e-3).long() * 9 + uv[..., 0].clamp(0, 8.999).long())
        at = torch.arange(len(y["view"]), device=DEV)[None, :, None]
        ok &= (y["point"][at, cell, 3] - w).abs() < .15 * w + .3
        ok &= y["kind"][at, cell] == k[:, None]
        out.append(torch.where(ok & real[:, None], cell, -1) if where else ((ok & real[:, None]).sum(-1) / real.sum(-1).clamp(min=1)[:, None]).float())
    return torch.cat(out)


def apart(x, t, scale, y=None):
    """How far apart each part of moments t is from each moment of y (its own past): {part: [Q, T]}."""
    own, y = y is None, x if y is None else y
    far = lambda k: torch.cdist((x[k][t] / scale[k]).nan_to_num(), (y[k] / scale[k]).nan_to_num(), p=1)
    d = dict(state=far("state"), hidden=far("hidden"), command=(x["command"][t][:, None] != y["command"][None]).float(),
             path=torch.cdist(x["after"][t, 1:3].nan_to_num(), y["after"][:, 1:3].nan_to_num()))
    d["path"][x["after"][t, 1].isnan()] = torch.nan
    if own:
        d |= dict(things=1 - cover(x, t), place=torch.cdist(x["xy"][t], x["xy"]))
    return d


def allowed(t, things, place):
    """The moments that count as the past of t: at least LAG steps ago, the agent having been out of sight of here in between."""
    s = torch.arange(things.shape[1], device=DEV)
    gone = (things >= 1) & (place > AWAY) & (s < t[:, None])
    return (gone.flip(1).cummax(1).values.flip(1)) & (s <= t[:, None] - LAG)


def followed(x):
    """Whether something good, or bad, followed each moment within 8 steps [2, T] (nan: not known, or never in this world)."""
    gain, ended = x["after"][:, 0], x["after"][:, -1]
    bad = ((gain <= -.05) | (ended > 0)).float() if x["kind"].any() else torch.full_like(gain, torch.nan)
    return torch.stack([(gain >= .5).float(), bad]).masked_fill(gain.isnan(), torch.nan)


class Rank:
    """Closeness: a distance -> the share (%) of the allowed past that is farther from the present; ties count half."""

    def __init__(self, d, ok):
        self.order = d.masked_fill(~ok, torch.inf).nan_to_num(torch.inf, posinf=torch.inf).sort(1).values.contiguous()
        self.n, self.known = ok.sum(1, keepdim=True), ~d.isnan().all(1)

    def __call__(self, d):
        d = d.contiguous()
        below, upto = torch.searchsorted(self.order, d), torch.searchsorted(self.order, d, right=True)
        c = 100 * (1 - (below + upto.minimum(self.n)) / (2 * self.n))
        return torch.where(self.known[:, None], c, torch.nan)


# ---- what the agent holds

class Stats:
    """How codes are spread, on the monitor worlds: what every moment shares says nothing."""

    def __init__(self, pasts):
        cat = lambda k: torch.cat([x[k][::7].float().flatten(0, -2) for x in pasts])
        self.code = {k: (z.mean(0).to(DEV), z.std(0).clamp(min=1e-3).to(DEV)) for k, z in ((k, cat(k)) for k in ("sight", "felt", "belief", "inner"))}
        self.truth = {k: cat(k)[~cat(k).isnan().any(1)].std(0).clamp(min=1e-3).to(DEV) for k in ("state", "hidden")}
        self.truth["hidden"] = torch.ones_like(self.truth["hidden"])


class Views:
    """The best linear view of a code for telling the same from another, in closed form, on the monitor worlds: what changes between two meetings with the same thing
    is made small (a discriminant). For sight: one view for every cell, from pairs of cells that show the same spot on two visits; that it is the same spot is all they
    know, as the agent does from its sense of place, not what stands there or whether it has changed. For the belief: one for each part, from pairs of moments among the 1% closest in that part. And where the simulator names what each cell shows: the best linear reading of that name from the
    cell's look (Gaussian classes, one covariance), to tell what the look has lost from what a comparison of looks doesn't see. says: what the belief itself, without any
    memory, tells of whether something good comes (the same, two classes)."""

    def __init__(self, pasts, stats, world, size=32):
        r, pairs, every = torch.Generator(DEV).manual_seed(0), {k: [] for k in ("sight", *(f"{c}*{k}" for c in ("belief", "inner") for k in PARTS[:4]))}, {"belief": [], "inner": []}
        for n, x in enumerate(pasts):
            q = question(x, stats, world, n, every=2)
            if q is None:
                continue
            x, t, d, ok, _ = q
            z = {k: (x[k].float() - m) / s for k, (m, s) in stats.code.items()}
            pick = lambda good, n: (good.any(1), torch.multinomial(good.float() + 1e-9, n, replacement=True, generator=r))
            for c in every:
                every[c].append(z[c][t])
                for k in PARTS[:4]:
                    has, s = pick((Rank(d[k], ok)(d[k]) >= 99) & ok, 8)
                    pairs[f"{c}*{k}"].append((z[c][t[has].repeat_interleave(8)], z[c][s[has].flatten()]))
            spots = {"point": x["point"], "view": x["view"], "kind": torch.zeros_like(x["kind"])}
            has, s = pick((cover(spots, t) > .3) & ok, 1)
            for a, b in zip(t[has].split(1), s[has][:, 0].split(1)):
                at = cover(spots, a, {k: v[b] for k, v in spots.items()}, where=True)[0, 0]
                pairs["sight"].append((z["sight"][a[0]][at >= 0], z["sight"][b[0]][at[at >= 0]]))
        self.m = {}
        for k, v in pairs.items():
            a, b = (torch.cat(q) for q in zip(*v))
            whole = torch.cat([a, b]) if k == "sight" else torch.cat(every[k.split("*")[0]])
            d = a - b
            within, total = d.T @ d / (2 * len(d)), torch.cov(whole.T)
            within = within + .05 * within.diagonal().mean() * torch.eye(len(within), device=DEV)
            low = torch.linalg.inv(torch.linalg.cholesky(within))
            e, u = torch.linalg.eigh(low @ total @ low.T)
            self.m[k] = (u.flip(1)[:, :min(size, len(e))] * (e.flip(0)[:min(size, len(e))].clamp(min=1) - 1).sqrt()).T @ low    # each direction counts by how much it tells
        standard = lambda k, z: (z.to(DEV).float() - stats.code[k][0]) / stats.code[k][1]
        good = torch.cat([followed(x)[0][::3] for x in pasts]).to(DEV)
        self.says = self.classes(standard("belief", torch.cat([x["belief"][::3] for x in pasts]))[~good.isnan()], good[~good.isnan()].long(), 2)
        self.reading = None
        if pasts[0]["kind"].any():                                       # (-1: outside the world)
            self.reading = self.classes(standard("sight", torch.cat([x["sight"][::11].flatten(0, 1) for x in pasts])), torch.cat([x["kind"][::11].flatten() for x in pasts]).to(DEV).long() + 1, 20)

    @staticmethod
    def classes(z, y, n):
        """The best linear reading of a class (Gaussian, one covariance): its weights and offsets."""
        c = y.bincount(minlength=n).clamp(min=1).double()
        mean = torch.zeros(n, z.shape[1], device=DEV, dtype=torch.float64).index_add_(0, y, z.double()) / c[:, None]
        r = z.double() - mean[y]
        inv = torch.linalg.inv(r.T @ r / len(r) + 1e-3 * torch.eye(z.shape[1], device=DEV))
        return (mean @ inv).float().T, ((c / c.sum()).log() - (mean @ inv * mean).sum(1) / 2).float()

    def read(self, z):
        """The kind of thing each cell shows, read from its look."""
        return (z @ self.reading[0] + self.reading[1]).argmax(-1) - 1


def codes(x, stats):
    """Each part of every moment as a unit vector, standardised; sight: each cell of it."""
    z = {k: (x[k].float() - m) / s for k, (m, s) in stats.code.items()}
    return dict(z=z, cells=F.normalize(z["sight"], dim=2), felt=F.normalize(z["felt"], dim=1), belief=F.normalize(z["belief"], dim=1),
                inner=F.normalize(z["inner"], dim=1), command=F.one_hot(x["command"].clamp(min=0), 17).float())


def fields(a, b):
    """How much two places have in common for place cells of several sizes that also mind which way one faces. a, b [.., (x, y, heading)]. (It can only fall with
    distance. Waves whose periods are multiples of each other call a place 24 cells away more alike than the next one: test_panel.py.)"""
    d = torch.cdist(a[:, :2], b[:, :2]).square()
    return sum(torch.exp(-d / (4 * s * s)) for s in FIELDS) / len(FIELDS) * (1 + (a[:, 2:] - b[:, 2]).cos()) / 2


def evidence(a, b):
    """What a rough sense of place says of each moment: the log-likelihood of being there again, its error known (cues add up as evidence: Ernst & Banks 2002)."""
    turn = (a[:, 2:] - b[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return -torch.cdist(a[:, :2], b[:, :2]).square() / (2 * (ROUGH ** 2 + 2 * NEAR ** 2)) - turn.square() / (4 * FACING ** 2)


def rarity(q, k, t, match=.9):
    """How telling each present cell is: -log of the share of all cells seen up to LAG steps ago that look like it (a match on something rare is stronger evidence:
    Shiffrin & Steyvers 1997). q [Q, n, 16] -> weights [Q, n], 1 on average."""
    T, N, C = k.shape
    few, out = max(1, 200_000_000 // (T * N * q.shape[1])), []
    for a, now in zip(q.split(few), t.split(few)):
        same = ((a.flatten(0, 1).half() @ k.reshape(-1, C).half().T) > match).view(len(a), a.shape[1], T, N).float().mean(-1)
        past = (torch.arange(T, device=q.device) <= now[:, None] - LAG)[:, None]
        out.append(-((same * past).sum(-1) / past.sum(-1) + 1e-4).log())
    w = torch.cat(out)
    return w / w.mean(1, keepdim=True)


def aligned(q, k, w):
    """Two sights compared cell by cell. q [Q, n, 16], k [T, n, 16], w [Q, n] -> [Q, T]."""
    return (q * w[..., None]).flatten(1) @ k.flatten(1).T / q.shape[1]


def anywhere(q, k, w):
    """Each present cell with its best partner in the past view."""
    T, N, C = k.shape
    few = max(1, 200_000_000 // (T * N * q.shape[1]))
    return torch.cat([((a.flatten(0, 1).half() @ k.reshape(-1, C).half().T).view(len(a), a.shape[1], T, N).amax(-1).float() * v[..., None]).mean(1) for a, v in zip(q.split(few), w.split(few))])


def displaced(q, k, w):
    """The same arrangement, displaced: one view slid over the other by up to half its size, the cells that meet compared, the best fit kept."""
    R, best = q.shape[1] // 9, None
    a, b = ((q * w[..., None]).half().unflatten(1, (R, 9)), k.half().unflatten(1, (R, 9)))
    for r in range(-(R // 2), R // 2 + 1):
        for s in range(-4, 5):
            u, v = a[:, max(0, -r):R - max(0, r), max(0, -s):9 - max(0, s)], b[:, max(0, r):R - max(0, -r), max(0, s):9 - max(0, -s)]
            fit = (u.flatten(1) @ v.flatten(1).T).float() / (R * 9)
            best = fit if best is None else torch.maximum(best, fit)
    return best


def sights(q, k, t, form, only=None):
    """form: aligned | anywhere | displaced, or the same with what is rare counting more: aligned-rare ... only [Q, n]: the cells that are given."""
    how, _, rare = form.partition("-")
    w = rarity(q, k, t) if rare else torch.ones(q.shape[:2], device=q.device)
    if only is not None:
        w = w * only
        w = w / w.mean(1, keepdim=True).clamp(min=1e-6)
    return dict(aligned=aligned, anywhere=anywhere, displaced=displaced)[how](q, k, w)


def window(n, R, size, gen):
    """A square of size x size cells somewhere in each of n views of R rows [n, 9 R]."""
    r, c = (torch.randint(0, max(1, m - size + 1), (n, 1, 1), device=DEV, generator=gen) for m in (R, 9))
    i, j = torch.arange(R, device=DEV)[None, :, None], torch.arange(9, device=DEV)[None, None]
    return ((i >= r) & (i < r + size) & (j >= c) & (j < c + size)).flatten(1).float()


def alike(x, c, t, ok, form, lost, views=None):
    """How alike each part of moments t is to that of every moment [Q, T], on one scale. lost: where they roughly think they are, and which way they face.
    recent: the later, the more. With views: the codes seen through them."""
    pose, T = torch.cat([x["xy"], x["heading"][:, None]], 1), len(x["xy"])
    out = {k: c[k][t] @ c[k].T for k in ("felt", "belief", "inner", "command")}
    out["place"] = fields(pose[t], pose)
    out["sight"] = sights(c["cells"][t], c["cells"], t, form)
    small = c["z"]["sight"].flatten(1)                                   # sight in as few numbers as the belief has, drawn at random
    small = F.normalize(small @ torch.randn(small.shape[1], x["belief"].shape[1], device=DEV, generator=torch.Generator(DEV).manual_seed(0)), dim=1)
    out["small sight"] = small[t] @ small.T
    if x["kind"].any():                                                  # what each cell really is, in the place of its look
        name = lambda k: F.one_hot(k + 1, 20).float()
        true = name(x["kind"])
        out["true sight"] = sights(true[t], true, t, form)
        if views is not None:
            read = name(views.read(c["z"]["sight"]))
            out["read sight"] = sights(read[t], read, t, form)
    if views is not None:
        cells = F.normalize(c["z"]["sight"] @ views.m["sight"].T, dim=2)
        out["sight*"] = sights(cells[t], cells, t, form)
        for k in PARTS[:4]:
            for kind in ("belief", "inner"):
                b = F.normalize(c["z"][kind] @ views.m[f"{kind}*{k}"].T, dim=1)
                out[f"{kind}*{k}"] = b[t] @ b.T
    out["recent"] = -(t[:, None] - torch.arange(T, device=t.device)).clamp(min=1).float().log()
    return {k: scale(v, ok) for k, v in out.items()} | {"rough": evidence(lost, pose)} | {k + "|raw": v for k, v in out.items()}      # (evidence is on its own scale)


def scale(a, ok):
    """On one scale: how many standard deviations above the allowed past's average."""
    n = ok.sum(1, keepdim=True).clamp(min=1)
    m = (a * ok).sum(1, keepdim=True) / n
    s = (((a - m) * ok).square().sum(1, keepdim=True) / n).sqrt()
    return (a - m) / s.clamp(min=1e-4)


def best(score, ok):
    """The most alike allowed moment: its weights (ties share), its index, its score."""
    z = score.masked_fill(~ok, -torch.inf)
    top = z.amax(1, keepdim=True)
    w = (z >= top - 1e-5).float()
    return w / w.sum(1, keepdim=True), z.argmax(1), top[:, 0]


class Mixes:
    """How much should each part of the present count? For each thing one may be after: the weights whose sum, sharpened into a choice over the whole past, recalls the
    best moments, by the very measure they are judged on: its closeness in that respect, or, for "good", how much more often something good followed it when
    something good comes now than when not. Seven numbers, fitted on the monitor worlds; then without each part in turn; and one set of weights for all wants at once."""

    def __init__(self, pasts, stats, views, world, form, every=3):
        rows = []
        for n, x in enumerate(pasts):
            q = question(x, stats, world, n, every)
            if q is None:
                continue
            x, t, d, ok, lost = q
            like, good = alike(x, codes(x, stats), t, ok, form, lost, views), followed(x)[0]
            gain = [Rank(d[k], ok)(d[k]).nan_to_num() / 100 for k in WANTS[:4]] + [good.nan_to_num().expand(len(t), -1)]
            rows.append((torch.stack([like[k] for k in MIXED], -1).half(), ok, torch.stack(gain, -1).half(), good[t]))
        T = max(len(r[1][0]) for r in rows)
        pad = lambda z, *more: F.pad(z, (*more, 0, T - z.shape[1]))
        L, ok, gain = torch.cat([pad(r[0], 0, 0) for r in rows]), torch.cat([pad(r[1]) for r in rows]), torch.cat([pad(r[2], 0, 0) for r in rows])
        now, self.w = torch.cat([r[3] for r in rows]), {}
        sign = torch.ones(len(now), len(WANTS), device=DEV) / len(now)   # each question's say in the mean; for "good": the mean where it comes less the mean where not
        sign[:, -1] = (now == 1).float() / (now == 1).sum().clamp(min=1) - (now == 0).float() / (now == 0).sum()

        def got(w, wants):
            return sum(((l.float() @ w).masked_fill(~o, -1e4).softmax(1)[..., None] * g[..., wants].float()).sum(1).mul(s[:, wants]).sum()
                       for l, o, g, s in zip(L.split(512), ok.split(512), gain.split(512), sign.split(512)))
        for i, k in enumerate(WANTS):
            self.w[k] = self.fit(got, [i])
            for j, part in enumerate(MIXED):
                self.w[f"{k} without {part}"] = self.fit(got, [i], j)
        self.w["everything"] = self.fit(got, list(range(len(WANTS))))

    def fit(self, got, wants, without=None):
        on = torch.ones(len(MIXED), device=DEV)
        if without is not None:
            on[without] = 0
        w = on.clone().requires_grad_()
        for sharp in SHARPER:                                            # only the direction of the weights matters to a choice: it is found softly first
            opt = torch.optim.LBFGS([w], max_iter=30, line_search_fn="strong_wolfe")

            def step():
                opt.zero_grad()
                v = -got(sharp * F.normalize(w * on, dim=0), wants)
                v.backward()
                return v
            opt.step(step)
        return F.normalize(w * on, dim=0).detach()


def judge(name, score, ok, near, t, out, deal=True, blend=False):
    """One cue: how close what it recalls is, part by part, and the same for its two controls. blend: not the best moment, but the average of the whole past, each
    moment counting for its score (>= 0)."""
    w, i, top = best(score, ok)
    if blend:
        w = score * ok / (score * ok).sum(1, keepdim=True)
    out[name] = torch.stack([(w * c.nan_to_num()).sum(1).masked_fill(c.isnan().all(1), torch.nan) for c in near.values()], 1)
    out[name + "|index"], out[name + "|top"] = i, top
    if deal:
        q = torch.arange(len(t), device=DEV)
        other = q[:, None] != q
        for control, s in (("dealt", i.expand(len(t), -1)), ("ages", t[:, None] - (t - i))):
            real = (s >= 0) & other
            real &= ok.gather(1, s.clamp(min=0))
            n = real.sum(1)
            got = [(c.gather(1, s.clamp(min=0)) * real).nansum(1) / n.clamp(min=1) for c in near.values()]
            out[f"{name}|{control}"] = torch.stack([torch.where((n > 0) & ~c.isnan().all(1), g, torch.nan) for g, c in zip(got, near.values())], 1)


def question(x, stats, world, seed, every=1):
    """The moments at which one past is asked: (x on the card, t, how far apart each part is, what counts as their past, where they roughly think they are)."""
    x = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in x.items()}
    x["kind"] = x["kind"].long()
    t = torch.arange(LAG * 2, len(x["xy"]) - 1, EVERY[world] * every, device=DEV)
    t = t[x["command"][t] >= 0]
    d = apart(x, t, stats.truth)
    ok = allowed(t, d["things"], d["place"])
    keep = ok.sum(1) >= LAG
    if not keep.any():
        return None
    t, ok, d = t[keep], ok[keep], {k: v[keep] for k, v in d.items()}
    gen = torch.Generator(DEV).manual_seed(seed)
    lost = torch.cat([x["xy"][t], x["heading"][t, None]], 1) + torch.randn(len(t), 3, device=DEV, generator=gen) * torch.tensor([ROUGH, ROUGH, FACING], device=DEV)
    if not x["heading"].any():
        lost[:, 2] = 0
    return x, t, d, ok, lost


@torch.no_grad()
def ask(x, stats, world, form, seed, donor=None, views=None, mixes=None):
    """Every question put to one past."""
    q = question(x, stats, world, seed)
    if q is None:
        return None
    (x, t, d, ok, lost), T = q, len(q[0]["xy"])
    c, gen = codes(x, stats), torch.Generator(DEV).manual_seed(seed)
    rank, happened = {k: Rank(d[k], ok) for k in PARTS}, followed(x)
    near = {k: rank[k](d[k]) for k in PARTS}
    near |= {"same things": 100. * (d["things"] <= 1 - SAME), "same place": 100. * (d["place"] <= NEAR)} | {k: v.expand(len(t), -1) for k, v in zip(EVENTS, happened)}
    like = alike(x, c, t, ok, form, lost, views)
    out = {"t": t, "allowed": ok.sum(1), "follows": happened[:, t].T, "cover": (1 - d["things"]).masked_fill(~ok, 0).amax(1),
           "nearest": d["place"].masked_fill(~ok, torch.inf).amin(1), "ceiling": torch.stack([near[k].masked_fill(~ok, -1).amax(1) for k in PARTS], 1)}
    for cues in SUBSETS:                                                 # every subset of the present's parts; then with the place known only roughly
        name = "+".join(cues)
        judge(name, sum(like[k] for k in cues), ok, near, t, out)
        if "place" in cues:
            judge(name.replace("place", "rough"), sum(like["rough" if k == "place" else k] for k in cues), ok, near, t, out)
    judge("address", x["asks"][t] @ x["held"].T, ok, near, t, out, deal=False, blend=True)       # Mamba's own memory of situations, as it reads today
    for name in ("inner", "small sight", "true sight", "read sight", "sight*", *(f"{b}*{k}" for b in ("belief", "inner") for k in PARTS[:4])):
        if name in like:                                                 # more single cues: other codes, the best linear views, and truth in the place of the looks
            judge(name, like[name], ok, near, t, out)
    if views is not None:
        judge("sight*+rough", like["sight*"] + like["rough"], ok, near, t, out)
    if mixes is not None:                                                # each part counting as it should, for one want or for all
        parts = torch.stack([like[k] for k in MIXED], -1)
        for want, w in mixes.w.items():
            judge(f"mix: {want}", parts @ w, ok, near, t, out, deal=False)
        for name, score in (("belief", like["belief"]), ("sight*+rough", like["sight*"] + like["rough"])):
            for b in BLENDS:                                             # one moment, or a blend of many?
                judge(f"{name} x{b:.0f}", (b * score).masked_fill(~ok, -torch.inf).softmax(1), ok, near, t, out, deal=False, blend=True)
    for size in (1, 3, 5):                                               # how much of a sight is enough?
        judge(f"sight {size}x{size}", scale(sights(c["cells"][t], c["cells"], t, form, window(len(t), c["cells"].shape[1] // 9, size, gen)), ok), ok, near, t, out)
    judge("newest", torch.arange(T, device=DEV).float().expand(len(t), -1), ok, near, t, out, deal=False)
    judge("random", torch.zeros_like(ok, dtype=torch.float), ok, near, t, out, deal=False)
    for k in PARTS[:5]:                                                  # truth as the cue
        judge(f"true {k}", -d[k], ok, near, t, out, deal=False)
    judge("true everything", sum(near[k] for k in WANTS[:4]), ok, near, t, out, deal=False)      # the one moment that is closest in all four respects together
    for name in ("sight", "true sight", "read sight", "sight*", "belief", "inner", "sight*+rough", "true things"):         # how much of this the recalled moment had in view
        if name in out:
            out[name + "|cover"] = 1 - d["things"].gather(1, out[name + "|index"][:, None])[:, 0]
        if name + "|raw" in like:                                        # how alike the two are, not how much it stands out
            out[name + "|raw"] = like[name + "|raw"].gather(1, out[name + "|index"][:, None])[:, 0]
    if donor is not None:                                                # the same cue asked of another world's past
        y = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in donor.items()}
        y["kind"] = y["kind"].long()
        e, then = codes(y, stats), torch.arange(len(y["xy"]), device=DEV) <= t[:, None] - LAG
        far = apart(x, t, stats.truth, y)
        nothing = torch.full_like(then, torch.nan, dtype=torch.float)
        close = {k: rank[k](far[k]) if k in far else nothing for k in PARTS} | {k: nothing for k in HITS} | {k: v.expand(len(t), -1) for k, v in zip(EVENTS, followed(y))}
        strange = {k: scale(c[k][t] @ e[k].T, then) for k in ("felt", "belief", "inner", "command")}
        strange["sight"] = scale(sights(c["cells"][t], e["cells"], t, form), then)
        judge("address|elsewhere", x["asks"][t] @ y["held"].T, then, close, t, out, deal=False, blend=True)
        for b in BLENDS:
            judge(f"belief x{b:.0f}|elsewhere", (b * strange["belief"]).masked_fill(~then, -torch.inf).softmax(1), then, close, t, out, deal=False, blend=True)
        for cues in [k for k in SUBSETS if "place" not in k] + [("inner",)]:
            judge("+".join(cues) + "|elsewhere", sum(strange[k] for k in cues), then, close, t, out, deal=False)
    real = (d["things"] <= 1 - SAME) & ok                                # the true returns: how unlike the present the most similar one was
    turn = ((x["heading"][t][:, None] - x["heading"] + np.pi) % (2 * np.pi) - np.pi).abs()
    out["light gap"] = (x["light"][t][:, None] - x["light"]).abs().masked_fill(~real, 9.).amin(1)
    out["stand gap"] = torch.maximum(d["place"] / 2, turn / (np.pi / 6)).masked_fill(~real, 9.).amin(1)
    if views is not None:
        out["belief says"] = (c["z"]["belief"][t] @ views.says[0] + views.says[1]).diff(dim=1)[:, 0]
    if views is not None and views.reading:
        out["read right"], out["light"] = (views.read(c["z"]["sight"][t]) == x["kind"][t]).float().mean(1), x["light"][t]
    ahead(x, t, ok, stats, out)
    rivals(x, t, d, real, out)
    return {k: v.cpu() for k, v in out.items()}


def ahead(x, t, ok, stats, out):
    """Followed forward: k steps after both, is the recalled moment still close to the present? [Q, STEPS, (things, place, state)]"""
    names, got, T = [n for n in ("sight*", "sight", "belief", "inner", "sight*+rough", "true things", "true place") if n in out], {}, ok.shape[1]
    for k in STEPS:
        u = (t + k).clamp(max=T - 1)
        d = apart(x, u, stats.truth)
        for p in PARTS[:3]:
            shifted = d[p][:, k:]
            c = Rank(shifted, ok[:, :T - k])(shifted).masked_fill((t + k >= T)[:, None], torch.nan)
            for n in names:
                got.setdefault(n, []).append(c.gather(1, out[n + "|index"][:, None])[:, 0])
    for n in names:
        out[n + "|ahead"] = torch.stack(got[n], 1).view(len(t), len(STEPS), 3)


def rivals(x, t, d, real, out):
    """When several past visits really fit (they had half of the present in view), do they tell the same? Each visit is its best moment. Columns: how many visits;
    how far apart where they went next (mean over pairs), and that of any two moments of the past; the error, on where the agent goes next, of the newest visit, of
    the most similar one, of their average, and of the past's average."""
    path, T = x["after"][:, 1:3], len(x["xy"])
    rows = torch.full((len(t), 7), torch.nan, device=DEV)
    for q, now in enumerate(t.tolist()):
        s = torch.nonzero(real[q])[:, 0]
        if not len(s) or path[now].isnan().any():
            continue
        visit = torch.cat([torch.zeros(1, dtype=torch.long, device=DEV), (s.diff() > 16).long().cumsum(0)])
        n = int(visit[-1]) + 1
        c = 1 - d["things"][q, s]
        top = torch.full((n,), -1., device=DEV).scatter_reduce(0, visit, c, "amax")
        best = torch.stack([s[(visit == v) & (c == top[v])][-1] for v in range(n)]) if n < 40 else s[-1:]
        p, all_ = path[best], path[:max(1, now - LAG)]
        err = lambda z: (z - path[now]).norm()
        pair = torch.pdist(p).mean() if len(p) > 1 else torch.tensor(torch.nan)
        rows[q] = torch.stack([torch.tensor(float(len(p)), device=DEV), pair.to(DEV), (all_ - all_.flip(0)).norm(dim=1).mean(), err(p[-1]), err(p[(1 - d["things"][q, best]).argmax()]),
                               err(p.mean(0)), err(all_.mean(0))])
    out["rivals"] = rows


def run(world, net, split, form):
    others = G.load(world, net, "monitor")
    pasts, rows = others if split == "monitor" else G.load(world, net, split), []
    for x in others + (pasts if split != "monitor" else []):
        x["inner"] = x["inner"][:, :CARRIED]
    stats = Stats(others)
    views = Views(others, stats, world)
    mixes = Mixes(others, stats, views, world, form)
    size = lambda x: x["name"].split(":")[0] if world == "maze" else ""
    for n, x in enumerate(pasts):
        donor = next(pasts[(n + j) % len(pasts)] for j in range(1, len(pasts)) if size(pasts[(n + j) % len(pasts)]) == size(x))
        r = ask(x, stats, world, form, n, donor, views, mixes)
        if r is not None:
            rows.append({**r, "world": torch.full((len(r["t"]),), n), "large": torch.full((len(r["t"]),), size(x) == "15")})
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]} | {"weights": mixes.w}


if __name__ == "__main__":
    world, net, split = sys.argv[1:4]
    form = sys.argv[4] if len(sys.argv) > 4 else "displaced-rare"        # settled on the monitor worlds (report.py form)
    for a in sys.argv[5:]:
        k, v = a.split("=")
        globals()[k] = type(globals()[k])(v)
    out = run(world, net, split, form)
    torch.save(out, G.OUT / f"panel-{world}-{net}-{split}-{'-'.join([form, *sys.argv[5:]])}.pt")
    print(world, net, split, form, len(out["t"]), "questions")
