"""How each asker asks, read on a trained agent (the user's questions of 26 December: what does each field do for each asker, and what of focus and depth?). Nothing is trained.

    NEW=1 ./run.sh craftax|maze anatomy.py denoiser|mamba|motor CHECKPOINT OUT.npz [WORLDS]

The same changes for all three, on the same lives, looks and memories; what it costs is read in each one's own measure.
    without FIELD       that field counts for nothing in any of its questions; the others share its weight (the motor's: exam.py)
    seen only, felt only   (denoiser) its questions may only use what is seen (look, sharp look, light), or only the rest
    no recency          how old a memory is doesn't count
    best only           each question takes the one memory that it likes best (or nothing), instead of a blend
    sharper, softer     its choice is made four times sharper, or softer
    without round R     the answers of that round are withheld, as if there had been nothing to recall (the denoiser and the motor ask four times over, one round after the other)
    chain cut           every question is formed before any answer has been heard; then all the answers are given
    first key           the key as it was before any training (the shared views' first weights): what have the askers made of it?
And how a question spreads over the memories: how many it blends (the exponential of its entropy), the weight of the best one, of "nothing"; and how many different memories are the best of
some question, when all the questions of one asker at one moment are taken together.
"""
import contextlib, json, sys, time

import numpy as np
import torch

import exam as E, judge as J
from saccade import data as D, model as M, motor as MO, train as TR

DEV, P = J.DEV, J.P
HARD, SEEN = 50., ("look", "sharp", "light")


class Hand:
    """Between an asker and its questions (contents, then what scores them): scales the scores, keeps the questions, gives kept ones back; and withholds a round's answers."""

    def __init__(self):
        self.heat, self.keep, self.give, self.out = 1., None, None, ()

    def question(self, out):
        out = self.give.pop(0) if self.give is not None else out
        if self.keep is not None:
            self.keep.append(out)
        return out if self.heat == 1 else (out[0], *(z * self.heat for z in out[1:]))

    @contextlib.contextmanager
    def doing(self, **k):
        before = {n: getattr(self, n) for n in k}
        self.__dict__.update(k)
        try:
            yield
        finally:
            self.__dict__.update(before)


@contextlib.contextmanager
def key(fields, views):
    """The key made with other views."""
    now = {n: v.clone() for n, v in fields.view.state_dict().items()}
    fields.view.load_state_dict(views)
    try:
        yield
    finally:
        fields.view.load_state_dict(now)


def conditions(fields, rounds, own=True):
    """{name: what it changes}: tilt (exam.Tilt), heat, out (rounds withheld), blind, first (the first key)."""
    part = lambda ix: torch.zeros(64, device=DEV).index_fill(0, torch.tensor(ix, device=DEV, dtype=torch.long), -1e4)
    c = {"as it is": {}}
    if own:
        c |= {f"without {n}": dict(tilt={"part": part(ix)}) for n, ix in fields.items()}
    if "look" in fields and own:
        for name, off in (("seen only", [n for n in fields if n not in SEEN]), ("felt only", SEEN)):
            c[name] = dict(tilt={"part": part([i for n in off for i in fields[n]])})
    c |= {"no recency": dict(tilt={"part": part([]), "fresh": -20.}), "best only": dict(heat=HARD), "sharper": dict(heat=4.), "softer": dict(heat=.25), "first key": dict(first=True)}
    if rounds:
        c |= {f"without round {r + 1}": dict(out=(r,)) for r in range(rounds)} | {"chain cut": dict(blind=True)}
    return c


def spread(z, best=None):
    """Scores [questions, 1 + memories], "nothing" first, -inf where there is none -> per question: memories blended, weight of the best, of nothing; and which is the best."""
    w = z.float().softmax(-1)
    none, w = w[:, 0], w[:, 1:]
    p = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
    return torch.stack([(-(p * p.clamp(min=1e-12).log()).sum(-1)).exp(), p.amax(-1), none], -1), p.argmax(-1)


# ---- the denoiser: its error on remembered places, in pictures (judge.py)

@torch.no_grad()
def denoiser(path, out, few=None):
    model, cfg, w0 = E.load(path)
    place, hand, seen = model.denoiser.place, Hand(), {}
    f, first = place.fields, M.M0(cfg).denoiser.place.fields.view.state_dict()
    ask, hear, read = place.ask, place.hear, place.read
    place.ask = lambda x: hand.question(ask(x))
    place.hear = lambda y, s, r: hear(y, s, r) * (0 if r in hand.out else 1)

    def listen(s, x, store, index, *fresh):
        seen.update(index=index, store=store)
        return read(s, x, store, index, *fresh)
    place.read = listen
    what = conditions(E.groups(f, "denoiser"), len(place.phi_v))
    split, rows, looks = D.load_split(cfg), [], []
    with TR.autocast(DEV, cfg):
        reader, panel, tic = J.Reader(model, cfg, [e for e in split["monitor"] if J.MAZE or e.world]), J.Panel(split), time.time()
        for n in np.linspace(0, len(panel.worlds) - 1, min(len(panel.worlds), int(few or len(panel.worlds)))).astype(int):
            times, kind = panel.frames(n)
            rare = np.argsort(-np.isin(kind, E.FAR[1:]).sum(1), kind="stable")[:4]                     # four frames with most of the rarer kinds of remembered place, and four with
            pick = np.sort(np.r_[rare, [j for j in np.argsort(-(kind == 1).sum(1), kind="stable") if j not in rare][:4]])      # most of the common one
            w, st = J.life(model, cfg, panel.worlds[n], [0, panel.worlds[n][0].shard, panel.worlds[n][0].slot])
            st.rekey(f, st.t)
            kept = st.key, st.kin
            with key(f, first):
                st.rekey(f, st.t)
                other = st.key, st.kin
            for j in pick:
                t, k = int(times[j]), torch.as_tensor(kind[j], device=DEV)
                true, v, errors = J.coarse(w["c"]["frames"][0, t]), w["P"].v[0, t].float(), []
                draw = lambda: J.draw(model, cfg, w, st, t, none=False)[0]
                for name, c in what.items():
                    st.key, st.kin = other if c.get("first") else kept
                    with E.Tilt([place.question], c.get("tilt")), hand.doing(heat=c.get("heat", 1.), out=c.get("out", ()), give=None):
                        if c.get("blind"):
                            with hand.doing(keep=[], out=tuple(range(len(place.phi_v)))):
                                draw()
                                asked = hand.keep
                            hand.give = asked
                        if name == "as it is":
                            hand.keep = []
                        x = draw()
                        if name == "as it is":
                            looks.append(np.r_[n, blend(f, seen, hand.keep, st, k)])
                            hand.keep = None
                    errors.append((reader(x, v) - true).square().mean(-1).mean(0))
                on = k >= 0
                rows.append(torch.cat([torch.full((int(on.sum()), 1), float(n), device=DEV), torch.full((int(on.sum()), 1), float(t), device=DEV), k[on][:, None].float(),
                                       torch.stack(errors, 1)[on]], 1).float().cpu().numpy())
            print(f"world {n}, {time.time() - tic:.0f} s", flush=True)
    np.savez_compressed(out, rows=np.concatenate(rows), names=list(what), looks=np.array(looks), first=changed(f, first, st))


def blend(f, seen, asked, st, kind, most=48, reach=4096):
    """How the questions of the remembered cells of a frame spread over their sightings, drawn from pure noise and from half: the mean over cells and questions of spread()'s three numbers, how
    many sightings there were, and how many different ones were the best of some question, over the 4 rounds of 4."""
    src, where, spans, pair = seen["index"]
    S, T = len(st.slots), len(where) // 8                                # (8 levels of noise, each a window of T frames; the frame itself is the last)
    slot = st.slot[torch.nonzero((kind >= 1) & (kind <= 4))[:, 0]]
    cells = slot[slot >= 0].long()[:most]
    ids = torch.cat([(level * T + T - 1) * S + cells for level in (0, 4)])
    ids = ids[spans[ids, 1] > 1]
    if not len(ids):
        return np.zeros(5)
    base, count = spans[ids, 0].long(), spans[ids, 1].long().clamp(max=reach)
    at = (base + spans[ids, 1].long())[:, None] - 1 - torch.arange(int(count.max()), device=DEV)       # the newest first
    ok = at >= base[:, None]
    off = src[at.clamp(min=0)].long()
    row, now = off // S, where[ids // S].long()[:, None]
    k = torch.cat([st.key.flatten(0, 2)[off], st.kin.flatten(0, 1)[row]], -1).float()                  # [cells, sightings, D]
    age = (now - row).clamp(min=1).float().log()
    old = age - torch.where(ok, age, torch.inf).amin(1, keepdim=True)
    way = pair[off % S, (ids % S)[:, None]] if pair.ndim == 3 else pair[at.clamp(min=0)]
    part = torch.arange(len(f.sizes()), device=DEV).repeat_interleave(torch.tensor(f.sizes(), device=DEV))
    got, best = [], []
    for y, c, fresh, none, lie in asked:                                 # round by round
        y, c, fresh, none, lie = (z[ids].float() for z in (y, c, fresh, none, lie))
        z = torch.einsum("csd,chd->chs", k * y[:, None], c[..., part]) + torch.einsum("csn,chn->chs", way.float(), lie[..., :way.shape[-1]]) - old[:, None] * fresh[..., None] + \
            st.quality.flatten()[row][:, None]
        z = torch.cat([none[..., None], z.masked_fill(~ok[:, None], -torch.inf)], -1)
        a, b = spread(z.flatten(0, 1))
        got.append(a), best.append(b.view(len(ids), -1))
    many = torch.tensor([len(q.unique()) for q in torch.cat(best, 1)], dtype=torch.float)
    g = torch.stack(got).flatten(0, 1)
    return np.r_[float(g[:, 0].log().mean().exp()), g[:, 1:].mean(0).cpu().numpy(), float(count.float().mean()), float(many.mean())]


def changed(f, first, st):
    """How much the key has changed since the start, field by field: the correlation between the likenesses of 1,000 stored codes under the first views and under today's."""
    rows = torch.arange(P, st.t, device=DEV)
    pick = rows[torch.randperm(len(rows), device=DEV, generator=torch.Generator(DEV).manual_seed(0))[:1000]]
    codes, there = st.split(f, slice(0, st.t))
    x = {n: codes[n][0, pick].float() for n in f.moments} | {"look": st.look[0, pick, 10].float(), "sharp": st.sharp[0, pick, 4].float()}
    like = lambda: {n: torch.einsum("avd,bvd->abv", *(2 * [f.part(n, z).unflatten(-1, (f.views, -1)).float()])).mean(-1).flatten() for n, z in x.items()}
    now = like()
    with key(f, first):
        then = like()
    return json.dumps({n: float(torch.corrcoef(torch.stack([now[n], then[n]]))[0, 1]) for n in x})


# ---- Mamba: its forecast of the next reward (judge.foresee)

def relive(model, c, embs, store, n, f, which, first):
    """A world lived again by Mamba alone, n times side by side, asking a store that is already written: the belief predicted before each frame (train.live, without the writing)
    [n, L, W]. which: those of the n that ask by the first key, made with the views `first`."""
    dev, L, wide = embs.device, embs.shape[1], lambda x: x.expand(n, *x.shape[1:])
    carry, before, last = model.belief.initial(n, dev), [], None
    for a in range(0, L, 64):
        s, new = slice(a, min(a + 64, L)), wide(c["first"][:, a:a + 64])
        past = model.belief.recollection.past(store, t=P + a)
        past = M.Past(*(wide(getattr(past, k)).clone() for k in ("key", "what", "born", "now")))
        if len(which):
            with key(f, first):
                past.key[which] = model.belief.recollection.past(store, t=P + a).key
        x = model.belief.tokens(wide(embs[:, s]), *(wide(c[k][:, s]) for k in ("reward", "terminated", "action", "felt") if k in c))
        y, carry = model.belief(x, (*carry[:-1], past), new.long().cumsum(1).repeat_interleave(2, 1), fresh=wide(torch.arange(s.start, s.stop, device=dev)[None] == 0))
        last = torch.zeros_like(y[:, :1]) if last is None else last
        before.append(torch.cat([last, y[:, 1::2][:, :-1]], 1) * (~new)[..., None])
        last = y[:, -1:]
    return torch.cat(before, 1)


@torch.no_grad()
def mamba(path, out, few=None):
    model, cfg, _ = E.load(path)
    mind, embs, rows, looks = model.belief.recollection, [], [], []
    f, first = mind.fields[0], M.M0(cfg).denoiser.place.fields.view.state_dict()
    what = conditions(E.groups(f, "mamba"), 0)
    # every condition is a stream of its own: which parts count, how much recency does, how sharp the choice is
    on = torch.stack([(k["tilt"]["part"] if "tilt" in k else torch.zeros(64, device=DEV))[:mind.question.P] > -1 for k in what.values()]).float()[:, None, None, None]
    fresh, heat = (torch.tensor(v, device=DEV)[:, None, None, None] for v in ([float("fresh" not in k.get("tilt", {})) for k in what.values()], [k.get("heat", 1.) for k in what.values()]))
    now = [None]                                                         # the conditions that are being lived; five at a time (6 GB card)

    def change(module, x, y):
        if now[0] is None:
            return y
        c, total, hot = y[1] * on[now[0]], y[1].sum(-1, keepdim=True), heat[now[0]]
        return y[0], c * total / c.sum(-1, keepdim=True).clamp(min=1e-9) * hot[..., None], y[2] * fresh[now[0]] * hot, y[3] * hot
    mind.question.register_forward_hook(change)
    embed = model.belief.percept_embed
    model.belief.percept_embed = lambda *a: embs.append(embed(*a)) or embs[-1]
    worlds, tic = J.Panel(D.load_split(cfg)).worlds, time.time()
    with TR.autocast(DEV, cfg):
        for i in np.linspace(0, len(worlds) - 1, min(len(worlds), int(few or len(worlds)))).astype(int):
            embs.clear()
            w, st = J.life(model, cfg, worlds[i], [0, worlds[i][0].shard, worlds[i][0].slot], notes=False)
            c, e, mind.tally, before = w["c"], torch.cat(embs, 1), [], []
            for now[0] in torch.arange(len(what)).split(5):
                before.append(relive(model, c, e, st, len(now[0]), f, torch.nonzero(now[0] == list(what).index("first key"))[:, 0], first))
                tally, mind.tally = tally if len(before) > 1 else mind.tally, None                         # (the first of all is as it is)
            now[0], before = None, torch.cat(before)
            if not rows:
                print(f"lived again as it was: its beliefs move by {float((before[0].float() - w['before'][0].float()).norm() / w['before'].float().norm()):.1e} of their length", flush=True)
            looks += [np.r_[i, over(z[-1][:1])] for z in tally[len(tally) // 2:]]                         # the second half of the world
            got = [model.outcome.reward_logp(model.outcome.features(b, None), c["reward"][0]) for b in before]
            L, live = len(c["reward"][0]), ~c["first"][0]
            rows.append(torch.stack([torch.full((L,), i, device=DEV), torch.arange(L, device=DEV), c["reward"][0], *got], 1)[live].float().cpu().numpy())
            print(f"world {i}, {time.time() - tic:.0f} s", flush=True)
    np.savez_compressed(out, rows=np.concatenate(rows), names=list(what), looks=np.array(looks))


def over(w):
    """Mamba's weights over the moments of its past [1, T, heads, rows] -> per head: blended, best, nothing; then rows there were, and how many different ones are the best of some head."""
    w = w[0].float()
    p = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
    n = (-(p * p.clamp(min=1e-12).log()).sum(-1)).mean(0).exp()
    many = np.mean([len(q.unique()) for q in p.argmax(-1)])
    return np.r_[n.cpu().numpy(), p.amax(-1).mean(0).cpu().numpy(), (1 - w.sum(-1)).mean(0).cpu().numpy(), w.shape[-1], many]


# ---- the motor: how often it does what is best (exam.py)

@torch.no_grad()
def motor(path, out, few=None):
    model, cfg, w = E.load(path)
    mo, hand, rows, looks = w.motor, Hand(), [], []
    f, first = w.fields, M.M0(cfg).denoiser.place.fields.view.state_dict()
    for r, a in enumerate(mo.asks.values()):
        a.question.register_forward_hook(lambda m, x, y: hand.question(y))
        a.register_forward_hook(lambda m, x, y, r=r: m.back(y.new_zeros(*y.shape[:-1], m.back.in_features)).to(y.dtype) if r in hand.out else None)
    what, none = conditions(E.groups(f, "motor"), len(mo.asks), own=False), cfg["data"]["actions"]
    with TR.autocast(DEV, cfg):
        for i, world, life, store, lane, begin, best, need in E.walk(model, cfg, w, few):
            for a in map(int, begin):
                win, got = E.Window(model, cfg, life, store, lane, a), []
                whose = dict(whose=torch.tensor([lane], device=DEV))

                def decide(asked=None):
                    return mo(f, store, win.seen, None, asked, draw=torch.Generator(DEV).manual_seed(a), **whose)[0][0]
                for name, k in what.items():
                    with E.Tilt([q.question for q in mo.asks.values()], k.get("tilt")), hand.doing(heat=k.get("heat", 1.), out=k.get("out", ()), give=None), \
                            key(f, first) if k.get("first") else contextlib.nullcontext():
                        if k.get("blind"):
                            with hand.doing(keep=[], out=tuple(range(len(mo.asks)))):
                                decide()
                                asked = hand.keep
                            hand.give = asked
                        heard = [] if name == "as it is" else None
                        got.append(decide(heard))
                    if heard:
                        looks.append(np.r_[i, asks(heard, mo.drawn)])
                logp, t = torch.stack(got, 1).float().log_softmax(-1)[E.SKIP:], np.arange(a + E.SKIP, a + E.S)
                pick = torch.as_tensor(np.where(best[t] < none, best[t], 0), device=DEV)[:, None, None].expand(-1, len(what), 1)
                rows.append(np.concatenate([np.stack([np.full(len(t), i), t, need[t], best[t]], 1), logp.gather(-1, pick)[..., 0].cpu().numpy(), logp.argmax(-1).cpu().numpy()], 1).astype(np.float32))
    np.savez_compressed(out, rows=np.concatenate(rows), names=list(what), looks=np.array(looks))


def asks(heard, drawn, every=8):
    """The motor's questions after the look, every eighth frame: round by round, memories blended, weight of the best, of nothing, moments blended; then the memories offered, and how many
    different ones are the best of some of its 128 questions."""
    *rounds, k = heard
    (_, row, cell, ok), out, best = drawn, [], []
    k = k[::every].float()
    for q in rounds:
        q = q[::every, q.shape[1] // 2:].float()
        z = q @ k.transpose(1, 2)                                        # [frames, questions, 1 + memories]
        z = torch.cat([z[..., :1], z[..., 1:].masked_fill(~ok[::every, None], -torch.inf)], -1)
        a, b = spread(z.flatten(0, 1))
        p = z.softmax(-1)[..., 1:]
        p = p / p.sum(-1, keepdim=True).clamp(min=1e-9)
        m = torch.zeros(*p.shape[:2], int(row.max()) + 1, device=DEV).scatter_add_(2, row[::every, None].expand_as(p), p)
        out.append(torch.cat([a[:, 0].log().mean().exp()[None], a[:, 1:].mean(0), (-(m * m.clamp(min=1e-12).log()).sum(-1)).mean().exp()[None]]))
        best.append(b.view(*z.shape[:2]))
    many = np.mean([len(q.unique()) for q in torch.cat(best, 1)])
    return np.r_[torch.cat(out).cpu().numpy(), float(ok[::every].sum(1).float().mean()), many]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("craftax", "maze")]
    {"denoiser": denoiser, "mamba": mamba, "motor": motor}[args[0]](*args[1:])
