"""Whose errors, and what when the context changes? (PLAN.md) AP1.5 frozen but for its associative memory and one new reader, on the run's own chunks, under the trainer's
outcome losses, as 20261223_memory_read/real.py.
    python own.py check | errors | change        # from the repository root, GPU; needs 20261223_writer_credit/rate.py states and confirm-dev.pt -> errors.json, change.json"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.getcwd(), "artifacts/experiments/20261223_memory_read", "artifacts/experiments/20261223_writer_credit"]
import real as R
from walk import B, M, N, P, Q, S, T, W, dev, losses

HERE, SPANS = Path(__file__).parent, (math.inf, 1024, 256, 64)


class Sums:
    """Sums of past vectors over several spans, by Association.scan's rules: a row is readable after lag frames, or with its life; a new world empties them. A span s weighs a
    row of age a by exp(-a / s). What is read: each sum over the root of its summed squared weights, so that noise reads as one at any age and any span."""

    def __init__(self, spans, lag):
        self.lag, self.spans = lag, len(spans)
        keep = torch.tensor([math.exp(-1 / s) for s in spans], dtype=torch.float64, device=dev)
        self.keep = torch.cat([keep.repeat_interleave(W), keep ** 2])    # each span's vector, then its squared weights

    def blank(self, n):
        return torch.zeros(n, len(self.keep), dtype=torch.float64, device=dev), torch.zeros(n, self.lag, len(self.keep), dtype=torch.float64, device=dev)

    def __call__(self, carry, v, first, fresh):
        (base, pending), (n, L) = carry, v.shape[:2]
        at, j, lag = torch.arange(n, device=dev)[:, None], torch.arange(L, device=dev), self.lag
        rows = torch.cat([v.double().repeat(1, 1, self.spans), torch.ones(n, L, self.spans, dtype=torch.float64, device=dev)], -1).masked_fill(first[..., None], 0.)
        end = torch.maximum(j + 1, torch.where(first, j + lag, 0).cummax(1).values)
        start = torch.where(fresh, j + lag, 0).cummax(1).values
        rows = torch.cat([pending, rows], 1)
        total = F.pad((rows * self.keep ** -torch.arange(lag + L, device=dev, dtype=torch.float64)[:, None]).cumsum(1), (0, 0, 1, 0))
        age = lambda k: self.keep ** (j[:, None] + k).double()
        table = (total[at, end] - total[at, start]) * age(lag) + base[:, None] * age(1) * (start == 0)[..., None]
        left = torch.arange(L, L + lag, device=dev) >= end[:, -1:]
        z, w = table.split([W * self.spans, self.spans], -1)
        return (z / w.clamp_min(1).sqrt().repeat_interleave(W, -1)).float(), (table[:, -1].clone(), rows[:, -lag:] * left[..., None])


class Reader(nn.Module):
    def __init__(self, errors, sums, unit, foresight):
        super().__init__()
        self.errors, self.sums, self.unit = errors, sums, unit           # "none"; "extra"; "own": live, with the read; "own, unread": a second pass without it
        self.__dict__["foresight"] = foresight
        self.now, self.past, self.out = nn.Linear(W, 64), nn.Linear(W * sums.spans, 64, bias=False), nn.Linear(64, W)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, h, e):
        return self.out(F.silu(self.now(h) + self.past(e)))


def own_error(o, pred, y):
    """The gradient of the agent's own next-reward forecast loss on the belief it was made from [B, L, W]."""
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        b = pred.detach().float().requires_grad_()
        return torch.autograd.grad(F.cross_entropy(o.reward(o.features(b, None)).flatten(0, 1), y.flatten(), reduction="sum"), b)[0]


def begin(model, X, n, deep=None, main=None, pred=None):
    a = model.belief.association
    return (tuple(deep or model.belief.initial(n, dev)[3:6]), main or a.initial(n, dev), X.sums.blank(n), None, torch.zeros(n, 1, W, device=dev) if pred is None else pred, None)


def step(model, X, x, carry, first, fresh, r, block):
    """-> the predicted beliefs before each frame [B, L, W], those after each command, the carry. block: the upper layers run so many frames at a time; the agent's own errors are
    known, and stored, after each. A life's start always opens a block, so 5 frames, the memory's delay, is exactly life."""
    b, a, o = model.belief, model.belief.association, model.outcome
    deep, main, side, last_q, last, bare = carry
    L, y = first.shape[1], o.bin_of(r)
    with torch.autocast("cuda", enabled=False):
        p, q = x[:, ::2].float(), x[:, 1::2].float()
        h = a.norm(p)
        t, main = a.scan(main, a.key(a.norm(q)).softmax(-1), a.value(p).softmax(-1), first, fresh)
        p = p + a.read(torch.cat([h, R.K.unit((t * a.query(h).softmax(-1)[..., None]).sum(2))], -1))
        zero, (m, s) = torch.zeros_like(p), X.unit
        if X.errors == "extra":
            v = (X.foresight.stored("surprise about the outcome", torch.cat([q[:, :1] if last_q is None else last_q, q[:, :-1]], 1), h, y) - m) / s
            if last_q is None:                                           # the run's first frame follows a command it never saw
                v[:, 0] = 0
            e, side = X.sums(side, v, first, fresh)
    if X.errors == "own, unread":                                        # the same layers and head on the same stream, but for what the new reader adds
        with torch.no_grad():
            z, before, out = torch.stack([p, q], 2).flatten(1, 2).to(x.dtype), last if bare is None else bare[1], []
            for norm, mixer, c in zip(b.norms[3:], b.mixers[3:], deep if bare is None else bare[0]):
                u, c = mixer(norm(z), c, first.long().cumsum(1).repeat_interleave(2, 1), None)
                z = z + u
                out.append(c)
            nxt = b.final_norm(z)[:, 1::2]
            v = own_error(o, torch.cat([before.to(nxt.dtype), nxt[:, :-1]], 1) * (~first)[..., None], y)
            bare = tuple(out), nxt[:, -1:]
        with torch.autocast("cuda", enabled=False):
            e, side = X.sums(side, (v - m) / s, first, fresh)
    cuts = [0, L]
    if X.errors == "own":
        cuts, starts = [0], first.any(0).nonzero()[:, 0].tolist() + [L]
        while cuts[-1] < L:
            cuts.append(min(cuts[-1] + block, next(z for z in starts if z > cuts[-1])) if block <= a.lag else min(cuts[-1] + block, L))
    before, beliefs = [], []
    for i, j in zip(cuts, cuts[1:]):
        k = slice(i, j)
        with torch.autocast("cuda", enabled=False):
            if X.errors == "own":
                e_k, _ = X.sums(side, zero[:, k], first[:, k], fresh[:, k])   # what is readable before this block's own errors
            else:
                e_k = zero[:, k].repeat(1, 1, X.sums.spans) if X.errors == "none" else e[:, k]
            z = torch.stack([p[:, k] + X(h[:, k], e_k), q[:, k]], 2).flatten(1, 2).to(x.dtype)
        seq, out = first[:, k].long().cumsum(1).repeat_interleave(2, 1), []
        for norm, mixer, c in zip(b.norms[3:], b.mixers[3:], deep):
            u, c = mixer(norm(z), c, seq, None)
            z = z + u
            out.append(c)
        deep = tuple(out)
        nxt = b.final_norm(z)[:, 1::2]
        pred = torch.cat([last.to(nxt.dtype), nxt[:, :-1]], 1) * (~first[:, k])[..., None]
        last = nxt[:, -1:]
        if X.errors == "own":
            _, side = X.sums(side, (own_error(o, pred, y[:, k]) - m) / s, first[:, k], fresh[:, k])
        before.append(pred), beliefs.append(nxt)
    return torch.cat(before, 1), torch.cat(beliefs, 1), (deep, main, side, q[:, -1:].detach(), last, bare)


def loose(carry):
    f = lambda z: None if z is None else z.detach() if torch.is_tensor(z) else tuple(f(q) for q in z) if isinstance(z, tuple) else type(z)(*(getattr(z, k.name).detach() for k in M.fields(z)))
    return f(carry)


class Rig(R.Real):
    def __init__(self):
        super().__init__()
        self.lag, self.curve = self.a.lag, []                            # curve: the training forecast loss, update by update
        self.unit = {"extra": self.units["surprise about the outcome"], "none": (0., 1.), "own": self.own_unit()}
        self.unit["own, unread"] = self.unit["own"]
        self.games = [w for w in self.held if not w["world"]]
        self.dev = torch.load(Q.OUT / "confirm-dev.pt")

    @torch.no_grad()
    def own_unit(self, chunks=40):
        X, kept = Reader("none", Sums((math.inf,), self.lag), (0., 1.), None).to(dev), []
        carry = self.opening(X)
        with T.autocast(dev, self.cfg):
            for u in range(chunks):
                x, _, c = self.chunk(u)
                f, r = c["first"][:, P:], c["reward"][:, P:]
                pred, _, carry = step(self.model, X, x.to(torch.bfloat16), carry, f, c["fresh"], r, S)
                kept.append(own_error(self.model.outcome, pred, self.model.outcome.bin_of(r))[~f])
        v = torch.cat(kept)
        return v.mean(0), v.std(0).clamp_min(1e-3 * v.std())

    def opening(self, X):
        *deep, main = R.K.Rig.begin(self)
        return begin(self.model, X, B, deep, main, self.ck["cache"].to(dev)[:, -1:])

    def fit(self, errors, spans, seed, silent, rate=1e-3, block=64):
        a, o, model, sigma = self.a, self.cfg["optimizer"], self.model, self.model.harmoniser.log_sigma.exp()
        a.load_state_dict(self.start)
        torch.manual_seed(seed)
        X = Reader(errors, Sums(spans, self.lag), self.unit[errors], self.foresight).to(dev)
        opt = torch.optim.AdamW([{"params": [p], "weight_decay": self.decay[n]} for n, p in a.named_parameters()] + [{"params": list(X.parameters()), "weight_decay": 0.01}], lr=rate, betas=tuple(o["betas"]), eps=o["eps"])
        for n, p in a.named_parameters():
            opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.moments[n].items()}
        carry, cache = self.opening(X), self.ck["cache"].to(dev).clone()
        for u in range(N):
            for g in opt.param_groups:
                g["lr"] = rate * (o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u / N)))
            x, emb, c = self.chunk(u)
            first, fresh = c["first"][:, P:], c["fresh"]
            if silent:                                                   # half of the new worlds begin without notice; the same ones for every arm
                fresh = fresh & (torch.rand(fresh.shape, generator=torch.Generator().manual_seed(u)).to(dev) < 0.5)
            with T.autocast(dev, self.cfg):
                _, nxt, after = step(model, X, x.to(torch.bfloat16), carry, first, fresh, c["reward"][:, P:], block)
                pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~c["first"])[..., None]
                g3, g4 = losses(model, pred, None, emb, c)
            opt.zero_grad(set_to_none=True)
            (self.clip * (g3 / sigma[2] + g4 / sigma[3])).backward()
            opt.step()
            cache, carry = torch.cat([pred[:, -P:], nxt[:, -1:]], 1).detach().float(), loose(after)
            self.curve.append(float(g4))
        return X.eval()

    @torch.no_grad()
    def judge(self, X, worlds, size, told=None, block=5):
        """Per world: next-reward loss, whether a change was foreseen on a quiet step, whether a real one was foreseen exactly [steps, 3]. told: each world follows the one before
        it in the list, announced (True) or in silence (False); its own steps alone are returned."""
        o, out = self.model.outcome, [None] * len(worlds)
        order = sorted(range(len(worlds)), key=lambda i: worlds[i]["first"].shape[1])
        join = lambda i, k, d: worlds[i][k][0] if told is None else torch.cat([worlds[i - 1][k][0], worlds[i][k][0]])
        with T.autocast(dev, self.cfg):
            for g in range(0, len(order), size):
                ids = order[g:g + size]
                pad = lambda k: nn.utils.rnn.pad_sequence([join(i, k, 0) for i in ids], batch_first=True).to(dev)
                x, first, fresh, r = pad("x"), pad("first"), pad("fresh"), pad("reward")
                if told is False:
                    for z, i in enumerate(ids):
                        fresh[z, worlds[i - 1]["first"].shape[1]] = False
                carry, L, rows = begin(self.model, X, len(ids)), first.shape[1], []
                for s in range(0, L, 1280):
                    k = slice(s, s + 1280)
                    pred, _, carry = step(self.model, X, x[:, 2 * s:2 * s + 2560].to(torch.bfloat16), carry, first[:, k], fresh[:, k], r[:, k], block)
                    z = o.reward(o.features(pred, None)).float().log_softmax(-1)
                    y, top = o.bin_of(r[:, k]), z.argmax(-1)
                    rows.append(torch.stack([-z.gather(-1, y[..., None])[..., 0], (top != o.bin_of(torch.zeros((), device=dev))).float(), (top == y).float()], -1).cpu())
                rows = torch.cat(rows, 1)
                for z, i in enumerate(ids):
                    skip = 0 if told is None else worlds[i - 1]["first"].shape[1]
                    own = rows[z, skip:skip + worlds[i]["first"].shape[1]]
                    out[i] = torch.cat([own, worlds[i]["reward"][0][:, None].float()], -1)[~worlds[i]["first"][0]].numpy()
        return out


def ci(d, draw):
    return [float(d.mean()), *np.percentile(d[draw].mean(1), [2.5, 97.5]).tolist()]


show = lambda q: f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]"


def errors(rig):
    tic, kept, res = time.time(), {}, {}
    draw, drawn = (np.random.default_rng(0).integers(n, size=(4000, n)) for n in (len(rig.dev), len(rig.games)))
    curves = {}
    for arm, seed in [(a, s) for s in range(3) for a in ("none", "extra", "own, unread", "own")] + [("own, exact", 0)]:
        if True:
            rig.curve = []
            X = rig.fit(arm.removesuffix(", exact"), (math.inf,), seed, silent=False, block=5 if arm == "own, exact" else 64)
            curves[f"{arm}, {seed}"] = np.array(rig.curve).reshape(-1, 125).mean(1).round(4).tolist()
            kept[arm, seed] = [np.stack([z[:2520] for z in rig.judge(X, rig.dev, 24)]), rig.judge(X, rig.games, 40)]
            if arm == "own":
                kept["own, updated every 64 steps when judged", seed] = [np.stack([z[:2520] for z in rig.judge(X, rig.dev, 24, block=64)]), kept[arm, seed][1]]
            print(arm, seed, "late loss %.5f" % kept[arm, seed][0][:, 1265:2481, 0].mean(), "ordinary %.5f" % np.concatenate(kept[arm, seed][1])[:, 0].mean(), f"{time.time() - tic:.0f} s", "training", curves[f"{arm}, {seed}"], flush=True)
    mean = lambda arm, f: np.mean([f(kept[arm, s]) for s in range(3) if (arm, s) in kept], 0)
    late = lambda k: 1000 * k[0][:, 1265:2481, 0].mean(1)
    every = lambda k: 1000 * k[0][:, :, 0].mean(1)
    game = lambda k: 1000 * np.array([z[:, 0].sum() for z in k[1]]) / np.mean([len(z) for z in k[1]])
    quiet = np.stack([(w["reward"][0][~w["first"][0]][:2520] == 0).numpy() for w in rig.dev])[:, 1265:2481]
    alarm = lambda k: 100 * np.where(quiet, k[0][:, 1265:2481, 1], 0).sum(1) / quiet.sum(1)
    right = lambda k: 100 * np.where(~quiet, k[0][:, 1265:2481, 2], 0).sum(1) / np.maximum((~quiet).sum(1), 1)
    for a, b in (("extra", "none"), ("own, unread", "none"), ("own", "none"), ("own, updated every 64 steps when judged", "none"), ("own, exact", "none"), ("own, unread", "extra")):
        q = res[f"{a} against {b}"] = {"late, saved": ci(mean(b, late) - mean(a, late), draw), "all steps, saved": ci(mean(b, every) - mean(a, every), draw), "ordinary games, saved": ci(mean(b, game) - mean(a, game), drawn),
                                       "per fit": [float((late(kept[b, s]) - late(kept[a, s])).mean()) for s in range(3) if (a, s) in kept], "false alarms, points": ci(mean(a, alarm) - mean(b, alarm), draw),
                                       "changes foreseen exactly, points": ci(mean(a, right) - mean(b, right), draw)}
        print(f"{a} against {b}: " + "   ".join(f"{k} {show(v) if k != 'per fit' else [round(x, 2) for x in v]}" for k, v in q.items()), flush=True)
    (HERE / "errors.json").write_text(json.dumps({**res, "training forecast loss, per 125 updates": curves}, indent=1) + "\n")


def change(rig):
    tic, kept, res, ages = time.time(), {}, {}, ((0, 250), (250, 625), (625, 1265), (1265, 2481))
    draw = np.random.default_rng(0).integers(len(rig.dev), size=(4000, len(rig.dev)))
    arms = {"nothing": ("none", (math.inf,), True), "one sum, always told in training": ("own, unread", (math.inf,), False), "one sum": ("own, unread", (math.inf,), True), "four spans": ("own, unread", SPANS, True)}
    for name, (err, spans, silent) in arms.items():
        for seed in range(3):
            X = rig.fit(err, spans, seed, silent)
            kept[name, seed] = {told: np.stack([[z[a:b, 0].mean() * 1000 for a, b in ages] for z in rig.judge(X, rig.dev, 8, told)]) for told in (True, False)}
            print(name, seed, {("announced" if t else "in silence"): v.mean(0).round(2).tolist() for t, v in kept[name, seed].items()}, f"{time.time() - tic:.0f} s", flush=True)
    mean = lambda name, told: np.mean([kept[name, s][told] for s in range(3)], 0)
    for name in list(arms)[1:]:
        for told in (True, False):
            q = res[f"{name}, change {'announced' if told else 'in silence'}"] = {f"{a}-{b}": ci((mean("nothing", told) - mean(name, told))[:, i], draw) for i, (a, b) in enumerate(ages)}
            print(f"{name:34s} {'announced ' if told else 'in silence'} saved against nothing to read, by steps since the change: " + "   ".join(f"{k} {show(v)}" for k, v in q.items()), flush=True)
    for told in (True, False):
        q = res[f"four spans against one sum, change {'announced' if told else 'in silence'}"] = {f"{a}-{b}": ci((mean("one sum", told) - mean("four spans", told))[:, i], draw) for i, (a, b) in enumerate(ages)}
        print(f"four spans against one sum, {'announced ' if told else 'in silence'}: " + "   ".join(f"{k} {show(v)}" for k, v in q.items()), flush=True)
    (HERE / "change.json").write_text(json.dumps(res, indent=1) + "\n")


def check(rig):
    """The sums against their definition, row by row; the agent's own errors one frame at a time against five; nothing changed where the reader is silent."""
    torch.manual_seed(0)
    n, L, g = 3, 400, torch.Generator(dev).manual_seed(0)
    v, first = torch.randn(n, L, W, device=dev, generator=g), torch.rand(n, L, device=dev, generator=g) < 0.02
    fresh = first & (torch.rand(n, L, device=dev, generator=g) < 0.4)
    s, worst = Sums(SPANS, rig.lag), 0.
    carry, got = s.blank(n), []
    for i, j in ((0, 90), (90, 97), (97, 100), (100, 400)):
        e, carry = s(carry, v[:, i:j], first[:, i:j], fresh[:, i:j])
        got.append(e)
    got = torch.cat(got, 1)
    for b in range(n):
        for t in range(0, L, 7):
            world = max([z for z in fresh[b].nonzero()[:, 0].tolist() if z <= t], default=0)
            life = max([z for z in first[b].nonzero()[:, 0].tolist() if z <= t], default=0)
            i = torch.tensor([z for z in range(world, t + 1) if (z <= t - rig.lag or z < life) and not first[b, z]], device=dev, dtype=torch.long)
            for k, span in enumerate(SPANS):
                w = torch.exp(-(t - i).double() / span)
                want = (w[:, None] * v[b, i].double()).sum(0) / w.square().sum().clamp_min(1).sqrt()
                worst = max(worst, float((got[b, t, k * W:(k + 1) * W] - want).abs().max()))
    print("sums against their definition: largest difference %.1e" % worst)
    assert worst < 1e-4
    X = Reader("own", Sums((math.inf,), rig.lag), rig.unit["own"], None).to(dev)
    w = rig.dev[0]
    quiet = rig.judge(Reader("none", X.sums, (0., 1.), None).to(dev), rig.dev[:2], 2)
    same = rig.judge(X, rig.dev[:2], 2)
    print("a silent reader changes the forecast by %.1e" % max(float(np.abs(a[:, 0] - b[:, 0]).mean()) for a, b in zip(quiet, same)))
    nn.init.normal_(X.out.weight, 0, 0.02)
    five, one = rig.judge(X, rig.dev[:2], 2), rig.judge(X, rig.dev[:2], 2, block=1)
    print("five frames at a time against one: mean difference %.1e of a loss of %.3f; the reader moved it by %.1e" % (np.abs(five[0][:, 0] - one[0][:, 0]).mean(), five[0][:, 0].mean(), np.abs(five[0][:, 0] - same[0][:, 0]).mean()))
    base = np.stack([z[:2520] for z in rig.judge(Reader("none", X.sums, (0., 1.), None).to(dev), rig.dev, 24)])
    print("AP1.5 on DEV, late: %.5f (0.10143 in confirm.py)" % base[:, 1265:2481, 0].mean())


if __name__ == "__main__":
    {"check": check, "errors": errors, "change": change}[sys.argv[1]](Rig())
