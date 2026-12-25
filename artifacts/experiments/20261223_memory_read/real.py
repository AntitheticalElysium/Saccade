"""The same question on Saccade's own path (PLAN.md, second part): AP1.5's memory, upper layers, heads and optimizer, the trainer's outcome losses on the run's own chunks, credit
within the chunk only. Beside its memory, a second sum over the world's past: of what each step leaves unforeseen, or of a control. Its reader is new and silent at the start.
    python real.py [NAME ...]        # from the repository root, GPU; needs 20261223_writer_credit/rate.py states -> real.json"""
import json, math, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import walk as K
from walk import B, HERE, M, N, P, Q, S, T, W, ci, dev, next_reward, show

# name: (what is stored, where the reader speaks, seed)
ARMS = {f"{store} -> {place}, seed {s}": (store, place, s) for s in range(3) for store, place in
        (("surprise about the outcome", "before layer 4"), ("the state", "before layer 4"), ("nothing", "before layer 4"), ("the outcome itself", "before layer 4"),
         ("surprise about the state", "before layer 4"), ("surprise about the outcome", "forecast"), ("nothing", "forecast"))}


class Foresight(nn.Module):
    """What the next step will bring, from the command's state after layer 3, before any memory is read: the next percept's state, the next reward.
    Taught by the very next step."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, W), nn.SiLU())
        self.state, self.reward = nn.Linear(W, W), nn.Linear(W, 256)

    def forward(self, q):
        h = self.net(q)
        return self.state(h), self.reward(h)

    def stored(self, what, q, p, y):
        """The vector a step stores, from the command's state q, the percept's state p it led to, and the reward's bin y [B, T, ..]."""
        if what == "the state":
            return F.layer_norm(p, (W,))
        if what == "the outcome itself":
            return F.one_hot(y, 256).float()
        with torch.enable_grad():
            c = q.detach().requires_grad_()
            state, reward = self(c)
            if what == "surprise about the state":
                return (p - state).detach()
            return torch.autograd.grad(F.cross_entropy(reward.flatten(0, 1), y.flatten(), reduction="sum"), c)[0].detach()


class Beside(nn.Module):
    """The second sum and its reader. What is read: the sum of the past's vectors over the square root of their number, each channel in units of its spread from step to
    step. Where nothing is unusual this is noise of size one at any age; a rule that differs makes it grow as evidence does."""

    def __init__(self, what, place, foresight, unit):
        super().__init__()
        self.what, self.place = what, place
        self.__dict__["foresight"] = foresight
        if unit is not None:
            self.register_buffer("m", unit[0]), self.register_buffer("s", unit[1])
        self.now, self.past, self.out = nn.Linear(W, 64), nn.Linear(W, 64, bias=False), nn.Linear(64, 256)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def look(self, a, p, q, last, y, carry, first, fresh, table=None):
        """-> what is read at each frame [B, T, W], the sum's carry, the sums."""
        if self.what == "nothing":
            return torch.zeros_like(p), carry, None
        before = torch.cat([last, q[:, :-1]], 1)
        v = (self.foresight.stored(self.what, before, p, y) - self.m) / self.s
        t, carry = a.scan(carry, torch.ones(*p.shape[:2], 1, device=dev), torch.cat([v, torch.ones_like(v[..., :1])], -1), first, fresh)
        t = t if table is None else table
        return t[:, :, 0, :W] / t[:, :, 0, W:].clamp_min(1).sqrt(), carry, t

    def forward(self, now, e):
        return self.out(F.silu(self.now(now.float()) + self.past(e)))


def blank(a, n):
    return M.AssociationCarry(torch.zeros(n, 1, W + 1, device=dev), torch.zeros(n, a.lag, 1, W + 1, device=dev), torch.ones(n, 1, device=dev))


def step(model, X, x, carry, first, fresh, r, tables=(None, None)):
    """rate.upper with X beside the association. carry: the upper layers', the association's, X's, the last command's state."""
    b, a, seq, out = model.belief, model.belief.association, first.long().cumsum(1).repeat_interleave(2, 1), []
    *deep, main, side, last = carry
    with torch.autocast("cuda", enabled=False):
        p, q = x[:, ::2].float(), x[:, 1::2].float()
        h = a.norm(p)
        t, main = a.scan(main, a.key(a.norm(q)).softmax(-1), a.value(p).softmax(-1), first, fresh)
        t = t if tables[0] is None else tables[0]
        e, side, t2 = X.look(a, p, q, last, model.outcome.bin_of(r), side, first, fresh, tables[1])
        p = p + a.read(torch.cat([h, K.unit((t * a.query(h).softmax(-1)[..., None]).sum(2))], -1)) + (X(h, e) if X.place == "before layer 4" else 0)
        z = torch.stack([p, q], 2).flatten(1, 2).to(x.dtype)
    for norm, mixer, c in zip(b.norms[3:], b.mixers[3:], deep):
        y, c = mixer(norm(z), c, seq, None)
        z = z + y
        out.append(c)
    nxt = b.final_norm(z)[:, 1::2]
    with torch.autocast("cuda", enabled=False):
        extra = X(nxt, e) if X.place == "forecast" else None
    return nxt, extra, (*out, main, side, q[:, -1:].detach()), (t, t2)


@torch.no_grad()
def judge(model, cfg, X, held):
    late, games, donor, worlds = [], [], None, [w for w in held if w["world"]]
    ages = []
    with T.autocast(dev, cfg):
        for w in [worlds[-1], *held]:
            c = {k: v.to(dev) for k, v in w.items() if torch.is_tensor(v)}
            begin, one, L = (*model.belief.initial(1, dev)[3:], blank(model.belief.association, 1), torch.zeros(1, 1, W, device=dev)), [], c["first"].shape[1]
            for lent in (False, True) if w["world"] and donor else (False,):
                t = tuple(None if z is None else z[:, torch.arange(L).clamp(max=z.shape[1] - 1)] for z in donor) if lent else (None, None)
                y, extra, _, own = step(model, X, c["x"].to(torch.bfloat16), begin, c["first"], c["fresh"], c["reward"], t)
                mine = mine if lent else own
                shift = lambda z: None if z is None else torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], 1) * (~c["first"])[..., None]
                one.append(next_reward(model, shift(y), shift(extra), c["reward"])[0][~c["first"][0]])
            if w["world"]:
                if donor:
                    late.append([float(z[1265:2481].mean()) for z in one])
                    ages.append([float(one[0][s:e].mean()) for s, e in ((0, 250), (250, 625), (625, 1265))])
                donor = mine
            else:
                games.append(float(one[0].sum()))
    return np.array(late), float(np.sum(games)), np.array(ages)


class Real(K.Rig):
    def __init__(self):
        super().__init__()
        self.foresight, self.units = self.foresee()

    def foresee(self, steps=2000):
        """The one-step predictor, taught on the run's own chunks before the fits, then left as it is; and each stored vector's mean and spread from step to step."""
        torch.manual_seed(0)
        f, rng, o = Foresight().to(dev), np.random.default_rng(0), self.model.outcome
        opt = torch.optim.AdamW(f.parameters(), lr=1e-3)

        def some(n):
            u = int(rng.integers(N))
            x, _, c = self.chunk(u)
            x, first, r = x.unflatten(1, (S, 2)).float(), c["first"][:, P:], c["reward"][:, P:]
            ok = (~first[:, 1:]).nonzero()
            i, t = ok[torch.randint(len(ok), (n,), device=dev)].T
            return x[i, t, 1], x[i, t + 1, 0], o.bin_of(r[i, t + 1])
        scale = some(4096)[1].std(0)
        for _ in range(steps):
            q, p, y = some(2048)
            state, reward = f(q)
            loss = ((state - p) / scale).square().mean() + F.cross_entropy(reward, y)
            opt.zero_grad(), loss.backward(), opt.step()
        f.requires_grad_(False)
        q, p, y = (torch.cat(z)[None] for z in zip(*(some(4096) for _ in range(40))))
        units = {}
        for what in ("the state", "surprise about the state", "surprise about the outcome", "the outcome itself"):
            v = f.stored(what, q, p, y)[0]
            units[what] = v.mean(0), v.std(0).clamp_min(1e-3 * v.std())
        print("one-step predictor: next reward %.4f, share of the next state unexplained %.3f" % (float(F.cross_entropy(f(q)[1][0], y[0])), float(((f(q)[0] - p) / scale).square().mean())), flush=True)
        return f, units

    def fit(self, what, place, seed, rate=1e-3, at=(625, N)):
        a, o, model, sigma = self.a, self.cfg["optimizer"], self.model, self.model.harmoniser.log_sigma.exp()
        a.load_state_dict(self.start)
        torch.manual_seed(seed)
        X = Beside(what, place, self.foresight, self.units.get(what)).to(dev)
        opt = torch.optim.AdamW([{"params": [p], "weight_decay": self.decay[n]} for n, p in a.named_parameters()] + [{"params": list(X.parameters()), "weight_decay": 0.01}], lr=rate, betas=tuple(o["betas"]), eps=o["eps"])
        for n, p in a.named_parameters():
            opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.moments[n].items()}
        carry, cache, told, res = (*self.begin(), blank(a, B), torch.zeros(B, 1, W, device=dev)), self.ck["cache"].to(dev).clone(), torch.zeros(B, 1, 256, device=dev), {}
        for u in range(N):
            for g in opt.param_groups:
                g["lr"] = rate * (o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u / N)))
            x, emb, c = self.chunk(u)
            with T.autocast(dev, self.cfg):
                nxt, extra, after, _ = step(model, X, x.to(torch.bfloat16), carry, c["first"][:, P:], c["fresh"], c["reward"][:, P:])
                pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~c["first"])[..., None]
                g3, g4 = K.losses(model, pred, None if extra is None else torch.cat([told, extra[:, :-1]], 1), emb, c)
            opt.zero_grad(set_to_none=True)
            (self.clip * (g3 / sigma[2] + g4 / sigma[3])).backward()
            opt.step()
            cache = torch.cat([pred[:, -P:], nxt[:, -1:]], 1).detach().float()
            told = told if extra is None else extra[:, -1:].detach()
            carry = tuple(z.detach() if torch.is_tensor(z) else type(z)(*(getattr(z, f.name).detach() for f in M.fields(z))) for z in after)
            if u + 1 in at:
                res[u + 1] = judge(model, self.cfg, X, self.held)
        return res, X


def main():
    rig, tic, path = Real(), time.time(), HERE / "real.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    base = judge(rig.model, rig.cfg, Beside("nothing", "before layer 4", rig.foresight, None).to(dev), rig.held)
    print("AP1.5 late %.5f" % base[0][:, 0].mean(), flush=True)
    for name in sys.argv[1:] or ARMS:
        res, _ = rig.fit(*ARMS[name])
        for u, (late, games, ages) in res.items():
            q = out[f"{name}, {u}"] = {"saved": ci(1000 * (base[0][:, 0] - late[:, 0])), "own against another's": ci(1000 * (late[:, 1] - late[:, 0])), "ordinary, relative cost": games / base[1] - 1,
                                       "saved at steps 0-250, 250-625, 625-1265": (1000 * (base[2] - ages).mean(0)).tolist(), "late": late[:, 0].tolist()}
            print(f"{name:62s} {u:5d}  saved {show(q['saved'])}   own against another's {show(q['own against another' + chr(39) + 's'])}   ordinary {q['ordinary, relative cost']:+.1%}   younger "
                  + " ".join(f"{v:+.1f}" for v in q["saved at steps 0-250, 250-625, 625-1265"]) + f"   {time.time() - tic:.0f} s", flush=True)
        path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
