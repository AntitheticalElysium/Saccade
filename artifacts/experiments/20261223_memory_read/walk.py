"""Where is the memory's information lost? (PLAN.md) A fresh reader beside AP1.5's own, given different views of the same table, speaking at different places.
    python walk.py [NAME ...]        # from the repository root, GPU; needs 20261223_writer_credit/rate.py states -> walk.json"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.getcwd(), "artifacts/experiments/20261223_writer_credit"]
import rate as Q
from credit import Past, write
from saccade import model as M, train as T

HERE, dev, N, S, B, P, W = Path(__file__).parent, Q.dev, Q.N, Q.S, Q.B, Q.P, Q.W
ARMS = {"the real reader alone": None}                                   # name: (view, scaled, place) of the fresh reader, and after " | " the lessons
ARMS |= {f"{place}: no memory": ("none", False, place) for place in ("before", "after", "forecast")}
ARMS |= {"before: asked, raw": ("asked", False, "before"), "before: asked, scaled": ("asked", True, "before"), "before: average, raw": ("average", False, "before"), "before: average, scaled": ("average", True, "before"),
         "after: asked, scaled": ("asked", True, "after"), "after: average, raw": ("average", False, "after"), "after: average, scaled": ("average", True, "after"), "forecast: average, scaled": ("average", True, "forecast")}
LESSONS = ("next reward", "next reward, late in persistent worlds")     # instead of all the trainer's outcome losses on all its steps
ARMS |= {f"{name} | {lesson}": ARMS[name] for lesson in LESSONS for name in ("the real reader alone", "forecast: no memory", "forecast: average, scaled")}
OPTIONS = {"rewritten": dict(rewritten=True),                            # the past is written again by the present writer before every chunk, as the small readers had it
           "units of old worlds": dict(old=True),                        # each channel's mean and spread among late persistent steps alone, as they had it
           "new optimizer": dict(new=True), "writer alone": dict(alone=True)}   # without AP1.5's moments; the rest of the real memory frozen


def unit(r):
    n = r.sum(-1, keepdim=True)
    return 16 * ((torch.where(n > 1e-10, r / n.clamp_min(1e-10), 0.) + 1e-9).sqrt() - math.sqrt(1e-9))


class Fresh(nn.Module):
    def __init__(self, view, scaled, place, stats, old=False):
        super().__init__()
        self.view, self.place = view, place
        m, s = stats[view + ", old" * old] if scaled else (torch.zeros(W, device=dev), torch.ones(W, device=dev))
        self.register_buffer("m", m), self.register_buffer("s", s)
        self.now, self.past, self.out = nn.Linear(W, 64), nn.Linear(W, 64, bias=False), nn.Linear(64, 256)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, now, e):
        return self.out(F.silu(self.now(now.float()) + (0 if self.view == "none" else self.past((e - self.m) / self.s))))


def step(model, X, x, carry, first, fresh, table=None):
    """The association with a fresh reader beside its own, then the upper layers -> the predicted beliefs [B, T, W], what the reader adds to the
    next reward's logits (or None), the carry, the table read."""
    b, a, seq, out = model.belief, model.belief.association, first.long().cumsum(1).repeat_interleave(2, 1), []
    with torch.autocast("cuda", enabled=False):
        p, q = x[:, ::2].float(), x[:, 1::2].float()
        h = a.norm(p)
        t, after = a.scan(carry[-1], a.key(a.norm(q)).softmax(-1), a.value(p).softmax(-1), first, fresh)
        t = t if table is None else table
        asked = unit((t * a.query(h).softmax(-1)[..., None]).sum(2))
        e = asked if X is None or X.view != "average" else unit(t.sum(2))
        p = p + a.read(torch.cat([h, asked], -1)) + (X(h, e) if X is not None and X.place == "before" else 0)
        z = torch.stack([p, q], 2).flatten(1, 2).to(x.dtype)
    for norm, mixer, c in zip(b.norms[3:], b.mixers[3:], carry):
        y, c = mixer(norm(z), c, seq, None)
        z = z + y
        out.append(c)
    nxt, extra = b.final_norm(z)[:, 1::2], None
    with torch.autocast("cuda", enabled=False):
        if X is not None and X.place == "after":
            nxt = nxt.float() + X(nxt, e)
        if X is not None and X.place == "forecast":
            extra = X(nxt, e)
    return nxt, extra, (*out, after), t, asked


def next_reward(model, bp, extra, r):
    z = model.outcome.reward(model.outcome.features(bp, None)).float()
    return -(z if extra is None else z + extra).log_softmax(-1).gather(-1, model.outcome.bin_of(r)[..., None])[..., 0]


@torch.no_grad()
def judge(model, cfg, X, held):
    """Next-reward loss late in each world with its own memory and with another's at the same step; each ordinary game's sum."""
    late, games, donor = [], [], None
    with T.autocast(dev, cfg):
        for w in [[z for z in held if z["world"]][-1], *held]:           # the last world lends the first its memory
            c = {k: v.to(dev) for k, v in w.items() if torch.is_tensor(v)}
            begin, one, L = model.belief.initial(1, dev)[3:], [], c["first"].shape[1]
            for table in (None, donor) if w["world"] else (None,):
                lent = None if table is None else table[:, torch.arange(L).clamp(max=table.shape[1] - 1)]
                y, extra, _, t, _ = step(model, X, c["x"].to(torch.bfloat16), begin, c["first"], c["fresh"], lent)
                shift = lambda z: None if z is None else torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], 1) * (~c["first"])[..., None]
                one.append(next_reward(model, shift(y), shift(extra), c["reward"])[0][~c["first"][0]])
                mine = t if table is None and (donor is None or len(one) == 1) else mine
            if w["world"]:
                if donor is not None:
                    late.append([float(z[1265:2481].mean()) for z in one])
                donor = mine
            else:
                games.append(float(one[0].sum()))
    return np.array(late), float(np.sum(games))


def losses(model, pred, extra, emb, c):
    g3, g4 = Q.losses(model, pred, emb, c)
    if extra is not None:                                                # the forecast at distance 1, with what the fresh reader says
        nf, r = ~c["first"][:, P:] & c["valid"][:, P:], c["reward"][:, P:]
        g4 = g4 - next_reward(model, pred[:, P:], None, r)[nf].mean() + next_reward(model, pred[:, P:], extra, r)[nf].mean()
    return g3, g4


class Rig:
    def __init__(self):
        self.ck, self.cfg, self.model = Q.load()
        self.X, self.rows, self.held = np.load(Q.OUT / "rate-x.npy", mmap_mode="r"), dict(np.load(Q.OUT / "rate-rows.npz")), torch.load(Q.OUT / "rate-monitor.pt")
        model, o = self.model, self.cfg["optimizer"]
        self.a = model.belief.association
        self.start = {k: v.clone() for k, v in self.a.state_dict().items()}
        norms = [json.loads(l)["grad_norm"] for l in Path(Q.R["start"]).with_name("log.jsonl").read_text().splitlines() if '"grad_norm"' in l][-40:]
        self.clip = min(1., o["grad_clip"] / float(np.median(norms)))
        model.requires_grad_(True)
        opt = torch.optim.AdamW(model.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
        opt.load_state_dict(self.ck["opt"])
        self.moments = {n: {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[p].items()} for n, p in self.a.named_parameters()}
        self.decay = {n: g["weight_decay"] for g in opt.param_groups for n, p in self.a.named_parameters() if any(p is q for q in g["params"])}
        model.requires_grad_(False), self.a.requires_grad_(True)
        self.stats = self.spread()

    def begin(self):
        return tuple(type(c)(*(getattr(c, f.name).to(dev).clone() for f in M.fields(c))) for c in self.ck["carry"][3:])

    def chunk(self, u):
        z = torch.from_numpy(self.X[u]).to(dev)
        c = {k: torch.from_numpy(v[u]).to(dev) for k, v in self.rows.items()}
        return z[:, :, :2].flatten(1, 2), z[:, :, 2].to(torch.bfloat16), c

    @torch.no_grad()
    def spread(self, chunks=40):
        """Each channel's mean and spread over the first training chunks, by the writer as AP1.5 left it; "old": late in persistent worlds alone."""
        carry, kept = self.begin(), {"asked": [], "average": [], "asked, old": [], "average, old": []}
        with T.autocast(dev, self.cfg):
            for u in range(chunks):
                x, _, c = self.chunk(u)
                *_, carry, t, asked = step(self.model, None, x.to(torch.bfloat16), carry, c["first"][:, P:], c["fresh"])
                full = t.sum((2, 3)) > 0.5
                old = full & (t.sum((2, 3)) > 1259) & (torch.arange(B, device=dev) % 2 == 1)[:, None]
                for k, z in (("asked", asked), ("average", unit(t.sum(2)))):
                    kept[k].append(z[full]), kept[k + ", old"].append(z[old])
        return {k: (torch.cat(v).mean(0), torch.cat(v).std(0).clamp_min(1e-4)) for k, v in kept.items()}

    def fit(self, make, credit="far", seed=0, rate=1e-3, at=(625, N), lesson=None, rewritten=False, new=False, alone=False):
        """make(): the fresh reader or None -> {update: (late [worlds, 2], ordinary)} and the trained parts."""
        a, o, model, sigma = self.a, self.cfg["optimizer"], self.model, self.model.harmoniser.log_sigma.exp()
        a.load_state_dict(self.start)
        torch.manual_seed(seed)
        X = make()
        opt = torch.optim.AdamW([{"params": [p], "weight_decay": self.decay[n]} for n, p in a.named_parameters()] + ([] if X is None else [{"params": list(X.parameters()), "weight_decay": 0.01}]),
                                lr=rate, betas=tuple(o["betas"]), eps=o["eps"])
        for n, p in a.named_parameters():
            p.requires_grad_(not alone or n.startswith(("key", "value", "norm")))
            if not new:
                opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.moments[n].items()}
        carry, cache, told, past, res = self.begin(), self.ck["cache"].to(dev).clone(), torch.zeros(B, 1, 256, device=dev), Past(B, 2560 + S, W, a.lag, dev), {}
        past.whole = [False] * B
        for u in range(N):
            for g in opt.param_groups:
                g["lr"] = rate * (o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u / N)))
            x, emb, c = self.chunk(u)
            first = c["first"][:, P:]
            if rewritten and u:
                carry = (*carry[:-1], rewrite(past, a, carry[-1]))
            elif credit == "far":
                for k in ("base", "pending", "key"):
                    getattr(carry[-1], k).requires_grad_()
            with T.autocast(dev, self.cfg):
                nxt, extra, after, table, _ = step(model, X, x.to(torch.bfloat16), carry, first, c["fresh"])
                pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~c["first"])[..., None]
                g3, g4 = losses(model, pred, None if extra is None else torch.cat([told, extra[:, :-1]], 1), emb, c)
                loss = self.clip * (g3 / sigma[2] + g4 / sigma[3])
                if lesson:
                    nf = ~first & c["valid"][:, P:]
                    if lesson == LESSONS[1]:                             # as many writes readable as the judged steps have; the odd streams are the persistent corpus's
                        nf &= (table.detach().sum((2, 3)) > 1259) & (torch.arange(B, device=dev) % 2 == 1)[:, None]
                    loss = self.clip * next_reward(model, pred[:, P:], None if extra is None else torch.cat([told, extra[:, :-1]], 1), c["reward"][:, P:])[nf].sum() / nf.sum().clamp(min=1) / sigma[3]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if credit == "far" and not (rewritten and u):                # a rewritten past is part of the graph already
                past.teach(list(range(B)), a, *(getattr(carry[-1], k).grad for k in ("base", "pending", "key")))
            if credit == "far" or rewritten:
                past.add(list(range(B)), x, first, c["fresh"], a, u)
            past.whole = [w or bool(f) for w, f in zip(past.whole, c["fresh"].any(1).tolist())]
            if not lesson or nf.any():
                opt.step()
            cache = torch.cat([pred[:, -P:], nxt[:, -1:]], 1).detach().float()
            told = told if extra is None else extra[:, -1:].detach()
            carry = tuple(type(k)(*(getattr(k, f.name).detach() for f in M.fields(k))) for k in after)
            if u + 1 in at:
                res[u + 1] = judge(model, self.cfg, X, self.held)
        return res, X


def rewrite(past, a, c):
    """The association's carry as the present writer would have left it. Worlds under way at the start keep what they held before it."""
    n = max(past.n)
    i, (count, read) = torch.arange(n, device=dev), (torch.tensor(v, device=dev)[:, None] for v in (past.n, past.read))
    live, x = dict(a.named_parameters()), past.x[:, :n].float()
    k, v = write(x, live)
    row = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1) * (past.row[:, :n] & (i < count))[..., None]
    wait = count - past.lag + torch.arange(past.lag, device=dev)
    ok = ((wait >= 0) & (wait >= read)).float()
    pick = lambda z, j: z.gather(1, j.clamp(min=0)[..., None].expand(-1, -1, z.shape[-1]))
    base = (row * (i < read)[..., None]).mT @ v
    whole = torch.tensor([bool(past.whole[s]) for s in range(B)], device=dev)[:, None, None]
    return M.AssociationCarry(torch.where(whole, base, c.base), torch.where(whole[..., None], torch.einsum("bik,biv,bi->bikv", pick(row, wait), pick(v, wait), ok), c.pending), pick(k, count - 1)[:, 0])


DRAW = np.random.default_rng(0).integers(72, size=(4000, 72))
ci = lambda d: [float(d.mean()), *np.percentile(d[DRAW].mean(1), [2.5, 97.5]).tolist()]
show = lambda q: f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]"


def tell(name, base, res, out, tic):
    """Saved against AP1.5, and how much worse another world's memory is."""
    for u, (late, games) in res.items():
        q = out[f"{name}, {u}"] = {"saved": ci(1000 * (base[0][:, 0] - late[:, 0])), "own memory against another world's": ci(1000 * (late[:, 1] - late[:, 0])), "ordinary, relative cost": games / base[1] - 1,
                                   "late": late[:, 0].tolist()}
        print(f"{name:100s} {u:5d}  saved {show(q['saved'])}   own against another's {show(q['own memory against another world' + chr(39) + 's'])}   ordinary {q['ordinary, relative cost']:+.1%}   {time.time() - tic:.0f} s", flush=True)


def main():
    rig, out, tic, path = Rig(), {}, time.time(), HERE / "walk.json"
    base = judge(rig.model, rig.cfg, None, rig.held)
    out = json.loads(path.read_text()) if path.exists() else {}
    tell("AP1.5", base, {0: base}, out, tic)
    for name in sys.argv[1:] or ARMS:                                    # "arm + option + option"
        arm, *more = name.split(" + ")
        how, opts = ARMS[arm], {k: v for m in more for k, v in OPTIONS[m].items()}
        old = opts.pop("old", False)
        res, _ = rig.fit(lambda: None if how is None else Fresh(*how, rig.stats, old).to(dev), lesson=arm.partition(" | ")[2] or None, **opts)
        tell(name, base, res, out, tic)
        path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
