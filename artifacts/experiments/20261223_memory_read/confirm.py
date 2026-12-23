"""The last checks of what real.py found (PLAN.md, third part). Same rig, same losses, credit within the chunk.
  "learning along": the one-step predictor starts from nothing and learns during the run, so early surprises are poor and stay stored; units from a running mean.
  "alone": AP1.5's own associative memory is emptied, in training and in the judging: the new sum in its place.
Each arm is then read on the 144 DEV worlds: next reward, rewards 2 to 8 steps ahead, endings; by world, with its rules.
    python confirm.py        # from the repository root, GPU -> confirm.json, OUT/confirm-*.npz"""
import json, math, time

import numpy as np
import torch
import torch.nn.functional as F

import real as R
import walk as K
from walk import B, HERE, M, N, P, Q, S, T, W, dev, next_reward
from saccade import data as D
from saccade.eval import memory as E

ARMS = {"nothing": ("nothing", False, False), "surprise about the outcome": ("surprise about the outcome", False, False), "surprise about the outcome, learning along": ("surprise about the outcome", True, False),
        "surprise about the outcome, alone": ("surprise about the outcome", False, True), "nothing, alone": ("nothing", False, True), "surprise about the state": ("surprise about the state", False, False)}


class Along(R.Beside):
    """With its own one-step predictor, taught by the very next step of the run; what it stores is centred and scaled by a running mean (DreamerV3's normaliser rate, 0.01)."""

    def __init__(self):
        super().__init__("surprise about the outcome", "before layer 4", None, (torch.zeros(W, device=dev), torch.ones(W, device=dev)))
        self.__dict__["foresight"] = R.Foresight().to(dev)
        self.opt, self.seen = torch.optim.AdamW(self.foresight.parameters(), lr=1e-3), 0

    def learn(self, o, x, last, c):
        x, first, r = x.unflatten(1, (S, 2)).float(), c["first"][:, P:], c["reward"][:, P:]
        q, p, y, ok = torch.cat([last, x[:, :-1, 1]], 1), x[:, :, 0], o.bin_of(r), ~first
        with torch.enable_grad():
            state, reward = self.foresight(q[ok])
            loss = ((state - p[ok]) / p[ok].std(0)).square().mean() + F.cross_entropy(reward, y[ok])
            self.opt.zero_grad(), loss.backward(), self.opt.step()
        v = self.foresight.stored(self.what, q, p, y)[ok]
        rate = max(0.01, 1 / (self.seen + 1))
        self.m += rate * (v.mean(0) - self.m)
        self.s.copy_((self.s ** 2 + rate * ((v - self.m).square().mean(0) - self.s ** 2)).sqrt().clamp_min(1e-3 * v.std()))
        self.seen += 1


def fit(rig, what, along, alone, seed=0, rate=1e-3):
    a, o, model, sigma = rig.a, rig.cfg["optimizer"], rig.model, rig.model.harmoniser.log_sigma.exp()
    a.load_state_dict(rig.start)
    torch.manual_seed(seed)
    X = (Along() if along else R.Beside(what, "before layer 4", rig.foresight, rig.units.get(what))).to(dev)
    opt = torch.optim.AdamW([{"params": [p], "weight_decay": rig.decay[n]} for n, p in a.named_parameters()] + [{"params": list(X.parameters()), "weight_decay": 0.01}], lr=rate, betas=tuple(o["betas"]), eps=o["eps"])
    for n, p in a.named_parameters():
        opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in rig.moments[n].items()}
    carry, cache = (*rig.begin(), R.blank(a, B), torch.zeros(B, 1, W, device=dev)), rig.ck["cache"].to(dev).clone()
    for u in range(N):
        for g in opt.param_groups:
            g["lr"] = rate * (o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u / N)))
        x, emb, c = rig.chunk(u)
        first, r = c["first"][:, P:], c["reward"][:, P:]
        if along:
            X.learn(model.outcome, x, carry[-1], c)
        empty = (torch.zeros(B, S, a.key.out_features, a.value[1].out_features, device=dev), None) if alone else (None, None)
        with T.autocast(dev, rig.cfg):
            nxt, _, after, _ = R.step(model, X, x.to(torch.bfloat16), carry, first, c["fresh"], r, empty)
            pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~c["first"])[..., None]
            g3, g4 = K.losses(model, pred, None, emb, c)
        opt.zero_grad(set_to_none=True)
        (rig.clip * (g3 / sigma[2] + g4 / sigma[3])).backward()
        opt.step()
        cache = torch.cat([pred[:, -P:], nxt[:, -1:]], 1).detach().float()
        carry = tuple(z.detach() if torch.is_tensor(z) else type(z)(*(getattr(z, f.name).detach() for f in M.fields(z))) for z in after)
    return X


@torch.no_grad()
def read(rig, X, worlds, alone):
    """Per world and step: the three forecasts' losses, with the world's own memory and with another's (the world before it, at the same step)."""
    model, out, donor = rig.model, [], None
    with T.autocast(dev, rig.cfg):
        for w in [worlds[-1], *worlds]:
            c = {k: v.to(dev) for k, v in w.items() if torch.is_tensor(v)}
            L, begin, row = c["first"].shape[1], (*model.belief.initial(1, dev)[3:], R.blank(rig.a, 1), torch.zeros(1, 1, W, device=dev)), {}
            for tag, lent in (("own", None), ("another's", donor))[:2 if donor else 1]:
                t = tuple(None if z is None else z[:, torch.arange(L).clamp(max=z.shape[1] - 1)] for z in lent) if lent else (None, None)
                t = (torch.zeros(1, L, rig.a.key.out_features, W, device=dev), t[1]) if alone else t
                y, _, _, tables = R.step(model, X, c["x"].to(torch.bfloat16), begin, c["first"], c["fresh"], c["reward"], t)
                mine = tables if lent is None else mine
                bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1) * (~c["first"])[..., None]
                row |= {f"{k}, {tag}": v[~c["first"][0].cpu()][:2520].numpy() for k, v in E.forecast(model, bp, c).items()}
            if donor:
                out.append(row)
            donor = mine
    return {k: np.stack([r[k] for r in out]) for k in out[0]}


def main():
    rig, tic = R.Real(), time.time()
    dev_eps = [e for e in D.load_split(rig.cfg)["dev"] if e.store == E.STORE]
    path, laws = Q.OUT / "confirm-dev.pt", []
    if not path.exists():
        held = []
        with torch.no_grad(), T.autocast(dev, rig.cfg):
            for ids in D.worlds(dev_eps):
                w = E.encode(rig.model, rig.cfg, [dev_eps[i] for i in ids])
                x, _ = Q.lower(rig.model, w["x"], rig.model.belief.initial(1, dev), w["c"]["first"])
                held.append({"x": x.half().cpu(), **{k: w["c"][k].cpu() for k in ("first", "reward", "terminated", "episode")}, "fresh": w["fresh"].cpu()})
        torch.save(held, path)
    held = torch.load(path)
    rules = {k: np.array([E.labels([dev_eps[i] for i in ids])[1][k] for ids in D.worlds(dev_eps)]) for k in E.STANDARD}
    changed = {k: v != E.STANDARD[k] for k, v in rules.items()}
    base = read(rig, R.Beside("nothing", "before layer 4", None, None).to(dev), held, False)
    draw = np.random.default_rng(0).integers(len(held), size=(4000, len(held)))
    ci = lambda d: [round(1000 * float(q), 2) for q in (np.nanmean(d), *np.percentile(np.nanmean(d[draw], 1), [2.5, 97.5]))]
    res = {"AP1.5": {k: float(np.nanmean(v[:, 1265:2481])) for k, v in base.items()}}
    print("AP1.5", {k: round(v, 5) for k, v in res["AP1.5"].items()}, flush=True)
    for name, (what, along, alone) in ARMS.items():
        got = [read(rig, fit(rig, what, along, alone, s), held, alone) for s in range(2)]
        got = {k: np.mean([g[k] for g in got], 0) for k in got[0]}
        late = lambda z, k: np.nanmean(z[k][:, 1265:2481], 1)
        q = res[name] = {f"{k} saved": ci(late(base, f"{k}, own") - late(got, f"{k}, own")) for k in ("reward", "reward 2-8 ahead", "continuation")}
        q["own against another's"] = ci(late(got, "reward, another's") - late(got, "reward, own"))
        q["reward saved by age"] = {f"{a}-{b}": ci(np.nanmean((base["reward, own"] - got["reward, own"])[:, a:b], 1)) for a, b in ((0, 250), (250, 625), (625, 1265), (1265, 2481))}
        d = late(base, "reward, own") - late(got, "reward, own")
        q["reward saved, by rule"] = {k: {"changed": round(1000 * float(d[m].mean()), 2), "standard": round(1000 * float(d[~m].mean()), 2), "worlds changed": int(m.sum())} for k, m in changed.items()}
        q["worlds better"] = float((d > 0).mean())
        np.savez(Q.OUT / f"confirm-{name.replace(' ', '_').replace(',', '')}.npz", **got)
        print(f"{name:44s}", {k: v for k, v in q.items() if k != "reward saved, by rule"}, f"{time.time() - tic:.0f} s", flush=True)
        print(" " * 44, "by rule", {k: (v["changed"], v["standard"]) for k, v in q["reward saved, by rule"].items()}, flush=True)
        (HERE / "confirm.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
