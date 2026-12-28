"""Learn precision from motion and local visual agreement without a target for precision."""

import torch, numpy as np, sys, time, copy, math, json
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import interval_data as S
import confidence as L
import trust as T
from walk_data import E, ROOT, CONDITIONS
from trajectory_data import FOLLOW

HERE = S.DIR
NAMES = ("body", "view", "joint")
TYPES = ("interval", "recent")
DECAY = T.RHO ** (1 / 8)


@torch.no_grad()
def data(groups, seed):
    part = L.bank(groups)
    net = L.restore("time", seed)[0]
    stats = []
    i = E.SEEDS.index(seed)
    for b, phase in enumerate(CONDITIONS):
        for c in range(2):
            raw = torch.cat([S.ready(g, phase)[:, c] for g in groups])
            for index in torch.arange(len(part["cue"])).split(32):
                x = L.sample(part, index, b, c, i)
                k = net.codes(x["cue"], x["old"])
                query = net.codes(x["cue"], x["question"])
                a, beta = net.weight(x["signal"], x["feat"], x["extra"])
                state = net.learn(x["native"], x["rho"], k, x["signal"], a, beta)
                delta = query @ state.mT
                f = T.R.design(delta, state[:, :, None])
                # Only the size of the actual proposed change and instantaneous field for the readout.
                stats.append(
                    dict(
                        legs=raw[index],
                        s=x["question"],
                        h=f[..., 1:3],
                        delta=delta,
                        y=x["target"],
                        phase=torch.full((len(index),), b),
                    )
                )
    return {k: torch.cat([p[k] for p in stats]) for k in stats[0]}


class Precision(nn.Module):
    def __init__(self, mode, typ, statistics):
        super().__init__()
        self.range = {"joint": slice(None), "body": slice(None, 21), "view": slice(21, None)}[mode]
        self.mode, self.typ = mode, typ
        self.register_buffer("stats", statistics)
        self.net = nn.Sequential(
            nn.Linear(dict(joint=30, body=21, view=9)[mode], 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.out = nn.Parameter(torch.tensor([0.0, 0.3, 0.3, 1.0, 0.0]))

    def evidence(self, x):
        scale = self.stats[:, self.range]
        z = ((x[..., self.range] - scale[0]) / scale[1]).clamp(-8, 8)
        positive = F.softplus(self.net(z).squeeze(-1)) + 1.0e-7
        positive = positive.double()
        if self.typ == "recent":
            u = DECAY ** torch.arange(len(positive[0]), dtype=torch.float64)
            v = u * ((positive / u).cumsum(1))
            mass = u * ((1 / u).cumsum(0))
            trace = v / mass
        else:
            trace = positive.cumsum(1)
        return trace

    def confidence(self, logh, trace, b, t, s):
        # Last usable observed displacement is into frame t-1. Difference excludes the motion *to* s.
        length = t - s - 1
        if self.typ == "interval":
            rms = (trace[b, t - 1] - trace[b, s]) / length
        else:
            rms = trace[b, t - 1]
        age = (length.float() / 180.0).log()
        a = self.out
        latent = (
            a[0]
            + a[1] * (logh[..., 0] + 2.0)
            + a[2] * (logh[..., 1] + 2.0)
            + a[3] * rms.clamp_min(1.0e-8).log().float()
            + a[4] * age
        )
        return latent.sigmoid()

    def forward(self, seq, s, h):
        b = torch.arange(len(s))[:, None, None]
        return self.confidence(h, self.evidence(seq), b, torch.tensor(FOLLOW)[None, :, None], s)


def cap(data):
    flat = data["legs"].flatten(0, 1)
    return torch.stack([flat.mean(0), flat.std(0).clamp_min(0.000001)])


@torch.no_grad()
def validate(m, v):
    raw = []
    uplift = []
    for ids in torch.arange(len(v["y"])).split(24):
        a = m(*(v[k][ids] for k in ("legs", "s", "h")))
        e = (a[..., None] * v["delta"][ids] - v["y"][ids]).norm(dim=-1)
        raw.append(e.mean((1, 2)))
        uplift.append(a.mean((1, 2)))
    return [torch.cat(x).reshape(3, -1).mean(1).tolist() for x in (raw, uplift)]


def dest(mode, typ, seed):
    return HERE / f"{mode}-{typ}-{seed}.pt"


def fit_one(data, val, mode, typ, seed, stats, n=600):
    torch.manual_seed(seed)
    random = torch.Generator().manual_seed(seed + 5113)
    m = Precision(mode, typ, stats)
    opt = torch.optim.AdamW(
        [dict(params=m.net.parameters(), lr=0.006), dict(params=[m.out], lr=0.017)], weight_decay=0.001
    )
    goal = val["y"]
    base = goal.norm(dim=-1).reshape(3, -1).mean(1).numpy()
    full = (val["delta"] - goal).norm(dim=-1).reshape(3, -1).mean(1).numpy()
    minimum = None
    times = []
    tic = time.monotonic()
    for step in range(n):
        ids = torch.randint(len(data["s"]), (16,), generator=random)
        a = m(*(data[k][ids] for k in ("legs", "s", "h")))
        delta = data["delta"][ids]
        loss = ((a[..., None] * delta - data["y"][ids]).square().sum(-1) + 1.0e-10).sqrt().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 0.5, error_if_nonfinite=True)
        for g, w in zip(opt.param_groups, (0.006, 0.017)):
            g["lr"] = w * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * step / n)))
        opt.step()
        if step + 1 in (1, 40, n) or (step + 1) % 100 == 0:
            errors, coef = validate(m, val)
            credit = (base[:2] - errors[:2]).mean() / (base[:2] - full[:2]).mean()
            score = float(np.mean(errors))
            if credit >= 0.9 and (minimum is None or score < minimum["risk"]):
                minimum = dict(
                    step=step + 1,
                    risk=score,
                    errors=errors,
                    retention=float(credit),
                    coef=coef,
                    state=copy.deepcopy(m.state_dict()),
                )
            times.append(dict(step=step + 1, loss=score, means=coef, credit=float(credit)))
    if minimum is None:
        minimum = dict(
            step=n,
            risk=score,
            errors=errors,
            retention=float(credit),
            coef=coef,
            state=copy.deepcopy(m.state_dict()),
        )
    print(
        seed,
        mode,
        typ,
        minimum["step"],
        round(minimum["risk"], 5),
        np.round(minimum["errors"], 4),
        np.round(minimum["coef"], 3),
        round(time.monotonic() - tic, 1),
        flush=True,
    )
    return dict(
        **minimum,
        logs=times,
        source=E.FILES.name,
        mode=mode,
        typ=typ,
        seed=seed,
        base=base.tolist(),
        uncalibrated=full.tolist(),
    )


def saved(m, t, seed):
    ck = torch.load(dest(m, t, seed), map_location="cpu", weights_only=True)
    net = Precision(m, t, ck["state"]["stats"])
    net.load_state_dict(ck["state"])
    return net.eval().requires_grad_(False), ck


def run():
    table = {}
    for seed in E.SEEDS:
        train = data(E.FIT, seed)
        stop = data(E.EARLY, seed)
        stats = cap(train)
        table[str(seed)] = {}
        for measure in TYPES:
            for key in NAMES:
                path = dest(key, measure, seed)
                if path.exists():
                    fit = saved(key, measure, seed)[1]
                else:
                    fit = fit_one(train, stop, key, measure, seed, stats)
                    torch.save(fit, path.with_suffix(".part"))
                    path.with_suffix(".part").replace(path)
                table[str(seed)][key + "-" + measure] = {
                    k: v for k, v in fit.items() if k not in ("state", "logs")
                }
        del train, stop
    choices = {}
    for name in table[str(E.SEEDS[0])]:
        pairs = [t[name] for t in table.values()]
        if all(v["retention"] >= 0.9 for v in pairs):
            choices[name] = float(np.mean([v["risk"] for v in pairs]))
    result = min(choices, key=choices.get)
    print("validation", result, choices, flush=True)
    (ROOT / "interval_fit.json").write_text(
        json.dumps(dict(winner=result, validation=choices, fits=table), indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
