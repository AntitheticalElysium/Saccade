"""Can naturally measured relative poses teach transfer between older observations?
All three asks use the same learned confidence update, with frozen 20% AP1.6 dynamics.
"""

import sys, time, json, math, copy, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from trajectory_data import BASE, E, B, W, SNAP, FOLLOW, MOMENT, R
from binding import D
from carrier import fetch

ROOT = Path(__file__).parent
SCHEMES = ("shared", "visual", "time")
N = 600


def bank(groups):
    files = [
        torch.load(BASE / f"train{g}.pt", map_location="cpu", weights_only=True, mmap=True) for g in groups
    ]
    return {k: torch.cat([f[k] for f in files], 0) for k in files[0]}


def stats(data):
    x = data["feat"].flatten(0, -2)
    return torch.stack([x.mean(0), x.std(0).clamp_min(0.005)])


def sample(data, a, b, c, s):
    return dict(
        native=data["native"][a, s],
        rho=data["rho"][a],
        cue=data["cue"][a],
        old=data["old"][a, b],
        question=data["question"][a, b],
        target=data["y"][a, b],
        signal=data["delta"][a, b, s, c],
        feat=data["feat"][a, b, c],
        extra=data["extra"][a, b],
    )


def loss(e):
    # Teacher is a relative displacement. Same physical scale for every arm.
    return torch.log1p(e.square().sum(-1) / 0.3**2)


class Interpret(nn.Module):
    def __init__(self, scheme, normalize, seed):
        super().__init__()
        self.scheme = scheme
        self.register_buffer("statistics", normalize)
        self.net = nn.Sequential(
            nn.Linear(84 + 5 + 1, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 2)
        )
        nn.init.constant_(self.net[-1].bias[0], -2.0)
        nn.init.constant_(self.net[-1].bias[1], -1.0)
        self.register_buffer("time", torch.arange(1001, dtype=torch.float32))
        self.mix = nn.Parameter(torch.zeros(12))
        self.period = nn.Parameter(torch.linspace(math.log(16.0), math.log(4096.0), 11))
        self.head = nn.Parameter(W.variant(("delta", seed)).rate.clone())

    def basis(self):
        if self.scheme == "shared":
            return self.time.new_full((len(self.time), D), 1.0 / math.sqrt(D))
        a = self.time[:, None] * 2 * math.pi * (-self.period).exp()
        w = self.mix.softmax(0).sqrt()
        return torch.cat(
            [w[0].expand(len(a), 1), a.cos() * w[1:], a.sin() * w[1:], torch.zeros_like(a[:, :1])], 1
        )

    def codes(self, cue, ids):
        if self.scheme == "visual":
            return cue[torch.arange(len(cue))[:, None, None], ids]
        return self.basis()[ids]

    def weight(self, signal, feat, extra):
        a, b = self.statistics
        x = torch.cat([((feat - a) / b).clamp(-6, 6), extra, signal.norm(dim=-1, keepdim=True)], -1)
        ab = self.net(x)
        # Two observations per write. Share the input scale across all mechanisms.
        accept = ab[..., 0].sigmoid()
        beta = ab[..., 1].sigmoid() * 0.5
        return accept, beta

    def learn(self, native, rho, key, signal, accept, beta):
        # This is exactly the difference equation for the chosen subspace of the live carrier.
        # Native perturbations do not change the frozen lower token in this assay.
        gain = self.head.softmax(0)[None, :, None, None]
        values = signal * accept[..., None] / 0.5
        inc = native[:, 0] * 0
        all_reads = []
        for i in range(key.size(1)):
            ask = key[:, i, None]
            value = values[:, i, None]
            prior = ask @ (native[:, i] + inc).mT
            incoming = value - prior * beta[:, i, None, :, None]
            inc = (inc + incoming.mT @ ask) * rho[:, i, :, None, None]
            all_reads.append(((native[:, i + 1] + inc) * gain).sum(1) * 0.5)
        return torch.stack(all_reads, 1)

    def forward(self, b):
        key = self.codes(b["cue"], b["old"])
        query = self.codes(b["cue"], b["question"])
        a, beta = self.weight(b["signal"], b["feat"], b["extra"])
        response = self.learn(b["native"], b["rho"], key, b["signal"], a, beta)
        return query @ response.mT


def valid(m, data, s):
    groups = []
    with torch.no_grad():
        for b in range(3):
            for c in range(2):
                x = sample(data, torch.arange(len(data["y"])), b, c, s)
                groups.append(float(loss(m(x) - x["target"]).mean()))
    return groups


def fit(mode, seed, train, stop, n):
    torch.manual_seed(seed)
    s = E.SEEDS.index(seed)
    rng = torch.Generator().manual_seed(seed + 814)
    model = Interpret(mode, stats(train), seed)
    opt = torch.optim.AdamW(
        [
            {"params": model.net.parameters(), "lr": 0.003},
            {"params": [model.mix, model.head], "lr": 0.018},
            {"params": [model.period], "lr": 0.001},
        ],
        weight_decay=0.002,
    )
    h = []
    best = None
    tic = time.monotonic()
    for i in range(n):
        a, b, c = [torch.randint(k, (16,), generator=rng) for k in (len(train["y"]), 3, 2)]
        x = sample(train, a, b, c, s)
        y = model(x)
        error = loss(y - x["target"]).mean()
        opt.zero_grad(set_to_none=True)
        error.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for g, l in zip(opt.param_groups, (0.003, 0.018, 0.001)):
            g["lr"] = l * (0.2 + 0.8 * 0.5 * (math.cos(math.pi * i / n) + 1))
        opt.step()
        if i + 1 in (1, 25, n) or (i + 1) % 100 == 0:
            each = valid(model, stop, s)
            sc = float(np.mean(each))
            if best is None or sc < best["val"]:
                best = dict(val=sc, step=i + 1, state=copy.deepcopy(model.state_dict()))
            h.append(dict(val=sc, each=each, step=i + 1, seconds=time.monotonic() - tic))
            print(
                mode,
                seed,
                i + 1,
                round(sc, 5),
                [round(a, 4) for a in each],
                round(h[-1]["seconds"], 2),
                flush=True,
            )
    return dict(**best, history=h, mode=mode, seed=seed, n=n, formula=B.sha(Path(__file__)))


def path(mode, seed):
    return BASE / f"confidence-{mode}-{seed}.pt"


def restore(mode, seed):
    ck = torch.load(path(mode, seed), weights_only=True, map_location="cpu")
    assert ck["formula"] == B.sha(Path(__file__))
    net = Interpret(mode, ck["state"]["statistics"], seed)
    net.load_state_dict(ck["state"])
    return net.eval().requires_grad_(False), ck


def run(modes, seeds, smoke=False):
    train, stop = bank(E.FIT[:1] if smoke else E.FIT), bank(E.EARLY)
    for seed in seeds:
        for mode in modes:
            dest = path(mode, seed)
            if not smoke and dest.exists():
                continue
            result = fit(mode, seed, train, stop, 8 if smoke else N)
            if not smoke:
                torch.save(result, dest.with_suffix(".part"))
                dest.with_suffix(".part").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=SCHEMES)
    p.add_argument("--seeds", nargs="+", default=E.SEEDS, type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.modes, a.seeds, a.smoke)
