"""Learn two projections in the real final Mamba-3 matrix. No extra entry buffer.
Under the fixed lower inputs a write innovation follows the mixer's own exponential decay.
The live version writes directly to the actual matrix. No difference state enters its readout.
"""

from pathlib import Path
import copy, sys, argparse, json, time, math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

import binding as B
from binding import network, E, M, D, Context, DECK, KEYS, TRIALS
from mamba_ssm.modules.mamba3 import heavy_tail_activation

BASE = TRIALS / "carrier"
HERE = Path(__file__).parent.resolve()


def change(z, ssm):
    return M.Mamba3Carry(z.angle, ssm, z.k, z.v)


def orth(p):
    q, r = torch.linalg.qr(p, mode="reduced")
    return q * torch.where(r.diagonal(dim1=1, dim2=2).unsqueeze(1) < 0, -1.0, 1.0)


@torch.no_grad()
def initialize(deck):
    # Empirical second moments with one snapshot per 64 real steps, no output supervision.
    points = []
    for g in E.FIT:
        blocks = deck.src[g]["carry"]
        use = np.array(blocks[:, ::8], dtype="float32")
        points.append(deck.unpack(torch.from_numpy(use.reshape(-1, use.shape[-1]))).ssm)
    s = torch.cat(points)
    x = (s @ s.mT).mean(0)
    y = (s.mT @ s).mean(0)
    d, u = torch.linalg.eigh(x.double())
    e, v = torch.linalg.eigh(y.double())
    return dict(u=u[:, :, :2].float(), v=v[:, :, :D].float(), varx=d.float(), vary=e.float(), samples=len(s))


class Field(nn.Module):
    """One tied pair of bases. Read and write in the existing heads' matrices."""

    def __init__(self, init, mode, rule, level=1.0):
        super().__init__()
        self.mode, self.rule, self.level = mode, rule, level
        self.scale = 0.5 if self.mode == "conditional" else 1.7
        self.u = nn.Parameter(init["u"].clone())
        self.v = nn.Parameter(init["v"].clone())
        self.input = nn.Linear(4, 2, bias=False)
        nn.init.zeros_(self.input.weight)
        self.rate = nn.Parameter(torch.zeros(4))

    def basis(self):
        return orth(self.u), orth(self.v)

    def population(self, s, uv):
        u, v = uv
        return (u.mT @ s) @ v

    def gain(self):
        return self.rate.softmax(0)[None, :, None, None]

    def read(self, s, cue, uv):
        body = self.population(s, uv)
        small = (body * self.gain()).sum(1)
        return (cue @ small.mT) * (self.scale / self.level)

    def increment(self, s, cue, old, signal, uv):
        u, v = uv
        pos = old / 1.7 if self.mode == "direct" else torch.zeros_like(old)
        content = self.input(torch.cat([pos, signal / 0.5], -1)) * self.level
        inc = content[:, None].expand(-1, 4, -1, -1)
        if self.rule == "delta":
            prior = self.population(s, uv)
            inc = inc - (cue[:, None] @ prior.mT)
        assert inc.shape == (len(cue), 4, cue.shape[1], 2)
        return (u @ inc.mT) @ (cue[:, None] @ v.mT)

    def write(self, state, cue, old, signal, uv):
        return change(state, state.ssm + self.increment(state.ssm, cue, old, signal, uv))


def readout(m, h, cue, uv):
    return m.read(h.ssm, cue, uv)


def transport(net, x, state, endpoints, outputs=False):
    # Real recurrence in pieces, each final carry is the state at a requested time.
    head = net.belief
    m = head.mixers[-1]
    n = head.norms[-1]
    out = []
    trajectory = []
    a = 0
    for endpoint in endpoints:
        b = 2 * endpoint + 1
        raw = x[:, a:b]
        z, state = m(n(raw), state)
        out.append(state.ssm)
        trajectory.append(z + raw)
        a = b
    if a < x.size(1):
        z, state = m(n(x[:, a:]), state)
        trajectory.append(z + x[:, a:])
    if outputs:
        return out, head.final_norm(torch.cat(trajectory, 1))
    return out


def attenuation(net, x):
    core = net.belief.mixers[-1].core
    j, h = 2 * core.d_inner + 2 * core.d_state * core.num_bc_heads, core.nheads
    w = core.in_proj
    ddt, da = F.linear(
        net.belief.norms[-1](x), w.weight[j : j + 2 * h], None if w.bias is None else w.bias[j : j + 2 * h]
    ).chunk(2, -1)
    return (-heavy_tail_activation(da)).clamp(max=-core.A_floor) * F.softplus(ddt + core.dt_bias)


@torch.no_grad()
def validate(model, net, deck, data):
    ids = torch.arange(20)
    x, st = B.batch(data, ids, deck, 8)
    cue, file, signal = B.choose(data, ids, 0)
    uv = model.basis()
    delta = model.increment(st.ssm, cue, file, signal, uv)
    steps = [0, 4, 8]
    changed = change(st, st.ssm + delta)
    a, b = transport(net, x, st, steps), transport(net, x, changed, steps)
    factor = attenuation(net, x).cumsum(1).exp()
    analytic = [h + delta * factor[:, 2 * k, :, None, None] for k, h in zip(steps, a)]
    gap = max((u - v).abs().max().item() for u, v in zip(b, analytic))
    read = max(
        (model.read(u, cue, uv) - model.read(v, cue, uv)).abs().max().item() for u, v in zip(b, analytic)
    )
    ck = net.belief.mixers[-1](net.belief.norms[-1](x), changed)[1].ssm
    piece = (ck - b[-1]).abs().max().item()
    order = model.increment(st.ssm, cue.flip(1), file.flip(1), signal.flip(1), uv)
    between = (order - delta).abs().max().item()
    assert max(gap, read, piece, between) < 0.0001, (gap, read, piece, between)
    # A conditional answer never needs the address again. The direct value is completely inside the carry.
    r = readout(model, change(changed, b[-1]), cue, uv)
    assert torch.isfinite(r).all()
    return dict(write=gap, query=read, pieces=piece, permutation=between, fade=factor[:, -1].mean(0).tolist())


def trainstep(field, net, deck, data, ids, mode):
    x, st = B.batch(data, ids, deck, 8)
    cue, old, delta = B.choose(data, ids, mode)
    with torch.no_grad():
        states = transport(net, x, st, [4, 8])
        fade = attenuation(net, x).cumsum(1)[:, [8, 16]].exp()
    uv = field.basis()
    inc = field.increment(st.ssm, cue, old, delta, uv)
    # Exact identity enables the shortcut on the training gradient alone.
    direct = [field.read(state + inc * fade[:, q, :, None, None], cue, uv) for q, state in enumerate(states)]
    y = B.target(field.mode, data, ids)
    error = (torch.stack(direct, 1) - y[:, None]).square().sum(-1)
    return error


@torch.no_grad()
def valid(field, net, deck, data, sub):
    v = []
    for i in sub.split(64):
        for j in (0, 1):
            v.append(trainstep(field, net, deck, data, i, j)[:, -1].flatten())
    return float(torch.cat(v).mean().sqrt())


def path(mode, rule, seed):
    return BASE / f"{mode}-{rule}-{seed}.pt"


def runone(net, init, deck, train, stop, mode, rule, seed, n, smoke):
    torch.manual_seed(seed)
    f = Field(init, mode, rule)
    opt = torch.optim.AdamW(
        [dict(params=[f.u, f.v], lr=0.0007), dict(params=[f.input.weight, f.rate], lr=0.012)],
        weight_decay=0.003,
    )
    keep = torch.where(stop["kind"] == 0)[0]
    if smoke:
        keep = keep[:48]
    rng = torch.Generator().manual_seed(seed + 702)
    best, history, values = None, [], []
    tic = time.monotonic()
    for s in range(1, n + 1):
        ids = torch.randint(len(train["t"]), (B.BATCH,), generator=rng)
        quality = torch.randint(2, (B.BATCH,), generator=rng)
        err = trainstep(f, net, deck, train, ids, quality)
        loss = err.mean() / (f.scale**2)
        for rate, g in zip((0.0007, 0.012), opt.param_groups):
            g["lr"] = rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / n)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(f.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        values.append(float(err[:, -1].detach().mean()))
        if s in (1, 40, 100, n) or s % 200 == 0:
            cost = valid(f, net, deck, stop, keep)
            if best is None or cost < best["val"]:
                best = dict(val=cost, step=s, state=copy.deepcopy(f.state_dict()))
            history.append(
                dict(
                    step=s,
                    train=np.mean(values[-100:]).item() ** 0.5,
                    val=cost,
                    elapsed=time.monotonic() - tic,
                )
            )
            print(mode, rule, seed, s, round(cost, 4), round(history[-1]["elapsed"], 2), flush=True)
    f.load_state_dict(best["state"])
    proof = validate(f, net, deck, train)
    print("check", proof, flush=True)
    return dict(
        **best,
        mode=mode,
        rule=rule,
        trace=history,
        seed=seed,
        proof=proof,
        init=init,
        script=B.sha(Path(__file__)),
    )


def train(modes, rules, seeds, smoke):
    net, cfg, details = network(2)
    BASE.mkdir(exist_ok=True)
    deck = Context(net.belief.mixers[-1], (*E.FIT, *E.EARLY))
    init = initialize(deck)
    for seed in seeds:
        data = B.assemble(E.FIT[:1] if smoke else E.FIT, "mixed", seed)
        stop = B.assemble(E.EARLY, "independent", seed)
        for rule in rules:
            for mode in modes:
                dst = path(mode, rule, seed)
                if dst.exists() and not smoke:
                    continue
                ck = runone(net, init, deck, data, stop, mode, rule, seed, 40 if smoke else 1600, smoke)
                if not smoke:
                    ck["source"] = details["model"]
                    torch.save(ck, dst.with_suffix(".part"))
                    dst.with_suffix(".part").replace(dst)


def fetch(mode, rule, seed):
    ck = torch.load(path(mode, rule, seed), weights_only=True, map_location="cpu")
    assert ck["script"] == B.sha(Path(__file__))
    field = Field(ck["init"], mode, rule)
    field.load_state_dict(ck["state"])
    field.eval().requires_grad_(False)
    return field, ck


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["conditional", "direct"])
    p.add_argument("--rules", nargs="+", default=["add", "delta"])
    p.add_argument("--seeds", nargs="+", type=int, default=E.SEEDS)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    train(args.modes, args.rules, args.seeds, args.smoke)
