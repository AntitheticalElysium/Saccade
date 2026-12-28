"""Two signed comparisons per observed view, in a learned 24-coordinate relationship code.
The comparison and generated cameras are fixed across alternatives. No goal or map supervision.
"""

from pathlib import Path
import json, sys, copy, time, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import relation as H
from relation import L, E, B, D, ROOT, CE, W, BASE

FOLDER = BASE / "covariance"
FOLDER.mkdir(exist_ok=True)
CASES = ("fixed-now", "fixed-pairs", "carry-now", "carry-pairs")


def update(h, p, d, y, precision, scale, carry):
    # Two measurements, one prior. p is the covariance on cues, tied across Cartesian axes.
    w = precision.sqrt()[..., None]
    x = d * w
    v = y * scale[..., None] * w
    right = x @ p
    s = right @ x.mT + torch.eye(2, dtype=x.dtype, device=x.device)
    k = torch.linalg.solve(s, right)
    h = h + (v - x @ h.mT).mT @ k
    if carry:
        p = p - right.mT @ k
        p = (p + p.mT) * 0.5
    return h, p


def sequence(d, y, precision, scale, carry, save=False):
    h = d.new_zeros(len(d), 2, D)
    p = torch.eye(D, device=d.device, dtype=d.dtype).expand(len(d), -1, -1)
    states = []
    cov = []
    for k in range(d.size(1)):
        h, p = update(h, p, d[:, k], y[:, k], precision[:, k], scale[:, k], carry)
        states.append(h)
        if save:
            cov.append(p)
    z = torch.stack(states, 1)
    if save:
        return z, torch.stack(cov, 1)
    return z


class Fit(H.Link):
    def __init__(self, mode, normalize, seed):
        super().__init__("persistent-linked", normalize, seed)
        self.carry = mode.startswith("carry")
        self.contrast = mode.endswith("pairs")

    def weight(self, signal, feat, extra):
        a, b = self.statistics
        q = torch.cat([((feat - a) / b).clamp(-6, 6), extra, signal.norm(dim=-1, keepdim=True)], -1)
        u, v = self.net(q).unbind(-1)
        return F.softplus(v) + 1.0e-5, 2.0 * torch.sigmoid(u + 2.0)

    def components(self, b):
        k = self.codes(b["cue"], b["old"])
        a, c = self.weight(b["signal"], b["feat"], b["extra"])
        return k, b["signal"], a, c

    def forward(self, b):
        q = self.codes(b["cue"], b["question"])
        h = sequence(*self.components(b), self.carry)
        return q @ h.mT


def objective(err, contrast):
    if contrast:
        a, b = err.chunk(2, dim=-2)
        err = torch.cat([a - b, b], -2)
    return L.loss(err).mean()


@torch.no_grad()
def validation(m, data, s):
    tests = []
    for b in range(3):
        for c in range(2):
            x = L.sample(data, torch.arange(len(data["y"])), b, c, s)
            e = m(x) - x["target"]
            tests.append([float(objective(e, i)) for i in (False, True)])
    return np.array(tests)


def fit(mode, seed, train, stop, n):
    torch.manual_seed(seed)
    s = E.SEEDS.index(seed)
    rng = torch.Generator().manual_seed(seed + 814)
    model = Fit(mode, L.stats(train), seed)
    opt = torch.optim.AdamW(
        [
            {"params": model.net.parameters(), "lr": 0.003},
            {"params": [model.mix, model.head], "lr": 0.018},
            {"params": [model.period], "lr": 0.001},
        ],
        weight_decay=0.002,
    )
    history = []
    best = None
    tic = time.monotonic()
    for i in range(n):
        a, b, c = [torch.randint(k, (16,), generator=rng) for k in (len(train["y"]), 3, 2)]
        x = L.sample(train, a, b, c, s)
        y = model(x)
        error = objective(y - x["target"], model.contrast)
        opt.zero_grad(set_to_none=True)
        error.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for g, l in zip(opt.param_groups, (0.003, 0.018, 0.001)):
            g["lr"] = l * (0.2 + 0.8 * 0.5 * (math.cos(math.pi * i / n) + 1))
        opt.step()
        if i + 1 in (1, 25, n) or (i + 1) % 100 == 0:
            each = validation(model, stop, s)
            both = each.mean(0)
            value = float(both[int(model.contrast)])
            if best is None or value < best["val"]:
                best = dict(
                    val=value,
                    step=i + 1,
                    state=copy.deepcopy(model.state_dict()),
                    other=both.tolist(),
                    each=each.tolist(),
                )
            history.append(dict(val=value, each=each.tolist(), step=i + 1, seconds=time.monotonic() - tic))
            print(mode, seed, i + 1, np.round(both, 5), round(history[-1]["seconds"], 1), flush=True)
    return dict(**best, history=history, mode=mode, seed=seed, n=n, formula=B.sha(Path(__file__)))


def path(name, seed):
    return FOLDER / f"{name}-{seed}.pt"


def restore(mode, seed):
    ck = torch.load(path(mode, seed), weights_only=True, map_location="cpu")
    assert (
        ck["formula"] == B.sha(Path(__file__))
        and ck["n"] == L.N
        and ck["mode"] == mode
        and ck["seed"] == seed
    )
    model = Fit(mode, ck["state"]["statistics"], seed)
    model.load_state_dict(ck["state"])
    return model.eval().requires_grad_(False), ck


def run(modes):
    training, early = L.bank(E.FIT), L.bank(E.EARLY)
    for seed in E.SEEDS:
        for m in modes:
            assert m in CASES
            dest = path(m, seed)
            if not dest.exists():
                result = fit(m, seed, training, early, L.N)
                torch.save(result, dest.with_suffix(".part"))
                dest.with_suffix(".part").replace(dest)
            restore(m, seed)
    if all(path(m, seed).exists() for seed in E.SEEDS for m in CASES):
        scores = {}
        for mode in CASES:
            scores[mode] = [
                {k: v for k, v in restore(mode, seed)[1].items() if k != "state"} for seed in E.SEEDS
            ]
        (ROOT / "spatial_fit.json").write_text(json.dumps(scores, indent=1) + "\n")


@torch.no_grad()
def verify():
    r = torch.Generator().manual_seed(9934)

    def sample(*shape):
        return torch.randn(3, 17, 2, *shape, dtype=torch.float64, generator=r)

    d = sample(D) / math.sqrt(D)
    y = sample(2)
    weight = sample().exp()
    scale = sample().sigmoid() * 2.0
    h, p = sequence(d, y, weight, scale, True, True)
    identity = torch.eye(D, dtype=torch.float64)
    delta = []
    for t in range(1, 18):
        x = d[:, :t].flatten(1, 2)
        target = (y * scale[..., None])[:, :t].flatten(1, 2)
        weighted = (x * weight[:, :t].flatten(1, 2)[..., None]).mT
        normal = weighted @ x + identity
        a = torch.linalg.solve(normal, weighted @ target)
        b = torch.linalg.inv(normal)
        delta.append([(h[:, t - 1] - a.mT).abs().max().item(), (p[:, t - 1] - b).abs().max().item()])
    assert np.max(delta) < 2.0e-13
    # Each update sees the pooled evidence from two cameras, independent of their order.
    swap = sequence(d.flip(2), y.flip(2), weight.flip(2), scale.flip(2), True)
    u = y.clone()
    u[:, 6:] += 100
    alt = sequence(d, u, weight, scale, True)
    assert torch.equal(alt[:, :6], h[:, :6]) and (alt[:, 6:] - h[:, 6:]).abs().max() > 1
    assert torch.allclose(swap, h, rtol=0.0, atol=2.0e-13)
    assert torch.linalg.eigvalsh(p).amin() > 0.0
    # Current-time prediction is a linear consequence of the field.
    train = L.bank([10])
    x = L.sample(train, torch.arange(8), 0, 1, 0)
    match = {}
    for mode in CASES:
        torch.manual_seed(120)
        m = Fit(mode, L.stats(train), 120)
        assert m.link and m.separate
        v = m(x)
        keys, signal, a, c = m.components(x)
        h2, p2 = sequence(keys.double(), signal.double(), a.double(), c.double(), m.carry, True)
        ref = m.codes(x["cue"], x["question"]).double() @ h2.mT
        assert torch.allclose(v.double(), ref, rtol=0.0, atol=5.0e-5)
        match[mode] = float((v.double() - ref).abs().max())
    res = dict(
        against_solve=np.max(delta, 0).tolist(),
        prefix_exact=True,
        permutation=float((h - swap).abs().max()),
        eigen_min=float(torch.linalg.eigvalsh(p).min()),
        fp32=match,
    )
    (ROOT / "update_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        verify()
    elif sys.argv[1:] == ["smoke"]:
        verify()
        a, b = L.bank([10]), L.bank(E.EARLY)
        fit("carry-pairs", 120, a, b, 4)
    else:
        run(sys.argv[1:] or CASES)
