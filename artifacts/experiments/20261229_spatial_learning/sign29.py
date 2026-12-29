"""Local visual gradients from the frozen AP1.6. Never used for fitting."""

import math, json, time, sys, gc
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
from base29 import M, SP, torch, world, live, RUN, HERE, record, save, sha, CK, GPU
import spatial29 as geo

assert not GPU
sys.path.insert(0,str(HERE.parent/"20261228_geometry_belief"))
import terminal as T

SIZES = (0.0, 0.06, 0.25, 1.0)
AT = [72, 104, 136, 168, 200, 232]
GROUPS = 16
BORDERS = (0.0, 0.20)


def forecast(agent, c, t, seed):
    m, st = agent.model, agent.memory
    den = m.denoiser
    levels = torch.tensor([[0], [4], [7]])
    k = len(levels)
    code = M.shortcut_code(levels, den.k_max.bit_length() - 1, den.k_max)
    pos = c["position"][:, t : t + 1].clone()
    pos[..., 12:336] = 0.0
    pos = pos.expand(k, 1, -1)
    fix = c["fixation"][:, t : t + 1].expand(k, 1, 2)
    move = agent.command.expand(k, 1)
    prior = m.belief.memory(agent.foreseen).expand(k, 1, -1, -1), agent.record[:, None].expand(k, 1, -1, -1)
    frozen = T.cache_for(agent.cache, k)
    with torch.no_grad():
        target = m.perception(c["frames"][:, t : t + 1], fix[:1])
        rng = torch.Generator().manual_seed(seed)

        def cue(z):
            a = levels.reshape(k, *([1] * (z.ndim - 1))) / den.k_max
            noise = torch.randn((1, *z.shape[1:]), generator=rng)
            return a * z + (1 - a) * noise

        x = tuple(cue(z) for z in target.parts())
    one = torch.ones_like(levels)

    def select(shift, border, p, frozen_support=None, reference=False):
        D = geo.Dispatch(shift.expand(k, st.t, 2), border=border, confidence=p.expand(k, st.t))
        if frozen_support is not None:

            def fixed(store, lane, row, pos, origin, life, stop):
                return geo.terms(store, pos, D.shift, None, frozen_support, border, D.confidence)

            D.project = fixed
        with D.use() if not reference else nullcontext():
            place = M.PlaceRun(den.place, st, one * 0, st.t * one, pos, one, one, st.t)
            pred = den.step(x, code, move, prior, fix, frozen, pos, place=place)[0]
            err = [(y - z).square().flatten(1).sum(-1) for y, z in zip(pred, target.parts())]
            return (sum(err) / sum(t[0].numel() for t in target.parts())), D.members, pred[0]

    return select


def inspect(q):
    # Compare gradients on fixed membership against a smooth central difference.
    scale = torch.tensor([0.81]).requires_grad_()
    move = torch.tensor([0.032, 0.024]).requires_grad_()
    one = torch.ones(1)
    zero = torch.zeros(2)
    v, _, y = q(zero, 0.0, one, reference=True)
    tested, ix, w = q(zero, 0.0, one)
    assert torch.allclose(w, y, rtol=2e-5, atol=1e-5)
    out = {"parity": float((w - y).abs().max()), "cells": len(ix[0]), "check": []}
    for border in BORDERS:
        a, members, _ = q(move, border, scale)

        def total(y):
            return (y * torch.tensor([0.1, 0.55, 0.8875])).mean()

        du, dm = torch.autograd.grad(total(a), (move, scale))
        base = move.detach()
        coeff = scale.detach()
        row = dict(border=border, edges=len(members[0]), grad=torch.cat([du, dm]).tolist(), samples={})
        with torch.no_grad():
            for eps in [0.001, 0.0001]:
                est = []
                for d in eps * torch.eye(3):
                    f = lambda i: total(q(base + i * d[:2], border, coeff + i * d[2:], members)[0])
                    est.append(float((f(1) - f(-1)) / (2 * eps)))
                exact = torch.cat([du, dm])
                rel = float((torch.tensor(est) - exact).norm() / exact.norm().clamp_min(1e-9))
                row["samples"][eps] = [est, rel]
        out["check"].append(row)
    print("derivative", out, flush=True)
    return out


def probe(q, angle):
    unit = torch.tensor([math.cos(angle), math.sin(angle)])
    tests = []
    for border in BORDERS:
        for step in [0.0, *[v * sign for v in SIZES[1:] for sign in [1, -1]]]:
            m = (step * unit).requires_grad_()
            p = torch.tensor([0.90], requires_grad=True)
            a, ix, _ = q(m, border, p)
            grad = []
            for j in range(len(a)):
                du, dm = torch.autograd.grad(a[j], (m, p), retain_graph=j + 1 < len(a))
                grad.append([float(du @ unit), float(dm)])
            tests.append(
                dict(step=step, border=border, n=len(ix[0]), loss=a.detach().tolist(), derivative=grad)
            )
    return tests


def run(first, last, proof):
    net, cfg, ck = world()
    eye = live.Eye(net, cfg, ck["fixation_controller"])
    del ck
    tic = time.monotonic()
    for j in range(first, last):
        dest = RUN / f"force-{j}.json"
        if not proof and dest.exists():
            assert json.loads(dest.read_text())["program"] == sha(__file__)
            continue
        c = record(20, j)
        agent = T.History(net, cfg, eye, AT[-1] + 1, 40803 + j)
        rng = np.random.default_rng([1924, j])
        cases = []
        for t in range(AT[-1] + 1):
            if t in AT:
                q = forecast(agent, c, t, 414 + j * 400 + t)
                if proof:
                    check = inspect(q)
                    save("local_gradient", check)
                    assert all(min(z[1] for z in row["samples"].values()) < 0.03 for row in check["check"])
                    return
                angle = rng.uniform(-np.pi, np.pi)
                cases.append(dict(t=t, angle=float(angle), scores=probe(q, angle)))
                del q
            with torch.no_grad(), T.S.active():
                agent.advance(*T.get(c, t))
        save(
            f"force-{j}",
            dict(walk=[20, j], program=sha(__file__), spatial=sha(geo.__file__), cases=cases),
            RUN,
        )
        del c, agent
        gc.collect()
        print(j, len(cases), round(time.monotonic() - tic, 2), T.W.resident(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        run(0, 1, True)
    else:
        run(int(sys.argv[1]), int(sys.argv[2]), False)
