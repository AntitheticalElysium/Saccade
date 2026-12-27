"""The mathematics of place.py against its definitions.   ../../../.venv/bin/python -m pytest test_place.py -q"""
import math

import numpy as np
import pytest
import torch

import place as W


@pytest.fixture(scope="module")
def dev():
    return torch.load(W.CACHE / "dev.pt", weights_only=False)


def test_the_mazes_are_those_of_the_earlier_tests(dev):
    import often
    for n in (5, 17):
        true, rel, solid, _ = often.life(n)
        assert np.abs(dev["pose"][n - 1].numpy() - true).max() < 1e-5 and np.abs(dev["rel"][n - 1].numpy() - rel)[solid].max() < 1e-3 and (dev["solid"][n - 1].numpy() == solid).all()


def test_the_pilots_eye_gives_the_pilots_looks(dev):
    import often
    z = np.load(often.LIVES / "maze-05.npz")
    got = W.Eye("pilot").to(W.DEV)(dev["coarse"][4].to(W.DEV), dev["stats"][4].to(W.DEV).float()).cpu().numpy()
    assert np.abs(got - z["look"]).max() < .06, np.abs(got - z["look"]).max()


def test_a_path_and_its_steps(dev):
    import drift
    x = dev["pose"][:4]
    u = W.steps(x)
    assert (W.count(x[:, 0], u) - x).abs().max() < 1e-6
    a = np.random.default_rng(3)
    s = drift.sensed(x[0].numpy(), drift.ROBOTS["poor"], a)
    p = [x[0, 0].numpy()]
    for v in s:
        p.append(drift.ahead(p[-1], v))
    assert np.abs(W.count(x[0, 0], torch.tensor(s)).numpy() - np.array(p)).max() < 1e-6


def test_the_step_is_the_slope_of_the_fit():
    """b is the gradient, by the place, of the sum over surfaces of worth . log(e^nothing + sum e^score); along a bare wall the curvature is nothing, across it 1 / reach^2."""
    torch.manual_seed(0)
    net = W.Where().double()
    T, C, E = 3, 6, 200
    rel, x = torch.randn(1, T, C, 3).double() * 2, torch.randn(1, T, 3).double() * .3
    q, k = (torch.nn.functional.normalize(torch.randn(1, *s, W.VIEWS, W.SIZE).double(), dim=-1).flatten(-2) for s in ((T, C), (E,)))
    mem = torch.randn(1, E, 3).double() * 2, k, torch.rand(1, E, 2).double(), torch.rand(1, E) < .9, torch.zeros(1).double()
    P = torch.eye(3).double().expand(1, T, 3, 3) * .04
    with torch.no_grad():
        b, _, _ = net.compare(0, x, P, (rel, q, torch.ones(1, T, C, dtype=torch.bool)), mem)
        full = net.ask(0, W.lay(rel, x).flatten(1, 2), q.flatten(1, 2), torch.full((1, T * C, 2), 1.).double(), *mem)
    # the worth of each surface held as it is at x
    keep = {}
    inner = net.cell.forward
    net.cell.forward = lambda s: keep.setdefault("say", inner(s).detach())
    with torch.no_grad():
        net.compare(0, x, P, (rel, q, torch.ones(1, T, C, dtype=torch.bool)), mem)
    net.cell.forward = inner
    worth = torch.nn.functional.softplus(keep["say"][..., 0])
    y = x.clone().requires_grad_()
    p, e = W.lay(rel, y), (2 * net.reach[0]).exp()
    r2 = e[:, 0] + e[:, 1] * rel.norm(dim=-1)[..., None].square() + e[:, 2] * .04
    like = (net.lean[0].softmax(-1) @ torch.stack([torch.einsum("btcn,en->btce", a, c).flatten() for a, c in zip(q.split(W.SIZE, -1), k[0].split(W.SIZE, -1))])).view(2, 1, T, C, E)
    far = (p[..., None, :] - mem[0][0]).square().sum(-1)
    F_ = 0
    for h in range(2):
        z = (net.sharp[0, h].exp() * like[h] - far / (2 * r2[..., h, None]) - net.fresh[0, h] * mem[2][0, :, 0] - net.sure[0, h] * mem[2][0, :, 1]).masked_fill(~mem[3][0], -torch.inf)
        f = (worth[..., h] * torch.logaddexp(net.none[0, h], torch.logsumexp(z, -1))).sum(-1)
        g, = torch.autograd.grad(f.sum(), y, retain_graph=True)
        assert (g - b[:, :, h]).abs().max() < 1e-6 * g.abs().max().clamp(min=1), (h, (g - b[:, :, h]).abs().max())
    # a bare wall along x, dense: no hold along it, a firm one across it
    wall = torch.stack([torch.linspace(-20, 20, 8001), torch.zeros(8001), torch.zeros(8001)], -1).double()[None]
    same = torch.zeros(1, 1, 1, W.VIEWS * W.SIZE).double()
    with torch.no_grad():
        _, C_, _ = net.compare(0, torch.zeros(1, 1, 3).double(), P[:, :1], (torch.tensor([[[[0., .05, 0.]]]]).double(), same, torch.ones(1, 1, 1, dtype=torch.bool)),
                               (wall, same[0, 0].expand(8001, -1)[None], torch.zeros(1, 8001, 2).double(), torch.ones(1, 8001, dtype=torch.bool), torch.zeros(1).double()))
    assert C_[0, 0, 0, 0, 0] < 5e-3 * C_[0, 0, 0, 1, 1] and full.isfinite().all()


def test_the_filter_is_the_filter():
    """The scan against one step after the other, on winding paths; and that against the best estimate by least squares of all the steps and proofs so far, on paths without turns."""
    torch.manual_seed(1)
    net, T = W.Where().double(), 21
    for straight in (False, True):
        u = torch.cat([torch.randn(3, T, 2) * .3, torch.randn(3, T, 1) * (0 if straight else .4)], -1).double()
        x0, P0 = torch.randn(3, 3).double() * (0 if straight else 1), torch.diag(torch.tensor([.1, .2, 1e-12 if straight else .02])).double().expand(3, 3, 3)
        G = torch.randn(3, T, 3, 2).double()
        C = torch.diag_embed(torch.rand(3, T, 3).double() * torch.tensor([20., 20., 0.])) if straight else G @ G.mT * 5
        b, at = torch.randn(3, T, 3).double() * (torch.tensor([1., 1., 0.]) if straight else 1), W.count(x0, u)[:, 1:] + torch.randn(3, T, 3).double() * (0 if straight else .1)
        with torch.no_grad():
            if straight:
                net.moved[3:] = -20
            got, want = net.follow(x0, P0, u, (b, C, at)), net.walked(x0, P0, u, (b, C, at))
            for g, w in zip(got, want):
                assert (g - w).abs().max() < 1e-7, (straight, (g - w).abs().max())
            along, _ = net.noise(u)
    x, P, z = got[0][0], got[1][0], at[0] + b[0] / torch.diagonal(C[0], dim1=-2, dim2=-1).clamp(min=1e-9)      # (a slope at `at` and a curvature are a sighting at this place)
    for k in (0, 1):
        A, y = np.zeros((T + 1, T + 1)), np.zeros(T + 1)
        A[0, 0] += 1 / float(P0[0, k, k])
        for t in range(T):
            w, d, c = 1 / float(along[0, t]), float(u[0, t, k]), float(C[0, t, k, k])
            A[t, t] += w; A[t + 1, t + 1] += w; A[t, t + 1] -= w; A[t + 1, t] -= w
            y[t] -= w * d; y[t + 1] += w * d
            A[t + 1, t + 1] += c; y[t + 1] += c * float(z[t, k])
        assert abs(np.linalg.solve(A, y)[-1] - float(x[-1, k])) < 1e-6 and abs(np.linalg.inv(A)[-1, -1] - float(P[-1, k, k])) < 1e-6


def test_what_it_practises_on():
    """Rows from before it lost itself lie where they truly are, the true answer is the movement as it was felt, and a stretch without anything made worse starts right."""
    data, _ = W.mazes(["dev"], W.Eye("blank").to(W.DEV))
    torch.manual_seed(2)
    z = W.practise(data, W.Where().to(W.DEV), 64, 512, 8, "exact")
    off = (z["x0"][:, :2] - z["true"][:, 0, :2]).norm(dim=-1)
    assert z["true"].isfinite().all() and z["on"].float().mean() > .9 and (off < 1.).float().mean() > .5
    p = W.lay(z["rel"], z["true"])                                       # at the true places, most of what is seen lies near something it remembers
    near = torch.stack([torch.cdist(p[b].flatten(0, 1), z["m"][b][z["ok"][b]]).amin(-1).median() for b in range(64)])
    assert near.median() < .6, near.median()


def test_what_the_end_reveals_is_carried_back():
    """The smoother is least squares over the whole stretch: every step and every proof at once."""
    torch.manual_seed(3)
    net, T = W.Where(), 7
    u = torch.cat([torch.rand(1, T, 2) * .3, torch.randn(1, T, 1) * .1], -1).double()
    x0, P0 = torch.zeros(1, 3).double(), torch.diag_embed(torch.tensor([[.01, .01, .001]])).double()
    at = W.count(x0, u)[:, 1:]
    L = torch.zeros(1, T, 3, 3).double()
    L[0, 2], L[0, 6] = torch.diag(torch.tensor([50., 5., 20.])), torch.diag(torch.tensor([400., 400., 900.]))
    b = (L @ (torch.randn(1, T, 3).double() * .05)[..., None])[..., 0]
    net = net.double()
    x, P, bx, bP = net.follow(x0, P0, u, (b, L, at))
    y, Q = W.carried_back(x, P, bx, bP, u)
    # least squares over all the errors e_t from `at`, linear as the filter has it
    along, spin = net.noise(u)
    n, H, g = 3 * T, torch.zeros(3 * T, 3 * T).double(), torch.zeros(3 * T).double()
    was = torch.cat([x0[:, None], at[:, :-1]], 1)[0]
    for t in range(T):
        i = slice(3 * t, 3 * t + 3)
        H[i, i] += L[0, t]
        g[i] += b[0, t]
        v, A = W.turn(u[0, t, :2], was[t, 2]), torch.eye(3).double()
        A[0, 2], A[1, 2] = -v[1], v[0]
        D = torch.diag(torch.stack([along[0, t], along[0, t], spin[0, t]]))
        if t == 0:
            H[i, i] += torch.linalg.inv(A @ P0[0] @ A.T + D)
        else:
            D, j = torch.linalg.inv(D), slice(3 * t - 3, 3 * t)
            H[i, i] += D; H[j, j] += A.T @ D @ A; H[i, j] -= D @ A; H[j, i] -= A.T @ D
    e = torch.linalg.solve(H, g).view(T, 3)
    torch.testing.assert_close(y[0], at[0] + e, atol=2e-3, rtol=0)        # (the smoother turns each step by the filtered heading, not by the counted one)
    torch.testing.assert_close(torch.linalg.inv(H).view(T, 3, T, 3)[range(T), :, range(T)], Q[0], atol=2e-4, rtol=.02)
