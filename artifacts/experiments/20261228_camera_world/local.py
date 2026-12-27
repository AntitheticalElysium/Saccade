"""A single camera coordinate system on the three-read maze arm.
The only learned recurrent state below is the existing Mamba. The additional
camera state is the three coordinates of a pose and their covariance.
"""

from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PRE = 8
V = HERE.parent / "20261228_maze_clock"
D = HERE.parent / "20261228_sensed_place"
sys.path[:0] = [str(V), str(D)]
from runtime import M, TR, AS, torch as Lib, configuration, install, FAST, optimized, check, variants  # noqa: E402,F401
from place_ref import C  # noqa: E402
import walk3  # noqa: E402
from before import prior  # noqa: E402
import optics as O  # noqa: E402
from view_model import objective, Range  # noqa: E402
from data_view import retina  # noqa: E402


def filtered(module, x0, P0, step, at, proof, more, first, fast, internal=None):
    # "at" is a fixed linearization path. Never differentiate through the
    # sampled motion instrument or the discrete surface correspondence.
    u = step.detach()
    st = at.detach()
    b, L = proof
    a, t = module.noise(u)
    q = torch.stack((a, a, t), -1) + torch.cat([more[..., :1], more], -1)
    last = torch.cat([x0[:, None], st[:, :-1]], 1)
    A, travel = walk3.coefficients(u, last)
    shift = last + travel - st
    A = A.masked_fill(first[..., None, None], 0.0)
    shift = shift.masked_fill(first[..., None], 0.0)
    q = torch.where(first[..., None], module.origin_variance, q)
    if fast:
        e, P, m, v = walk3.Filter.apply(A, shift, q, b, L, P0)
        if internal is not None:
            internal.extend(((st + m).detach(), v.detach()))
        return st + e, P
    # Explicit reference on small batches. Symmetrize both matrices before use.
    e, P = torch.zeros_like(x0), P0
    out = []
    for j in range(step.shape[1]):
        A1 = A[:, j]
        mu = (A1 @ e[..., None])[..., 0] + shift[:, j]
        cov = A1 @ P @ A1.mT + torch.diag_embed(q[:, j])
        cov = (cov + cov.mT) * 0.5
        P = torch.linalg.solve(torch.eye(3, device=u.device) + cov @ L[:, j], cov)
        P = (P + P.mT) * 0.5
        e = mu + (P @ (b[:, j] - (L[:, j] @ mu[..., None])[..., 0])[..., None])[..., 0]
        out.append((e, P, mu.detach(), cov.detach()))
    errors, v, point, prior_P = map(lambda g: torch.stack(g, 1), zip(*out))
    if internal is not None:
        internal.extend((st + point, prior_P))
    return st + errors, v


def count(x0, u, first):
    # Body-frame integration restarted at every physical reset. Samples on
    # the reset frame have zero input displacement, regardless of tape.
    a = x0[:, 2:].double() + u[..., 2].double().cumsum(1)
    prior = torch.arange(1, u.shape[1] + 1, device=u.device) * first
    origin = prior.cummax(1).values

    def reset(x):
        return x - F.pad(x, (1, 0)).gather(1, origin)

    angle = reset(a).to(u.dtype)
    disp = O.rot(u[..., :2], angle - u[..., 2])
    xy = x0[:, None, :2].double() + disp.double().cumsum(1)
    return torch.stack([reset(xy[..., 0]), reset(xy[..., 1]), angle], -1).to(u.dtype)


def root(n, device):
    mu = torch.zeros(n, 3, device=device)
    P = torch.diag_embed(mu.new_tensor([0.0004, 0.0004, 0.00001]).expand(n, 3)).clone()
    return mu, P


class Camera(C.Where):
    """Keep the two geometric questions. Mamba is the judge on each round."""

    def __init__(self, width=256):
        super().__init__()
        del self.view, self.state, self.hear, self.say
        self.listen = nn.ModuleList(nn.Linear(27, width, bias=False) for _ in range(3))
        self.trust = nn.ModuleList(nn.Linear(width, 4) for _ in range(3))
        self.message = nn.ModuleList(nn.Linear(6, width, bias=False) for _ in range(3))
        for layer in [*self.listen, *self.message]:
            nn.init.normal_(layer.weight, std=0.003)
        for layer in self.trust:
            nn.init.zeros_(layer.bias)
            nn.init.normal_(layer.weight, std=0.001)
        self.register_buffer("origin_variance", torch.tensor([0.0004, 0.0004, 0.00001]), persistent=False)
        self.register_buffer("units", torch.tensor([1.0, 0.05]), persistent=False)
        self.dnn = Range()

    def observe(self, frames, first, valid, u):
        assert frames.shape[-1] == 3
        raw = retina(frames[:, PRE - 1 :]).float() / 255
        n, t = raw.shape[:2]
        a = self.dnn(raw.flatten(0, 1)).reshape(n, t, 27, 27)
        v = (~first[:, PRE:]) & valid[:, PRE:] & valid[:, PRE - 1 : -1]
        i, j = raw[:, :-1], raw[:, 1:]
        target = torch.stack([i, j], 2)
        depth = torch.stack([a[:, :-1], a[:, 1:]], 2)
        if v.any():
            opt = objective(target[v], depth[v].flatten(0, 1), u[v])[0]
        else:
            opt = a.sum() * 0.0
        samples = a[:, 1:, 1::3, 1::3].detach().flatten(2)
        return samples, opt

    def zero_proof(self, x0, P0, u, first, fast=True):
        s = count(x0, u, first)
        cov = u.new_zeros(*u.shape, 3)
        zeros = torch.zeros_like(u)
        return filtered(self, x0, P0, u, s, (zeros, cov), zeros[..., :2], first, fast)

    def update(self, k, sub, x0, P0, u, first, state, visible, past, fast):
        x, P = state
        b, C0, tell = self.compare(k, x.detach(), P.detach(), visible, past)
        size = (
            torch.stack([0.5 * (P[..., 0, 0] + P[..., 1, 1]), P[..., 2, 2]], -1)
            .detach()
            .clamp(min=1.0e-12)
            .log()
            * 0.25
        )
        context = torch.cat([tell.flatten(2), u, size], -1)
        hearing = self.listen[k](context)
        answer = self.trust[k](F.layer_norm(sub + hearing, (256,)))
        # Two visual reliabilities. The remaining outputs describe extra
        # uncertainty after seeing this view and must stay out of the forecast.
        trust = (answer[..., :2] - 3).sigmoid()
        more = F.softplus(answer[..., 2:] - 5).square() * self.units
        b = (trust[..., None] * b).sum(2)
        C0 = (trust[..., None, None] * C0).sum(2)
        self.linearization = []
        place, v = filtered(self, x0, P0, u, x, (b, C0), more, first, fast, self.linearization)
        old = torch.cat([x0[:, None], place[:, :-1]], 1)
        prev = torch.cat([P0[:, None], v[:, :-1]], 1)
        mu, noise = prior(self, old, prev, u, first)
        off = place - mu
        reply = torch.cat(
            [
                O.rot(off[..., :2], -mu[..., 2]),
                off[..., 2:],
                v.diagonal(dim1=-2, dim2=-1).clamp(min=1.0e-10).log() * 0.25,
            ],
            -1,
        )
        return hearing + self.message[k](reply), (place, v), (mu, noise, trust, more)


def chunk_map(c):
    # Sensor adapter for the staged maze. Do not take a position or depth
    # out of the simulator's rendering packet, even as an input to a target.
    return {k: v for k, v in c.items() if k not in ("position", "frames")} | {
        "frames": c["frames"][..., :3].copy()
    }
