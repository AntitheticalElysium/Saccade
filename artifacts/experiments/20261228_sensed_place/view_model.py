"""Local camera learning by comparing two real views. No location, depth, semantic or reward target."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from optics import warp, inverse, rays


class Range(nn.Module):
    """A contextual range read on 9 by 9 cells. Camera ray coordinates carry no scene information."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, stride=3)
        self.register_buffer("ray", rays(9, "cpu")[None])
        self.fit = nn.Sequential(
            nn.Conv2d(35, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 9, 1),
        )
        nn.init.normal_(self.fit[-1].weight, std=0.01)
        nn.init.zeros_(self.fit[-1].bias)

    def forward(self, frames):
        # Inputs are quantized in data_view.retina, rescaled once here.
        h = F.silu(self.stem(frames * 2 - 1))
        d = self.fit(torch.cat([h, self.ray.expand(len(h), -1, -1, -1)], 1))
        ell = F.pixel_shuffle(d, 3).squeeze(1)
        return torch.exp(math.log(3.0) + 3.0 * torch.tanh(ell / 3.0))


class Step(nn.Module):
    """Either a short command history or a comparison of two observed views, or both."""

    def __init__(self, mode):
        super().__init__()
        self.rgb = mode in ("video", "both")
        self.cmd = mode in ("action", "both")
        count = self.rgb * 17 * 9 + self.cmd * 6 * 8
        self.out = nn.Sequential(
            nn.Linear(count, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3)
        )
        nn.init.normal_(self.out[-1].weight, std=0.01)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, previous=None, current=None, actions=None, mask=None):
        codes = []
        if self.rgb:

            def contrast(rgb):
                g = rgb.mean(1)
                mu = g.mean((-1, -2), keepdim=True)
                return (g - mu) / (g.std((-1, -2), keepdim=True) + 0.03)

            x = contrast(previous)
            y = contrast(current)
            # Horizontal displacement profile in 9 sectors. Body twist is around gravity.
            z = F.pad(x, (8, 8, 0, 0), mode="replicate").unfold(-1, 17, 1)
            cost = (z - y[..., None]).abs().reshape(len(z), 3, 9, 3, 9, 17).mean((2, 4))
            codes.append((cost - cost.mean(-1, keepdim=True)).flatten(1) * 3)
        if self.cmd:
            # The missing command at a reset is a vector of zeros.
            codes.append(
                ((actions[..., None] == torch.arange(6, device=actions.device)).float() * 2).flatten(1)
            )
        if mask is not None:
            assert self.rgb and self.cmd
            codes = [v * mask[:, i, None].to(v) for i, v in enumerate(codes)]
        u = self.out(torch.cat(codes, 1))
        return u * u.new_tensor([0.5, 0.25, 0.4])


class Local(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.distance = Range()
        if mode in ("video", "action", "both"):
            self.step = Step(mode)
        else:
            assert mode in ("instrument", "noisy")
            self.step = None

    def pair(self, prev, current, cmd=None, obs=None):
        if self.step is None:
            assert obs is not None
            return obs
        return self.step(prev, current, cmd)


def error(a, b, valid):
    # Robust photometric agreement. Invalid locations are excluded separately per example.
    r = (a - b).abs().mean(1)
    denom = valid.sum((-1, -2)).clamp(min=1)
    return ((r + 0.025).log() * valid).sum((-1, -2)) / denom


def smooth(im, d):
    log_distance = d.log()

    def one(dim):
        z = log_distance.diff(dim=dim).abs()
        w = torch.exp(-im.diff(dim=dim).abs().mean(1) * 8.0)
        return (z * w).mean()

    return one(-1) + one(-2)


def objective(x, d, u, smoothness=0.035):
    """x: [B,2,3,27,27]. u maps coordinates of the second camera into the first."""
    a = x.flatten(0, 1)
    b = x.flip(1).flatten(0, 1)
    du = torch.stack([inverse(u), u], 1).flatten(0, 1)
    pred, valid = warp(b, d, du)
    photo = error(a, pred, valid)
    return photo.mean() + smoothness * smooth(a, d), torch.stack(
        [photo.detach().mean(), valid.float().mean(), d.detach().mean()]
    )


def command_order(a):
    return F.pad(a, (7, 0), value=-1).unfold(-1, 8, 1)


def fitstep(m, x, act=None, obs=None):
    d = m.distance(x.flatten(0, 1))
    u = m.pair(x[:, 0], x[:, 1], act, obs)
    return objective(x, d, u)


def noisy_instrument(u, seed):
    # The real corpus has exact short steps. Corrupt for a declared sensor robustness check.
    rng = torch.Generator("cpu").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=rng)

    shift = 1 + 0.05 * rnd(len(u), 1, 1)
    v = u.clone()
    v[..., :2] = v[..., :2] * shift + 0.05 * u[..., :2].norm(dim=-1, keepdim=True) * rnd(*u[..., :2].shape)
    v[..., 2] += math.radians(5.0) * u[..., :2].norm(dim=-1).sqrt() * rnd(*u[..., 2].shape) / 10
    return v
