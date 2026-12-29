"""A causal interpretation of an unchanged archive. No teacher, performance labels or simulator in this file."""

from dataclasses import dataclass
import math, json
from base29 import HERE, torch
from torch import nn
from torch.nn import functional as F

BANDS = 12
WIDTH = 2 * BANDS


def rot(x, th):
    u, v = x.unbind(-1)
    c, s = th.cos(), th.sin()
    return torch.stack([u * c - v * s, u * s + v * c], -1)


def clock(index):
    # No fitted period or future endpoint. Any reference date is a change of basis.
    freq = (
        2
        * math.pi
        / torch.logspace(
            math.log10(16.0), math.log10(4096.0), BANDS, dtype=torch.float32, device=index.device
        )
    )
    a = index.float()[..., None] * freq
    return torch.cat([a.cos(), a.sin()], -1) * (2 * BANDS) ** -0.5


def explicit(old, k, z, a):
    history = []
    for i in range(k.shape[1]):
        q = k[:, i]
        delta = (z[:, i] - a[:, i, :, None] * (q @ old.mT)).mT @ q
        old = old + delta
        history.append(old)
    return torch.stack(history, 1)


def blocked(old, k, z, a):
    # Contributions r_i = z_i - a_i K_i (H_0 + sum_{j<i} r_j K_j^T)^T .
    # Thus a block lower triangular solve gives all r, with no within-step reading.
    b, t, n, d = k.shape
    keys = k.flatten(1, 2)
    x = z.flatten(1, 2)
    coeff = a.reshape(b, -1, 1)
    i = torch.arange(t * n, device=k.device) // n
    lower = coeff * (keys @ keys.mT) * (i[:, None] > i[None, :])
    r = torch.linalg.solve_triangular(lower, x - coeff * (keys @ old.mT), upper=False, unitriangular=True)
    increments = r.reshape(b, t, n, 2).mT @ k
    return old[:, None] + increments.cumsum(1)


@dataclass
class Carry:
    # Prior for the next question plus P preceding estimates for the temporal overlap.
    h: torch.Tensor
    # Path prefix up to and including each observation.
    path: torch.Tensor


def initial(batch, device, prefix=8):
    return Carry(
        torch.zeros(batch, prefix + 1, 2, WIDTH, device=device), torch.zeros(batch, 0, device=device)
    )


@dataclass
class Update:
    h: torch.Tensor
    path: torch.Tensor
    start: int
    z: torch.Tensor
    gain: torch.Tensor
    risk: torch.Tensor

    def after(self):
        n = self.start
        return Carry(self.h[:, -n - 1 :].detach(), self.path.detach())

    def prior(self):
        return self.h[:, self.start : -1]

    def query(self):
        # A query contains t, estimated movement into t and posterior information through t-1.
        prefix = self.start
        device = self.h.device
        count = self.path.shape[1]
        t = torch.arange(count - self.h.shape[1] + 1, count, device=device)
        idx = t.clamp_min(0)
        dates = clock(torch.arange(count, device=device))
        shift = self.h[:, :-1] @ dates.T
        shift = shift - (self.h[:, :-1] * dates[idx][None, :, None]).sum(-1, keepdim=True)
        var = self.path[:, (idx - 1).clamp_min(0), None] - self.path[:, None, :]
        var = var.clamp_min(0) + 1e-4
        shift = F.pad(shift.transpose(-1, -2), (0, 0, prefix, 0))
        var = F.pad(var, (prefix, 0), value=1.0)
        return shift.flatten(0, 1).contiguous(), var.flatten(0, 1).contiguous()


class Estimate(nn.Module):
    def __init__(self, mode, stats=None):
        super().__init__()
        if stats is None:
            stats = json.loads((HERE / "stats.json").read_text())["tables"]
        for name, v in stats.items():
            self.register_buffer(name + "_norm", torch.as_tensor(v, dtype=torch.float32))
        assert mode in ("active", "local", "direct")
        self.mode = mode
        self.compare = nn.Sequential(nn.Linear(89, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(30, 32), nn.SiLU())
        self.listen = nn.Linear(64, 256, bias=False)
        self.hint = nn.Linear(256, 32, bias=False)
        self.change = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3))
        self.mass = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.express = nn.Linear(256, 2 * WIDTH)
        with torch.no_grad():
            # Same starting field and path scale, no inherited alignment teacher.
            self.listen.weight.zero_()
            self.change[-1].weight[:2].zero_()
            self.change[-1].bias[:2].zero_()
            self.change[-1].bias[2].fill_(-1.0)
            self.mass[-1].weight.zero_()
            self.mass[-1].bias.fill_(-1.0)
            self.express.weight.zero_()
            self.express.bias.zero_()

    def encode(self, data, t):
        pair, local, old = data["pairs"].float(), data["body"].float(), data["selected"].long()
        times = t + torch.arange(local.shape[1], device=local.device)
        valid = old < times[None, :, None]

        def unit(x, s):
            return ((x - s[0]) / s[1]).clamp(-6, 6)

        vision = self.compare(unit(pair, self.pairs_norm)) * valid[..., None]
        step = self.body(unit(local, self.body_norm))
        token = self.listen(torch.cat([vision.mean(2), step], -1))
        return vision, step, valid, token

    def predict(self, carry, data, sense, hidden, *, deny=False, operation=blocked):
        vision, step, valid, _ = sense
        h = F.layer_norm(hidden.float(), (256,))
        if self.mode == "local" or deny:
            h = torch.zeros_like(h)
        hint = self.hint(h)
        sv = step if self.mode != "direct" else torch.zeros_like(step)
        raw = self.mass(torch.cat([sv, hint], -1)).squeeze(-1)
        risk = torch.exp(-7 + 7 * torch.tanh(raw / 7))
        b, t = step.shape[:2]
        start = carry.path.shape[1]
        times = start + torch.arange(t, device=h.device)
        path = (
            torch.cat([carry.path, risk], 1).cumsum(1)
            if not start
            else torch.cat([carry.path, carry.path[:, -1:] + risk.cumsum(1)], 1)
        )
        p = data["pose"].float()
        if self.mode == "direct":
            # Predict a spatial basis in the arriving observer's coordinates.
            v = self.express(h).unflatten(-1, (WIDTH, 2))
            H = rot(v, p[..., 2:]).mT
            z = v
            gain = torch.zeros_like(risk)
        else:
            a = self.change(
                torch.cat(
                    [vision, step[:, :, None].expand_as(vision), hint[:, :, None].expand_as(vision)], -1
                )
            )
            d = clock(data["selected"]) - clock(times)[None, :, None]
            gain = 0.5 * a[..., 2].sigmoid() * valid
            z = rot(a[..., :2].tanh(), p[..., 2:]) * gain[..., None] * 2
            H = operation(carry.h[:, -1], d, z, gain)
        return Update(torch.cat([carry.h, H], 1), path, carry.h.shape[1] - 1, z, gain, risk)


def movement(update, pose, teacher):
    """Only this scoring function sees the reliable relative-motion teacher.
    Reduce all earlier dates before taking means over independent questions.
    """
    b, n, _ = pose.shape
    m = update.prior().shape[1]
    assert update.path.shape == (b, n)
    time = torch.arange(n - m, n, device=pose.device)
    earlier = torch.arange(n, device=pose.device)
    shift, var = update.query()
    disp = shift.unflatten(0, (b, -1))[:, -m:, -n:]
    var = var.unflatten(0, (b, -1))[:, -m:, -n:]
    c = teacher
    actual = rot(c[:, None, :, :2] - c[:, time, None, :2], pose[:, time, None, 2] - c[:, time, None, 2])
    raw = pose[:, None, :, :2] - pose[:, time, None, :2]
    target = (actual - raw).detach()
    valid = earlier[None] <= time[:, None] - 5

    # Isotropic bivariate Student with four degrees of freedom. Constant omitted.
    def score(err):
        mse = err.square().sum(-1)
        term = var.log() + 3 * torch.log1p(mse / (4.0 * var))
        return (term * valid).sum(-1) / valid.sum(-1).clamp_min(1)

    return score(disp - target).mean(), disp, target, var, valid
