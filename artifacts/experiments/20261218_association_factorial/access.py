"""Two switches on the same content based access to time-ordered two-strip observations."""

import torch
import math
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
ARMS = ["I1", "I2", "K1", "K2"]
SEEDS = [1801, 1802, 1803]
N = 4
W = 21 * 16
D = 128


def dataset(split):
    a = []
    for i in range(3, 7) if split == "test" else range(3):
        with np.load(RUN / f"features{i}.npz") as data:
            sel = (
                np.ones(len(data["rows"]), bool)
                if split == "test"
                else (data["rows"][:, 0] >= 112) == (split == "valid")
            )
            a.append({k: data[k][sel] for k in data.files})
    out = {k: np.concatenate([z[k] for z in a]) for k in a[0]}
    out["world"] = out["group"] * 128 + out["rows"][:, 0]
    return out


def load_features(data, device="cuda"):
    return (
        torch.as_tensor(data["sensory"], device=device).flatten(-2),
        torch.as_tensor(data["rows"][:, 3] > data["rows"][:, 2], device=device),
    )


def rows(x, repeat):
    # One exposure per record. Entries have no world ID or relative slot in the memory table.
    return (
        x[:, :, :6:2].float(),
        x[:, :, 1:6:2].float(),
        torch.stack([torch.ones_like(repeat), torch.ones_like(repeat), repeat], 2),
    )


class Access(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.feedback = arm[1] == "2"
        self.bind = arm[0] == "K"
        self.proj = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, D, bias=False), nn.LayerNorm(D))
        self.log_scales = nn.Parameter(torch.full((3,), math.log(9.0)))
        self.null = nn.Parameter(torch.full((3,), 1.5))
        # Direct or two displacements, with a retrospective or current reference time.
        self.bias = nn.Parameter(torch.zeros(2, 2, 3))
        self.gates = nn.Parameter(torch.zeros(2, 3))
        self.out = nn.Parameter(torch.zeros(2))
        self.earlier = nn.Parameter(torch.zeros(3))
        self.hist = nn.Linear(D, D, bias=False)
        self.refine = nn.Linear(D, D, bias=False)
        self.parallel = nn.Linear(D, D, bias=False)
        for x in (self.hist, self.refine, self.parallel):
            nn.init.eye_(x.weight)

    def feature(self, x):
        return F.normalize(self.proj(x), dim=-1)

    def score(self, k, mask, stage):
        r = k.masked_fill(~mask, -torch.inf)
        return torch.cat([r, self.null[stage].expand(*r.shape[:-1], 1)], -1).softmax(-1)[..., :-1]

    def forward(
        self,
        mem,
        query,
        request,
        order=None,
        exchange=None,
        deny_first=None,
        deny_second=None,
        cut_keys=False,
        cut_refine=False,
        return_info=False,
    ):
        # [batch, contexts, periods, features]. order only changes the physical order in memory.
        local_left, r, avail = mem
        b, n = local_left.shape[:2]
        time = torch.arange(3, device=local_left.device).repeat(n)
        left = local_left.flatten(1, 2)
        right = r.flatten(1, 2)
        alive = avail.flatten(1, 2)
        enc = self.feature(torch.cat([left, right, query], 1))
        kl, kr, q = enc.split([n * 3, n * 3, query.shape[1]], 1)
        # Access at encoding: local content asks about older outcomes. Nothing from a later row is eligible.
        scales = self.log_scales.exp().clamp(max=50)
        if self.bind and not cut_keys:
            valid = (time[None, :] < time[:, None])[None] & alive[:, None, :]
        else:
            valid = torch.eye(n * 3, device=local_left.device, dtype=torch.bool)[None] & alive[:, None, :]
        back = self.score((kl @ kr.transpose(1, 2)) * scales[0], valid, 0)
        # Fallback is the observation's local representation. No facts are overwritten.
        lookup = back @ kl + (1 - back.sum(-1, keepdim=True)) * kl
        hist = F.normalize(self.hist(lookup), dim=-1)
        if exchange is not None:
            hist = hist.gather(1, exchange[..., None].expand_as(hist))
        if order is None:
            order = torch.arange(n * 3, device=local_left.device)[None].expand(b, -1)

        def reorder(z):
            return z.gather(1, order[..., None].expand_as(z))

        mask = alive.gather(1, order)[:, None, :]
        keys = reorder(kl)
        derived = reorder(hist)
        values = reorder(kr)
        g = self.gates[request % 2].sigmoid()
        tb = self.bias[request % 2] + (request >= 2)[:, :, None, None] * self.earlier
        age = time[order]

        def attend(ask, ix, deny):
            # Content similarity, address context and age all use the same candidates.
            w = g[:, :, ix, None]
            logits = (1 - w) * (ask @ keys.transpose(1, 2)) + w * (ask @ derived.transpose(1, 2))
            logits = logits * scales[ix + 1] + tb[:, :, ix].gather(
                2, age[:, None, :].expand(-1, ask.size(1), -1)
            )
            ok = mask
            if deny is not None:
                ok = ok & ~deny.gather(2, order[:, None, :].expand(-1, ask.size(1), -1))
            return self.score(logits, ok, ix + 1)

        first = attend(q, 0, deny_first)
        first_value = first @ values
        # Single-stage control substitutes local processing. Neither request sees an answer label.
        recalled = first_value if self.feedback and not cut_refine else q
        h = g[:, :, 2, None]
        ask2 = F.normalize((1 - h) * self.parallel(q) + h * self.refine(recalled), dim=-1)
        second = attend(ask2, 1, deny_second)
        blend = self.out[request % 2].sigmoid()[..., None]
        att = (1 - blend) * first + blend * second
        w = att.scatter(2, order[:, None, :].expand_as(att), att)
        pred = w @ right
        if not return_info:
            return pred
        return (
            pred,
            w,
            first.scatter(2, order[:, None, :].expand_as(first), first),
            second.scatter(2, order[:, None, :].expand_as(second), second),
            back,
        )


def get(arm, seed, device="cuda"):
    m = Access(arm).to(device)
    m.load_state_dict(torch.load(RUN / f"{arm}_{seed}.pt", map_location=device, weights_only=True)["state"])
    return m.requires_grad_(False).eval()
