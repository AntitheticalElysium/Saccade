"""Feed the existing judge a prediction error derived from the current action record.
No information about the reliability of a stream or which intervention was applied.
"""

from types import ModuleType
import torch
from torch import nn
from combined import C, pinned
from teach import getrows


def sample():
    new = ModuleType("innovation")
    new.__file__ = C.__file__
    signature = "return dict(x0=start, P0=P0, u=felt, rel=pick"
    src = pinned.decode()
    assert src.count(signature) == 1
    src = src.replace(signature, 'return dict(cue=data["cue"][ii,at], x0=start, P0=P0, u=felt, rel=pick')
    exec(compile(src, "<motion cue>", "exec"), new.__dict__)
    new.DEV = C.DEV
    return new.practise


class Innovation(nn.Module):
    def __init__(self, port):
        super().__init__()
        self.port = port
        self.weight = nn.Parameter(torch.zeros(port.out_features, 6))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("norm", torch.ones(3))

    def fit(self, prior, obs):
        # Scale and whitening belong to the *training* environment only.
        p = prior[..., 1:, :].double()
        u = C.steps(obs.double())
        self.scale.fill_(((u[..., :2] * p[..., :2]).sum() / p[..., :2].square().sum()).float())
        err = self.difference(u, p)
        self.norm.copy_(err.square().mean((0, 1)).sqrt().clamp(min=1.0e-6))

    def difference(self, u, x):
        d = u[..., :2] - x[..., :2] * self.scale
        theta = u[..., 2:] - x[..., 2:]
        return torch.cat([d, theta], -1)

    def forward(self, x):
        # Last five numbers in the evidence report are u, log uncertainty.
        diff = self.difference(x[..., -5:-2], self.expectation) / self.norm
        z = torch.log1p(diff.abs())
        return self.port(x) + nn.functional.linear(torch.cat([z, z * diff.sign()], -1), self.weight)


def model(data=None):
    w = C.Where()
    w.hear = Innovation(w.hear)
    if data is not None:
        w.hear.fit(data["cue"].cpu(), data["pose"].cpu())
    return w


def commands(shards):
    return getrows(shards, "walkprior").float()


def for_test(panel, index):
    subset = panel[index]
    pieces = sorted(set(int(a) for a, b in subset))
    return commands(pieces)[[pieces.index(a) * 24 + b for a, b in subset]]
