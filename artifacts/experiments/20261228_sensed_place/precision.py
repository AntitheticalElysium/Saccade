"""Allow the movement *variance*, rather than the content of the judge, to respond to the cue."""

import torch
from torch import nn
from combined import C
from cue import Innovation


class Conditional(C.Where):
    def __init__(self, amount=None):
        super().__init__()
        self.amount = amount
        if amount is None:
            with torch.random.fork_rng(devices=[]):
                self.reliability = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 2))
            nn.init.zeros_(self.reliability[-1].weight)
            nn.init.zeros_(self.reliability[-1].bias)
            self.register_buffer("norm", torch.ones(3))
            self.register_buffer("scale", torch.tensor(1.0))
        self.expectation = None

    difference = Innovation.difference
    fit = Innovation.fit

    def sense(self, u, forecast):
        diff = self.difference(u, forecast) / self.norm
        err = diff.abs().log1p()
        # Every prediction sees only the reported steps and the commanded
        # movements available up to then. Means restart with each teaching block.
        ago = torch.arange(1, 1 + len(err[0]), device=u.device)[None, :, None]
        cues = torch.cat([err * diff.sign(), err, err.cumsum(1) / ago], -1)
        self.stepscale = (5 * (self.reliability(cues) / 5).tanh()).exp()
        self.expectation = forecast

    def end(self):
        self.expectation = None
        if hasattr(self, "stepscale"):
            del self.stepscale

    def multiplier(self, u):
        if self.amount is not None:
            return u.new_full((*u.shape[:2], 2), self.amount)
        if self.expectation is None:
            return None
        assert u.shape == self.expectation.shape
        return self.stepscale

    def noise(self, u):
        a, s = super().noise(u)
        power = self.multiplier(u)
        if power is None:
            return a, s
        return a * power[..., 0], s * power[..., 1]

    def follow(self, x0, P0, u, proof=None, more=None):
        if more is not None:
            x = self.multiplier(u)
            if x is not None:
                more = more * x
        return super().follow(x0, P0, u, proof, more)


def model(name, data=None):
    if name.startswith("q"):
        return Conditional(10.0 ** -int(name[1:]))
    if name == "variance":
        net = Conditional()
        if data is not None:
            net.fit(data["cue"].cpu(), data["pose"].cpu())
        return net
    raise ValueError(name)
