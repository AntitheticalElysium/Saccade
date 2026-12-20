"""Control the same body with the canonical endpoint query plus a possible intent."""

import math, gc, fit
from tape import SEEDS, GR, torch
from torch import nn


class Endpoint(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.base = GR.LookHead(512)
        self.plan = nn.Linear(17, 48, bias=False)
        nn.init.zeros_(self.plan.weight)

    def forward(self, x, kv, plan, mode=None):
        h = self.base.stem(x)
        change = self.plan(plan.detach()) if mode != "plain" else torch.zeros_like(h[:, 0])
        q = self.base.query[None] + change
        w = ((h * q[:, None]).sum(2) / math.sqrt(48)).softmax(1)
        scene = (h * w[..., None]).sum(1)
        return self.base.head(torch.cat([h, scene[:, None].expand_as(h)], 2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    fit.Eye = Endpoint
    for seed in SEEDS:
        for mode in ["end_intent", "end_control"]:
            fit.fit(mode, seed)
            gc.collect()
