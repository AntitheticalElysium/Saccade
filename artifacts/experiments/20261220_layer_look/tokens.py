"""One-way side tokens. No task loss reaches frozen physical K/V. Live and replay use the same per-layer step."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from tape import GR


class Read(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, 256, bias=False)
        self.qn = nn.RMSNorm(64)
        self.out = nn.Linear(256, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def ask(self, z):
        return self.qn(self.query(self.norm(z)).view(-1, 4, 1, 64))

    def forward(self, z, kv, world_q=None):
        q = self.ask(z)
        key, value = kv.float().unbind(1)
        if world_q is None:
            a = F.scaled_dot_product_attention(q, key, value)
        else:
            # Literal physical and look tokens, all physical rows blind to the additional read-only token.
            q0 = torch.cat([world_q, q], 2)
            k0 = torch.cat([key, torch.zeros_like(q)], 2)
            v0 = torch.cat([value, torch.zeros_like(q)], 2)
            mask = torch.ones((q0.size(2), k0.size(2)), dtype=torch.bool)
            mask[:, -1] = False
            full = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=mask)
            torch.testing.assert_close(
                full[:, :, :-1], F.scaled_dot_product_attention(world_q, key, value), rtol=1e-4, atol=1e-5
            )
            a = full[:, :, -1:]
        z = z + self.out(a.flatten(1)) / 4
        return z + self.ff(z) / 4


class Stream(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.first = nn.Parameter(torch.randn(width) * 0.02)
        self.blocks = nn.ModuleList([Read(width) for _ in range(8)])
        self.end = nn.LayerNorm(width)

    def forward(self, kv, mode="layer", seed=None):
        z = self.first.expand(len(kv), -1)
        if seed is not None:
            z = z + seed
        for j, layer in enumerate(self.blocks):
            if mode == "last":
                which = 7
            elif mode == "reverse":
                which = 6 - j if j < 7 else 7
            else:
                which = j
            z = layer(z, kv[:, which])
        return self.end(z)


class Eye(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.base = GR.LookHead(512)
        self.mode = mode
        if mode != "plain":
            self.token = Stream()
            self.out = nn.Linear(48, 48, bias=False)
            nn.init.zeros_(self.out.weight)
            if mode in ("intent", "dummy", "control"):
                self.plan = nn.Linear(17, 48, bias=False)

    def finish(self, x, code):
        h = self.base.stem(x)
        w = (h @ self.base.query / math.sqrt(48)).softmax(-1)
        scene = (w[..., None] * h).sum(-2)
        if code is not None:
            scene = scene + self.out(code)
        return self.base.head(torch.cat([h, scene[:, None].expand_as(h)], -1))

    def forward(self, x, kv=None, plan=None, mode=None):
        mode = mode or self.mode
        if mode == "plain":
            return self.base(x)
        seed = None
        if hasattr(self, "plan"):
            # Only a detached pre-observation motor proposal, never the action target.
            seed = self.plan(plan.detach())
        return self.finish(x, self.token(kv, mode, seed))
