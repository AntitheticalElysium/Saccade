"""Control numerical scale, output coding, address, contribution of a private correction, and timing."""

import study as S
from study import torch, DEV, setup, guard, F, M, nn, cache, Read, weights, np, math
import sys
import bridge


class Codes(Read):
    def __init__(self, tag):
        super().__init__(tag)
        if "table" in self.parts:
            self.table = nn.Embedding(256, 256)
            with torch.no_grad():
                self.table.weight.copy_(torch.eye(256))
        if "standard" in self.parts:
            self.register_buffer("mu", torch.zeros(2))
            self.register_buffer("sd", torch.ones(2))
            self.register_buffer("init", torch.tensor(False))

    @torch.no_grad()
    def start(self, m, d, ids):
        # One training calibration on actual *event* observations, never on a held-out world.
        if "standard" in self.parts and not bool(self.init):
            assert self.training and d.lo == 28
            pair = torch.stack([M.SYMLOG(d.r), d.dead.float()], -1)
            total = pair.cumsum(1)
            j = torch.arange(5000, device=DEV).expand(d.n, -1)
            last = torch.where(d.first, j, 0).cummax(1).values
            lim = torch.maximum(last, j - 5)
            means = (
                total.gather(1, (lim - 1).clamp_min(0)[..., None].expand_as(pair))
                / lim.clamp_min(1)[..., None]
            )
            sd, mu = torch.std_mean(means[lim > 0], dim=0)
            self.mu.copy_(mu)
            self.sd.copy_(sd.clamp_min(0.00001))
            self.init.fill_(True)
            print("TRAIN calibration", self.mu, self.sd, flush=True)

    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        flags = self.parts
        h = self.n(x[:, :, 0])
        q = self.query(h).softmax(2)
        k = self.key(self.n(x[:, :, 1])).softmax(2)
        # The support comes from the model's own reward code, never a list of game events.
        r = M.SYMLOG(reward)
        edges = m.outcome.edges
        z = ((r - edges[0]) / (edges[-1] - edges[0])).clamp(0, 1)
        if "standard" in flags:
            v = torch.stack([(1 + r) / 4, (1 - r) / 4, dead.float() / 2, (~dead).float() / 2], 2)
        elif "coarse" in flags:
            v = F.one_hot(y // 16, 16).float()
        elif "continuous" in flags:
            d = z[:, :, None] * 256 - torch.arange(256, device=DEV) - 0.5
            v = (-d.square() / 32).softmax(2)
        elif "wave" in flags:
            arg = z[:, :, None] * math.pi * torch.arange(1, 65, device=DEV)
            a, b = arg.sin(), arg.cos()
            v = torch.cat([1 + a, 1 - a, 1 + b, 1 - b], 2) / 256
        elif "table" in flags:
            v = F.one_hot(y, 256).float()
        else:
            raise ValueError(self.tag)
        if mode == "deny":
            res = torch.zeros_like(v)
            carry = None
        else:
            res, carry = weights(q, k, v, first, state, mode)
        any_ = res.sum(2, keepdim=True) > 0
        if "standard" in flags:
            p = torch.stack([2 * (res[:, :, 0] - res[:, :, 1]), 2 * res[:, :, 2]], 2)
            code = ((p - self.mu) / self.sd * any_).repeat(1, 1, 128)
        elif "coarse" in flags:
            code = (4 * ((res + 1.0e-9).sqrt() - math.sqrt(1.0e-9))).repeat(1, 1, 16)
        elif "table" in flags:
            code = 16 * (res @ self.table.weight)
        elif "wave" in flags:
            code = math.sqrt(2) * (256 * res - any_.float())
        else:
            code = 16 * ((res + 1.0e-9).sqrt() - math.sqrt(1.0e-9))
        msg = self.read(torch.cat([h, code], 2))
        if "silent" in flags:
            msg = msg - self.read(torch.cat([h, code * 0], 2))
        return 0, msg, carry


factory = S.getnet


def make(tag):
    if tag.startswith("code+"):
        return Codes(tag)
    return factory(tag)


S.getnet = make
if __name__ == "__main__":
    setup()
    bridge.fits(sys.argv[1:])
