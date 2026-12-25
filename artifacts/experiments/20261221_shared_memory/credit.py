"""Rebuild projected prior writes with or without training credit. Factual events never change."""

import study as S
from study import Read, np, torch, F, DEV, cache, math, setup, sys
import bridge, codes


class Rebuild(Read):
    def start(self, m, d, idx):
        self.step = 0
        self.life = d.l[idx]
        self.history = d.h[idx].to(DEV, dtype=torch.float32)

    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        n = self.step
        self.step += x.size(1)
        if n and self.training:
            assert mode == "intact" and n > 5
            with torch.set_grad_enabled("credit" in self.parts):
                prior = self.history[:, :n]
                k = self.key(self.n(prior[:, :, 1])).softmax(2)
                v = self.value(prior[:, :, 5]).softmax(2)
                total = k[:, :-5].transpose(1, 2) @ v[:, :-5]
                q = k[:, -5:, :, None] * v[:, -5:, None, :]
                latest = (self.life[:, n - 5 : n] != self.life[:, n - 1 : n]).sum(1) - 5
                state = (total.double(), latest, q, total * 0)
        return super().forward(m, x, first, y, reward, dead, act, state, mode)


def getnet(tag):
    return Rebuild(tag) if "credit" in tag or "fresh" in tag else codes.make(tag)


S.getnet = getnet


@torch.no_grad()
def test():
    torch.manual_seed(20477)
    net = Rebuild("percept+latent+credit").to(DEV)
    net.load_state_dict(torch.load(cache / "latent_53782.pt", map_location=DEV, weights_only=True))

    class Z:
        pass

    d = Z()
    d.h = torch.randn(4, 384, 6, 256)
    d.l = (torch.rand((4, 384), device=DEV) < 0.06).int().cumsum(1)
    earliest = d.l != F.pad(d.l[:, :-1], (1, 0), value=-1)
    q = torch.zeros_like(d.l)
    res = []
    for enabled in (True, False):
        net.train(enabled)
        net.start(None, d, np.arange(4))
        carry = None
        v = []
        for j in range(0, 384, 128):
            r = slice(j, j + 128)
            _, x, carry = net(
                None,
                net.history[:, r],
                earliest[:, r],
                q[:, r],
                q[:, r].float(),
                q[:, r].bool(),
                q[:, r],
                carry,
                "intact",
            )
            v.append(x)
        res.append(torch.cat(v, 1))
    diff = float((res[0] - res[1]).abs().max())
    assert diff < 1.0e-5, diff
    print("rebuild parity", diff, flush=True)


if __name__ == "__main__":
    setup()
    test()
    bridge.fits(sys.argv[1:])
