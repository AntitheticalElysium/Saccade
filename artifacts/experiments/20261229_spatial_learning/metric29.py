"""Matched change to the geometry of the temporal difference. No use of the measured target in a read."""

from contextlib import contextmanager
from unittest.mock import patch
import torch, sys
from base29 import sha, save, HERE, RUN
import belief29 as B
import positive29 as test
from variants import replacement

ORG = B.clock


def weight(alpha):
    y = torch.linspace(0.0, 8.0, B.BANDS, device=alpha.device)
    return ((alpha * y * 0.6931471805599453).softmax(-1) * B.BANDS).sqrt().repeat(2)


def build(name):
    base = B.Estimate

    class Estimator(base):
        def __init__(self, label):
            super().__init__(label)
            if name == "slope":
                self.alpha = torch.nn.Parameter(torch.tensor(0.0))
            else:
                self.register_buffer("alpha", torch.tensor(1.0 if name == "period" else 0.0))

            def new(i):
                return ORG(i) * weight(self.alpha)

            B.clock = new

    return Estimator


def test_norm():
    a = torch.arange(1100)
    reports = {}
    for alpha in (0.0, 1.0):
        x = ORG(a) * weight(torch.tensor(alpha))
        c = (x - x[:1]).square().sum(-1)
        assert float((x.norm(dim=-1) - (1 / 2) ** 0.5).abs().max()) < 1e-5
        assert not alpha == 0.0 or torch.equal(x, ORG(a))
        i = torch.arange(1, 901)
        assert (c[i] - (x[i + 130] - x[130]).square().sum(-1)).abs().max() < 1e-4
        reports[alpha] = [float(c[h]) for h in (1, 5, 16, 64, 256, 512, 1000)]
    save("phase_shape", reports)


def study(name, seed):
    assert name in ("period", "slope", "equal")
    match = replacement(
        test.main,
        [
            ('key = f"pressure_{name}_{seed}"', 'key = f"phase_{experiment}_{seed}"'),
            (
                "save(key, doc)",
                "doc.update(alpha=float(h.alpha.detach()), version=stamp)\n                save(key, doc)",
            ),
        ],
        experiment=name,
        stamp=sha(__file__),
    )
    with patch.object(B, "Estimate", build(name)), patch.object(B, "clock", ORG):
        match(["all"], seed)
    assert B.clock is ORG


if __name__ == "__main__":
    test_norm()
    for kind in sys.argv[1].split(","):
        study(kind, int(sys.argv[2]) if len(sys.argv) > 2 else test.START)
