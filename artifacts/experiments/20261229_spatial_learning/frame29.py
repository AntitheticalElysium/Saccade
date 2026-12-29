"""An agent should not have to recover arbitrary choices of calendar or compass from pictures."""

import math
from base29 import torch, replacement
import belief29 as B


def phases(t):
    periods = torch.logspace(
        math.log10(16.0), math.log10(4096.0), B.BANDS, dtype=torch.float32, device=t.device
    )
    return t[..., None].float() * (2 * math.pi / periods)


def spectrum(power):
    a = power * torch.linspace(0.0, 8.0, B.BANDS, device=power.device) * math.log(2)
    return (a.softmax(0) * B.BANDS).sqrt().repeat(2)


def local_to_calendar(x, t):
    """x [..., xy, cos+sin], in a basis centered on t, returns the same linear map in the common frame."""
    u, v = x.chunk(2, -1)
    ang = phases(t)[..., None, :]
    a, b = ang.cos(), ang.sin()
    return torch.cat([u * a - v * b, u * b + v * a], -1)


class Estimate(B.Estimate):
    """Store the output as coefficients in the original basis so all consumers share a fixed read."""

    def __init__(self, mode, power=0.0, stats=None):
        super().__init__(mode, stats)
        if power == "learn":
            self.power = torch.nn.Parameter(torch.zeros(()))
        else:
            self.register_buffer("power", torch.tensor(float(power)))

    predict = replacement(
        B.Estimate.predict,
        [
            ('p = data["pose"].float()', 'p = data["pose"].float()\n        weight=spectrum(self.power)'),
            ("H = rot(v, p[..., 2:]).mT", "H = local_to_calendar(rot(v, p[..., 2:]).mT,times)*weight"),
            (
                "H = operation(carry.h[:, -1], d, z, gain)",
                "H = operation(carry.h[:, -1]/weight, d*weight, z, gain)*weight",
            ),
        ],
        spectrum=spectrum,
        local_to_calendar=local_to_calendar,
    )


def proof():
    import json
    from base29 import save
    from unittest.mock import patch

    origin = B.clock
    torch.manual_seed(7262)
    t = torch.arange(100)
    x = torch.randn(3, 100, 2, B.WIDTH)
    s = t + 55
    v = (local_to_calendar(x, t) @ B.clock(s).T).diagonal(dim1=1, dim2=3).movedim(2, 1)
    direct = x @ B.clock(torch.tensor(55))
    assert float((v - direct).abs().max()) < 1.0e-5
    out = dict(original=float((v - direct).abs().max()))
    for mode in ("local", "active", "direct"):
        head = Estimate(
            mode,
            1.0,
            dict(
                pairs=[torch.zeros(89).tolist(), torch.ones(89).tolist()],
                body=[torch.zeros(30).tolist(), torch.ones(30).tolist()],
            ),
        )
        torch.nn.init.normal_(head.change[-1].weight, std=0.02)
        torch.nn.init.normal_(head.express.weight, std=0.03)
        initial = B.initial(3, "cpu", 8)
        hidden = torch.randn(3, 100, 256)
        data = dict(
            pose=torch.randn(3, 100, 3),
            selected=(torch.rand(3, 100, 2) * t[None, :, None]).long(),
            body=torch.randn(3, 100, 30),
            pairs=torch.randn(3, 100, 2, 89),
        )
        a = head.predict(initial, data, head.encode(data, 0), hidden)
        now = initial
        maximum = 0.0
        for i, j in ((0, 30), (30, 62), (62, 91), (91, 100)):
            item = {k: v[:, i:j] for k, v in data.items()}
            part = head.predict(now, item, head.encode(item, i), hidden[:, i:j])
            now = part.after()
            maximum = max(maximum, float((part.h[:, 8:] - a.h[:, 8 + i : 8 + j + 1]).abs().max()))
        assert maximum < 0.0001
        metric = {}
        if mode != "direct":
            with patch.object(B, "clock", lambda d: origin(d) * spectrum(head.power)):
                b = B.Estimate.predict(head, initial, data, head.encode(data, 0), hidden)
                metric["converted"] = float((a.h - b.h * spectrum(head.power)).abs().max())
                actual = b.query()[0]
            metric["lookup"] = float((actual - a.query()[0]).abs().max())
            assert max(metric.values()) < 1e-5
        y = a.query()[0].reshape(3, 108, 108, 2)
        peak = float(y.diagonal(dim1=1, dim2=2).abs().max())
        assert peak < 1e-5
        out[mode] = dict(invariance=maximum, zero=peak, **metric)
    print(out)
    save("frame_check", out)


if __name__ == "__main__":
    with torch.no_grad():
        proof()
