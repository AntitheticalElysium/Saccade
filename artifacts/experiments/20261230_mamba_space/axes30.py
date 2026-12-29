"""Hold Mamba-3 fixed in architecture. Change only input and output coordinate conventions."""

import json, sys, gc
import channel30 as A
from base30 import B, F, torch, sha, save, replacement, HERE
import math

AXES = {
    "dated": (False, False),
    "compass": (True, False),
    "calendar": (False, True),
    "common": (True, True),
}


# All headings are the measured angles in a local frame rooted at the first camera.
# There is no north and the observation dates have no wall-clock information.
def proposal_matrix(value, old, now, angle, power, axes):
    fixed_heading, fixed_dates = AXES[axes]
    v = B.rot(value, angle[..., None]) if fixed_heading else value
    if fixed_dates:
        keys = (
            (B.clock(old) - B.clock(now)) * F.spectrum(power) * (old < now)[..., None]
        )
    else:
        keys = A.relkeys(old, now, power)
    return v.mT @ keys


def export(v, t, angle, power, axes):
    fixed_heading, fixed_dates = AXES[axes]
    h = (v if fixed_heading else B.rot(v, angle[..., None])).mT
    return (h if fixed_dates else F.local_to_calendar(h, t)) * F.spectrum(power)


class Candidate(A.Candidate):
    def __init__(self, kind, seed):
        super().__init__("dated", seed)
        self.axes = kind

    def signal(self, obs, encoded, intervention):
        look, body, valid, heard = encoded
        ctx = body[:, :, None].expand_as(look)
        val = self.value(torch.cat([ctx, look], -1)).tanh() * valid[..., None]
        old = obs["selected"].long()
        if intervention == "exchange":
            old = old.roll(1, 0)
        stamps = torch.arange(old.shape[1], device=old.device)[None, :, None]
        matrix = proposal_matrix(
            val, old, stamps, obs["pose"][..., 2], self.head.power, self.axes
        )
        heard = heard + self.inject(matrix.flatten(-2) * math.sqrt(B.WIDTH))
        return heard.roll(1, 0) if intervention == "wrong" else heard

    def forward(self, obs, segment="full", operation="normal", provided=None):
        u = super().forward(obs, segment, operation, provided)
        t = torch.arange(u.z.size(1), device=u.z.device)
        h = export(u.z, t, obs["pose"][..., 2], self.head.power, self.axes)
        u.h = torch.cat([u.h[:, :1], h], 1)
        return u


def sources():
    return dict(
        channel=A.stamp(), program=sha(__file__), config=sha(HERE / "channel.json")
    )


def book():
    study = json.loads((HERE / "channel.json").read_text())
    assert study["source"] == A.stamp()
    study["source"] = sources()
    study["arms"] = [
        A.label(k, "full", i)
        for k in ("compass", "calendar", "common")
        for i in A.SEEDS
    ]
    return study


def require():
    assert sources() == json.loads((HERE / "axes_check.json").read_text())["sources"]
    return book()


learn = replacement(
    A.learn,
    [
        ('json.loads((HERE / "channel.json").read_text())', "require()"),
        ('book["source"] == stamp()', 'book["source"] == sources()'),
        ("source=sha(__file__)", "source=sha(__file__), axes_hash=sources()"),
    ],
    Candidate=Candidate,
    require=require,
    sources=sources,
)


@torch.no_grad()
def tests():
    n = 193
    seed = A.SEEDS[0]
    x, t = A.collect(A.order(1)[0][:3], n)
    plain = A.Candidate("dated", seed).to(A.DEV)
    r = Candidate("dated", seed).to(A.DEV)
    for k, q in plain.state_dict().items():
        assert torch.equal(q, r.state_dict()[k])
    torch.nn.init.normal_(plain.head.express.weight, std=0.025)
    r.load_state_dict(plain.state_dict())
    y = plain(x)
    y1 = r(x)
    assert torch.equal(y.h, y1.h) and torch.equal(y.risk, y1.risk)
    tick = torch.arange(n, device=A.DEV)
    power = plain.head.power
    angle = x["pose"][..., 2]
    old = x["selected"].long()
    v = torch.randn(old.shape + (2,), device=A.DEV)
    stamps = tick[None, :, None]
    h = proposal_matrix(v, old, stamps, angle, power, "common")
    g = h / F.spectrum(power)
    proofs = {}
    for k, (comp, cal) in AXES.items():
        u = proposal_matrix(v, old, stamps, angle, power, k)
        rot = u if comp else B.rot(u.mT, angle[..., None]).mT
        complete = rot if cal else F.local_to_calendar(rot, tick)
        z = g if cal else F.local_to_calendar(g, -tick)
        z = z.mT if comp else B.rot(z.mT, -angle[..., None])
        restored = export(z, tick, angle, power, k)
        input_error = float((complete - h).abs().max())
        output_error = float((restored - h).abs().max())
        assert max(input_error, output_error) < 3e-5
        r.axes = k
        obs = {key: q.clone() for key, q in x.items()}
        obs["pose"][:, 86:, 2] += 0.5
        obs["pairs"][:, 86:] = 0
        now, shift = r(x), r(obs)
        assert torch.equal(shift.h[:, :87], now.h[:, :87])
        assert not torch.equal(shift.h[:, 87:], now.h[:, 87:])
        proofs[k] = dict(
            input=input_error, output=output_error, field=float(now.h.abs().mean())
        )
    checks = dict(
        sources=sources(), original=True, report=proofs, settings=book(), gpu=A.GPU
    )
    save("axes_check" + ("" if A.GPU else "_cpu"), checks)
    print(proofs)


if __name__ == "__main__":
    if A.GPU:
        A.TR.pin_kernels()
    if sys.argv[1] == "test":
        tests()
    else:
        assert A.GPU
        import stable

        torch.use_deterministic_algorithms(True)
        for k in book()["arms"]:
            name, seg, seed = k.split("_")
            with stable.use():
                fit = learn(name, seg, int(seed))
            A.testmodel(fit, k)
            del fit
            gc.collect()
