"""Use the optical model's command-only displacement to provide an observable comparison.
No privilege for the disturbance or the state of the environment. Compare the
already existing control arm and its own neutral scale.
"""

from pathlib import Path
import sys
from unittest.mock import patch
import contextlib
import hashlib
import gc
import torch
import torch.nn.functional as F
from torch import nn
import adaptive
from adaptive import R, S, local, pilot, replay, judge
from combined import D
from view_model import command_order
import cue
from grade import read


def get_source():
    return D.OUT / "residual_2401_2400.pt"


class Expected(adaptive.Adaptive):
    blind = False

    def __init__(self):
        super().__init__()
        del self.variance, self.last, self.signal
        with torch.random.fork_rng(devices=[]):
            self.coefficients = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)
        raw = torch.load(get_source(), map_location="cpu", weights_only=True)["state"]
        for j in (0, 2, 4):
            for p in ("weight", "bias"):
                self.register_buffer(p + str(j), raw[f"prior_step.out.{j}.{p}"].clone())
        self.register_buffer("unit", torch.tensor([0.5, 0.25, 0.4]))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("norm", torch.ones(3))
        self.register_buffer("buttons", torch.arange(6))
        self.fit()

    @torch.no_grad()
    def forecast(self, cmd):
        x = ((cmd[..., None] == self.buttons).float() * 2.0).flatten(-2)
        for j in (0, 2, 4):
            x = F.linear(x, getattr(self, "weight" + str(j)), getattr(self, "bias" + str(j)))
            if j != 4:
                x = F.silu(x)
        return x * self.unit

    @torch.no_grad()
    def fit(self):
        group = list(D.SPLIT["fit"])
        predicted = cue.commands(group)
        obs = torch.cat([read(i, "instrument") for i in group]).float()
        p, v = predicted[:, 1:], obs[:, 1:]
        self.scale.copy_((v[..., :2] * p[..., :2]).sum() / p[..., :2].square().sum())
        self.norm.copy_(self.residual(v, p).square().mean((0, 1)).sqrt().clamp(min=1.0e-6))
        probe = command_order(read(group[0], "command")[:1])
        torch.testing.assert_close(self.forecast(probe), p[:1], atol=1.0e-5, rtol=1.0e-5)

    def residual(self, v, p):
        return torch.cat((v[..., :2] - self.scale * p[..., :2], v[..., 2:] - p[..., 2:]), -1)

    def condition(self, u, first, c):
        assert u.shape[-1] == 3
        report = self.forecast(c)
        offset = self.residual(u, report) / self.norm
        z = offset.abs().log1p().masked_fill(first[..., None], 0.0)
        n = torch.arange(1, u.shape[1] + 1, device=u.device)
        cut = (first * n).cummax(1).values
        sums = F.pad(z.double().cumsum(1), (0, 0, 1, 0))
        before = sums.gather(1, cut[..., None].expand_as(z))
        mean = ((sums[:, 1:] - before) / (n - cut).clamp(min=1)[..., None]).float()
        feat = torch.cat([z * offset.sign(), z, mean], -1)
        code = self.coefficients(feat)
        self.factor = (5.0 * (code / 5.0).tanh()).exp()
        if self.blind:
            self.factor = torch.ones_like(self.factor)


@contextlib.contextmanager
def installed():
    original = S.Segment.__init__
    hear = S.Segment.hear

    def started(self, model, tape, h, *a, **kw):
        original(self, model, tape, h, *a, **kw)
        fields = []
        for k in ("prev_action", "world"):
            v = torch.as_tensor(tape[k], device=self.u.device)
            fields.append(v.unfold(1, 8, 1)[:, 1:])
        cmd, world = fields
        self.expected = cmd.masked_fill(world != world[..., -1:], -1)

    def listen(self, mod, args, y):
        if args[-1] == 0:

            def extend(t):
                return torch.cat((t, t), 0) if len(y) == 2 * self.n else t

            with torch.autocast(y.device.type, enabled=False):
                self.read.condition(extend(self.u), extend(self.first), extend(self.expected))
                self.factor = self.read.factor[: self.n].detach()
        return hear(self, mod, args, y)

    with (
        patch.object(S.Segment, "__init__", started),
        patch.object(S.Segment, "hear", listen),
        patch.object(S, "Camera", Expected),
        patch.object(local, "Camera", Expected),
    ):
        yield


def fit():
    identity = pilot.hashes()
    for f in (Path(__file__), Path(adaptive.__file__), get_source()):
        identity[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    run = R.variants.replacement(
        pilot.run,
        [
            ('name in ("pilot", "smoke")', 'name=="expected"'),
            ("replay.use(shared=True)", "guards()"),
            (
                '            st = book["store"]',
                '            if i%16==0:gc.collect()\n            st = book["store"]',
            ),
        ],
        gc=gc,
        hashes=lambda: identity,
        guards=lambda: patch.object(Expected, "compare", replay.share(replay.contiguous_slices())),
    )
    with installed():
        run("expected")


def test(label):
    with installed():
        if label.endswith("blind"):
            with patch.object(Expected, "blind", True), adaptive.remap("expected"):
                judge.run("expected", judge.TESTS)
        else:
            judge.run("expected", judge.TESTS)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        fit()
    elif sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "check":
        import stream_check

        with installed():
            stream_check.run("expected_check")
    else:
        raise ValueError()
