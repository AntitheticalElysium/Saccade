"""Can the same estimate set travel confidence AND calibrate a movement after the observation?
Late intervention on the frozen world. No held-out pose or distance input.
"""

from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import json
import sys
import torch
import scale
import instrument
from expected import S, judge as J, local
from before import prior

HERE = Path(__file__).parent.resolve()


def signed(x, d, u):
    # One scale check in each direction. Compare exactly the same visible
    # samples. The velocities are expressed in the source camera frame.
    n, t = u.shape[:2]
    a = torch.stack([x[:, :-1], x[:, 1:]], 2).flatten(0, 2)
    b = torch.stack([x[:, 1:], x[:, :-1]], 2).flatten(0, 2)
    dep = torch.stack([d[:, :-1], d[:, 1:]], 2).flatten(0, 2)
    step = torch.stack([S.O.inverse(u), u], 2).flatten(0, 2)
    residuals = []
    coverage = []
    for multiplier in (-0.08, 0.0, 0.08):
        v = step.clone()
        import math

        v[:, :2] *= math.exp(multiplier)
        image, visible = S.O.warp(b, dep, v)
        residuals.append(((a - image).abs().mean(1) + 0.025).log())
        coverage.append(visible)
    mask = coverage[0] & coverage[1] & coverage[2]
    z = ((residuals[-1] - residuals[0]) * mask).sum((-1, -2)) / mask.sum((-1, -2)).clamp(min=1)
    return z.reshape(n, t, 2).mean(-1)


@contextmanager
def optical(neutral=False):
    spec = json.loads((HERE / "linked_gain.json").read_text())
    row = next(r for r in spec["arms"] if r["interval"] == spec["selected"])
    assert row["interval"] == 1
    make = S.Segment.__init__
    commit = S.Segment.positions

    def start(self, model, tape, h, step, *args, **kw):
        raw = []
        take = model.sensor.dnn.register_forward_hook(lambda m, i, o: raw.append((i[0].detach(), o.detach())))
        try:
            make(self, model, tape, h, step, *args, **kw)
        finally:
            take.remove()
        assert len(raw) == 1
        n, t = self.u.shape[:2]
        x, d = [v.reshape(n, t + 1, *v.shape[1:]) for v in raw[0]]
        self.untouched = self.u
        with torch.no_grad(), torch.autocast(self.u.device.type, enabled=False):
            self.read.collect(self.h, self.current, n)
            e = self.read.factor[..., 0]
            available = ~self.first
            if getattr(h, "fact", None) is None or neutral:
                available = torch.zeros_like(available)
            else:
                available = available & (self.current == h.source[:, None])
            response = row["intercept"] + row["slope"] * signed(x, d, self.u)
            self.adjustment = torch.where(available, response * e / (e + row["prior"]), 0.0)
            self.u = torch.cat((self.u[..., :2] * (1 + self.adjustment[..., None]), self.u[..., 2:]), -1)

    def publish(self, t):
        # Before the view, no residual or posterior at this step exists.
        # The physical instrument remains the movement field and target.
        n = self.n
        scale_before = self.read.factor
        self.read.factor = scale_before[:n]
        sensed = self.u
        self.u = self.untouched
        try:
            for index, (x, p, _, _, gate, extra) in enumerate(self.recorded[0]):
                # Publication is under no_grad. Keep the ordinary before-view
                # supervision's graph while reconstructing the causal prior
                # from the differentiable previous posterior in a training pass.
                with torch.set_grad_enabled(x.requires_grad or p.requires_grad):
                    then = torch.cat([self.a[:, None], x[:, :-1]], 1)
                    spread = torch.cat([self.h.covariance[:, None], p[:, :-1]], 1)
                    mean, var = prior(self.read, then, spread, self.u, self.first)
                assert not x.requires_grad or mean.requires_grad
                assert not p.requires_grad or var.requires_grad
                self.recorded[0][index] = (x, p, mean, var, gate, extra)
            return commit(self, t)
        finally:
            self.u = sensed
            self.read.factor = scale_before

    with patch.object(S.Segment, "__init__", start), patch.object(S.Segment, "positions", publish):
        yield


if __name__ == "__main__":
    mode = sys.argv[1]
    with scale.use("cue"), optical(mode == "null"):
        if mode == "check":
            import stream_check

            stream_check.run("optical_check")
        elif mode == "null":
            with instrument.rename("pilot", "unchanged"):
                J.run("pilot", ["intact", "clean"])
        elif mode == "test":
            with instrument.rename("pilot", "joint"):
                J.run("pilot", J.TESTS)
        else:
            raise ValueError()
