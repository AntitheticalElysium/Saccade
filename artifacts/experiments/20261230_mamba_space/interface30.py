"""Two matched interventions. Keep the real percept alongside the measured geometry.
Only installed for the matched intervention families. No edits to the AP1.6 modules on disk."""

from contextlib import contextmanager
from unittest.mock import patch
from base30 import C, F, torch, replacement

REVISED = ("first", "together")
MOTION_ONLY = ("lesson", "together")
ROOT = next(c for c in C.Engine.__mro__ if c.__module__ == "core29")
root_forward = ROOT.forward
route = C.Route.use


def select(self, total):
    return (
        total.detach() if getattr(self.arm, "interface", None) in MOTION_ONLY else total
    )


objective = replacement(
    root_forward,
    [
        (
            "total = net.harmoniser(TR.groups(terms))",
            "total = select(self,net.harmoniser(TR.groups(terms)))",
        )
    ],
    select=select,
)


@contextmanager
def where(self):
    if getattr(self.arm, "interface", None) not in REVISED:
        with route(self):
            yield self
        return

    def enter(module, args):
        if self.intervention == "noinput":
            return args
        x = args[0]
        p = self.sense[-1].to(x.dtype)
        y = torch.stack([x[:, ::2] + p, x[:, 1::2]], 2).flatten(1, 2)
        return (y, *args[1:])

    tap = self.model.belief.register_forward_pre_hook(enter)
    try:
        with (
            patch.object(self, "hear", lambda module, args, original: original),
            route(self),
        ):
            yield self
    finally:
        tap.remove()


def build(arm):
    if arm.interface in ("moving", "fixed"):
        assert arm.mode == "direct" and arm.start == "fresh"
        return Framed(arm)
    assert arm.interface in ("first", "together", "lesson")
    assert arm.mode == "direct" and arm.start != "world"
    assert ROOT.forward in (root_forward, objective)
    assert C.Route.use in (route, where)
    ROOT.forward = objective
    C.Route.use = where
    return F.Estimate(arm.mode, arm.power)


class Framed(F.Estimate):
    """Extra measurement input to the same neural state. No state or correction bypass."""

    def __init__(self, arm):
        import math
        from base30 import B, HERE, sha
        import axes30

        assert (
            sha(HERE / "axes30.py")
            == "c8a5a7710fc38c8b0b609758b08def7088c7b495f1329018cf45b60564ca2406"
        )
        assert (
            sha(HERE / "channel30.py")
            == "445849ff6a312cad06c6e5c8f68dc10b4b197f6d4aa0f86e7839e5c2c41ea00f"
        )
        super().__init__(arm.mode, arm.power)
        self.axes = "dated" if arm.interface == "moving" else "common"
        self.value = torch.nn.Linear(64, 2, bias=False)
        self.inject = torch.nn.Linear(48, 256, bias=False)
        torch.nn.init.zeros_(self.inject.weight)
        self.units = math.sqrt(B.WIDTH)

    def encode(self, data, t):
        from axes30 import proposal_matrix

        look, step, valid, base = super().encode(data, t)
        v = (
            self.value(torch.cat([step[:, :, None].expand_as(look), look], -1)).tanh()
            * valid[..., None]
        )
        dates = t + torch.arange(step.shape[1], device=step.device)[None, :, None]
        received = proposal_matrix(
            v,
            data["selected"].long(),
            dates,
            data["pose"][..., 2],
            self.power,
            self.axes,
        )
        extra = self.inject(received.flatten(-2) * self.units)
        return look, step, valid, base + extra

    def predict(self, carry, data, sense, hidden, **kwargs):
        y = super().predict(carry, data, sense, hidden, **kwargs)
        if self.axes == "common":
            # Express in the local coordinate frame fixed at the start of the walk.
            value = y.z.mT * F.spectrum(self.power)
            y.h = torch.cat([carry.h, value], 1)
        return y
