"""Two matched interventions. Keep the real percept alongside the measured geometry.
Only installed for the bridge family. No edits to the AP1.6 modules on disk."""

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
    assert arm.interface in ("first", "together", "lesson")
    assert arm.mode == "direct" and arm.start != "world"
    assert ROOT.forward in (root_forward, objective)
    assert C.Route.use in (route, where)
    ROOT.forward = objective
    C.Route.use = where
    return F.Estimate(arm.mode, arm.power)
