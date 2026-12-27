"""Only the changed block walk equations for the later pilot, prior to evidence normalization.
Original source SHA256 1a2a1cf52729ab91103e774adde15ee3346d11be3dcb0baf0aaa4fc32fdb1bc7.
The same short reader was initialized at lower trust, and the rest of the model reused unchanged.
"""

import inspect
import math
import textwrap
import torch
import study_math as core

STEPS = 64
OLD = 64
lay = core.lay
count = core.count
ASKED = core.ASKED


def lower():
    source = textwrap.dedent(inspect.getsource(core.Where.forward))
    assert source.count("torch.sigmoid(y[..., :ASKED] + 1)") == 1
    ns = dict(vars(core))
    exec(source.replace("torch.sigmoid(y[..., :ASKED] + 1)", "torch.sigmoid(y[..., :ASKED] - 3)"), ns)
    return ns["forward"]


class Where(core.Where):
    forward = lower()


class Lives:
    """B lives in step, each through a whole maze, STEPS frames at a time, as AP1's streams: what a stretch may ask is every moment before it, filed where the agent then believed itself to be. x [B, 1001, 3]: the places as its movement tells them (the
    teacher); u [B, 1000, 3]: the steps as it senses them here."""

    def __init__(self, data, i, x, u, at=0):
        B, self.data, self.i, self.x, self.u, self.s = (len(i), data, i, x, u, at)
        self.path, self.var = (x.clone(), torch.full(x.shape[:2], 0.0004, device=x.device))
        self.P, self.judge = (
            torch.diag_embed(torch.tensor([0.0004, 0.0004, 1e-05], device=x.device).expand(B, 3)),
            None,
        )

    def stretch(self, net, rows, cells, n=STEPS, looks=None, old=True, draw=None):
        """The next n frames -> what net needs, and the true places. looks: the looks that memories keep, if not their own; old: may it ask moments from more than OLD steps before the stretch."""
        B, s, dev = (len(self.i), self.s, self.x.device)
        lo = 0 if old else max(0, s + 1 - OLD)
        ii, lane = (self.i[:, None], torch.arange(B, device=dev)[:, None])
        row, cell = (
            lo + (torch.rand(B, rows, device=dev, generator=draw) * (s + 1 - lo)).long(),
            torch.randint(81, (B, rows), device=dev, generator=draw),
        )
        mid = self.path[:, s, None, :2]
        m = lay(self.data["rel"][ii, row, cell][:, :, None].double(), self.path[lane, row])[:, :, 0]
        a = torch.stack([(s + 1 - row).float().log(), 0.5 * self.var[lane, row].log()], -1)
        at = torch.arange(s + 1, s + 1 + n, device=dev)
        solid = self.data["solid"][ii, at]
        some = (torch.rand(solid.shape, device=dev, generator=draw) + solid).topk(cells, -1).indices

        def pick(z):
            return z[ii, at].gather(2, some[..., None].expand(-1, -1, -1, z.shape[-1]))

        def here(x):
            return torch.cat([x[..., :2] - mid, x[..., 2:]], -1).float()

        self.now, self.mid = (at, mid)
        return dict(
            x0=here(self.path[:, s, None])[:, 0],
            P0=self.P,
            u=self.u[:, at - 1].float(),
            rel=pick(self.data["rel"]),
            look=pick(self.data["look"]),
            on=solid.gather(2, some),
            m=here(m),
            mlook=(self.data["look"] if looks is None else looks)[ii, row, cell],
            a=a,
            ok=self.data["solid"][ii, row, cell],
            bulk=torch.full((B,), math.log(max((s + 1 - lo) * 81 / rows, 1.0)), device=dev),
            true=here(self.x[:, at]),
        )

    @torch.no_grad()
    def lived(self, out, judge):
        """The stretch is over: its moments are filed where the last round put them."""
        x, P = (out[0].detach(), out[1].detach())
        self.path[:, self.now], self.var[:, self.now] = (
            torch.cat([x[..., :2].double() + self.mid, x[..., 2:].double()], -1),
            (P[..., 0, 0] + P[..., 1, 1]) / 2,
        )
        self.P, self.judge, self.s = (P[:, -1], judge, int(self.now[-1]))
