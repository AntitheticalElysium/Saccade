"""Let the previous movement prediction errors inform the next instrument.
Read only losses computed by the ordinary world. Never evaluate the motion readout twice.
No gradients from sensor confidence to the prediction it evaluates.
"""

from dataclasses import dataclass
import sys
from unittest.mock import patch
from contextlib import contextmanager
from pathlib import Path
import torch
from torch import nn
import instrument
from expected import S, R, judge, adaptive, local
import chronology


@dataclass
class History(S.History):
    fact: torch.Tensor | None = None
    source: torch.Tensor | None = None


class Delayed(adaptive.Adaptive):
    neutral = False
    exchange = False

    def __init__(self):
        super().__init__()
        del self.last, self.signal, self.variance
        with torch.random.fork_rng(devices=[]):
            self.coefficients = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def collect(self, h, worlds, shape):
        fact = getattr(h, "fact", None)
        if fact is None:
            prior = worlds.new_zeros((*worlds.shape, 9), dtype=torch.float32)
        else:
            prev = fact.roll(1, 0) if self.exchange else fact
            prior = prev[:, None].expand(-1, worlds.shape[1], -1)
            prior = prior.masked_fill((worlds != h.source[:, None])[..., None], 0.0)
        if len(prior) * 2 == shape:
            prior = torch.cat([prior, prior])
        code = self.coefficients(prior)
        self.factor = (5 * (code / 5).tanh()).exp()
        if self.neutral:
            self.factor = torch.ones_like(self.factor)


@contextmanager
def installed():
    hear = S.Segment.hear
    initial = S.Segment.__init__
    put = S.Segment.positions
    branch = chronology.Publication.active

    def start(self, model, tape, h, step, *a, **kw):
        initial(self, model, tape, h, step, *a, **kw)
        self.current = torch.as_tensor(tape["world"][:, S.PRE :], device=step.device)

    def current(self, mod, args, y):
        if args[-1] == 0:
            with torch.autocast(y.device.type, enabled=False):
                self.read.collect(self.h, self.current, len(y))
                self.factor = self.read.factor[: self.n].detach()
        return hear(self, mod, args, y)

    def filed(self, *a):
        y = put(self, *a)
        self.next = History(
            **vars(self.next), fact=getattr(self.h, "fact", None), source=getattr(self.h, "source", None)
        )
        return y

    @contextmanager
    def listen(self):
        head = self.model.movement
        logit = head.logits
        raw = []

        def track(z, k, prev):
            y = logit(z, k, prev)
            assert k == len(raw)
            raw.append(y.detach())
            return y

        @torch.no_grad()
        def latest(_, x, y):
            assert len(raw) == 3
            with torch.autocast(y.device.type, enabled=False):
                motion = x[-1].detach().float()
                level = ((motion - head.lo) / head.width).floor().long().clamp(0, head.bins - 1)
                unit = torch.stack(raw, 1).log_softmax(-1)
                N = -unit.gather(2, level[..., None]).squeeze(-1)
                H = -(unit * unit.exp()).sum(-1)
                sign = N - H
                # Retain the log probability of what happened, expected
                # entropy, and their excess. Bound the effect of outliers.
                value = torch.cat([N.log1p(), H.log1p(), sign.sign() * sign.abs().log1p()], 1)
                torch.testing.assert_close(N.sum(1), y, atol=2e-5, rtol=1.0e-5) if getattr(
                    head, "verify_cue", False
                ) else None

                def read(key):
                    return torch.as_tensor(self.tape[key][:, S.PRE :], device=motion.device)

                valid = read("valid")
                legal = valid[:, 1:] & valid[:, :-1] & ~read("first")[:, 1:]
                world = read("world")[:, 1:]
                valid_source = world[:, -1].clone()
                take = legal & (world == valid_source[:, None])
                rows = y.new_zeros((*legal.shape, 9), dtype=torch.float32)
                rows[legal] = value
                result = (rows * take[..., None]).sum(1) / take.sum(1, keepdim=True).clamp(min=1)
                self.next.fact = result
                self.next.source = valid_source
                raw.clear()

        with branch(self), patch.object(head, "logits", track):
            handler = head.register_forward_hook(latest)
            try:
                yield
            finally:
                handler.remove()

    with (
        patch.object(S, "Camera", Delayed),
        patch.object(local, "Camera", Delayed),
        patch.object(S.Segment, "hear", current),
        patch.object(S.Segment, "__init__", start),
        patch.object(S.Segment, "positions", filed),
        patch.object(chronology.Publication, "active", listen),
    ):
        yield


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        import stream_check

        with installed(), instrument.lesson(), patch.object(S.M.Movement, "verify_cue", True, create=True):
            stream_check.run("delay_check")
    elif mode == "train":
        instrument.learn("lagged", installed, [Path(__file__)], Delayed)
    elif mode == "test":
        with installed():
            if sys.argv[2] == "blind":
                with patch.object(Delayed, "neutral", True), instrument.rename("lagged", "blind"):
                    judge.run("lagged", judge.TESTS)
            elif sys.argv[2] == "wrong":
                with patch.object(Delayed, "exchange", True), instrument.rename("lagged", "exchange"):
                    judge.run("lagged", ["clean", "intact"])
            else:
                judge.run("lagged", judge.TESTS)
    else:
        raise ValueError()
