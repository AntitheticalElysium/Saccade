"""End-to-end price only for a changed motor organization at equal observation expense.

New timing arms have no validity as relabelled controllers. Only fresh fits
in course.py are compared for accuracy.
"""

from context import MO, torch
from stream import Motor, CONFIG
from unittest.mock import patch
from contextlib import contextmanager
import timing, variants
import sys

reference = variants.install


def execute(kind):
    def run(self, f, store, seen, past=None, asked=None, given=None, **kwargs):
        assert given is None and asked is None
        old = {}
        at = [i for i, z in enumerate(self.layers) if z.temporal]
        if past:
            for k, slot in zip(at, past, strict=True):
                for b in (False, True):
                    old[k, b] = tuple(q[:, :, :, int(b) * self.T : (1 + int(b)) * self.T] for q in slot)
        mem = self.remember(f, store, seen, **kwargs)
        r = Motor.decide(self, f, seen, mem, old)
        actual = []
        for k in at:
            # Keep the shape of the original checkpoint. The other half is never read when a stage is absent.
            a, b = r.memory.get((k, False)), r.memory.get((k, True))
            actual.append(tuple(torch.cat([u, v], 3) for u, v in zip(a or b, b or a)))
        z = r.final.detach().float()
        self.apart = ((z - z.mean(2, keepdim=True)).norm(dim=-1) / z.norm(dim=-1)).mean()
        return r.logits, r.early, actual

    return run


@contextmanager
def trial(tag):
    base, _, org = tag.partition("+org-")
    with reference(base):
        if not org:
            yield
        else:
            assert org in CONFIG
            with patch.multiple(MO.Motor, create=True, forward=execute(org), stage=Motor.stage, seed=Motor.seed, kind=org):
                yield


if __name__ == "__main__":
    assert "--quality" not in sys.argv and "--compare" not in sys.argv
    variants.install = trial
    timing.main()
