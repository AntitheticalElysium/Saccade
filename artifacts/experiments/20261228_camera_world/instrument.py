"""A local uncertainty question on the joint pilot."""

import sys
from unittest.mock import patch
import torch
import expected as E
from expected import judge
from contextlib import contextmanager


@contextmanager
def rename(base, suffix):
    root = judge.ROOT

    class Output:
        def __truediv__(self, key):
            if str(key).startswith(base + "-") and str(key).endswith(".npz"):
                return root / (base + suffix + "-" + key[len(base) + 1 :])
            return root / key

    with patch.object(judge, "ROOT", Output()):
        yield


def low(self, u, first, c):
    self.factor = u.new_full((*u.shape[:2], 2), 0.01)


def bound():
    with E.installed(), patch.object(E.Expected, "condition", low), rename("expected", "low"):
        judge.run("expected", ["intact", "clean"])


import gc
import hashlib
from pathlib import Path
from expected import S, R, pilot, replay
from local import C


def instrument_score(predicted, reference, bad, valid):
    # Each axis has an instrument variance. The first two share a scale.
    # This is the Student(5) moment score already used for the full path.
    var = predicted.clamp_min(1.0e-12)
    m = ((reference - bad).square() / var).sum(-1)
    per = 0.5 * (C.NU + 3) * torch.log1p(m / C.NU) + 0.5 * var.log().sum(-1)
    return (per * valid).sum() / valid.sum().clamp_min(1)


@contextmanager
def lesson():
    initial = S.Segment.__init__
    original = S.Segment.supervision
    hear = S.Segment.hear

    def listen(self, mod, args, y):
        out = hear(self, mod, args, y)
        if args[-1] == 0:
            with torch.autocast(y.device.type, enabled=False):
                n = self.n
                x, r = self.read.noise(torch.cat([self.u, self.u]) if len(y) == n * 2 else self.u)
                self.instrument_variance = torch.stack([x[:n], x[:n], r[:n]], -1)
        return out

    def start(self, model, tape, h, step, *a, **kw):
        initial(self, model, tape, h, step, *a, **kw)
        self.clean_step = step.detach()
        self.valid_step = torch.as_tensor(tape["valid"], device=step.device)[:, S.PRE :] & ~self.first

    def score(self):
        path, photo = original(self)
        sensor = instrument_score(self.instrument_variance, self.clean_step, self.u, self.valid_step)
        return path + sensor, photo

    with (
        patch.object(S.Segment, "hear", listen),
        patch.object(S.Segment, "supervision", score),
        patch.object(S.Segment, "__init__", start),
    ):
        yield


def learn(name, view, files, cls):
    identity = pilot.hashes()
    for f in (Path(__file__), Path(E.__file__), Path(E.adaptive.__file__), *files):
        identity[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    run = R.variants.replacement(
        pilot.run,
        [
            ('name in ("pilot", "smoke")', f'name=="{name}"'),
            ("replay.use(shared=True)", "guards()"),
            (
                '            st = book["store"]',
                '            if i%16==0:gc.collect()\n            st = book["store"]',
            ),
        ],
        gc=gc,
        hashes=lambda: identity,
        guards=lambda: patch.object(cls, "compare", replay.share(replay.contiguous_slices())),
    )
    with view(), lesson():
        run(name)


def analytic():
    torch.manual_seed(257)
    view = torch.randn(8, 64, 3)
    clean = view + torch.randn_like(view) * 0.01
    mask = torch.rand(8, 64) > 0.15
    p = torch.rand_like(view, requires_grad=True)
    s = instrument_score(p, clean, view, mask)
    q = (C.miss(view, torch.diag_embed(p), clean) * mask).sum() / mask.sum()
    torch.testing.assert_close(s, q)
    torch.testing.assert_close(
        torch.autograd.grad(s, p)[0], torch.autograd.grad(q, p)[0], rtol=1.0e-4, atol=2.0e-5
    )
    print("matched independent full matrix loss and gradient", s.item(), q.item())


if __name__ == "__main__":
    if sys.argv[1] == "bound":
        bound()
    elif sys.argv[1] == "train":
        analytic()
        learn("instrument", E.installed, [E.get_source()], E.Expected)
    elif sys.argv[1] == "test":
        with E.installed():
            if sys.argv[2] == "blind":
                with patch.object(E.Expected, "blind", True), rename("instrument", "blind"):
                    judge.run("instrument", judge.TESTS)
            else:
                judge.run("instrument", judge.TESTS)
    elif sys.argv[1] == "check":
        import stream_check

        with E.installed(), lesson():
            stream_check.run("local_instrument")
    elif sys.argv[1] == "analytic":
        analytic()
    else:
        raise ValueError()
