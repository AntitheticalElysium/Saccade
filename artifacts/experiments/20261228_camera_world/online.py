"""One scalar read, fitted during the initial camera run on the same data.
The exposure loop has no branch teacher or external calibration dataset.
"""

from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
import json
import gc
import hashlib
import numpy as np
from scipy.optimize import minimize
import torch
import scale
import lagged
import instrument
import chronology
import exercise_time as A
import pilot
from expected import R, S, replay, judge as J

HERE = Path(__file__).parent.resolve()
CUE = 1024
PERIOD = 64


def fit(samples):
    assert samples.ndim == 2 and samples.shape[1] == 10
    x, y = samples[:, :-1], samples[:, -1]
    mean = x.mean(0)
    std = x.std(0).clip(min=1.0e-5)
    phi = np.column_stack([np.ones(len(y)), (x - mean) / std])

    def score(line):
        p = phi @ line
        z = np.clip(p, -5, 5)
        u = y * np.exp(-z)
        d = phi.T @ ((1 - u) * (p == z)) / len(z)
        d[1:] += 0.002 * line[1:]
        return (z + u).mean() + 0.001 * (line[1:] @ line[1:]), d

    const = float(y.mean())
    start = np.r_[np.clip(np.log(max(const, 1.0e-5)), -4.99, 4.99), np.zeros(9)]
    result = minimize(score, start, jac=True, method="L-BFGS-B", options=dict(ftol=1.0e-11, maxiter=400))
    if not np.isfinite(result.fun) or result.fun > score(start)[0] + 1.0e-6:
        raise RuntimeError("Unsuccessful sensor likelihood check")
    return dict(mean=mean, std=std, line=result.x, constant=const), dict(
        constant=const,
        constant_loss=score(start)[0],
        score=result.fun,
        converged=bool(result.success),
        p=[float(x) for x in np.quantile(np.exp((phi @ result.x).clip(-5, 5)), [0.0, 0.25, 0.5, 0.75, 1.0])],
    )


class Online(scale.Scalar):
    mode = "cue"

    def __init__(self):
        scale.Physical.__init__(self)
        self.register_buffer("fit_mean", torch.zeros(9))
        self.register_buffer("fit_std", torch.ones(9))
        self.register_buffer("fit_line", torch.zeros(10))
        self.register_buffer("fit_constant", torch.ones(()))
        self.register_buffer("history", torch.zeros(CUE, 10))
        self.register_buffer("seen", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def data(self, pub):
        # All features and variances come from the same completed update.
        # No signal is retained for a row across a world boundary.
        u = torch.cat([z.u for z in pub.blocks], 1)
        v = pub.reference

        def field(k):
            return torch.as_tensor(pub.tape[k], device=v.device)[:, 8:]

        valid = field("valid")
        mask = (
            valid[:, 1:]
            & valid[:, :-1]
            & ~field("first")[:, 1:]
            & (field("world")[:, 1:] == pub.next.source[:, None])
        )
        a, b = scale.Physical.noise(self, u)
        var = torch.stack([a, a, b], -1)
        z = ((v - u).square() / var).mean(-1)[:, 1:]
        y = (z * mask).sum(-1) / mask.float().sum(-1).clamp(min=1.0)
        return torch.cat((pub.next.fact, y[:, None]), -1)[mask.any(-1)]

    @torch.no_grad()
    def publish(self, rows, index):
        self.history.index_copy_(0, (torch.arange(len(rows), device=rows.device) + self.seen) % CUE, rows)
        self.seen.add_(len(rows))
        if index % PERIOD == 0:
            x = self.history[: min(int(self.seen), CUE)].double().cpu().numpy()
            updated, stats = fit(x)
            for k, v in updated.items():
                target = getattr(self, "fit_" + k)
                target.copy_(torch.as_tensor(v, dtype=target.dtype, device=target.device))
            stats.update(update=index, count=int(self.seen))
            print("Calibration", json.dumps(stats, allow_nan=False), flush=True)


@contextmanager
def active(mode):
    with patch.object(lagged, "Delayed", Online), patch.object(Online, "mode", mode), lagged.installed():
        yield


@contextmanager
def learn():
    agent_step = A.step
    supervise = chronology.Publication.supervision
    pending = []

    def observe(pub):
        if pub.model.training and torch.is_grad_enabled():
            pending.append(pub.model.sensor.data(pub))
        return supervise(pub)

    def call(m, cfg, opt, state, raw, i, *args, **kw):
        assert not pending
        out = agent_step(m, cfg, opt, state, raw, i, *args, **kw)
        if kw.get("update", True):
            assert len(pending) == 1
            m.sensor.publish(pending.pop(), i + 1)
        assert not pending
        return out

    with (
        active("cue"),
        patch.object(A, "step", call),
        patch.object(chronology.Publication, "supervision", observe),
    ):
        yield


def train():
    identity = pilot.hashes()
    for f in (Path(__file__), Path(lagged.__file__), Path(instrument.__file__), Path(scale.__file__)):
        identity[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    kernel = R.variants.replacement(
        pilot.run,
        [
            ('name in ("pilot", "smoke")', 'name=="online"'),
            ("replay.use(shared=True)", "guards()"),
            (
                '            st = book["store"]',
                '            if i%16==0:gc.collect()\n            st = book["store"]',
            ),
        ],
        gc=gc,
        hashes=lambda: identity,
        guards=lambda: patch.object(Online, "compare", replay.share(replay.contiguous_slices())),
    )
    with learn():
        kernel("online")


def test(mode):
    with active(mode), instrument.rename("online", "" if mode == "cue" else mode):
        J.run("online", J.TESTS if mode == "cue" else ["intact", "clean"])


def equivalent():
    x = np.load(scale.TRAIN)
    reads = np.column_stack([x["x"], x["y"]]).astype(np.float64)
    ref = json.loads(scale.CAL.read_text())
    fit_again, score = fit(reads)
    a, b = [z["line"] for z in (ref, fit_again)]
    print("static replay", score, "coefficient max", np.max(abs(np.asarray(a) - b)))
    assert abs(score["score"] - ref["calibration_score"]) < 1e-6
    assert np.max(abs(np.asarray(a) - b)) < 1e-3
    t = Online()
    for n in range(1, 201):
        t.publish(torch.tensor(reads[n : n + 8]).float(), n)
    assert int(t.seen) == 1600
    assert torch.isfinite(t.fit_line).all()


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "train":
        train()
    elif arg == "equivalent":
        equivalent()
    elif arg == "test":
        test(sys.argv[2])
    elif arg == "check":
        import stream_check

        with learn(), patch.object(S.M.Movement, "verify_cue", True, create=True):
            stream_check.run("online_check")
    else:
        raise ValueError()
