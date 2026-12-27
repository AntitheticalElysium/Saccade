"""Keep a correction from moving a short retinal history. This is independent of the spatial store."""

import sys
import json
from pathlib import Path
import torch
import numpy as np
from contextlib import contextmanager
from unittest.mock import patch
import instrument
from expected import S, judge
from combined import records, drift
from grade import ci


def compare():
    target = records()["pose"].numpy()
    measures = {}
    for tag, steps in zip(("clean", "intact"), judge.motions()):
        z = np.load(judge.ROOT / ("pilot-" + tag + ".npz"))
        body = S.O.integrate(torch.from_numpy(steps).double()).numpy()
        arm = measures[tag] = {}
        for lag in range(1, 5):

            def rel(x, y):
                return np.stack([drift.between(a[:-lag], b[lag:]) for a, b in zip(x, y)])

            true = rel(target, target)

            def score(x, y):
                d = rel(x, y) - true
                d[..., 2] = np.degrees(np.angle(np.exp(1j * d[..., 2])))
                return {
                    "metres": np.linalg.norm(d[..., :2], axis=-1).mean(1),
                    "degrees": np.abs(d[..., 2]).mean(1),
                }

            a = score(z["post"], z["prior"])
            b = score(body, body)
            arm[lag] = {k: dict(filter=ci(a[k]), steps=ci(b[k]), change=ci(b[k] - a[k])) for k in a}
            print(tag, lag, *[round(float(x["metres"].mean()), 6) for x in [a, b]], flush=True)
    Path(__file__).with_name("relative.json").write_text(
        json.dumps(measures, indent=1, allow_nan=False, default=float) + "\n"
    )


def retinal(pos, episode):
    # Use the already sensed movements. Denoiser._places only requires each
    # token's *own* current offset and projections of earlier 3D points.
    with torch.autocast(pos.device.type, enabled=False):
        u = S.M.SP.motion(pos).float()
        first = torch.ones_like(episode, dtype=torch.bool)
        first[:, 1:] = episode[:, 1:] != episode[:, :-1]
        state = S.count(u.new_zeros(len(u), 3), u.masked_fill(first[..., None], 0), first)
        return S.O.pack(state, S.M.SP.point(pos)[..., 3], u)


@contextmanager
def active():
    original = S.M.shortcut_loss

    def estimate(den, x, a, m, fix, episode, valid, pos, *args, **kw):
        return original(den, x, a, m, fix, episode, valid, retinal(pos, episode), *args, **kw)

    with patch.object(S.M, "shortcut_loss", estimate):
        yield


def grade():
    out = {}
    for tag in ["clean", "intact"]:
        left, right = [np.load(judge.ROOT / (v + "-" + tag + ".npz")) for v in ("pilot", "pilotretinal")]
        exact = {
            k: float(np.max(np.abs(left[k] - right[k])))
            for k in ("prior", "post", "depth", "sources", "spread")
        }
        assert not any(exact.values()), exact
        out[tag] = dict(same=exact)
        for k in ("g1", "coarse"):
            values = judge.bootratio(right[k][:, 1:].mean(1), left[k][:, 1:].mean(1))
            out[tag][k] = [float(q - 1) for q in values]
        print(tag, out[tag])
    Path(__file__).with_name("retinal.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compare":
        compare()
    elif mode == "check":
        import stream_check

        with active():
            stream_check.run("retinal_check")
    elif mode == "test":
        with active(), instrument.rename("pilot", "retinal"):
            judge.run("pilot", ["intact", "clean"])
    elif mode == "grade":
        grade()
    else:
        raise ValueError()
