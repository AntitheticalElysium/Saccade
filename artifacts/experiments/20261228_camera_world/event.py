"""Probe reliability under little or no movement. Single-episode control is diagnostic only."""

from pathlib import Path
import numpy as np
import torch
import sys
from unittest.mock import patch
from contextlib import contextmanager
from dataclasses import replace
import json
import lagged
from lagged import S, judge as J
import instrument


@contextmanager
def one():
    init = S.Segment.__init__
    prev = []

    def change(self, m, tape, h, *args, **kw):
        stamp = tape["ts"][:, 8]
        ids = tape["world"][:, 8]
        for i in range(len(ids)):
            if int(ids[i]) == 302 + 11:
                if int(stamp[i]) == 64:
                    prev.append(h.fact[i].clone())
                if int(stamp[i]) == 128:
                    value = h.fact.clone()
                    value[i] = prev.pop()
                    h = replace(h, fact=value)
        return init(self, m, tape, h, *args, **kw)

    with patch.object(S.Segment, "__init__", change):
        yield


def single():
    with lagged.installed(), one(), instrument.rename("lagged", "past"):
        J.run("lagged", ["clean", "intact"])


def outcome():
    result = {}
    X = J.records()["pose"].numpy()
    truth = J.rebase(X, X[:, :1])
    for z in ("clean", "intact"):
        files = [np.load(J.ROOT / (k + "-" + z + ".npz")) for k in ("lagged", "laggedpast")]
        a, b = files
        which = 11
        entry = result[z] = {}
        other = np.arange(24) != which
        for k in ("post", "prior", "factor", "spread", "g1"):
            assert np.array_equal(a[k][other], b[k][other])
            assert np.array_equal(a[k][which, :128], b[k][which, :128])
        for k, f in zip(("natural", "previous"), files):
            d = np.linalg.norm(f["post"][which, :, :2] - truth[which, :, :2], axis=1)
            entry[k] = dict(
                travel=f["factor"][which, 128].tolist(),
                before=d[127],
                after=d[191],
                end=d[-1],
                mean=d[200:].mean(),
            )
    print(result)
    Path(__file__).with_name("incident.json").write_text(json.dumps(result, indent=1, default=float) + "\n")


def mix(self, rows, take, valid_source, legal, steps, raw):
    # Under a gain error, a still instrument is uninformative about the gain.
    # Keep past evidence only in the same physical session. Use ordinary
    # summaries if there was no supported predecessor.
    sensor = self.model.sensor

    def values(x):
        distance, angle = S.C.Where.noise(sensor, x)
        return torch.stack((distance, distance, angle), -1)

    mass = (1.0 - values(torch.zeros_like(steps)) / values(steps)).square().mean(-1)
    per = raw.new_zeros(legal.shape)
    per[legal] = mass
    per = per * take
    previous = getattr(self.h, "fact", None)
    if previous is None:
        return raw
    denominator = take.sum(1, keepdim=True).clamp_min(1)
    incoming = (rows * per[..., None]).sum(1)
    borrowed = previous * (denominator - per.sum(1, keepdim=True))
    out = (incoming + borrowed) / denominator
    return torch.where((self.h.source == valid_source)[:, None], out, raw)


def sensitive():
    return lagged.R.variants.replacement(
        lagged.installed,
        [
            (
                "                self.next.fact = result",
                "                self.next.fact = mix(self,rows,take,valid_source,legal,motion,result)",
            )
        ],
        mix=mix,
    )


def weighted():
    with sensitive()(), instrument.rename("lagged", "info"):
        J.run("lagged", J.TESTS)


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "single":
        single()
    elif k == "outcome":
        outcome()
    elif k == "weighted":
        weighted()
    elif k == "check":
        import stream_check

        with sensitive()(), patch.object(S.M.Movement, "verify_cue", True, create=True):
            stream_check.run("motion_weight_check")
    else:
        raise ValueError(k)
