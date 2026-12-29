"""Measure time and peak pressure with the same exposure.
Control the frequency of full Python garbage collection, not trajectory length.
"""

import sys
import gc
import json
from pathlib import Path
import numpy as np
from unittest.mock import patch
import stable
import scaled_live as F
import stages
import end_check as E

HERE = Path(__file__).resolve().parent


class Periodic:
    tick = 0

    def collect(self):
        self.tick += 1
        return gc.collect(2 if (self.tick - 1) % 8 == 0 else 1)


def run(tag):
    assert tag in ("long", "short")
    args = (256, 52, 4, "retained") if tag == "long" else (64, 40, 8, "rapid")
    measure = Periodic()
    visits = [0, 0]
    op = E.keep.Down
    old = op.forward

    def record(ctx, x, w, slot):
        visits[int(bool(slot))] += 1
        return old(ctx, x, w, slot)

    name = "margin_" + tag
    with (
        stable.use(),
        F.use("frozen"),
        patch.object(F.scale.Scalar, "mode", "off"),
        patch.object(E, "init", stages.other(4909)),
        patch.object(E, "gc", measure),
        patch.object(op, "forward", staticmethod(record)),
    ):
        E.run(name, *args, "full")
    assert visits[0] == visits[1]
    if tag == "long":
        assert visits[0] == 52 * 8 * 8
    data = [json.loads((HERE / (name0 + "_" + tag + ".json")).read_text()) for name0 in ("wide", "margin")]
    sets = []
    for d in data:
        rows = d["times"][d["warm"] :]
        sets.append(
            dict(
                rate=float(np.mean([r["seconds"] + r["collect"] for r in rows])),
                peak=d["peak"],
                maxheld=max(x["held"] for x in rows),
                maxreserve=max(x["reserved"] for x in rows),
                held_range=[float(np.mean([x["held"] for x in f])) for f in np.array_split(rows, 4)],
            )
        )
    a, b = data

    def values(ax):
        return np.array([[*q["objectives"], q["norm"]] for q in ax["times"]])

    def counters(ax):
        return [[q[k] for k in ("version", "labels", "rows", "cursor", "head_updates")] for q in ax["times"]]

    error = np.abs(values(a) - values(b))
    change = (error / np.abs(values(a)).clip(min=0.001)).max(0)
    summary = dict(
        timing=sets,
        delta=change.tolist(),
        max_error=error.max(0).tolist(),
        counters=counters(a) == counters(b),
        n=measure.tick,
        reuse=visits,
    )
    print(summary)
    (HERE / ("test_" + name + ".json")).write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
