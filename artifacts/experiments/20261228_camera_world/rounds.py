"""Intervene on geometry, Mamba's state or the ordinary situation read, independently."""

import json, sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
import torch
import support, scale, one_view, instrument
from expected import R
from cross import J, extra
import countercheck

HOME = Path(__file__).resolve().parent
MODES = ("neutral", "parallel", "silence", "other", "empty")


@contextmanager
def rule(name, totals):
    root = scale.Scalar
    call = root.update
    ordinary = R.M.Recollection.ask
    start = None

    def ask(net, q, key, what, born, now, gone, k):
        totals["usual"] += 1
        if name == "empty":
            totals["muted"] += 1
            born = torch.full_like(born, -1)
        return ordinary(net, q, key, what, born, now, gone, k)

    def update(net, k, sub, x0, P0, u, first, state, visible, past, fast):
        nonlocal start
        totals[k] += 1
        if k == 0:
            start = state
        if name == "parallel" and k != 0:
            assert start is not None
            state = start
        if name == "other":
            assert len(sub) == 2 * J.BATCH
            # Two copies of the same streams are the two gradient roots.
            # Never confuse a gradient copy with the foreign-state control.
            sub = sub.unflatten(0, (2, J.BATCH)).roll(1, 1).flatten(0, 1)
        result = call(net, k, sub, x0, P0, u, first, state, visible, past, fast)
        if name == "silence" and k != 2:
            return torch.zeros_like(result[0]), *result[1:]
        return result

    with patch.object(root, "update", update), patch.object(R.M.Recollection, "ask", ask):
        yield totals


def run(name, b):
    assert name in MODES
    counts = Counter()
    real = J.A.context

    @contextmanager
    def entered(*args, **kw):
        # The trainer specializes the original source at entry. Observe that installed version.
        with real(*args, **kw), rule(name, counts):
            yield

    tag = "72" if b == "second" else ""
    with (
        extra() if tag else nullcontext(),
        support.use(),
        one_view.use(),
        patch.object(J.A, "context", entered),
        instrument.rename("pilot", "round" + name + tag),
    ):
        J.run("pilot", ["clean", "intact"] if name != "neutral" else ["intact"])
        if counts:
            assert counts[0] == counts[1] == counts[2]
            assert counts["usual"] == 3 * counts[0]
            if name == "empty":
                assert counts["muted"] == counts["usual"]
            print(name, counts)
        if name == "neutral":
            with (
                np.load(HOME / "run" / ("pilotroundneutral" + tag + "-intact.npz")) as a,
                np.load(HOME / "run" / ("pilotprotectedslope" + tag + "-intact.npz")) as x,
            ):
                assert a.files == x.files
                r = {k: float(abs(a[k] - x[k]).max()) for k in a.files}
                assert max(r.values()) == 0, r
                save("round_control", r)


def save(name, obj):
    (HOME / (name + ".json")).write_text(
        json.dumps(obj, allow_nan=False, indent=1, default=lambda v: v.tolist()) + "\n"
    )


def score(group, *which):
    tag = "72" if group == "second" else ""
    correct = "pilotprotectedslope" + tag
    count = "pilotcue72" if tag else "pilotscaled"
    results = {}
    with extra() if tag else nullcontext():
        for name in which:
            path = "pilotround" + name + tag
            countercheck.compare(path, correct, count)
            d = json.loads((HOME / (path + "_paired.json")).read_text())
            row = results[name] = {}
            warning = False
            for k in ("clean", "intact"):
                j = d[k]
                u = row[k] = {
                    key: j[key] for key in ("measured", "mean", "paired", "risk_after", "max_after")
                }
                for metric, threshold in (("placement", 0.01), ("g1", 0.0025)):
                    if abs(j["paired"][metric][0]) >= threshold:
                        warning = True
                print(
                    name,
                    k,
                    "points",
                    np.round(np.array(u["paired"]["placement"]) * 100, 3),
                    "g1",
                    np.round(np.array(u["paired"]["g1"]) * 100, 4),
                )
            row["follow"] = warning
    save("rounds" + tag, results)


if __name__ == "__main__":
    op, b, *names = sys.argv[1:]
    assert b in ("first", "second") and all(k in MODES for k in names)
    if op == "test":
        for k in names:
            run(k, b)
    elif op == "score":
        score(b, *names)
    else:
        raise ValueError(op)
