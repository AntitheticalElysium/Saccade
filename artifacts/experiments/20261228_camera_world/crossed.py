"""Complete the controlled comparisons for the preferred physical read."""

import copy
from contextlib import nullcontext
import sys, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import support
import one_view
import instrument
import cross
from cross import J
from expected import S

HERE = Path(__file__).parent.resolve()


def borrow(real):
    def incorrect(model, tape, camera, st, *a, **kw):
        rows = copy.copy(st)
        for key in ("look", "point", "camera_var"):
            v = getattr(st, key)
            assert len(v) > 1
            setattr(rows, key, v.roll(1, dims=0))
        return real(model, tape, camera, rows, *a, **kw)

    return incorrect


def run(tag):
    controls = ["intact", "clean", "count", "clean_count", "wrong"]
    with support.use(), one_view.use(), instrument.rename("pilot", "protectedslope" + tag):
        J.run("pilot", controls)
        with patch.object(S, "prepare", borrow(S.prepare)):
            J.run("pilot", ["foreign"])


def score(tag):
    _, ix, maze, t, s, slot, target = J.eligible()
    order = np.lexsort((slot, s, ix))
    latest = np.full(len(t), -1)
    latest[ix[order]] = order
    use = latest >= 0
    count = use.sum()
    known = np.bincount(maze[use], minlength=J.N)
    base = "pilotcue72" if tag else "pilotscaled"
    label = "pilotprotectedslope" + tag
    loc = "pilotprotectedonly" + tag
    truth = J.records()["pose"].numpy()
    real = J.rebase(truth, truth[:, :1])
    rows = {}
    for current, physical in (("clean", "clean_count"), ("intact", "count")):
        cases = dict(
            count=(base, physical), optical=(label, physical), map=(loc, current), both=(label, current)
        )
        if current == "intact":
            cases.update(wrong=(label, "wrong"), foreign=(label, "foreign"))

        def collect(val):
            return np.bincount(maze, val * use, minlength=J.N)

        table = rows[current] = {}
        raw = {}
        for k, (file, kind) in cases.items():
            with np.load(J.ROOT / (file + "-" + kind + ".npz")) as f:
                hits = J.addresses.project(f["sources"], f["prior"][maze[ix], t[ix]], target[ix])
                some = np.bincount(ix, hits, minlength=len(t)) > 0
                err = np.linalg.norm(f["post"][:, :, :2] - real[:, :, :2], axis=-1)
                raw[k] = dict(
                    new=collect(hits[latest]),
                    any=collect(some),
                    mae=err[:, 200:].mean(1),
                    max=err.max(1),
                    g1=f["g1"][:, 1:].mean(1),
                    cell=collect(f["weighted"]),
                )
            table[k] = {
                i: (J.ratios(d, known) if i in ("new", "any", "cell") else J.ci(d)) for i, d in raw[k].items()
            }
            print(tag, current, k, *[round(float(table[k][i][0]), 4) for i in ["new", "any", "mae", "g1"]])
        contrast = table["contrast"] = {}
        winner = raw["both"]
        for k, v in raw.items():
            if k == "both":
                continue
            contrast[k] = dict(
                new=J.ratios(winner["new"] - v["new"], known),
                any=J.ratios(winner["any"] - v["any"], known),
                position=J.ci(winner["mae"] - v["mae"]),
                g1=np.array(J.bootratio(winner["g1"], v["g1"])) - 1,
                cell=np.array(J.bootratio(winner["cell"], v["cell"])) - 1,
                wins=int((winner["mae"] < v["mae"]).sum()),
            )
        table["peak"] = float(winner["max"].max())
    (HERE / ("all_routes" + tag + ".json")).write_text(
        json.dumps(
            dict(n=J.N, sources=int(count), results=rows),
            indent=1,
            allow_nan=False,
            default=lambda v: v.tolist(),
        )
        + "\n"
    )


if __name__ == "__main__":
    mode, which = sys.argv[1:]
    extra = which == "second"
    with cross.extra() if extra else nullcontext():
        (score if mode == "score" else run)("72" if extra else "")
