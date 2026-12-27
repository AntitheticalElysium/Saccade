"""Same worlds, camera noise, actions, fixations and episode inputs in both branches.
Report price of serving during learning separately from the within-learner location test.
"""

import sys
from pathlib import Path
import json
import numpy as np
from expected import judge as J

HERE = Path(__file__).parent.resolve()


def match():
    trials = [json.loads((HERE / (label + ".json")).read_text()) for label in ("later", "shadow")]
    one, two = trials
    assert all(all(x["transferred"].values()) for x in trials)
    assert one["sources"] == two["sources"] and one["rate"] == two["rate"]
    assert len(one["history"]) == len(two["history"]) and one["history"][-1]["update"] == 1152
    assert all(
        x["rng"] == y["rng"] and x["digest"] == y["digest"] and x["update"] == y["update"]
        for x, y in zip(one["history"], two["history"])
    )
    assert one["history"][0]["g1"] == two["history"][0]["g1"]
    print("same initial loss, stream digest, rates, generators, parent and implementation")
    return dict(
        ancestor=one["sources"]["ancestor"],
        first_step=one["history"][0]["g1"],
        boundary=one["history"][-1]["digest"],
        last=one["history"][-1]["update"],
        rates=one["rate"],
    )


def score(suffix=""):
    report = match()
    _, edge, m, t, src, cell, target = J.eligible()
    latest = np.full(len(m), -1)
    order = np.lexsort((cell, src, edge))
    latest[edge[order]] = order
    ok = latest >= 0

    def by_lane(x):
        return np.bincount(m, x * ok, minlength=J.N)

    group = by_lane(ok)

    def load(label, kind):
        with np.load(J.ROOT / (label + suffix + "-" + kind + ".npz")) as f:
            answer = J.addresses.project(f["sources"][latest], f["prior"][m, t], target)
            return by_lane(answer), f["g1"][:, 1:].mean(1), by_lane(f["weighted"])

    def ratio(x, y):
        a, b, c = x
        d, e, f = y
        return dict(
            placement=J.ratios(a - d, group),
            g1=np.array(J.bootratio(b, e)) - 1,
            cell=np.array(J.bootratio(c, f)) - 1,
        )

    out = {}
    for kind in ("clean", "intact"):
        a = load("later", kind)
        c = load("later", "clean_count" if kind == "clean" else "count")
        contrasts = out[kind] = dict(
            correction=ratio(a, c),
            development=ratio(a, load("shadow", kind)),
            address=J.ratios(a[0], group),
        )
        if not suffix:
            contrasts["serving"] = ratio(a, load("laterblind", kind))
        print(kind)
        for k, v in contrasts.items():
            if isinstance(v, dict):
                print(k, *[np.round(t, 5) for t in v.values()])
    report.update(paired=out)
    (HERE / ("continuations" + suffix + ".json")).write_text(
        json.dumps(report, indent=1, default=lambda v: v.tolist(), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "check":
        match()
    elif sys.argv[1] == "held":
        import cross

        with cross.extra():
            score("72")
    else:
        score()
