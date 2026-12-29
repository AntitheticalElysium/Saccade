"""Matched hold-out replay summary, with the same address rule and cluster unit."""

from pathlib import Path
import numpy as np
import sys
import json
import cross
from cross import J

HERE = Path(__file__).resolve().parent


def stats(label, conditions=None):
    _, edge, maze, instant, source, cell, asking = J.eligible()
    n = len(maze)
    order = np.lexsort((cell, source, edge))
    latest = np.full(n, -1, dtype=int)
    latest[edge[order]] = order
    good = latest >= 0
    assert good.sum() == 7489
    true = J.records()["pose"].numpy()
    truth = J.rebase(true, true[:, :1])

    def rate(a):
        return np.bincount(maze, weights=a * good, minlength=J.N)

    denom = rate(good)
    table = {}
    arrays = {}
    keys = conditions or J.TESTS
    for case in keys:
        p = J.ROOT / (label + "-" + case + ".npz")
        if not p.exists():
            continue
        d = np.load(p)
        projection = J.addresses.project(d["sources"], d["prior"][maze[edge], instant[edge]], asking[edge])
        assert len(projection) == len(edge)
        v = rate(projection[latest])
        metric = np.linalg.norm(truth[..., :2] - d["post"][..., :2], axis=-1)
        x = dict(
            address=v, metres=metric[:, 200:].mean(1), g1=d["g1"][:, 1:].mean(1), cell=rate(d["weighted"])
        )
        arrays[case] = x
        table[case] = {k: (J.ratios(t, denom) if k in ("address", "cell") else J.ci(t)) for k, t in x.items()}
        if "factor" in d:
            logs = np.log(d["factor"][:, 64:960])
            table[case]["scale"] = np.exp(logs.mean((0, 1))).tolist()
            table[case]["blocks"] = np.exp(logs.reshape(J.N, -1, 64, 2).mean((0, 2))).tolist()
    comparison = {}
    for case, alt in [("intact", "count"), ("clean", "clean_count"), ("intact", "wrong")]:
        if case in arrays and alt in arrays:
            a, b = arrays[case], arrays[alt]
            effect = dict(
                address=J.ratios(a["address"] - b["address"], denom), metres=J.ci(a["metres"] - b["metres"])
            )
            for key in ("cell", "g1"):
                effect[key] = [v - 1 for v in J.bootratio(a[key], b[key])]
            comparison[f"{case}-{alt}"] = effect
    assert table
    print(label, {k: [round(x["address"][0] * 100, 2), round(x["metres"][0], 3)] for k, x in table.items()})
    for k, x in comparison.items():
        print(k, np.round(x["address"], 4), np.round(x["g1"], 4))
    report = dict(n=J.N, eligible=int(good.sum()), controls=comparison, scores=table)
    (HERE / (label + "_held.json")).write_text(
        json.dumps(report, default=float, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with cross.extra():
        for a in sys.argv[1:]:
            stats(a)
