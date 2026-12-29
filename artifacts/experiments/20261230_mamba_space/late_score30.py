"""Paired readout of the predeclared later-query comparison."""

from score30_base import HERE, write, sha
import scan_review as A
import json, numpy as np

NAMES = ["pooled", "later", "reference", "lateref"]
TIERS = ("distinct", "all", "isolated")


def metrics(a, b):
    row = {}
    for level in TIERS:
        for item in ("", "ray_"):
            stem = level + ":full_" + item
            report = row[level + ("_ray" if item else "_objects")] = {}
            past = a[stem + "gone"]
            future = a[stem + "later"]
            report["change"] = A.reduce(future, past)
            report["earlier"] = A.reduce(past, b[stem + "gone"])
            report["later"] = A.reduce(future, b[stem + "later"])
            assert np.array_equal(future[:, 0], past[:, 0])

            def delta(z):
                return np.stack(
                    [
                        z[stem + "later"][:, 0],
                        z[stem + "later"][:, 1] - z[stem + "gone"][:, 1],
                    ],
                    1,
                )

            report["joint_change"] = A.reduce(delta(a), delta(b))
            report["later_vs_reported"] = A.reduce(
                future, a[level + (":file_ray" if item else ":file")]
            )
    return row


def case(k, m):
    a = {s: A.read(k, "full", s, m) for s in A.SEEDS}
    a["mean"] = {
        item: np.mean([a[s][item] for s in A.SEEDS], axis=0) for item in a[A.SEEDS[0]]
    }
    return a


def run():
    settings = json.loads((HERE / "later_check.json").read_text())
    assert settings["gpu"] and settings["design"]["program"] == sha(HERE / "later30.py")
    for name in settings["design"]["arms"]:
        r = json.loads((HERE / ("scan_train_" + name + ".json")).read_text())
        assert r["delayed"] == settings["design"]["program"]
    evaluation = A.evaluate([x + "_full" for x in NAMES], A.SEEDS)
    results = {}
    for k, v in [("later", "pooled"), ("lateref", "reference")]:
        rows = results[k] = {}
        for mode in A.SCALES:
            p, q = case(k, mode), case(v, mode)
            rows[mode] = {s: metrics(p[s], q[s]) for s in p}
    write("timing_comparison", dict(original=evaluation, holding=results))


if __name__ == "__main__":
    run()
