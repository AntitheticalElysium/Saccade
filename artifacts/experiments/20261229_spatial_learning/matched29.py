"""Aggregate by environment before any resampling. Keep interventions within a fit separate from between-fit comparisons."""

import hashlib
from functools import lru_cache
import json
import sys
import numpy as np
import score29 as S
from factor29 import average_ci


@lru_cache(maxsize=20)
def identity(key):
    if key == "study-parent":
        return None
    path = S.RUN / key
    p = json.loads((path / "recipe.json").read_text())
    sig = p["signature"]
    trace = json.loads((path / "trace.json").read_text())
    assert trace[-1]["frames"] == 691200 and trace[-1]["updates"] == 1800
    assert len(trace) == 120 and len(p["order"]) == 120
    assert all(S.digest(S.HERE / f) == v for f, v in sig["code"].items())
    for f, v in sig["plan"].get("confidence_traces", {}).items():
        assert S.digest(S.HERE / f) == v
    if "projection_credit" in sig["plan"]:
        assert S.digest(S.HERE / "readout29.py") == sig["plan"]["projection_credit"]["source"]
    return dict(
        ck=S.digest(path / "latest.pt"),
        order=hashlib.sha256(json.dumps(p["order"]).encode()).hexdigest(),
        start=sig["arm"]["seed"],
        seconds=sum(r["seconds"] for r in trace),
        first={
            k: trace[0]["first"][k] for k in ["g1", "tsp", "reward", "reward_forecast", "field", "scale"]
        },
        risk=sum(r["loss"].get("deferred_norm", 0.0) for r in trace) / len(trace),
        gap=max(r["loss"].get("replay_gap", 0.0) for r in trace),
    )


def read(key, mode):
    path = f"dev-{key}-{mode}"
    hdr = json.loads((S.HERE / (path + ".json")).read_text())["header"]
    if key != "study-parent":
        true = identity(key)
        assert hdr["source"]["checkpoint"] == true["ck"]
        assert hdr["source"]["arm"]["seed"] == true["start"]
    assert hdr["source"]["draws"] == 4
    with np.load(S.RUN / (path + ".npz")) as a:
        return hdr["trajectory"], dict(a)


def merge(rows):
    assert rows
    out = {}
    for k in set.intersection(*(set(q) for q in rows)):
        z = np.stack([q[k] for q in rows])
        assert np.all(z[:, :, 0] == z[0, :, 0]) and z.shape[1:] == (96, 2)
        out[k] = z.mean(0)
    return out


def compare(a, b):
    fields = ["default:" + k for k in ("return", "ordinary", "whole", "recent", "wall", "object", "new")]
    fields += [
        "reward",
        "paid",
        "full:hit",
        "full:error16",
        "full:error64",
        "full:error256",
        "full:error768",
        "full:within256",
        "all:full_later",
        "distinct:full_later",
        "isolated:full_later",
    ]
    return {k: S.result(a[k], b[k]) for k in fields if k in a and k in b}


def within(a):
    out = {}
    for arm in (
        "off",
        "file",
        "weight",
        "deny",
        "now",
        "no_chunks",
        "no_moments",
        "other_chunks",
        "fresh",
        "earlier",
    ):
        for lab in ("return", "ordinary", "recent", "hit", "error256"):
            u, v = "full:" + lab, arm + ":" + lab
            if u in a and v in a:
                out[v] = S.result(a[u], a[v])
    return out


def process(labels):
    receipt = {k: identity(k) for k in labels if k != "study-parent"}
    versions = set()
    for k, v in receipt.items():
        versions.add(v["order"])
    assert len(versions) == 1
    # First forward before any parameter change must match for the default initialization.
    first = {json.dumps(row["first"], sort_keys=True) for row in receipt.values() if row["start"] == 1381}
    assert len(first) <= 1
    out = dict(runs=receipt)
    for sensor in ("poor", "good", "clean"):
        pairs = [read(k, sensor) for k in labels]
        assert len({m for m, _ in pairs}) == 1
        out[sensor] = summarize(labels, pairs)
    return out


def summarize(labels, pairs):
    z = {key: x for key, (_, x) in zip(labels, pairs)}
    if {"study-joint", "study-local", "repeat-joint", "repeat-local"}.issubset(z):
        out = {}
        for seed in ("study", "repeat", "mean"):
            ys = ["study", "repeat"] if seed == "mean" else [seed]
            x, y = [merge([z[m + "-" + k] for m in ys]) for k in ("joint", "local")]
            row = out[seed] = dict(
                versus_local=compare(x, y), within_joint=within(x), within_local=within(y)
            )
            if "study-parent" in z:
                row.update(
                    joint_vs_parent=compare(x, z["study-parent"]),
                    local_vs_parent=compare(y, z["study-parent"]),
                )
            for i, size in enumerate(("small", "large")):
                ix = np.array([(g + j) % 2 == i for g, j in S.selection("dev")])
                sub = lambda d: {k: v[ix] for k, v in d.items()}
                row[size] = compare(sub(x), sub(y))
        return out
    first = z[labels[0]]
    return dict(within=within(first), comparisons={k: compare(first, z[k]) for k in labels[1:]})


if __name__ == "__main__":
    args = sys.argv[2:]
    data = process(args)
    S.write("matched_" + sys.argv[1], data)
    print("checked", sys.argv[1], args)
    for mode in ("poor", "good", "clean"):
        row = data[mode]
        result = row.get("comparisons") or {"mean": row["mean"]["versus_local"]}
        print(
            mode,
            [
                (k, np.round(np.array(q["default:return"]["relative"]) * 100, 3))
                for k, q in result.items()
            ],
        )
