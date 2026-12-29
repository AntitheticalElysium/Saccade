"""Predeclared comparisons across clocks, credit boundaries and seeds. No frames are independent replicates."""

import json, sys
import numpy as np
from score30_base import HERE, OLD, write, sha
from score29 import result
from factor29 import average_ci

SCALES = ("poor", "good", "clean")
KINDS = ("pooled", "tag", "dated", "reference")
SEEDS = (1381, 2227)
LENGTHS = ("full", "truncated")


def read(kind, grad, seed, mode):
    name = f"{kind}_{grad}_{seed}"
    score = json.loads((HERE / f"scan_scores_{name}.json").read_text())
    train = json.loads((HERE / f"scan_train_{name}.json").read_text())
    assert train["source"] == sha(HERE / "channel30.py")
    path = HERE / "run" / f"scan_{name}_{mode}.npz"
    assert sha(path) == score[mode]["source"]
    with np.load(path) as f:
        tab = dict(f)
    assert tab["file:hit"][:, 0].sum() == 9944
    return tab


def reduce(a, b):
    t = result(a, b)
    return {k: q for k, q in t.items() if k in ("left", "right", "difference", "cases")}


def judgment(a, ref):
    report = {}
    for m in ("poor", "good", "clean"):
        z = a[m]
        e = z["full:err256"]
        h = z["full:hit"]
        row = report[m] = dict(
            position=reduce(e, z["raw:err256"]),
            placement=reduce(h, z["file:hit"]),
            scale=average_ci(z["full:coverage"]),
            benefit=reduce(e, ref[m]["full:err256"]),
            hidden=reduce(z["distinct:full_later"], z["distinct:full_gone"]),
        )
        for name in ("wrong", "last", "local64", "exchange"):
            alt = name + ":err256"
            if alt in z:
                row[name] = reduce(e, z[alt])
    clean = report["clean"]["placement"]["difference"][1] >= -0.02
    good = True
    for m in ("good", "poor"):
        v = report[m]
        ref_gain = report[m]["position"]["right"] - report[m]["benefit"]["right"]
        v["ratio"] = (
            -v["position"]["difference"][0] / ref_gain if ref_gain > 0 else None
        )
        v["direction"] = all(
            v[k]["difference"][2] < 0 for k in ("position", "last") if k in v
        )
        v["placed"] = v["placement"]["difference"][1] > 0
        good = (
            good
            and v["direction"]
            and v["placed"]
            and ref_gain > 0
            and v["ratio"] >= 0.5
        )
    report["meets_all"] = bool(clean and good)
    return report


def evaluate(names, seeds):
    table = {}
    for name in names:
        k, l = name.split("_")
        for m in SCALES:
            rows = {s: read(k, l, s, m) for s in seeds}
            pool = {
                q: np.mean([z[q] for z in rows.values()], 0) for q in rows[seeds[0]]
            }
            for s, z in [*rows.items(), ("pooled", pool)]:
                table.setdefault(name, {}).setdefault(s, {})[m] = z
    results = {}
    for k in names:
        code = k.split("_")[1]
        ref = table["reference_" + code]
        results[k] = {s: judgment(a, ref[s]) for s, a in table[k].items()}
        for peer in names:
            if k == peer:
                continue
            order = {}
            for m in SCALES:
                a, b = table[k]["pooled"][m], table[peer]["pooled"][m]
                order[m] = {q: reduce(a[q], b[q]) for q in ("full:err256", "full:hit")}
            results[k].setdefault("peers", {})[peer] = order
        v = results[k]["pooled"]
        print(
            k,
            [
                (
                    m,
                    round(v[m]["position"]["left"], 3),
                    round(v[m]["placement"]["left"] * 100, 2),
                    round(v[m].get("last", {"right": 0})["right"], 3),
                )
                for m in SCALES
            ],
            v["meets_all"],
            flush=True,
        )
    return results


if __name__ == "__main__":
    names = (
        sys.argv[1].split(",")
        if len(sys.argv) > 1
        else [k + "_" + l for k in KINDS for l in LENGTHS]
    )
    z = evaluate(names, SEEDS)
    if len(names) == 8:
        write("scan_comparison", z)
