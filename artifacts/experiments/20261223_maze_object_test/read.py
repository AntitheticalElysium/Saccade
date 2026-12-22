"""Reads the object test's answers (probe.py), with intervals over the test mazes. -> results.json and a table
    python read.py [SOURCE ...]"""
import json, sys

import numpy as np

from probe import OUT

COLS = ("maze", "objects", "t", "object", "seen", "found", "on_other", "margin", "prompted", "centre", "filled")


def share(v, m, maze, draws=4000):
    ids, inv = np.unique(maze[m], return_inverse=True)
    s, c = np.bincount(inv, v[m]), np.bincount(inv)
    i = np.random.default_rng(0).integers(len(ids), size=(draws, len(ids)))
    return [round(100 * float(x), 1) for x in (s.sum() / c.sum(), *np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5]))]


out = {}
for source in sys.argv[1:] or ("raw", "blind"):
    source = source.replace("/", "-")
    z = np.load(OUT / f"{source}-0.npz")
    r = dict(zip(COLS, z["rows"].T))
    seen, said, maze = r["seen"] == 1, r["margin"] > z["threshold"], r["maze"]
    good = r["found"] * said
    groups = {"all seen before": seen, "  9x9": seen & (r["objects"] == 3), "  15x15": seen & (r["objects"] == 6), "  never asked for before": seen & (r["prompted"] == 0),
              "  never filled half a patch": seen & (r["filled"] == 0), "  a right answer exists": seen & (r["centre"] == 1), "  never filled half a patch, a right answer exists": seen & (r["filled"] == 0) & (r["centre"] == 1),
              "  never asked for before, a right answer exists": seen & (r["prompted"] == 0) & (r["centre"] == 1)}
    out[source] = {"found (says where, and is right)": {k: [int(m.sum()), *share(good, m, maze)] for k, m in groups.items() if m.sum() > 20},
                   "says where, and is wrong": share((said & (r["found"] == 0)).astype(float), seen, maze), "never seen: says so": share((~said).astype(float), ~seen, maze)}
    if "swapped" in z.files:
        s = dict(zip(COLS, z["swapped"].T))
        out[source]["asked for another object, points at that one"] = share(s["on_other"], s["seen"] == 1, s["maze"])
        out[source]["asked for another object, still points at the first"] = share(s["found"], s["seen"] == 1, s["maze"])
    out[source]["other seeds, found"] = [round(100 * float((q := np.load(OUT / f"{source}-{k}.npz"))["rows"][q["rows"][:, 4] == 1, 5].mean()), 1) for k in (1, 2) if (OUT / f"{source}-{k}.npz").exists()]
json.dump(out, open("results.json", "w"), indent=1)
for s, r in out.items():
    print(f"\n{s}")
    for k, v in r.items():
        if isinstance(v, dict):
            for g, q in v.items():
                print(f"  {k + ', ' + g.strip() if g == 'all seen before' else '    ' + g:62s} {q[1]:5.1f}% [{q[2]:.1f}, {q[3]:.1f}]   {q[0]} questions")
        else:
            print(f"  {k:62s} {v}")
