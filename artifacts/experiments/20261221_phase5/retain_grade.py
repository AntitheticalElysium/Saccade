"""Separate, post-hoc assessment of the single predeclared continuation-rate change."""

import json, numpy as np
from pathlib import Path
from analyse import C, R, bootstrap, entry, avg
from checks import study


def events():
    main = np.load(R / "cases.npz")
    p = np.load(R / "visual.npz")
    g = np.load(R / "guard.npz")
    files = [dict(np.load(C / "steady/visual" / f"{w}.npz")) for w in range(216, 312)]
    x = np.concatenate([d["on"] for d in files]).astype(float)
    np.testing.assert_array_equal(np.concatenate([d["reference"] for d in files]), p["real"][:, 0])
    s = np.stack([d["guard"] for d in files]).astype(float)
    panel = {
        "steady": x,
        **{k: p[k] for k in ["joint", "space", "parent", "soft"]},
        **{k: np.concatenate([d[k] for d in files]).astype(float) for k in ["wrong", "deny"]},
    }
    w = bootstrap(96)
    result = {}
    guard = {}
    for ref, z in panel.items():
        current = {}
        for k in ("change", "occluded", "stable", "sleep", "ordinary"):
            mask = main["kind"] == k
            idx = main["world"][mask] - 216
            sums = lambda u: np.bincount(idx, weights=u[mask], minlength=96)
            count = np.bincount(idx, minlength=96)
            summary = lambda v: avg(sums(v), count, w)
            if k in ("ordinary", "sleep"):
                a, b = sums(x[:, 2]), sums(z[:, 2])
                current[k] = (
                    summary(x[:, 2])
                    if ref == "steady"
                    else entry(a.sum() / b.sum() - 1, (w @ a) / (w @ b) - 1)
                )
            else:
                current[k] = summary(x[:, 0] if ref == "steady" else x[:, 0] - z[:, 0])
        result[ref] = current
        if ref in g:
            u = {}
            for i, name in enumerate(("periphery", "fine", "light")):
                a, b = s[:, :, i].mean(1), g[ref][:, :, i].mean(1)
                u[name] = entry(a.sum() / b.sum() - 1, (w @ a) / (w @ b) - 1)
            guard[ref] = u
    np.savez_compressed(R / "steady_cases.npz", guard=s, **panel)
    return dict(events=result, guard=guard)


def forecasts(second=False):
    if not second:
        z = {}
        for name in ("joint", "space", "belief", "steady", "parent"):
            p = [dict(np.load(C / name / f"forecast{i}.npz")) for i in range(4)]
            for k in p[0] if name == "steady" else ["on"]:
                z[name if k == "on" else k] = np.stack([v[k] for v in p]).astype(float).sum(-1).mean(2)
    else:
        z = {
            k: np.stack([np.load(C / f"held_{k}{i}.npz")["on"] for i in range(48)], 1).astype(float).mean(2)
            for k in ("joint", "space", "belief", "steady")
        }
    w = bootstrap(z["joint"].shape[1])
    result = {}
    for k, u in z.items():
        p = -u if k == "steady" else z["steady"] - u
        row = {}
        for nm, q in zip(["standard", "clocks", "damage", "both", "all"], [*p, p.mean(0)]):
            row[nm] = entry(q.mean(), (w @ q) / len(q))
        result[k] = row
    np.savez_compressed(R / ("steady_later.npz" if second else "steady_law.npz"), **z)
    return result


def main():
    tr = study("steady")

    def records(n):
        return [json.loads(x) for x in (C / n / "trace.jsonl").read_text().splitlines()]

    joint = records("joint")
    steady = records("steady")
    for a, b in zip(joint, steady, strict=True):
        assert a["lr"] == b["lr"] * 4 and all(a[k] == b[k] for k in ["t", "ids", "L", "group", "update"])
    print("training verified", flush=True)
    out = dict(trace=tr, time=steady[-1]["active"], forecast=forecasts())
    if (C / "steady/visual/311.npz").exists():
        out.update(events())
    if (C / "held_steady47.npz").exists():
        out["additional"] = forecasts(True)
    for k in ["forecast", "additional", "events", "guard"]:
        if k not in out:
            continue
        for name, r in out[k].items():
            z = r.get("all", r.get("change", r.get("periphery")))
            print(k, name, *np.round([z["value"], *z["ci"]], 6))
    (R / "retention.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
