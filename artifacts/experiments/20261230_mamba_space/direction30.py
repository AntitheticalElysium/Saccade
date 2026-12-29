"""Decompose the observed displacement error. No reweighting is applied inside the network."""

import sys, json, numpy as np
from score30_base import HERE, OLD, write, sha
import physical29 as J
from score29 import selection, boots, ci


def interval(d):
    y = np.asarray(d, float).mean(1)
    assert y.shape == (96,) and np.isfinite(y).all()
    return [float(y.mean()), *ci(boots(len(y)) @ y / len(y))]


def collect(name, mode):
    folder = OLD if name.startswith("study-") else HERE
    record = json.loads((folder / f"dev-{name}-{mode}.json").read_text())["header"]
    rows = []
    peak = 0.0
    for i, (g, j) in enumerate(selection("dev")):
        path = folder / "run" / "evaluation-dev" / name / f"{mode}-{g}-{j}.npz"
        assert sha(path) == record["paths"][i]
        with np.load(path) as x:
            p = x["pose"].astype(float)
            true = J.raw(g)[0][j]
            t = np.arange(16, 1001, 11)
            t = t[t >= 256]
            s = t - 256
            before = p[t - 1, 2]
            actual = J.turn(p[t, 2] - true[t, 2], true[s, :2] - true[t, :2])
            shift = actual - (p[s, :2] - p[t, :2])
            gauges = x["gauges"].tolist()
            scores = x["pose_errors"]
            peak = max(
                peak, abs(scores[gauges.index("raw"), 5, 0] - J.norm(shift).mean())
            )
            values = dict(required=J.turn(-before, shift))
            for key in (
                "full",
                "now",
                "fresh",
                "other_chunks",
                "no_chunks",
                "no_moments",
                "deny",
            ):
                if "field_" + key not in x.files:
                    continue
                H = x["field_" + key][t].astype(float)
                new = np.einsum("ndi,ni->nd", H, J.dates[s] - J.dates[t])
                values[key] = J.turn(-before, new)
                peak = max(
                    peak,
                    abs(scores[gauges.index(key), 5, 0] - J.norm(shift - new).mean()),
                )
            rows.append(values)
    assert peak < 0.0001, peak
    return {k: np.stack([v[k] for v in rows]) for k in rows[0]}, peak


def measures(c, e):
    l = J.norm(e)
    bias = J.norm(c)
    z = (c * e).sum(-1)
    tangent = np.where(l < 1.0e-8, -bias, z / np.maximum(l, 1.0e-12))
    prop = (z / np.maximum(bias**2, 1.0e-20)).clip(0, 1)
    best = l - J.norm(e - c * prop[..., None])
    assert np.min(best) > -1.0e-7 and np.max(best - np.maximum(0, tangent)) < 1.0e-7
    summary = dict(
        movement=bias,
        slope=tangent,
        positive=np.maximum(tangent, 0),
        best=best,
        unit=(tangent / bias.clip(1.0e-12)),
    )
    for a, name in [(1, "actual"), (0.5, "half"), (0.25, "quarter")]:
        summary[name] = l - J.norm(e - a * c)
        assert (
            np.max(summary[name] - a * tangent) < 1.0e-6
            and np.max(summary[name] - best) < 1.0e-6
        )
    return summary


def run(name):
    data = {}
    out = {}
    for m in ("clean", "poor", "good"):
        z, gap = collect(name, m)
        data[m] = z
        q = out[m] = dict(gap=gap, original=interval(J.norm(z["required"])))
        e = z.pop("required")
        z["other"] = z["full"][np.arange(96) ^ 2]
        z["intact"] = data["clean"]["full"]
        vals = {k: measures(c, e) for k, c in z.items()}
        for k, v in vals.items():
            q[k] = {f: interval(u) for f, u in v.items()}
            q[k]["better_slope"] = interval(vals["full"]["slope"] - v["slope"])
        v = q["full"]
        print(
            name,
            m,
            "original, change size, slope, saving, upper",
            round(q["original"][0] * 100, 2),
            [round(v[f][0] * 100, 3) for f in ("movement", "slope", "actual", "best")],
            flush=True,
        )
    write("direction_" + name, dict(results=out, code=sha(__file__)))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
