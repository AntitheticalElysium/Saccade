"""Recompute published effects from the per-step artifacts, independent of the report tables."""

import numpy as np
from pathlib import Path
import json
import hashlib

R = Path(__file__).resolve().parent
C = R / "run"


def read(name):
    return json.loads((R / (name + ".json")).read_text())


def weights(n, seed=621125):
    return np.random.default_rng(seed).multinomial(n, [1 / n] * n, 10000)


def compare(d, mu, values):
    np.testing.assert_allclose(d["value"] if "value" in d else d["mean"], mu, atol=1e-8, rtol=0)
    np.testing.assert_allclose(d["ci"], np.percentile(values, [2.5, 97.5]), atol=1e-8, rtol=0)


def main():
    checks = {}
    epi = read("manifest")
    new = read("independent_manifest")
    maps = set(x for group in epi.values() for x in group["hashes"])
    for chunk in new:
        assert all(row["eps"] == chunk[0]["eps"] and row["hashes"] == chunk[0]["hashes"] for row in chunk)
        assert not maps.intersection(chunk[0]["hashes"]) and len(set(chunk[0]["hashes"])) == 24
        maps.update(chunk[0]["hashes"])
        for k in range(24):
            u, v, s, t = [row["rules"][k] for row in chunk]
            assert not u and not set(v) & set(s) and t == {**v, **s}
    checks["independent_maps"] = 48
    for token, src, model in [("forecast", "forecast", 24), ("replication", "held", 48)]:
        w = weights(model)
        report = read(token)
        if token == "forecast":
            z = {}
            for arm in ["space", "joint", "belief", "parent", "soft", "scaffold"]:
                data = [dict(np.load(C / arm / f"forecast{k}.npz")) for k in range(4)]
                for key in data[0]:
                    x = np.stack([d[key] for d in data]).astype(float)
                    assert x.shape == (4, 24, 2000, 2)
                    z[arm if key == "on" else arm + "_" + key] = x.mean(2)
            n = 0
            for k, row in report.items():
                terms = k.split("-vs-")
                val = -z[k] if len(terms) == 1 else z[terms[0]] - z[terms[1]]
                for component, p in [("joint", val.sum(2)), ("reward", val[:, :, 0]), ("cont", val[:, :, 1])]:
                    for name, y in zip(["standard", "clocks", "damage", "both", "all"], [*p, p.mean(0)]):
                        compare(row[component][name], y.mean(), (w @ y) / model)
                        n += 1
            checks["main_forecast"] = n
        else:
            n = 0
            raw = np.load(R / "replication.npz")
            for key, row in report.items():
                v = raw[key]
                for name, y in zip(["standard", "clocks", "damage", "both", "overall"], [*v, v.mean(0)]):
                    compare(row[name], y.mean(), (w @ y) / model)
                    n += 1
                for h, mask in [("first", raw["first"]), ("later", 2000 - raw["first"])]:
                    count = mask.sum(0)
                    y = raw[key + "_" + h]
                    compare(row[h], y.sum() / count.sum(), (w @ y) / (w @ count))
                    n += 1
            for key in ("cut", "permuted", "wrong", "damage", "clocks", "lag32", "lag8", "uniform_old"):
                assert (raw[key + "_first"] == 0).all()
            checks["replication"] = n
    v = np.load(R / "visual.npz")
    case = np.load(R / "cases.npz")
    assert list(np.unique(case["world"])) == list(range(216, 312))
    w = weights(96)
    n = 0
    for key, d in read("visual").items():
        parts = key.split("-vs-")
        a = v[parts[0]]
        b = v[parts[1]] if len(parts) == 2 else 0 * a
        for g, measure in d.items():
            idx = case["kind"] == g
            wid = case["world"][idx] - 216
            den = np.bincount(wid, minlength=96)
            agg = lambda x: np.bincount(wid, weights=x[idx], minlength=96)
            for j, k in enumerate(("accuracy", "cell", "full", "logp")):
                if k not in measure:
                    continue
                s = agg(a[:, j]) - agg(b[:, j])
                compare(measure[k], s.sum() / den.sum(), (w @ s) / (w @ den))
                n += 1
            if "relative" in measure:
                u, y = agg(a[:, 2]), agg(b[:, 2])
                compare(measure["relative"], u.sum() / y.sum() - 1, (w @ u) / (w @ y) - 1)
                n += 1
    checks["sampled"] = n
    v = np.load(R / "guard.npz")
    n = 0
    for k, row in read("guard").items():
        for i, role in enumerate(["periphery", "fine", "light"]):
            if "-vs-" in k:
                a, b = [v[y][:, :, i].mean(1) for y in k.split("-vs-")]
                compare(row[role], a.sum() / b.sum() - 1, (w @ a) / (w @ b) - 1)
            else:
                assert abs(row[role] - v[k][:, :, i].mean()) < 1e-8
            n += 1
    checks["visual_guard"] = n
    assert read("origin") == read("restart")
    q = read("kernels") + read("crossed_kernels")
    assert all(v["begin"] == q[0]["begin"] for v in q)
    assert len(set(x["loss"]["reward_forecast_1"] for x in q)) > 1
    checks["configurations"] = len(q)
    if (R / "sleep.npz").exists():
        data = np.load(R / "sleep.npz")
        y = data["score"].astype(float)
        hist = case["kind"] == "sleep"
        for k in ["world", "t"]:
            np.testing.assert_array_equal(data[k], case[k][hist])
        assert np.isfinite(y).all()
        assert y.shape == (380, 6, 12, 3)
        n = np.bincount(data["world"] - 216, minlength=96)
        w = weights(96, 227801)
        names = ["legacy", "legacy_empty", "label", "label_empty", "live", "live_empty"]
        for name, r in read("sleep").items():
            ks = name.split("-vs-")
            a = y[:, names.index(ks[0]), :, 0]
            if len(ks) == 2:
                a = a - y[:, names.index(ks[1]), :, 0]
            sums = np.bincount(data["world"] - 216, weights=a.mean(1), minlength=96)
            compare(r["mse"], a.mean(), (w @ sums) / (w @ n))
        controls = np.load(R / "exchange.npz")
        np.testing.assert_array_equal(controls["joint"], np.load(R / "visual.npz")["joint"])
        checks["rerendered_sleep"] = 380 * 12 * 6
    print(checks)
    (R / "scores_checked.json").write_text(json.dumps(checks, indent=1) + "\n")


if __name__ == "__main__":
    main()
