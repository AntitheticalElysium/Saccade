"""Cluster resampling of paired predictions. No trained model is involved in significance tests."""

from pathlib import Path
import numpy as np, json, itertools, sys

R = Path(__file__).resolve().parent
C = R / "run"
A = ["joint", "space", "belief", "soft", "scaffold", "parent"]
N = ["standard", "clocks", "damage", "both"]


def dump(name, data):
    (R / (name + ".json")).write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")


def bootstrap(size):
    return np.random.default_rng(621125).multinomial(size, np.full(size, 1 / size), 10000)


w = bootstrap(24)
w96 = bootstrap(96)


def entry(x, distr):
    return dict(value=float(x), ci=np.quantile(distr, [0.025, 0.975]).tolist())


def avg(a, b, weights):
    return entry(a.sum() / b.sum(), weights @ a / (weights @ b))


def train():
    out = {}
    first = None
    for name in A[:-1]:
        p = C / name / "trace.jsonl"
        if not p.exists():
            continue
        h = [json.loads(l) for l in p.read_text().splitlines()]
        if not h:
            continue
        same = [[r[k] for k in ("ids", "t", "L", "lr", "update")] for r in h]
        if first is None:
            first = same
        assert same == first[: len(same)]
        a = [(r["dt"], r["L"]) for r in h]
        total = sum(4 * l for _, l in a)

        def stat(l):
            values = [s for s, k in a[2:] if k == l]
            if not values:
                return {}
            return dict(
                mean=float(np.mean(values)),
                med=float(np.median(values)),
                p90=float(np.quantile(values, 0.9)),
                n=len(values),
            )

        def losses(v):
            return {
                k: float(np.average([o["losses"][k] for o in v], weights=[o["L"] for o in v]))
                for k in v[0]["losses"]
            }

        out[name] = dict(
            steps=len(a),
            frames=total,
            elapsed=h[-1]["active"],
            peak=max(r["peak"] for r in h),
            short=stat(64),
            long=stat(256),
            mean=losses(h),
            tail=losses(h[-40:]),
            first_grad=h[0]["branches"],
            last_grad=h[-1]["branches"],
        )
        print(
            name,
            len(a),
            total,
            round(h[-1]["active"], 1),
            round(out[name]["mean"]["g1"], 6),
            round(out[name]["mean"]["reward_forecast_1"], 5),
        )
        if len(a) == 411:
            assert total == 165888 and (C / name / "final.pt").exists()
    return out


def outcomes():
    z = {}
    size = 0
    for name in A:
        path = C / name
        if not (path / "forecast3.npz").exists():
            continue
        blocks = [dict(np.load(path / f"forecast{i}.npz")) for i in range(4)]
        for k in blocks[0]:
            score = np.stack([b[k] for b in blocks]).astype(float)
            assert score.shape == (4, 24, 2000, 2) and np.isfinite(score).all()
            z[name if k == "on" else name + "_" + k] = score
            size += 1
    if not z:
        return
    out = {}
    arr = {}

    def add(tag, v):
        d = {}
        for key, x in [("reward", v[..., 0]), ("cont", v[..., 1]), ("joint", v.sum(3))]:
            rows = x.mean(2)
            d[key] = {}
            for g, u in zip([*N, "all"], [*rows, rows.mean(0)]):
                d[key][g] = entry(u.mean(), w @ u / 24)
                d[key][g]["wins"] = int((u > 0).sum())
                arr[tag + "__" + key + "__" + g] = u
        out[tag] = d

    for k, v in z.items():
        add(k, -v)
    for k in A:
        if k not in z:
            continue
        for ref in [k + "_deny", k + "_wrong", k + "_cut", "space", "belief", "soft", "scaffold", "parent"]:
            if k != ref and ref in z:
                add(k + "-vs-" + ref, z[k] - z[ref])
    print("joint forecast, lower loss / positive difference")
    for k, d in out.items():
        if k.startswith("joint") or k in A:
            x = d["joint"]["all"]
            print(
                k,
                *[round(b, 6) for b in [x["value"], *x["ci"]]],
                ",".join(str(round(d["joint"][p]["value"], 5)) for p in N),
            )
    np.savez_compressed(R / "forecast.npz", **arr)
    dump("forecast", out)
    return out


def visuals():
    case = dict(np.load(R / "cases.npz"))
    select = case["kind"]
    wids = case["world"] - 216
    obs = {}
    grd = {}
    output = {}
    guard = {}
    a0 = None
    for name in A:
        files = [C / name / "visual" / f"{u}.npz" for u in range(216, 312)]
        if not all(f.exists() for f in files):
            continue
        data = [dict(np.load(f)) for f in files]
        assert all(np.isfinite(v).all() for x in data for v in x.values())
        a = np.concatenate([d["reference"] for d in data])
        if a0 is not None:
            np.testing.assert_array_equal(a, a0)
        a0 = a
        for k in ["on", "deny", "wrong"]:
            if k not in data[0]:
                continue
            obs[name if k == "on" else name + "_" + k] = np.concatenate([part[k] for part in data]).astype(
                float
            )
        for k in ["guard", "guard_nomamba"]:
            if k in data[0]:
                grd[name if k == "guard" else name + "_nomamba"] = np.stack(
                    [part[k] for part in data]
                ).astype(float)
    if not obs:
        return
    obs["real"] = np.stack([a0, *[np.zeros_like(a0) for _ in range(3)]], 1)

    def summarise(x):
        row = {}
        for g in ["change", "stable", "occluded", "ordinary", "sleep"]:
            mask = select == g
            ids = wids[mask]
            den = np.bincount(ids, minlength=96)
            keep = (w96 @ den) > 0
            r = {"n": int(mask.sum()), "worlds": int((den > 0).sum())}
            for i, label in enumerate(["accuracy", "cell", "full", "logp"]):
                if i != 2 and g in ("ordinary", "sleep"):
                    continue
                y = np.bincount(ids, weights=x[mask, i], minlength=96)
                r[label] = avg(y, den, w96[keep])
            row[g] = r
        return row

    for k, x in obs.items():
        output[k] = summarise(x)
    for arm in A:
        if arm not in obs:
            continue
        for ref in [arm + "_deny", arm + "_wrong", "space", "belief", "soft", "scaffold", "parent"]:
            if arm != ref and ref in obs:
                output[arm + "-vs-" + ref] = summarise(obs[arm] - obs[ref])
                for g in ("ordinary", "sleep"):
                    mask = select == g
                    a, b = [
                        np.bincount(wids[mask], weights=obs[k][mask, 2], minlength=96) for k in (arm, ref)
                    ]
                    output[arm + "-vs-" + ref][g]["relative"] = entry(
                        a.sum() / b.sum() - 1, (w96 @ a) / (w96 @ b) - 1
                    )
    for k, v in grd.items():
        guard[k] = dict(zip(["periphery", "fine", "light"], v.mean((0, 1)).tolist()))
    for arm, ref in itertools.product(A, grd):
        if arm not in grd or arm == ref:
            continue
        d = {}
        for i, k in enumerate(("periphery", "fine", "light")):
            a, b = [grd[t][:, :, i].mean(1) for t in [arm, ref]]
            d[k] = entry(a.mean() / b.mean() - 1, (w96 @ a) / (w96 @ b) - 1)
        guard[arm + "-vs-" + ref] = d
    for k, x in output.items():
        if k in A or k.startswith("joint") or k == "real":
            print(
                k,
                *[round(x[g]["accuracy"]["value"] * 100, 2) for g in ("change", "occluded", "stable")],
                *[round(x[g]["full"]["value"], 6) for g in ("sleep", "ordinary")],
            )
    for k, x in guard.items():
        if k.startswith("joint-vs-"):
            print(k, *[tuple(round(a * 100, 3) for a in [v["value"], *v["ci"]]) for v in x.values()])
    dump("visual", output)
    dump("guard", guard)
    np.savez_compressed(R / "visual.npz", **obs)
    np.savez_compressed(R / "guard.npz", **grd)
    return output, guard


if __name__ == "__main__":
    report = train()
    if len(report) == 5 and min(row["steps"] for row in report.values()) == 411:
        dump("cost", report)
    outcomes()
    visuals()
