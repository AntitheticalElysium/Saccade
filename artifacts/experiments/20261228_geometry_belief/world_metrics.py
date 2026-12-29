"""Whole-walk reduction, preserving pairing, and an independent check on the address inputs.
A group enters only after every selected arm is saved. No gradients or model import."""

import json, numpy as np, sys
from pathlib import Path
from collections import defaultdict
from forecast_score import ROOT, FEATURES, HOME, ORDER

ARM = [
    "poor-bare",
    "poor-time",
    "poor-shared",
    "clean-bare",
    "clean-time",
    "poor-guarded",
    "clean-guarded",
    "poor-tiny",
    "poor-off",
    "clean-off",
]
PAIRS = {
    "harm_from_drift": (0, 3),
    "time": (1, 0),
    "common": (2, 0),
    "time_vs_common": (1, 2),
    "time_clean": (4, 3),
    "calibrated": (5, 0),
    "calibrated_vs_common": (5, 2),
    "calibrated_clean": (6, 3),
    "calibration_effect": (5, 1),
    "calibration_effect_clean": (6, 4),
    "separate": (7, 0),
    "separate_vs_inside": (7, 5),
    "decline": (8, 0),
    "decline_clean": (9, 3),
    "calibrated_vs_decline": (5, 8),
    "time_vs_decline": (1, 8),
    "count_vs_decline": (0, 8),
    "clean_vs_decline": (3, 9),
    "remaining_cost": (5, 3),
}


def evidence(arms):
    rec = []
    ids = []
    signed = [set(), set()]
    guards = []
    for g, j in ORDER:
        paths = [
            (ROOT / f"frame-{g}-{j}-{name}.npz")
            if not name.endswith("off")
            else ROOT / f"off-{g}-{j}-{name.split('-')[0]}.npz"
            for name in ARM[:arms]
        ]
        if not all(p.exists() for p in paths):
            continue
        rows = []
        for k, path in enumerate(paths):
            with np.load(path) as source:
                z = dict(source)
            if k < 8:
                assert (int(z["g"]), int(z["j"]), str(z["arm"])) == (g, j, ARM[k])
                signed[int(k >= 5)].add(str(z["source"]))
                assert int(z["uses"]) == (0 if ARM[k].endswith("bare") else 109)
            else:
                base = 0 if k == 8 else 3
                assert np.max(abs(z["prior_bare"] - rows[base]["prior"])) < 1e-5
                assert np.max(abs(z["prior_guarded"] - rows[base + 1]["prior"])) < 1e-5
                # No spatial reads in the denoiser do not change Mamba's own state.
                z.update({nm: rows[base][nm] for nm in ("prior", "react", "reward")})
            if k:
                assert all(np.array_equal(z[a], rows[0][a]) for a in ("t", "kind", "reward"))
                assert np.array_equal(z["scores"][..., 4], rows[0]["scores"][..., 4])
            assert np.isfinite(z["scores"]).all()
            rows.append(z)
        prov = [json.loads(str(r["source"])) for r in rows[: min(arms, 8)]]
        for case, ref in enumerate(prov):
            assert set(prov[0]) - set(ref) == ({"shared"} if case >= 5 else set())
            assert set(ref) - set(prov[0]) == (
                {"world_extra.py", "attribution.json", "trust_fit.json", "trust.py"} if case >= 5 else set()
            )
            assert all(ref[k] == prov[0][k] for k in set(ref) & set(prov[0]))
        if arms >= 8:
            # Calibration changes only a coordinate in the denoiser. The actual Mamba writes still happen.
            shifts = []
            for i, k in ((5, 1), (6, 4), (7, 0)):
                shifts.append(max(float(np.max(abs(rows[i][m] - rows[k][m]))) for m in ("prior", "react")))
            guards.append(shifts)
        d = {k: np.stack([r[k] for r in rows]).astype(float) for k in ("scores", "prior", "react")}
        d.update(where=rows[0]["kind"], t=rows[0]["t"], reward=rows[0]["reward"], large=(g + j) % 2)
        if arms == 10:
            for label, y in zip(("noise", "reliable"), rows[8:]):
                m = np.full((3, 8, 81), -1, dtype="int8")
                track = {t: i for i, t in enumerate(d["t"])}
                for i, (_, _, t, c) in enumerate(y["rows"]):
                    if t in track:
                        assert d["where"][track[t], c] == 4
                        m[:, track[t], c] = y["hit"][:, i]
                d[label] = m
        rec.append(d)
        ids.append([g, j])
    if not rec:
        return {}, None
    assert all(len(k) <= 1 for k in signed)
    return {k: np.stack([d[k] for d in rec]) for k in rec[0]}, dict(
        max_control_change=float(np.max(guards)) if guards else 0, episodes=ids
    )


def estimate(a, d, bags):
    ratio = a[bags].sum(1) / d[bags].sum(1).clip(min=1e-16)
    return [float(a.sum() / max(1.0e-16, d.sum())), *np.percentile(ratio, [2.5, 97.5]).tolist()]


def summarize(d, mask, label, arms, observations=None):
    n = int(mask.sum())
    f = {k: v[mask] for k, v in d.items()}
    bags = np.random.default_rng(88751).integers(n, size=(5000, n))

    def info(measure, eligible):
        denom = eligible.reshape(n, -1).sum(-1)
        values = (measure * eligible[:, None]).reshape(n, arms, -1).sum(-1)
        res = dict(
            n=int(eligible.sum()),
            episodes=int((denom > 0).sum()),
            mean={name: estimate(values[:, i], denom, bags) for i, name in enumerate(ARM[:arms])},
        )
        for name, (i, k) in PAIRS.items():
            if max(i, k) >= arms:
                continue
            change = values[:, i] - values[:, k]
            ratio = estimate(change, values[:, k], bags) if values[:, k].sum() > 1.0e-14 else None
            entry = dict(
                rate=ratio, absolute=estimate(change, denom, bags), benefit_count=int((change < 0).sum())
            )
            if k == 0 and i in [1, 2, 5, 7]:
                lost = values[:, 0] - values[:, 3]
                cost = lost[bags].sum(1)
                if (cost > 0).all():
                    entry["recovered"] = estimate(-change, lost, bags)
                entry["half_test"] = estimate(-change - 0.5 * lost, denom, bags)
            res[name] = entry
        return res

    results = {}
    for desc, use in [
        ("return", f["where"] == 4),
        ("recent", f["where"] == 2),
        ("novel", f["where"] == 1),
        ("all", f["where"] >= 0),
    ]:
        if use.sum() < 50:
            continue
        results[desc] = {key: info(f["scores"][..., j], use) for j, key in enumerate(FEATURES[:4])}
    pay = f["reward"]
    for tag in ["prior", "react"]:
        results[tag] = info(f[tag], pay >= 0)
        results[tag + "_paid"] = info(f[tag], pay > 0)
    if observations and arms == 10:
        maps = {}
        y = f["noise"]
        for place, targ in [("time", 1), ("guarded", 2)]:
            coh = {}
            for group, ok in [
                ("rescue", (y[:, 0] == 0) & (y[:, targ] == 1)),
                ("damage", (y[:, 0] == 1) & (y[:, targ] == 0)),
                ("kept", (y[:, 0] == 1) & (y[:, targ] == 1)),
                ("miss", (y[:, 0] == 0) & (y[:, targ] == 0)),
                ("no_ray", (y[:, 0] == -1) & (f["where"] == 4)),
            ]:
                if ok.sum() == 0:
                    continue
                result = {}
                for j, key in enumerate(FEATURES[:4]):
                    comp = info(f["scores"][..., j], ok)
                    result[key] = comp["time" if targ == 1 else "calibrated"]
                coh[group] = dict(n=int(ok.sum()), report=result)
            maps[place] = coh
        results["maps"] = maps
        for label in ("noise", "reliable"):
            hits = f[label]
            base = hits[:, 0] >= 0
            sub = {}
            for i, k in enumerate(("base", "time", "guarded")):
                sub[k] = estimate((hits[:, i] * base).sum((1, 2)), base.sum((1, 2)), bags)
            results["addresses_" + label] = sub
    return results


def run(arms, lowest):
    data, info = evidence(arms)
    n = len(data.get("large", []))
    print("Complete", n, arms, flush=True)
    if n < lowest:
        return
    summary = {}
    for title, mask in [
        ("all", data["large"] >= 0),
        ("small", data["large"] == 0),
        ("large", data["large"] == 1),
    ]:
        if not mask.any():
            continue
        result = summary[title] = summarize(data, mask, title, arms, True)
        for typ in ["code", "rgb", "rgb_zero"]:
            row = result["return"][typ]
            print(
                title,
                typ,
                row["n"],
                " ".join(
                    k + " %.2f" % (row[k]["rate"][0] * 100)
                    for k in [
                        "harm_from_drift",
                        "time",
                        "common",
                        "time_vs_common",
                        "calibrated",
                        "calibrated_clean",
                        "separate_vs_inside",
                        "calibrated_vs_decline",
                    ]
                    if k in row
                ),
            )
    out = (HOME / "all_worlds.json") if n == 96 and arms == 10 else ROOT / f"summary_{arms}_{n}.json"
    out.write_text(
        json.dumps(dict(quality=info, conditions=ARM[:arms], scores=summary), indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 96)
