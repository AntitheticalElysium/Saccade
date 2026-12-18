"""Same-noise comparisons. Cluster cases by game. Never bootstrap per draw."""

import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTRASTS = {
    "transfer": ("full_updated", "full_old"),
    "direct": ("direct_updated", "direct_old"),
    "supplied_write": ("only_updated", "only_old"),
    "present_vs_absent": ("full_factual", "full_empty"),
    "supplied_present_vs_absent": ("only_factual", "only_empty"),
    "old_vs_empty": ("full_old", "full_empty"),
    "updated_vs_empty": ("full_updated", "full_empty"),
    "supplied_old_vs_empty": ("only_old", "only_empty"),
    "supplied_updated_vs_empty": ("only_updated", "only_empty"),
}


def summarize(z, mask, full):
    names = list(z["arms"])
    x = {k: v[mask] for k, v in z.items() if k != "arms"}
    if not mask.any():
        return {}
    ep, inv = np.unique(x["e"], return_inverse=True)
    inv = inv.ravel()
    n = len(ep)
    read = x["weight"].mean(1)
    result = dict(
        n=int(mask.sum()),
        games=n,
        aligned_B=x["available"].sum(),
        used_C=(read > 0).sum(),
        witness_gap=np.quantile(x["s"] - x["r"], [0, 0.5, 1]),
        later_gap=np.quantile(x["t"] - x["s"], [0, 0.5, 1]),
        weight=np.quantile(read, [0, 0.1, 0.5, 0.9, 1]),
        change=np.median(x["change"], 0),
        direct_norm=np.median(np.linalg.norm(x["delta"], axis=1)),
        transferred_norm=np.median(np.linalg.norm(x["finaldelta"], axis=1)),
        median_fraction=np.median(
            np.linalg.norm(x["finaldelta"], axis=1) / np.maximum(1e-12, np.linalg.norm(x["delta"], axis=1))
        ),
        real_source=(x["probe_source"] == x["truth"]).mean(),
        real_target=(x["probe_target"] == x["truth"]).mean(),
    )
    b = np.random.default_rng(18260318).multinomial(n, np.ones(n) / n, size=10000 if full else 3000)
    den = b @ np.bincount(inv)
    m = {}
    for k in ("hit", "old_hit", "mse", "soft"):
        y = x[k].astype(float)
        scores = {a: y[:, j].mean() for j, a in enumerate(names)}
        col = {}
        for tag, (i, j) in CONTRASTS.items():
            if not full and tag not in ("transfer", "supplied_write", "direct", "present_vs_absent"):
                continue
            left = names.index(i)
            right = names.index(j)
            d = y[:, left] - y[:, right]
            boot = (b @ np.bincount(inv, weights=d)) / den
            row = dict(diff=d.mean(), ci=np.quantile(boot, [0.025, 0.975]))
            if k == "hit":
                a = x["hard"][:, left]
                c = x["hard"][:, right]
                ok = a == x["truth"][:, None]
                ref = c == x["truth"][:, None]
                row.update(
                    rescued=(ok & ~ref).sum(),
                    lost=(ref & ~ok).sum(),
                    classes_changed=(a != c).sum(),
                    rows_changed=(a != c).any(1).sum(),
                    increased=(d > 0).sum(),
                    decreased=(d < 0).sum(),
                )
            col[tag] = row
        m[k] = dict(means=scores, pairs=col)
    result.update(m)
    return result


def run():
    z = dict(np.load(ROOT / "paired.npz"))
    original = dict(np.load(ROOT.parent / "20261217_phase1_evidence" / "paired.npz"))
    expected = np.where(original["changed_last"] - original["changed_boundary"] >= 5)[0]
    assert np.array_equal(np.sort(z["j"]), expected)
    assert len(z["j"]) == 531
    assert np.array_equal(z["e"], original["changed_episode"][z["j"]])
    assert ((z["a"] < z["r"]) & (z["s"] >= z["r"] + 5) & (z["t"] > z["s"] + 8)).all()
    assert np.array_equal(z["hard"][:, 0], z["hard"][:, -1])
    assert np.allclose(z["hit"], (z["hard"] == z["truth"][:, None, None]).mean(2))
    assert np.allclose(z["old_hit"], (z["hard"] == z["old"][:, None, None]).mean(2))
    assert np.allclose(z["finaldelta"], z["weight"] * z["delta"])
    assert np.all(z["change"][:, 0] == 0)
    assert np.isfinite(z["mse"]).all()
    assert np.all(z["check"] < 1e-5) and np.all(z["peak"] < 1e-4)
    assert not set(z["e"][z["second"] == 0]).intersection(z["e"][z["second"] == 1])
    out = dict(peak=float(z["peak"].max()), check=float(z["check"].max()), draws=z["hard"].shape[-1])
    for g, k in enumerate(["original", "separate"]):
        m = z["second"] == g
        sub = summarize(z, m, True)
        out[k] = sub
        out[k + "_strata"] = {
            s: summarize(z, m & sel, False)
            for s, sel in {
                "aligned_b": z["available"] > 0,
                "no_aligned_b": z["available"] == 0,
                "readable": (z["probe_source"] == z["truth"]) & (z["probe_target"] == z["truth"]),
                "delay_64": z["t"] - z["s"] <= 64,
                "delay_long": z["t"] - z["s"] > 64,
                "used": z["alpha"] > 0,
            }.items()
        }
        print(k, sub["n"], sub["games"], sub["weight"], sub["change"])
        for name in ("transfer", "supplied_write", "present_vs_absent", "direct"):
            print(name, sub["hit"]["pairs"][name])
    (ROOT / "results.json").write_text(
        json.dumps(out, default=lambda t: t.tolist(), allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
