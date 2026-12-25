"""Reproduce the paired decision directly from saved held-out predictions. NumPy only."""

from pathlib import Path
import numpy as np
import json
import sys

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
N = 96
DRAWS = np.random.default_rng(63128521).multinomial(N, np.full(N, 1 / N), size=10000)


def bundle(raw=False, validation=False):
    if not raw:
        return dict(np.load(ROOT / "paired.npz"))
    items = []
    for w in [96, 117] if validation else range(120, 216):
        path = RUN / (f"val_{w}.npz" if validation else f"test_{w}.npz")
        a = dict(np.load(path))
        for group in ["p", "b"]:
            if group + "_t" not in a:
                continue
            assert np.all(a[group + "_world"] == w)
            for metric in ["mse", "allmse", "prob", "mass", "top", "null"]:
                val = a[group + "_" + metric]
                assert np.isfinite(val).all() and val.shape[2] == 4
            assert len(a[group + "_arms"]) == a[group + "_hard"].shape[1]
        items.append(a)
    out = {}
    for k in sorted(set.union(*(set(a) for a in items))):
        vals = [a[k] for a in items if k in a]
        if k.endswith("_arms"):
            assert all(np.array_equal(x, vals[0]) for x in vals)
            out[k] = vals[0]
        elif k == "seconds":
            out[k] = np.array(vals)
        else:
            out[k] = np.concatenate(vals)
    if not validation:
        np.savez_compressed(ROOT / "paired.npz", **out)
    return out


def group(z, k):
    d = {n[len(k) + 1 :]: v for n, v in z.items() if n.startswith(k + "_")}
    d["correct"] = d["hard"] == d["cls"][:, None, None]
    d["truth"] = d["cls"] == d["probe"]
    return d


def arms(d):
    return sorted(set(a.rstrip("01") for a in d["arms"]))


def scores(d, key, a, seed=None):
    names = d["arms"].tolist()
    data = d[key]
    if a in names:
        x = data[:, names.index(a)]
    else:
        both = np.stack([data[:, names.index(a + str(i))] for i in range(2)], 1)
        x = both.mean(1) if seed is None else both[:, seed]
    return x.mean(-1, dtype=float)


def reduce(world, val, den=None):
    z = world % N
    y = np.bincount(z, weights=val, minlength=N)
    n = np.bincount(z, weights=den, minlength=N)
    point = y.sum() / n.sum()
    bottom = DRAWS @ n
    sel = bottom > 0
    sims = (DRAWS @ y)[sel] / bottom[sel]
    lo, hi, lb, alo, ahi = np.quantile(sims, [0.025, 0.975, 0.05, 0.05 / 6, 1 - 0.05 / 6])
    return dict(
        value=float(point),
        n=int(n.sum()),
        worlds=int((n > 0).sum()),
        ci=[float(lo), float(hi)],
        lower95=float(lb),
        adjusted=[float(alo), float(ahi)],
    )


def stat(d, index, key="correct", arm="refine", control=None, den=None, seed=None):
    y = scores(d, key, arm, seed)
    if control:
        y = y - scores(d, key, control, seed)
    return reduce(d["world"][index], y[index], None if den is None else d[den][index])


def paired(b):
    assert np.array_equal(b["world"][::2], b["world"][1::2])
    assert np.array_equal(b["pair"][::2], b["pair"][1::2])
    assert (b["cls"][::2] != b["cls"][1::2]).all()
    assert (b["t"][::2] < b["t"][1::2]).all()
    a = {k: v[::2] for k, v in b.items() if k != "arms"}
    a["arms"] = b["arms"]
    a["both"] = b["correct"][::2] & b["correct"][1::2]
    a["old_ok"] = b["correct"][::2]
    a["new_ok"] = b["correct"][1::2]
    a["both_real"] = b["truth"][::2] & b["truth"][1::2]
    a["equal_reward"] = np.isclose(b["reward"][::2], b["reward"][1::2])
    a["different_life"] = b["life"][::2] != b["life"][1::2]
    a["distance"] = b["t"][1::2] - b["t"][::2]
    a["swapped"] = (b["hard"][::2] == b["cls"][1::2, None, None]) & (
        b["hard"][1::2] == b["cls"][::2, None, None]
    )
    a["same_answer"] = b["hard"][::2] == b["hard"][1::2]
    for k in ["top", "mass", "null", "prob", "mse", "allmse"]:
        a[k] = (b[k][::2] + b[k][1::2]) / 2
    return a


def table(d, mask, keys):
    out = {}
    for a in arms(d):
        out[a] = {k: float(scores(d, k, a)[mask].mean()) for k in keys}
    return out


def results(z):
    p = group(z, "p")
    b = group(z, "b")
    r = paired(b)
    change = p["tag"] == "change"
    match = r["tag"] == "matched"
    stable = p["tag"] == "stable"
    ords = p["tag"] == "ordinary"
    result = {}

    def sieve(d, index, key, names, den=None):
        rows = {}
        for item in names.split():
            a, _, b = item.partition("-")
            rows[item] = stat(d, index, key, a, b, den)
            rows[item]["seeds"] = [stat(d, index, key, a, b, den, seed=i)["value"] for i in [0, 1]]
        return rows

    result["change"] = sieve(
        p,
        change,
        "correct",
        "refine empty mean ridge latest clear parallel init blind pre post flip sham cold empty_cold clear_cold refine-empty refine-parallel refine-ridge refine-cut refine-blind refine-init refine-latest refine-clear refine-mean refine-sham refine-flip sham-flip post-pre refine-pre post-refine off-refine clear-empty cold-empty_cold clear_cold-empty_cold",
    )
    result["stable"] = sieve(p, stable, "correct", "refine ridge latest empty refine-empty refine-ridge")
    result["unrelated"] = sieve(
        p, change, "hits_all", "refine ridge empty refine-ridge refine-empty pre-post sham-flip", "den_all"
    )
    result["bind"] = sieve(
        r,
        match,
        "both",
        "refine parallel init empty exact other cosine latest full off blind cut force two flat_age partial exchange sham erase refine-off refine-exchange sham-exchange refine-sham refine-erase refine-partial refine-parallel refine-cut refine-blind refine-init exact-off force-off two-refine flat_age-refine",
    )
    result["bind_all"] = {}
    for tag in ("matched", "pair"):
        idx = r["tag"] == tag
        result["bind_all"][tag] = table(
            r,
            idx,
            [
                "both",
                "old_ok",
                "new_ok",
                "swapped",
                "same_answer",
                "null",
                "mass",
                "top",
                "prob",
                "mse",
                "allmse",
            ],
        )
    result["bind_groups"] = {}
    for k, g in {
        "matched": match,
        "pair": r["tag"] == "pair",
        "equal_reward": match & r["equal_reward"],
        "older_life": match & r["different_life"],
        "same_life": match & ~r["different_life"],
        "long_gap": match & (r["distance"] >= 256),
        "high_load": match & (r["end_n"] >= 512),
        "readable": match & r["both_real"],
    }.items():
        if g.any():
            result["bind_groups"][k] = {
                "n": int(g.sum()),
                "worlds": len(np.unique(r["world"][g])),
                "real": float(r["both_real"][g].mean()),
                "median_sources": float(np.median(r["end_n"][g])),
                "median_gap": float(np.median(r["distance"][g])),
                "scores": sieve(r, g, "both", "refine exact off exchange refine-off"),
            }
    result["present_all"] = table(p, change, ["correct", "mse", "allmse", "prob", "mass", "null"])
    result["groups"] = {}
    G = {k: p["tag"] == k for k in sorted(set(p["tag"])) if k != "ordinary"}
    G.update(
        {
            "changed_same": change & p["same"],
            "changed_shift": change & ~p["same"],
            "changed_stale_pose": change & p["stale"],
            "changed_other_life": change & p["across"],
            "changed_same_life": change & ~p["across"],
            "changed_long": change & p["late"],
            "changed_512": change & (p["source_n"] >= 512),
            "changed_low_support": change & (p["source_n"] <= 8),
            "changed_high_pose": change & (p["high"] >= 256),
            "changed_day": change & (p["light"] >= 0.5),
            "changed_dark": change & (p["light"] < 0.5),
            "standard": change & (p["law"] == 0),
            "varied": change & (p["law"] == 1),
            "first_life": change & (p["life"] == 1),
            "later_life": change & (p["life"] > 1),
            "changed_once": change & p["once"],
        }
    )
    # Descriptive splits defined after the primary analysis. Count of clear updated observations.
    if len(p["tag"][change]) == 573:
        cases = np.load(ROOT / "cases.npz")["change"]
        assert np.array_equal(cases[:, 0], p["world"][change]) and np.array_equal(cases[:, 1], p["t"][change])
        for code, mask in [
            ("minority", cases[:, 9] < 0.2 * cases[:, 8]),
            ("majority", cases[:, 9] > 0.5 * cases[:, 8]),
            ("reprior", cases[:, 12] == 1),
        ]:
            sel = np.zeros(len(change), dtype=bool)
            sel[change] = mask
            G["explore_" + code] = sel
    for k, g in G.items():
        if g.any():
            result["groups"][k] = {
                "n": int(g.sum()),
                "worlds": len(np.unique(p["world"][g])),
                "real": float(p["truth"][g].mean()),
                "median_sources": float(np.median(p["source_n"][g])),
                "scores": sieve(
                    p,
                    g,
                    "correct",
                    "refine ridge empty latest clear mean refine-ridge refine-latest refine-empty refine-mean post-pre off-refine",
                ),
            }
    for k in ["all", "unseen", "archived", "stable", "changed"]:
        for name, idx in [("ordinary", ords), ("changes", change)]:
            if p["den_" + k][idx].sum() > 0:
                result[name + "_" + k] = sieve(
                    p,
                    idx,
                    "hits_" + k,
                    "refine ridge latest empty clear refine-ridge refine-empty refine-latest",
                    "den_" + k,
                )
    for key, index in [("ordinary", ords), ("changes", change), ("stable", stable)]:
        result[key + "_mse"] = sieve(
            p,
            index,
            "allmse",
            "refine ridge empty mean latest clear parallel refine-ridge refine-empty refine-latest refine-parallel",
        )
    result["change_focal_mse"] = sieve(
        p,
        change,
        "mse",
        "refine ridge empty mean latest clear parallel refine-ridge refine-empty refine-latest refine-parallel",
    )
    result["old_output"] = table(
        dict(p, old_correct=p["old"][:, None, None] == p["hard"]), change, ["old_correct"]
    )
    return result


def decide(r):
    a = r["change"]
    b = r["bind"]

    def wins(x):
        return x["adjusted"][0] > 0 and min(x["seeds"]) > 0

    ceiling = b["exact-off"]["value"]
    return dict(
        current_beats_denial=wins(a["refine-empty"]),
        current_beats_blend=wins(a["refine-ridge"]),
        stable=r["stable"]["refine-ridge"]["lower95"] >= -0.01,
        unrelated=r["unrelated"]["refine-ridge"]["lower95"] >= -0.01,
        supplied_current=a["clear-empty"]["ci"][0] > 0,
        supplied_recall=b["exact-off"]["ci"][0] > 0,
        recall_beats_denial=wins(b["refine-off"]),
        selective=b["refine-exchange"]["value"] >= 0.10 and b["sham-exchange"]["ci"][0] > 0,
        half_gap=ceiling > 0 and b["refine-off"]["value"] >= 0.5 * ceiling,
    )


if __name__ == "__main__":
    z = bundle("--raw" in sys.argv, "--validate" in sys.argv)
    r = results(z)
    r["decision"] = decide(r)
    print(json.dumps(r["decision"], indent=1))
    for k in ["change", "bind", "stable", "unrelated"]:
        print(k, {a: round(v["value"], 4) for a, v in r[k].items()})
    if "--validate" not in sys.argv:
        (ROOT / "statistics.json").write_text(json.dumps(r, indent=1, allow_nan=False) + "\n")
