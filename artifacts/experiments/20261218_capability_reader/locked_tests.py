"""The locked tests (PLAN.md) on the held-out predictions, paired with Phase 2's archived arms. NumPy only.
Phase 2's statistics code is reused unchanged (analyze.py: group, paired, stat, reduce)."""

import sys
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent / "20261218_phase2"
sys.path.insert(0, str(PHASE2))
import analyze as A  # noqa: E402

MINE = ["capable", "softmax_only", "no_belief"]
EXTRA = ["mass_soft", "mass_stick", "null_soft", "null_stick"]


def merged():
    old = dict(np.load(PHASE2 / "paired.npz"))
    saved = HERE / "predictions.npz"
    if (HERE / "run" / "test_215.npz").exists():
        files = [dict(np.load(HERE / "run" / f"test_{w}.npz")) for w in range(120, 216)]
        if not saved.exists():
            flat = {f"{w}/{k}": v for w, f in zip(range(120, 216), files) for k, v in f.items()}
            np.savez_compressed(saved, **flat)
    else:
        z = np.load(saved)
        files = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{w}/")} for w in range(120, 216)]
    out = dict(old)
    for g in ("p", "b"):
        keys = sorted({k for f in files for k in f if k.startswith(g + "_") and k != g + "_arms"})
        new = {k[2:]: np.concatenate([f[k] for f in files if k in f]) for k in keys}
        new["arms"] = next(f[g + "_arms"] for f in files if g + "_arms" in f)
        assert all(np.array_equal(f[g + "_arms"], new["arms"]) for f in files if g + "_arms" in f)
        for k in ("t", "world", "tag", "cls", "pair", "den_all", "probe"):
            assert np.array_equal(new[k], old[f"{g}_{k}"]), (g, k)
        names = old[g + "_arms"].tolist() + new["arms"].tolist()
        assert len(set(names)) == len(names)
        out[g + "_arms"] = np.array(names)
        for k, v in new.items():
            key = f"{g}_{k}"
            if k in EXTRA:
                out[key] = v
            elif v.ndim == 3 and key in old and old[key].ndim == 3:
                out[key] = np.concatenate([old[key], v], 1)
        out[g + "_extra_arms"] = new["arms"]
    return out


def extra(d, g, key, arm, mask):
    names = d[g + "_extra_arms"].tolist()
    cols = [names.index(arm + s) for s in ("0", "1")]
    v = d[f"{g}_{key}"][:, cols].mean((1, 2))
    return float(v[mask].mean())


def main():
    z = merged()
    p, b = A.group(z, "p"), A.group(z, "b")
    r = A.paired(b)
    change, stable = p["tag"] == "change", p["tag"] == "stable"
    occluded, ords = p["tag"] == "occluded", p["tag"] == "ordinary"
    match = r["tag"] == "matched"
    R = {}

    def s(d, idx, a, c=None, key="correct", den=None):
        out = A.stat(d, idx, key, a, c, den)
        out["seeds"] = [A.stat(d, idx, key, a, c, den, seed=i)["value"] for i in (0, 1)]
        return out

    R["primary"] = {f"capable-{c}": s(p, change, "capable", c) for c in ("refine", "ridge", "empty")}
    R["guardrails"] = {
        f"stable capable-{c}": s(p, stable, "capable", c) for c in ("refine", "ridge")
    } | {f"unrelated capable-{c}": s(p, change, "capable", c, "hits_all", "den_all") for c in ("refine", "ridge")}
    R["decision"] = {
        **{k: v["adjusted"][0] > 0 and all(x > 0 for x in v["seeds"]) for k, v in R["primary"].items()},
        **{k: v["lower95"] > -0.01 for k, v in R["guardrails"].items()},
    }
    arms = "capable softmax_only no_belief refine ridge empty latest clear mean".split()
    R["levels"] = {
        name: {a: s(p, idx, a)["value"] for a in arms}
        for name, idx in [("change", change), ("stable", stable), ("occluded", occluded)]
    }
    R["contrasts"] = {
        "change capable-latest": s(p, change, "capable", "latest"),
        "occluded capable-latest": s(p, occluded, "capable", "latest"),
        "occluded capable-refine": s(p, occluded, "capable", "refine"),
        "occluded capable-mean": s(p, occluded, "capable", "mean"),
        "change capable-softmax_only": s(p, change, "capable", "softmax_only"),
        "change capable-no_belief": s(p, change, "capable", "no_belief"),
        "occluded capable-softmax_only": s(p, occluded, "capable", "softmax_only"),
        "occluded capable-no_belief": s(p, occluded, "capable", "no_belief"),
        "stable capable-softmax_only": s(p, stable, "capable", "softmax_only"),
        "stable capable-no_belief": s(p, stable, "capable", "no_belief"),
        "change softmax_only-refine": s(p, change, "softmax_only", "refine"),
        "change no_belief-refine": s(p, change, "no_belief", "refine"),
    }
    R["causal"] = {a: s(p, change, a)["value"] for a in
                   "capable_pre capable_post capable_flip capable_sham capable_off capable_cold empty_cold".split()}
    R["causal_contrasts"] = {
        "post-pre": s(p, change, "capable_post", "capable_pre"),
        "sham-flip": s(p, change, "capable_sham", "capable_flip"),
        "capable-capable_off": s(p, change, "capable", "capable_off"),
        "capable_cold-empty_cold": s(p, change, "capable_cold", "empty_cold"),
        "unrelated post-pre": s(p, change, "capable_post", "capable_pre", "hits_all", "den_all"),
    }
    R["ordinary"] = {
        **{f"terrain {a}": s(p, ords, a, None, "hits_all", "den_all")["value"] for a in ("capable", "refine", "ridge")},
        "terrain capable-refine": s(p, ords, "capable", "refine", "hits_all", "den_all"),
        "terrain capable-ridge": s(p, ords, "capable", "ridge", "hits_all", "den_all"),
        "mse capable-refine": s(p, ords, "capable", "refine", "allmse"),
        "mse capable-ridge": s(p, ords, "capable", "ridge", "allmse"),
    }
    G = {k: p["tag"] == k for k in ("same", "stale", "passive", "once")}
    G.update(across=change & p["across"], late=change & p["late"], first_life=change & (p["life"] == 1),
             standard=change & (p["law"] == 0), variable=change & (p["law"] == 1))
    R["panels"] = {k: {"n": int(g.sum()), **{a: s(p, g, a)["value"] for a in arms[:7]}} for k, g in G.items()}
    # Weight on post-change evidence against its share of sightings (Claude's Phase 2 reading).
    cases = np.load(PHASE2 / "cases.npz")["change"]
    share = cases[:, 9] / cases[:, 8]
    mass = {a: A.scores(p, "mass", a)[change] for a in ("capable", "softmax_only", "no_belief", "refine")}
    acc = {a: A.scores(p, "correct", a)[change] for a in ("capable", "softmax_only", "refine", "latest", "ridge")}
    bins = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.01]
    R["share"] = {"fit": {a: np.polyfit(share, m, 1)[::-1].tolist() for a, m in mass.items()}, "bins": []}
    for lo, hi in zip(bins[:-1], bins[1:]):
        g = (share >= lo) & (share < hi)
        R["share"]["bins"].append({"range": [lo, hi], "n": int(g.sum()),
                                   **{f"mass {a}": float(m[g].mean()) for a, m in mass.items()},
                                   **{f"acc {a}": float(v[g].mean()) for a, v in acc.items()}})
    R["heads"] = {f"{k} {a} {name}": extra(z, "p", k, a, idx) for k in EXTRA for a in ("capable", "softmax_only")
                  for name, idx in [("change", change), ("occluded", occluded), ("stable", stable)]}
    # Encounter recall: reported, not a gate.
    rec = "capable softmax_only no_belief capable_exchange capable_erase capable_drift capable_force refine init exact force".split()
    R["recall"] = {a: s(r, match, a, None, "both") for a in rec}
    R["recall_contrasts"] = {
        "capable-no_belief": s(r, match, "capable", "no_belief", "both"),
        "capable-refine": s(r, match, "capable", "refine", "both"),
        "capable-softmax_only": s(r, match, "capable", "softmax_only", "both"),
        "capable-capable_exchange": s(r, match, "capable", "capable_exchange", "both"),
        "capable-capable_erase": s(r, match, "capable", "capable_erase", "both"),
        "capable-capable_drift": s(r, match, "capable", "capable_drift", "both"),
    }
    R["recall_detail"] = {a: {k: float(A.scores(r, k, a)[match].mean()) for k in
                              ("old_ok", "new_ok", "swapped", "same_answer", "mass", "top", "null")}
                          for a in rec if a not in ("exact", "force") or True}
    R["recall_opportunity"] = {a: R["recall"][a]["value"] / R["recall"]["exact"]["value"]
                               for a in ("capable", "softmax_only", "capable_drift", "refine")}
    R["recall_pair_panel"] = {a: float(A.scores(r, "both", a)[r["tag"] == "pair"].mean()) for a in rec}
    (HERE / "results.json").write_text(json.dumps(R, indent=1) + "\n")
    return R


if __name__ == "__main__":
    R = main()
    for k in ("primary", "guardrails", "decision"):
        print(k, json.dumps(R[k], indent=1)[:3000])
