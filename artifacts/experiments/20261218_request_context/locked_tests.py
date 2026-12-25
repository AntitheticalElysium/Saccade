"""The locked tests (PLAN.md) on the fresh held-out worlds 216-311. Phase 2's statistics code is reused
unchanged (analyze.py: group, paired, stat, reduce; whole-world bootstrap, 10,000 resamples)."""

import sys
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent / "20261218_phase2"
sys.path.insert(0, str(PHASE2))
import analyze as A  # noqa: E402

TEST = range(216, 312)
EXTRA = ["mass_soft", "mass_stick", "null_soft", "null_stick", "logit_sensory", "logit_belief"]
TOL, TOL_MSE = 0.01, 0.01


def load():
    saved = HERE / "predictions.npz"
    if (HERE / "run" / "test_311.npz").exists():
        files = [dict(np.load(HERE / "run" / f"test_{w}.npz")) for w in TEST]
        if not saved.exists():
            np.savez_compressed(saved, **{f"{w}/{k}": v for w, f in zip(TEST, files) for k, v in f.items()})
    else:
        z = np.load(saved)
        files = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{w}/")} for w in TEST]
    out = {}
    for g in ("p", "b"):
        keys = sorted({k for f in files for k in f if k.startswith(g + "_") and k != g + "_arms"})
        out.update({k: np.concatenate([f[k] for f in files if k in f]) for k in keys})
        arms = next(f[g + "_arms"] for f in files if g + "_arms" in f)
        assert all(np.array_equal(f[g + "_arms"], arms) for f in files if g + "_arms" in f)
        out[g + "_arms"] = arms
    return out


def shares(p):
    """Clear updated sightings / all past sightings per change case, from Phase 2's audit (scoring labels)."""
    path = HERE / "fresh_cases.npz"
    if not path.exists():
        import request_heads  # noqa: F401  data folder
        import audit_cases
        import data_dir as D

        audit_cases.RUN = D.DATA
        rows = np.concatenate([np.array(audit_cases.audit(w)[0], dtype=int).reshape(-1, 13) for w in TEST])
        np.savez_compressed(path, change=rows)
    rows = np.load(path)["change"]
    ch = np.flatnonzero(p["tag"] == "change")
    assert np.array_equal(rows[:, 0], p["world"][ch]) and np.array_equal(rows[:, 1], p["t"][ch])
    return rows[:, 9] / rows[:, 8]


def main():
    z = load()
    p, b = A.group(z, "p"), A.group(z, "b")
    r = A.paired(b)
    ch, st, oc, od = (p["tag"] == k for k in ("change", "stable", "occluded", "ordinary"))
    match = r["tag"] == "matched"
    R = {"n": {"change": int(ch.sum()), "stable": int(st.sum()), "occluded": int(oc.sum()),
               "ordinary_cells": int(p["den_all"][od].sum()), "matched_pairs": int(match.sum())}}

    def s(d, idx, a, c=None, key="correct", den=None):
        if not idx.any():  # a group with no cases (only possible on small dry runs)
            return {"value": float("nan"), "n": 0, "worlds": 0, "ci": [float("nan")] * 2, "lower95": float("nan"),
                    "adjusted": [float("nan")] * 2, "seeds": [float("nan")] * 2}
        o = A.stat(d, idx, key, a, c, den)
        o["seeds"] = [A.stat(d, idx, key, a, c, den, seed=i)["value"] for i in (0, 1)]
        return o

    def mse_upper(a, c):  # one-sided 95% upper bound of the ordinary-frame MSE difference, relative to c
        o = s(p, od, a, c, "allmse")
        base = A.scores(p, "allmse", c)[od].mean()
        o["relative_upper95"] = float(-A.stat(p, od, "allmse", c, a)["lower95"] / base)
        return o

    R["primary"] = {f"request_context-{c}": s(p, ch, "request_context", c) for c in ("refine", "ridge", "empty")}
    R["guardrails"] = {f"stable request_context-{c}": s(p, st, "request_context", c) for c in ("refine", "ridge")}
    R["guardrails"] |= {f"unrelated request_context-{c}": s(p, ch, "request_context", c, "hits_all", "den_all")
                        for c in ("refine", "ridge")}
    tol = {}
    for a, c in [("request_context", "no_belief"), ("request_context_recall", "no_belief_recall")]:
        tol[f"{a}-{c}"] = {
            "change": s(p, ch, a, c), "stable": s(p, st, a, c), "obstructed": s(p, oc, a, c),
            "unrelated": s(p, ch, a, c, "hits_all", "den_all"), "ordinary_mse": mse_upper(a, c)}
    R["tolerance"] = tol
    R["usability"] = {"recall request_context_recall-no_belief_recall": s(r, match, "request_context_recall", "no_belief_recall", "both"),
                      "recall request_context_recall-nokey": s(r, match, "request_context_recall", "request_context_recall_nokey", "both")}
    dec = {k: v["adjusted"][0] > 0 and all(x > 0 for x in v["seeds"]) for k, v in R["primary"].items()}
    dec |= {k: v["lower95"] > -TOL for k, v in R["guardrails"].items()}
    for k, v in tol.items():
        dec[f"tolerance {k}"] = all(v[m]["lower95"] > -TOL for m in ("change", "stable", "obstructed", "unrelated")) \
            and v["ordinary_mse"]["relative_upper95"] < TOL_MSE
    dec["usability"] = all(v["lower95"] > 0 for v in R["usability"].values())
    R["decision"] = dec
    # Reported, descriptive.
    arms = ("request_context no_belief softmax_no_belief request_context_recall no_belief_recall refine "
            "prev_capable prev_no_belief ridge empty latest clear mean").split()
    light = p["light"] >= 0.5
    groups = {"change": ch, "stable": st, "obstructed": oc, "change_bright": ch & light, "change_dim": ch & ~light,
              "previous_life": ch & p["across"], "late": ch & p["late"], "first_life": ch & (p["life"] == 1),
              "standard": ch & (p["law"] == 0), "variable": ch & (p["law"] == 1)}
    groups |= {k: p["tag"] == k for k in ("same", "stale", "passive", "once")}
    share = shares(p)
    full = np.zeros(len(ch), bool)
    full[np.flatnonzero(ch)[share < 0.05]] = True
    groups["rare_update"] = full
    R["levels"] = {g: {"n": int(m.sum()), **{a: s(p, m, a)["value"] for a in arms}} for g, m in groups.items()}
    R["ordinary"] = {a: {"terrain": s(p, od, a, None, "hits_all", "den_all")["value"],
                         "mse": float(A.scores(p, "allmse", a)[od].mean())} for a in arms}
    R["changed_cell_mse"] = {a: float(A.scores(p, "mse", a)[ch].mean()) for a in arms}
    pairs = [("request_context", "latest", "change"), ("request_context", "latest", "obstructed"),
             ("no_belief", "latest", "change"), ("no_belief", "softmax_no_belief", "change"),
             ("no_belief", "softmax_no_belief", "obstructed"), ("no_belief", "refine", "change"),
             ("no_belief_recall", "no_belief", "change"), ("request_context_recall", "request_context", "change"),
             ("prev_no_belief", "refine", "change"), ("request_context", "prev_no_belief", "change"),
             ("request_context", "latest", "change_dim"), ("request_context", "latest", "change_bright"),
             ("request_context", "refine", "rare_update"), ("request_context", "latest", "rare_update")]
    R["contrasts"] = {f"{g} {a}-{c}": s(p, groups[g], a, c) for a, c, g in pairs}
    R["contrasts"] |= {f"ordinary terrain {a}-{c}": s(p, od, a, c, "hits_all", "den_all")
                       for a, c in [("request_context", "refine"), ("request_context", "ridge"),
                                    ("request_context", "mean"), ("no_belief", "softmax_no_belief")]}
    R["contrasts"] |= {f"ordinary mse {a}-{c}": s(p, od, a, c, "allmse")
                       for a, c in [("request_context", "refine"), ("request_context", "ridge"),
                                    ("request_context", "mean"), ("request_context", "latest")]}
    R["contrasts"] |= {f"changed-cell mse {a}-{c}": s(p, ch, a, c, "mse")
                       for a, c in [("request_context", "refine"), ("request_context", "latest")]}
    R["capable_2x2"] = {a: s(p, ch, a)["value"] for a in
                        ("prev_capable", "prev_capable_noquery", "prev_capable_nokey", "prev_capable_off")}
    R["causal"] = {a: s(p, ch, a)["value"] for a in ("request_context_pre request_context_post request_context_flip "
                                                    "request_context_sham request_context_off request_context_cold empty_cold").split()}
    R["causal_contrasts"] = {"post-pre": s(p, ch, "request_context_post", "request_context_pre"),
                             "sham-flip": s(p, ch, "request_context_sham", "request_context_flip"),
                             "cold-empty_cold": s(p, ch, "request_context_cold", "empty_cold")}
    # Use of the belief: withheld at test, and the size of the belief term (final step, focus cell).
    names = p["arms"].tolist()
    use = {}
    for g, m in {"change": ch, "stable": st, "obstructed": oc, "ordinary": od}.items():
        cols = [names.index(f"request_context{i}") for i in (0, 1)]
        offc = [names.index(f"request_context_off{i}") for i in (0, 1)]
        flipped = (p["hard"][:, cols] != p["hard"][:, offc]).mean((1, 2))
        use[g] = {"withheld_minus_full": s(p, m, "request_context_off", "request_context")["value"] if g != "ordinary"
                  else s(p, m, "request_context_off", "request_context", "allmse")["value"],
                  "focus_prediction_changes": float(flipped[m].mean()),
                  "logit_belief": float(p["logit_belief"][:, cols].mean((1, 2))[m].mean()),
                  "logit_sensory": float(p["logit_sensory"][:, cols].mean((1, 2))[m].mean())}
        for arm in ("request_context_recall",):
            cc = [names.index(f"{arm}{i}") for i in (0, 1)]
            use[g][f"{arm} logit_belief"] = float(p["logit_belief"][:, cc].mean((1, 2))[m].mean())
    R["belief_use"] = use
    R["heads"] = {f"{k} {a} {g}": float(p[k][:, [names.index(a + "0"), names.index(a + "1")]].mean((1, 2))[m].mean())
                  for k in EXTRA[:4] for a in ("request_context", "no_belief")
                  for g, m in {"change": ch, "stable": st, "obstructed": oc}.items()}
    rec = [a for a in ("request_context_recall request_context_recall_nokey request_context_recall_exchange "
                       "request_context_recall_force no_belief_recall request_context empty_reinstated empty exact "
                       "refine prev_capable").split()]
    R["recall"] = {a: s(r, match, a, None, "both") for a in rec}
    R["recall_detail"] = {a: {k: float(A.scores(r, k, a)[match].mean()) for k in
                              ("old_ok", "new_ok", "swapped", "same_answer", "mass", "top", "null")} for a in rec}
    R["recall_contrasts"] = {f"{a}-{c}": s(r, match, a, c, "both") for a, c in
                             [("request_context_recall", "empty_reinstated"), ("no_belief_recall", "empty_reinstated"),
                              ("request_context_recall", "request_context_recall_exchange"),
                              ("request_context_recall", "refine"), ("request_context", "empty_reinstated")]}
    # Added after the locked tests ran (descriptive only, not in PLAN.md): intervals for readings above that were
    # reported as levels, and the heavy tail of ordinary-frame MSE.
    post = {"belief_withheld": {g: s(p, m, "request_context_off", "request_context") for g, m in
                                {"change": ch, "stable": st, "obstructed": oc}.items()}}
    post["belief_withheld"]["ordinary_mse"] = s(p, od, "request_context_off", "request_context", "allmse")
    post["belief_withheld"]["withheld-no_belief change"] = s(p, ch, "request_context_off", "no_belief")
    post["capable_2x2"] = {f"{a}-{c}": s(p, ch, a, c) for a, c in
                           [("prev_capable_noquery", "prev_capable"), ("prev_capable_nokey", "prev_capable"),
                            ("prev_capable_off", "prev_capable"), ("prev_capable_off", "prev_capable_noquery")]}
    post["capable_2x2"] |= {f"ordinary mse {a}-prev_capable": s(p, od, a, "prev_capable", "allmse")
                            for a in ("prev_capable_noquery", "prev_capable_nokey")}
    post["rehearsal"] = {f"{g} {a}-{c}": s(p, m, a, c) for g, m in {"stable": st, "obstructed": oc}.items()
                         for a, c in [("request_context_recall", "request_context"), ("no_belief_recall", "no_belief")]}
    post["rehearsal"]["change no_belief-prev_no_belief"] = s(p, ch, "no_belief", "prev_no_belief")
    post["ordinary_mse"] = {f"{a}-{c}": s(p, od, a, c, "allmse") for a, c in
                            [("no_belief", "refine"), ("no_belief", "mean"), ("mean", "ridge"), ("refine", "mean"),
                             ("no_belief", "softmax_no_belief"), ("request_context_recall", "request_context"),
                             ("no_belief_recall", "no_belief")]}
    post["changed_cell_mse"] = {f"{a}-{c}": s(p, ch, a, c, "mse") for a, c in
                                [("no_belief", "latest"), ("no_belief", "softmax_no_belief"), ("request_context", "no_belief")]}
    w, frame = p["world"], A.scores(p, "allmse", "request_context") - A.scores(p, "allmse", "refine")
    ws = np.unique(w[od])
    per = np.array([frame[od & (w == k)].mean() for k in ws])
    worst = int(np.argmax(frame * od))
    post["ordinary_tail"] = {
        "per_world_median request_context-refine": float(np.median(per)), "share_worlds_better": float((per < 0).mean()),
        "worst_frame": {"world": int(w[worst]), "t": int(p["t"][worst]), "light": float(p["light"][worst]),
                        **{a: float(A.scores(p, "allmse", a)[worst]) for a in arms}}}
    rest = od & (w != w[worst])
    post["ordinary_without_worst_world"] = {f"{a}-{c}": s(p, rest, a, c, "allmse") for a, c in
                                            [("request_context", c) for c in ("refine", "mean", "latest", "ridge")]}
    post["ordinary_by_light"] = {f"{n} request_context-{c}": s(p, m, "request_context", c, "allmse")
                                 for n, m in {"bright": od & light, "dim": od & ~light}.items()
                                 for c in ("refine", "mean", "latest")}
    R["posthoc"] = post
    (HERE / "results.json").write_text(json.dumps(R, indent=1) + "\n")
    return R


if __name__ == "__main__":
    R = main()
    print(json.dumps({k: R[k] for k in ("n", "decision")}, indent=1))
