"""The ramp's arithmetic given a perfect event key (CPU, no model run). This is an upper bound for the gate, not its
mechanism: the key "a drink happened" is the HUD reader's, Craftax-specific.

The data are `20261122_rule_change/fast_channel_units.json`: 150 DEV episodes under rule A (+1) and rule B (+2), with 8
draws of P1.5 at every drink event. For each event, prequentially (scored before the event is learned from):
- **the world's probability of the observed increment:** its 8 draws, with a Dirichlet prior at the mean distribution
  of rule A's draws (weight 8);
- **the alternative's probability:** the increments of this episode's earlier drinks, with a Krichevsky-Trofimov
  prior over {0, 1, 2, other};
- **the evidence** E: the running sum of log alternative minus log world over the episode's earlier drink events;
- **the gate:** w = sigmoid(E + log prior odds), with prior odds of change 1/100 (Liakoni et al. 2021's m);
- **the prediction:** (1 - w) world + w alternative.

Raw surprise is -log world(observed). It flags the first +2 as strongly as later ones, and any one-off event the world
under-predicts.

    python -m artifacts.experiments.20261126_surprise_evidence.ramp_arithmetic
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261122_rule_change" / "fast_channel_units.json"
CLASSES = (0, 1, 2)                       # increments; anything else is "other"
PRIOR_ODDS = 1 / 100


def cls(inc):
    return CLASSES.index(inc) if inc in CLASSES else 3


def main():
    rec = json.loads(SRC.read_text())
    a_draws = np.zeros(4)
    for x in rec:
        for u in x.get("A", []):
            for d in u["drawn"]:
                a_draws[cls(d - u["prev"])] += 1
    pi = (a_draws + 1) / (a_draws.sum() + 4)
    rows = []
    for x in rec:
        for rule in ("A", "B"):
            seen = np.zeros(4)
            E = 0.0
            for u in sorted(x.get(rule, []), key=lambda u: u["t"]):
                if u["real_read"] != u["true"]:                      # reader-correct events, as the rule-change readings
                    continue
                obs = cls(u["true"] - u["prev"])
                n = np.zeros(4)
                for d in u["drawn"]:
                    n[cls(d - u["prev"])] += 1
                pw = (n + 8 * pi) / (8 + 8)
                pa = (seen + 0.5) / (seen.sum() + 2.0)
                w = 1 / (1 + np.exp(-(E + np.log(PRIOR_ODDS))))
                mix = (1 - w) * pw + w * pa
                rows.append({"rule": rule, "earlier": int(seen.sum()), "obs": obs, "surprise": float(-np.log(pw[obs])),
                             "E": E, "w": float(w), "p_obs_world": float(pw[obs]), "p_obs_mix": float(mix[obs]),
                             "p2_world": float(pw[2]), "p2_mix": float(mix[2]), "p1_world": float(pw[1]), "p1_mix": float(mix[1])})
                E += float(np.log(pa[obs]) - np.log(pw[obs]))
                seen[obs] += 1
    out = {"events": len(rows), "prior_odds": PRIOR_ODDS, "by_rule_and_earlier": {}}
    bands = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5+", 5, 10 ** 6))
    for rule in ("A", "B"):
        for name, lo, hi in bands:
            r = [z for z in rows if z["rule"] == rule and lo <= z["earlier"] <= hi]
            if not r:
                continue
            f = lambda k: float(np.mean([z[k] for z in r]))
            out["by_rule_and_earlier"][f"{rule}/{name}"] = {
                "events": len(r), "evidence_mean": f("E"), "gate_open_share": float(np.mean([z["w"] > 0.5 for z in r])),
                "gate_mean": f("w"), "raw_surprise_mean": f("surprise"),
                "p_observed_world": f("p_obs_world"), "p_observed_with_gate": f("p_obs_mix"),
                "p_plus2_world": f("p2_world"), "p_plus2_with_gate": f("p2_mix"), "p_plus1_world": f("p1_world"), "p_plus1_with_gate": f("p1_mix")}
    sA = np.array([z["surprise"] for z in rows if z["rule"] == "A"])
    sB1 = np.array([z["surprise"] for z in rows if z["rule"] == "B" and z["earlier"] == 0])
    thr = float(np.percentile(sB1, 10))
    out["raw_surprise"] = {"first_plus2_10th_percentile": thr,
                           "ruleA_events_above_it_share": float((sA > thr).mean()),
                           "ruleA_events_above_it": int((sA > thr).sum()), "ruleA_events": int(len(sA))}
    gA = [z for z in rows if z["rule"] == "A" and z["w"] > 0.5]
    out["gate_open_under_ruleA"] = {"events": len(gA), "share_of_ruleA": len(gA) / max(1, sum(z["rule"] == "A" for z in rows)),
                                    "p_observed_world": float(np.mean([z["p_obs_world"] for z in gA])) if gA else None,
                                    "p_observed_with_gate": float(np.mean([z["p_obs_mix"] for z in gA])) if gA else None}
    (HERE / "ramp_arithmetic.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
