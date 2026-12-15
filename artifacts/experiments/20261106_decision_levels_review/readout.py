"""Independent, read-only T3 analysis. Writes here, never into Claude's live experiment.

Preserves the declared outcomes; adds the missing paired difference of energy contrasts.
Does not interpret a failed 750-update intervention as proof of a capacity/routing limit.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import hashlib, importlib, json
from pathlib import Path
import numpy as np
import torch

F = importlib.import_module("artifacts.experiments.20261106_decision_levels.finetune")
HERE = Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1)
    arms = {a: torch.load(F.HERE / f"readings/eval_{a}.pt", map_location="cpu", weights_only=False)
            for a in ("f3", "C", "H", "F") if (F.HERE / f"readings/eval_{a}.pt").exists()}
    ids = lambda rows: [(r["kind"], r["e"], r["stratum"], json.dumps(r["truth"], sort_keys=True)) for r in rows]
    keys = [ids(v) for v in arms.values()]
    assert all(k == keys[0] for k in keys)
    out = {"available_arms": list(arms), "complete": all(a in arms for a in ("C", "H", "F")),
           "limits": ["One model and continuation seed per arm; intervals cover source episodes, not training seeds.",
                      "Ordered pair identities match; evaluator did not save transition indices or per-seed events.",
                      "Damage, lethal attacks, kills and full-world rollout harms are outside this T3 evaluation."]}
    def values(a, kind, recipe, member):
        rows = [r for r in arms[a] if r["kind"] == kind]
        return np.array([r["members"][member][recipe] for r in rows]), np.array([r["e"] for r in rows])
    for a in arms:
        r9, ep = values(a, "energy", "prefix20", 1)
        r8, _ = values(a, "energy", "prefix20", 0)
        out[a] = {"energy_9_minus_8": F.R.boot(r9 - r8, ep),
                  "wake_at_9": F.R.boot(r9, ep), "wake_at_8": F.R.boot(r8, ep)}
    for a in ("H", "F"):
        if a not in arms or "C" not in arms:
            continue
        a9, ep = values(a, "energy", "prefix20", 1)
        a8, _ = values(a, "energy", "prefix20", 0)
        c9, _ = values("C", "energy", "prefix20", 1)
        c8, _ = values("C", "energy", "prefix20", 0)
        out[f"{a}_minus_C"] = {"paired_energy_difference_of_differences": F.R.boot((a9-a8)-(c9-c8), ep)}
    # The literal branch in analyse_t3.py:60-61 labels even an arbitrarily large
    # increase in false waking "within 15 pp". This is a synthetic logic check,
    # not an observed training result. The code must bound BOTH interval ends.
    lo, hi = .30, .50
    branch = "lower by >15 pp" if hi < -.15 else "consistent within15pp" if lo > -.15 else "unresolved"
    assert branch == "consistent within15pp" and not (-.15 < lo and hi < .15)
    out["verdict_logic_counterexample"] = {"synthetic_ci": [lo,hi], "actual_branch": branch,
                                           "true_within15pp": False, "not_an_experiment_result": True}
    out["input_sha256"] = {a: hashlib.sha256((F.HERE/f"readings/eval_{a}.pt").read_bytes()).hexdigest() for a in arms}
    (HERE/"READOUT.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2),flush=True)

if __name__ == "__main__": main()
