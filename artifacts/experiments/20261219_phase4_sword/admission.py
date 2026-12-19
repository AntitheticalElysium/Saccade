"""Check the admission logic on actual Phase 3 forecasts. The proposed full loss wasn't logged."""

from pathlib import Path
import json, numpy as np

p = Path(__file__).resolve().parent
old = p.parent / "20261219_belief_audit"
z = np.load(old / "replay.npz")
assert len(z["world"]) == 96
boot = np.random.default_rng(612191).multinomial(96, np.ones(96) / 96, 10000)
out = {}
for tag in ["joint", "counter_joint", "changed_reward"]:
    i = list(z["metrics"]).index(tag)
    n = z["den"][:, i]
    a = z["scores"][:, i]
    res = {}
    for name in ["rotate", "off", "newest", "prior_off"]:
        b = a[:, 0] - a[:, list(z["arms"]).index(name)]
        q = boot @ b / (boot @ n)
        res[name] = [float(b.sum() / n.sum()), *np.quantile(q, [0.025, 0.975])]
    res["count"] = int(n.sum())
    print(tag, res)
    out[tag] = res
u = np.load(old / "updates.npz")
out["opportunities"] = {
    k: int(u[k].sum()) for k in ["strict", "usable", "from_other", "reader_strict", "simple_flow", "novel_flow"]
}
out["mass_latest"] = float(z["ages"].sum(0)[3, 0] / z["n"].sum())
(p / "admission.json").write_text(json.dumps(out, indent=1) + "\n")
