"""How much excess energy developed after the first step? Descriptive matched contrasts."""

from pathlib import Path
import json, numpy as np
from judge import evaluate, estimates

p = Path(__file__).resolve().parent


def run():
    groups = {}
    for name in ["start", "real", "sword"]:
        d = dict(np.load(p / f"roll_{name}.npz"))
        a = evaluate(d, 1)
        b = evaluate(d, 32)
        score = {k + "_growth": b[k] - a[k] for k in ["energy", "visual", "mob_error"]}
        after = slice(24, 32)
        m = d["alive"][:, :, after]
        mr = d["realalive"][:, after]

        def energy(e):
            return np.sqrt(e.astype(float)[:, :, after].mean(-1)).mean(1)

        score["last_eight"] = energy(d["err"]) - 0.5 * energy(d["spread"])
        score["second_half_alive_all"] = m.all((1, 2)).astype(float)
        score["surviving_mob_count"] = ((d["species"][:, :, after] > 0).sum(-1) * m).sum((1, 2)) / m.sum(
            (1, 2)
        ).clip(1)
        score["target_count"] = ((d["actual"][:, after] > 0).sum(-1) * mr).sum(1) / mr.sum(1).clip(1)
        groups[name] = score
    out = {}
    for key, mask in [("exogenous", d["exo"]), ("policy", ~d["exo"])]:
        fields = {
            f"{metric}_{which}": v[mask] for which, items in groups.items() for metric, v in items.items()
        }
        for metric, s in groups["sword"].items():
            for arm in ["real", "start"]:
                fields[metric + "_vs_" + arm] = (s - groups[arm][metric])[mask]
        out[key] = estimates(d["ids"][mask], fields)
        print(key, out[key]["energy_growth_vs_real"], out[key]["last_eight_vs_real"])
    (p / "growth.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
