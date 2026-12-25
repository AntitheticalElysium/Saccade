"""Stratify by player, resample paired world seeds. Quantify only the three shared diagnostic laws."""

from .audit import EPS, OUT, ROOT, save, ACTIONS
import numpy as np
import json


def run():
    mix = json.loads((OUT / "budget.json").read_text())
    w = np.array([mix[str(e)]["time_share"] for e in EPS])
    z = np.load(ROOT / "counts.npz")
    y = np.load(ROOT / "summary.npz")
    rng = np.random.default_rng(741)
    ix = rng.integers(0, 128, (4, 5000, 128))

    def pair(x, a):
        def boot(z):
            return sum(share * z[j][ix[j]].mean(1) for j, share in enumerate(w))

        sample = boot(x) - boot(a)
        return dict(
            yields=float(w @ x.mean(1)),
            all=float(w @ a.mean(1)),
            change=float(w @ (x - a).mean(1)),
            ci95=np.percentile(sample, [2.5, 97.5]),
        )

    out = {}
    for j, key in enumerate(["lives", "first_steps", "unlocks", "unlocks_256", "wood"]):
        out[key] = pair(*[np.stack([y[tag + str(e)][:, j] for e in EPS]) for tag in ("yields", "all")])
    q = {k: np.stack([y[f"yield_{e}_{k}"][:, 3] for e in EPS]) * 200.0 for k in ACTIONS}
    p = {k: np.stack([z[f"{e}_1_spawn_{k}"][:, 3] for e in EPS]) * 200.0 for k in ACTIONS}
    for k in ACTIONS:
        out[k] = pair(q[k], p[k])
    out["opportunities_per_million"] = pair(sum(q.values()), sum(p.values()))
    for k, v in out.items():
        print(k, v)
    save("contrasts", out)


if __name__ == "__main__":
    run()
