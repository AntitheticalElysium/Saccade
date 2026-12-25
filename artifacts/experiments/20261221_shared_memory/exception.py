"""Examine the recurrent tails and compare them with the earlier joint forecast-output intervention."""

import numpy as np, json
from pathlib import Path
from assess import cache, H, meta

D = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"


def main():
    data = []
    for g in range(37, 41):
        m = np.load(D / f"meta{g}.npz")
        ok = m["valid"] & ~m["first"]
        r = lambda key: m[key][ok].reshape(24, 5000)
        a, t = np.where(ok)
        sleep = m["sleeping"][a, t - 1].reshape(24, 5000)
        data.append([r("reward"), r("life"), sleep])
    reward, life, sleep = [np.concatenate(f) for f in zip(*data)]
    panels = meta()
    unusual = panels["clock_default_damage"]
    x = H.parent / "20261221_ap1_decision"
    laws = np.concatenate([np.load(x / "run" / f"meta{g}.npz")["values"] for g in range(37, 41)])
    result = {}
    q = {}
    for arm in ("percept", "percept+none", "percept+pooled", "percept+latent"):
        seeds = [np.load(cache / f"{arm}_{k}.npz") for k in (53782, 53783, 53784)]
        for key in ["intact", "cut", "deny"]:
            q[arm + "_" + key] = np.stack([v[key] for v in seeds]).astype(float)
    for arm in ("all", "none", "pooled"):
        q["head_" + arm] = np.stack(
            [np.load(x / "run" / f"output_{arm}_{k}.npz")["dev_intact"] for k in (53782, 53783, 53784)]
        ).astype(float)
    idx = panels["clock_default_damage"][:, 0]
    for arm, other in [
        ("percept_intact", "percept+none_intact"),
        ("percept_intact", "percept_cut"),
        ("percept_intact", "percept_deny"),
        ("percept+latent_intact", "percept+none_intact"),
        ("percept+pooled_intact", "percept+none_intact"),
        ("head_all", "head_none"),
    ]:
        d = q[arm] - q[other]
        dd = d.sum(3)
        res = {}
        for field, mask in [
            ("standard", panels["standard"]),
            ("altered_clocks_only", unusual),
            ("altered_damage", ~unusual & panels["varied"]),
            ("unusual_early", unusual & (life == 1)),
            ("unusual_late", unusual & (life > 1)),
            ("unusual_asleep", unusual & sleep),
            ("unusual_awake", unusual & ~sleep),
            ("unusual_quiet", unusual & panels["quiet"]),
        ]:
            res[field] = dict(
                worlds=int(mask.any(1).sum()),
                n=int(mask.sum()),
                mean=float(dd[:, mask].mean()),
                per_seed=dd[:, mask].mean(1).tolist(),
                contribution=float(dd[:, mask].sum() / dd.size),
            )
        res["cases"] = {}
        for i in np.where(idx)[0]:
            total = d[:, i].mean(0)
            res["cases"][str(888 + i)] = dict(
                law=laws[i].tolist(),
                joint=float(total.sum(1).mean()),
                by_seed=dd[:, i].mean(1).tolist(),
                cont=float(total[:, 1].mean()),
                quiet=float((total[:, 0] * panels["quiet"][i]).mean()),
                positive=float((total[:, 0] * (reward[i] > 0)).mean()),
                negative=float((total[:, 0] * (reward[i] < 0)).mean()),
            )
        result[arm + "_vs_" + other] = res
        print(
            arm,
            other,
            *[
                round(res[k]["mean"], 4)
                for k in (
                    "standard",
                    "altered_clocks_only",
                    "altered_damage",
                    "unusual_early",
                    "unusual_late",
                )
            ],
            flush=True,
        )
    (H / "exceptions.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
