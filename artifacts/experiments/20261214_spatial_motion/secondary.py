"""After primary endpoint lock. Motion dependence, corruption of the path, same-site adaptation, full attention."""

from .stats import ROOT, SEEDS, DELTA, stack, dump, ARMS, compare
import numpy as np


def calcs():
    all_results = {}
    for it in [0, 128, 280]:
        paths = [ROOT / f"intervention_{seed}_{it}.npz" for seed in SEEDS]
        if not all(p.exists() for p in paths):
            continue
        a = stack(paths)
        move = a["true"].any(-1)
        both = {}
        for arm in ARMS if it == 280 else ARMS[:2]:

            def info(name):
                field = arm + "_" + name + "_"
                shift = DELTA[a[field + "tok"]]
                seen = (shift == a["true" if name == "factual" else "alt"]).all(-1)
                cert = seen & a[field + "conf"]
                return {
                    "token": int(seen.sum()),
                    "confident": int(cert.sum()),
                    "confident_moves": int((cert & (move if name == "factual" else ~move)).sum()),
                    "confident_stays": int((cert & (~move if name == "factual" else move)).sum()),
                    "mse": float(a[field + "mse"].mean()),
                }, cert

            factual, f = info("factual")
            alt, q = info("alt")
            scene, s = info("scene")

            def alignment(k):
                return a[f"{arm}_{k}_attention"]

            def avg(mask):
                return (
                    np.where(mask[:, None, None, None], alignment("factual"), alignment("scene"))
                    .mean((0, 2))
                    .tolist()
                )

            both[arm] = dict(
                n=len(move),
                factual=factual,
                alt=alt,
                scene=scene,
                both_cues_correct=int((f & q).sum()),
                scene_switch=int((f & s).sum()),
                difference=float(a[arm + "_scene_effect"].mean()),
                move_map_conditional=avg(move),
                stay_map_conditional=avg(~move),
            )
        if it == 280:
            z = np.ones(len(move))
            both["paired_factual_error"] = compare(
                a["ep"], [(a[arm + "_factual_mse"], z) for arm in ARMS], True
            )

            def flags(arm, test):
                field = arm + "_" + test + "_"
                return (DELTA[a[field + "tok"]] == a["true" if test == "factual" else "alt"]).all(-1) & a[
                    field + "conf"
                ]

            both["paired_response"] = compare(
                a["ep"], [(flags(arm, "factual") & flags(arm, "alt"), z) for arm in ARMS]
            )
        all_results[it] = both
    dump(ROOT / "adaptation.json", all_results)
    paths = [ROOT / f"pathway_{s}.npz" for s in SEEDS]
    if not all(p.exists() for p in paths):
        return
    d = {}
    for p in paths:
        with np.load(p) as f:
            for k in f.files:
                d.setdefault(k, []).append(f[k])
    d = {k: np.concatenate(x) for k, x in d.items()}
    z = {}
    for name in ("factual", "scene", "alt"):
        true = (DELTA[d[name + "_decision"]] == a["true"][:, None]).all(-1)
        contrary = (DELTA[d[name + "_decision"]] == a["alt"][:, None]).all(-1)
        z[name] = dict(matches_actual=true.sum(0).tolist(), matches_contrary=contrary.sum(0).tolist())
    for label, mask in [("move", move), ("stay", ~move)]:
        mass = np.where(mask[:, None, None, None, None], d["factual_mass"], d["scene_mass"])
        z[label] = mass.mean((0, 3)).tolist()
    z["fields"] = ["shifted", "screen", "prior_frame", "all_history"]
    z["axes"] = ["temporal_layer", "physical_sampler_pass", "field"]
    dump(ROOT / "pathway_summary.json", z)


if __name__ == "__main__":
    calcs()
