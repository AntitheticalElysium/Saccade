"""Raw and confident control, paired factual imagery and fixed-rotation ablations."""

import sys
import numpy as np
from .stats import OUT, P


def combine(paths):
    f = [dict(np.load(p)) for p in paths]
    return {k: np.concatenate([x[k] for x in f]) for k in f[0]}


def metric(x, ref, baseline):
    true = x["true"]
    delta = x["alt"]
    items = {}
    for label in ("fact", "alt", "scene", "bank"):
        shift = P.DELTA[x[label + "_tok"]]
        cls = P.DELTA[x[label + "_cls"]]
        goal = true if label == "fact" else delta
        good = (goal == shift).all(-1)
        ok = good & x[label + "_conf"]
        if label == "fact":
            yes = ok
            raw = good
            agree = good & (goal == cls).all(-1)
        items[label] = dict(
            raw=int(good.sum()),
            conf=int(ok.sum()),
            conf_move=int((ok & goal.any(1)).sum()),
            conf_stay=int((ok & ~goal.any(1)).sum()),
            both=int((yes & ok).sum()),
            both_raw=int((raw & good).sum()),
            both_readers=int((agree & good & (cls == goal).all(1)).sum()),
        )
    ep = x["ep"]
    one = np.ones(len(ep))
    items["n"] = len(ep)
    cmp = P.compare(ep, [(m, one) for m in (ref, x["fact_mse"], baseline)], True)
    items["factual_parent"] = cmp["spatial_native"]
    items["factual_native"] = cmp["spatial_correction"]
    items["mse"] = float(x["fact_mse"].mean())
    return items


def run(var):
    result = {}
    for arm in ("native", "spatial"):
        for v in ("paired", "factual", "abstract", "early", "first", "anchor", "light", "rotation_off"):
            tag = "screen" if v != "rotation_off" else "no_rotations"
            files = {s: OUT / f"{tag}_{s}_{arm}_{var if v == 'rotation_off' else v}.npz" for s in P.SEEDS}
            for name, group in [("all", P.SEEDS), *[(str(s), [s]) for s in P.SEEDS]]:
                if not all(files[k].exists() for k in group):
                    continue
                source = combine([P.ROOT / f"intervention_{s}_280.npz" for s in group])
                x = combine([files[s] for s in group])
                assert all(np.array_equal(source[k], x[k]) for k in ("ep", "true", "alt"))
                z = metric(x, source[arm + "_factual_mse"], source["native_factual_mse"])
                result[f"{arm}_{v}_{name}"] = z
                print(arm, v, name, z["alt"]["both"], z["n"], np.round(z["factual_parent"], 2))
    for mode in ("all", "73034", "94673"):
        idx = P.SEEDS if mode == "all" else [int(mode)]
        paths = [OUT / f"screen_{s}_{a}_{var}.npz" for a in ("native", "spatial") for s in idx]
        if any(not p.exists() for p in paths):
            continue
        n = len(idx)
        ordinary, rotated = combine(paths[:n]), combine(paths[n:])
        base = combine([P.ROOT / f"intervention_{s}_280.npz" for s in idx])
        one = np.ones(len(ordinary["ep"]))

        def both(x):
            y = (P.DELTA[x["alt_tok"]] == x["alt"]).all(-1) & (P.DELTA[x["fact_tok"]] == x["true"]).all(-1)
            return y & x["fact_conf"] & x["alt_conf"]

        original = (
            (P.DELTA[base["correction_alt_tok"]] == base["alt"]).all(-1)
            & (P.DELTA[base["correction_factual_tok"]] == base["true"]).all(-1)
            & base["correction_alt_conf"]
            & base["correction_factual_conf"]
        )
        result["cross_" + mode] = dict(
            switch=P.compare(ordinary["ep"], [(x, one) for x in [both(ordinary), both(rotated), original]]),
            factual=P.compare(
                ordinary["ep"],
                [(x, one) for x in [ordinary["fact_mse"], rotated["fact_mse"], base["native_factual_mse"]]],
                True,
            ),
        )
    rotated = [OUT / f"screen_{s}_spatial_{var}.npz" for s in P.SEEDS]
    disabled = [OUT / f"no_rotations_{s}_spatial_{var}.npz" for s in P.SEEDS]
    if all(p.exists() for p in rotated + disabled):
        on, off = combine(rotated), combine(disabled)
        assert np.array_equal(on["ep"], off["ep"])
        a, b = both(on), both(off)
        z = np.ones(len(a))
        result["switch_rotations_only"] = dict(
            gains=int((a & ~b).sum()),
            losses=int((~a & b).sum()),
            paired=P.compare(on["ep"], [(x, z) for x in (b, a, b)])["spatial_native"],
        )
    P.dump(OUT / "screens.json", result)


if __name__ == "__main__":
    run(sys.argv[1])
