"""Join old followers on verified paths only. All newly generated output fields are retained independently."""

import numpy as np
from .stats import P, OUT, ORDER, triplets
from .audit import resolve
from .evidence import combine, metric


def compare_refresh():
    files = sorted((OUT / "contrast").glob("dream_*.npz"))
    a = P.stack(files)
    main = a["driver"] != "lesion"
    a = {k: x[main] for k, x in a.items()}
    b = P.stack([resolve(OUT / f.name) for f in files])
    sel = np.isin(a["driver"], P.ARMS)
    constant = ["episode", "driver", "policy", "seed", "h", "action", "actual", "valid"]
    assert all(np.array_equal(a[k], b[k]) for k in constant)
    control = [
        "fix",
        "step",
        "ended",
        "path",
        "pose",
        "archive",
        "new",
        "mob",
        "changed",
        "vanished",
        "appeared",
    ]
    for arm in P.ARMS:
        part = a["driver"] == arm
        for k in control:
            assert np.array_equal(a[k][part], b[k][part]), (arm, k)
        for k, x in a.items():
            if k.startswith("driver_"):
                assert np.array_equal(x[part], b[arm + k[6:]][part]), (arm, k)
    # Index the original follower values only on the unchanged drivers. The other entries
    # are poisoned and excluded by the metric selection, including all independent scores.
    for key, v in b.items():
        if key not in a:
            a[key] = v.copy()
            if v.dtype.kind == "f":
                a[key][~sel] = np.nan
    out = dict(order=ORDER, identical_original_leader_rows=int(sel.sum()), panels=len(files))
    for h in (15, 32):
        r = {}
        for label in ("original", "record", "engine", "own"):
            r[label] = (
                triplets(a, h, "sample", driver=P.ARMS) if label == "original" else triplets(a, h, label)
            )
            if "both_end" in r[label] and r[label]["both_end"]:
                print(
                    h,
                    label,
                    np.round(r[label]["both_end"]["means"], 4),
                    np.round(r[label]["both_end"]["rope_native"], 2),
                )
        for name in P.SEEDS:
            r[str(name)] = triplets(a, h, "sample", seed=name, driver=P.ARMS)
        r["dev"] = triplets(a, h, "sample", panel=["ordinary", "load"], driver=P.ARMS)
        # Extra follow-up minus the original learned layer, with identical action and noise seeds.
        for arm in ("learned", "rope"):
            q = {}
            for label in ("original", "own", "record", "engine"):
                ix = P.trajectories(
                    a,
                    (a["policy"] == ("sample" if label in ("original", "own") else label))
                    & (a["driver"] == arm if label == "own" else sel),
                )
                if label == "engine":
                    ix = ix[a["valid"][ix[:, 0]]]
                if not len(ix):
                    continue
                prior = P.metrics(b, ix, arm, h, label != "own")
                now = P.metrics(a, ix, arm, h, label != "own")
                ep = a["episode"][ix[:, 0]]
                q[label] = {
                    k: P.compare(
                        ep, [prior[k], now[k], prior[k]], relative=("rgb" in k or k in ("fine", "reward_nll"))
                    )["spatial_native"]
                    for k in ("both_end", "game_end", "game_path", "rgb_all")
                    + (() if label == "own" else ("rgb", "remembered"))
                    if now[k][1].sum() > 0
                }
            r[arm + "_delta"] = q
        out[h] = r
    P.dump(OUT / "followup.json", out)


def screen():
    res = {}
    for a in ORDER[:2]:
        base = combine([P.ROOT / f"intervention_{s}_280.npz" for s in P.SEEDS])
        test = combine([OUT / f"screen_{s}_{a}_contrast.npz" for s in P.SEEDS])
        res[a] = metric(test, base[a + "_factual_mse"], base["native_factual_mse"])
        print(a, res[a]["alt"], res[a]["factual_parent"])
    P.dump(OUT / "contrast_screen.json", res)


if __name__ == "__main__":
    screen()
    if list((OUT / "contrast").glob("dream_*.npz")):
        compare_refresh()
