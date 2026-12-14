"""Aggregate the command-variation intervention, keeping it separate from the locked primary experiment."""

import numpy as np
from .stats import P, OUT
from .audit import resolve


def main():
    files = sorted((OUT / "contrast").glob("dream_*.npz"))
    if not files:
        return
    x = P.stack(files)
    y = P.stack([resolve(OUT / f.name) for f in files])
    results = {"order": ["native", "spatial with anchor", "anchor lesion"]}
    for h in (15, 32):
        rows = {}
        for policy in ("original", "own", "record", "engine"):
            inputs = []
            for data, key, driver in [(y, "native", "native"), (y, "rope", "rope"), (x, "lesion", "lesion")]:
                which = "sample" if policy in ("original", "own") else policy
                idx = P.trajectories(
                    data,
                    (data["policy"] == which)
                    & ((data["driver"] == driver) if policy == "own" else np.isin(data["driver"], P.ARMS)),
                )
                if not len(idx):
                    continue
                if policy == "engine":
                    idx = idx[data["valid"][idx[:, 0]]]
                if not len(idx):
                    continue
                ep = data["episode"][idx[:, 0]]
                inputs.append((ep, data["seed"][idx[:, 0]], P.metrics(data, idx, key, h, policy != "own")))
            if not inputs:
                continue
            assert all(np.array_equal(e, ep) and np.array_equal(s, inputs[0][1]) for e, s, d in inputs)
            r = {}
            for field in inputs[0][2]:
                if field.startswith("real_"):
                    continue
                v = P.compare(
                    ep,
                    [d[field] for e, s, d in inputs],
                    relative=("rgb" in field or field in ("fine", "reward_nll")),
                )
                if v:
                    r[field] = dict(
                        means=v["means"],
                        n=v["counts"][0],
                        versus_native=v["correction_native"],
                        versus_anchor=(-np.asarray(v["spatial_correction"])[[0, 2, 1]]).tolist(),
                    )
            rows[policy] = r
            print(
                h,
                policy,
                "camera",
                np.round(r["both_end"]["means"], 4),
                "game",
                np.round(r["game_end"]["means"], 4),
            )
        results[h] = rows
    P.dump(OUT / "lesion.json", results)


if __name__ == "__main__":
    main()
