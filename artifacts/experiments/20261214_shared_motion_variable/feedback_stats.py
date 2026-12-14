"""Episode-paired probability changes on a fixed path. These swaps do not alter any future state."""

import numpy as np
from .stats import OUT, P


def main():
    out = {}
    data = [dict(np.load(OUT / f"feedback_{s}.npz")) for s in P.SEEDS]
    for d in data:
        # The initial probe logged the parent name and its probability under one key,
        # alternating batches of four. Both fields survive. The current probe separates them.
        if "origin" not in d:
            dual = d["parent"].reshape(-1, 2, 4)
            d["origin"] = dual[:, 0].reshape(-1)
            d["parent"] = dual[:, 1].reshape(-1).astype(np.float32)
        assert (d["origin"].reshape(-1, 2, 4) == np.array(["native", "spatial"])[None, :, None]).all()
        assert np.all((d["parent"] >= 0) & (d["parent"] <= 1))
        assert np.array_equal(d["parent"][d["h"] == 1], d["learnt"][d["h"] == 1])
        assert all(len(v) == len(d["ep"]) for k, v in d.items() if k != "native_gaze")
    gaze = np.concatenate([d.pop("native_gaze") for d in data])
    ref = []
    for s in P.SEEDS:
        x = dict(np.load(P.ROOT / f"dream_{s}_ordinary.npz"))
        ref.append(x["fix"][x["policy"] == "record"])
    out["native_gaze_agreement"] = float((np.concatenate(ref) == gaze).all(1).mean())
    d = {k: np.concatenate([z[k] for z in data]) for k in data[0]}
    move = d["actual"].any(-1)
    moving_cmd = np.isin(d["action"], np.unique(d["action"][move]))
    for a in P.ARMS[:2]:
        for h in (15, 32):
            for k, sub in [("move", move), ("block", ~move & moving_cmd), ("all", np.ones(len(move), bool))]:
                keep = (d["origin"] == a) & (d["h"] <= h) & sub
                ep = d["ep"][keep]
                group = {}
                for name in ["learnt", "map", "light", "appearance", "other", "overlap", "entering"]:
                    z = np.ones(len(ep))
                    group[name] = P.compare(ep, [(d[role][keep], z) for role in ("parent", name, "real")])
                out[f"{a}_{h}_{k}"] = group
                print(
                    a,
                    h,
                    k,
                    "mass",
                    np.round(group["learnt"]["means"], 4),
                    "deltas",
                    [
                        (n, np.round(group[n]["spatial_native"], 2).tolist())
                        for n in ("learnt", "map", "overlap", "entering", "other", "light")
                    ],
                    flush=True,
                )
    # Fixed recording, first mismatch in the sampled motion. Every image was generated
    # under the path and the sampled action is computed only as a diagnostic.
    for a in P.ARMS[:2]:
        mask = d["origin"] == a

        def matrix(k):
            return d[k][mask].reshape(-1, 32, 4).transpose(0, 2, 1).reshape(-1, 32)

        ep = matrix("ep")[:, 0]
        assert (matrix("h") == np.arange(1, 33)).all()
        for h in (15, 32):
            one = np.ones(len(ep))
            all_paths = {}
            for key in ("parent", "learnt", "real", "map", "overlap", "entering", "other", "light"):
                matrix_hits = matrix(key + "_hit")[:, :h]
                all_paths[key] = matrix_hits.all(1)
            group = {}
            for key in ("learnt", "map", "overlap", "entering", "other", "light"):
                group[key] = P.compare(ep, [(all_paths[j], one) for j in ("parent", key, "real")])
                group[key]["differs_from_parent"] = int((all_paths[key] != all_paths["parent"]).sum())
                group[key]["differs_from_adapted"] = int((all_paths[key] != all_paths["learnt"]).sum())
            hits = matrix("parent_hit")[:, :h] & matrix("learnt_hit")[:, :h]
            at_risk = np.c_[np.ones(len(hits), bool), hits[:, :-1].cumprod(1)].astype(bool)
            group["first_decision"] = P.compare(
                ep, [(matrix(k)[:, :h] * at_risk, at_risk) for k in ("parent", "learnt", "real")]
            )
            # Independence from the particular random draw: P(no mismatch) conditional on each
            # recorded-motion sequence of percepts and outcomes, product of the correct-step masses.
            group["prob_no_miss"] = P.compare(
                ep, [(matrix(k)[:, :h].astype(float).prod(1), one) for k in ("parent", "learnt", "real")]
            )
            out[f"{a}_{h}_path"] = group
    P.dump(OUT / "feedback.json", out)


if __name__ == "__main__":
    main()
