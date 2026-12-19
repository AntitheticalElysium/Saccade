"""Post hoc. Does the return ranker actually beat keeping the published choice? Analyze leverage by training fold."""

from fresh import ROOT, RUN
from grade import estimates
import numpy as np
import json


def run():
    out = {}
    for label in ["canonical", "historical"]:
        r = ROOT / "canonical" if label == "canonical" else ROOT
        directory = RUN / "canonical" if label == "canonical" else RUN
        feat = np.load(directory / "features.npz")["features"].astype(float)
        d = np.load(r / "paired.npz")
        s, z = d["sites"], d["score"]
        use = np.isin(s["tag"], ["return", "cross"])
        x = feat[use, 0] - feat[use, 1]
        y = z[use, :, 1, 1].astype(float) - z[use, :, 0, 1].astype(float)
        w = s["w"][use]
        pred = np.zeros_like(y)
        folds = np.unique(w // 24)
        for f in folds:
            val = w // 24 == f
            k = x[~val] @ x[~val].T
            pred[val] = x[val] @ x[~val].T @ np.linalg.solve(k + np.eye(len(k)) * k.diagonal().mean(), y[~val])
        gain = 0.5 * np.sign(pred[:, ::-1]) * y
        ref = 0.5 * y
        eff = (gain - ref).mean(1)
        res = estimates(w, dict(over_learned=eff, over_coin=gain.mean(1)))
        assert (
            abs(res["over_coin"][0] - json.load(open(r / "before.json"))["return"]["policy_over_coin"][0])
            < 1.0e-10
        )
        res["over_learned_by_fold"] = [float(eff[w // 24 == f].mean()) for f in folds]
        res["over_coin_by_fold"] = [float(gain[w // 24 == f].mean()) for f in folds]
        res["leave_one_world_out_score"] = [(int(i), gain[w != i].mean()) for i in np.unique(w)]
        out[label] = res
        print(
            label,
            res["over_learned"],
            res["over_coin_by_fold"],
            min(row[1] for row in res["leave_one_world_out_score"]),
        )
    (ROOT / "rank_audit.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
