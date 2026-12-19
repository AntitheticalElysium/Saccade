"""World-clustered diagnostic accuracy. Account for repetitions of the same old encounter."""

from pathlib import Path
import sys, numpy as np, json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "20261219_phase4"))
from grade import estimates


def run():
    c = np.load(ROOT.parent / "20261219_belief_audit/counters.npz")
    z = np.load(ROOT / "payloads.npz")
    order = np.argsort(z["w"], kind="stable")
    for x, y in [("world", "w"), ("source", "src"), ("tag", "tag")]:
        assert np.array_equal(c[x], z[y][order])
    conflict = c["after"] != c["native"]
    allval = {}
    for k in ["slot", "coarse", "whole", "value", "output", "change", "p_change", "p_only", "split", "recent"]:
        v = z[k][:, :, 1:, :]
        y = z["truth"][:, None]
        allval[k] = (np.diff(v, axis=-1) == np.diff(y, axis=-1)).mean((0, 2, 3))[order]
        allval[k + "_exact"] = (v == y).all(-1).mean((0, 2))[order]
    allval.update(
        change_whole=allval["change"] - allval["whole"],
        change_value=allval["change"] - allval["value"],
        pchange_pair=allval["p_change"] - allval["p_only"],
        value_whole=allval["value"] - allval["whole"],
    )
    _, idx = np.unique(np.c_[c["world"], c["source"]], axis=0, return_index=True)
    d = {}
    for key, sel in [("all", np.ones(len(order), bool)), ("conflict", conflict), ("distinct", idx)]:
        d[key] = estimates(c["world"][sel], {k: v[sel] for k, v in allval.items()})
        print(
            key,
            d[key]["rows"],
            {
                k: round(d[key][k][0], 4)
                for k in ["value", "whole", "change", "p_change", "p_only", "split", "output", "p_change_exact"]
            },
            d[key]["change_whole"],
        )
    (ROOT / "valuescore.json").write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    run()
