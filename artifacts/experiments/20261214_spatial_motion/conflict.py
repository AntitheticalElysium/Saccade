"""Exploratory. When native and spatial first propose different displacements, whose move is drawn?"""

import numpy as np
from .stats import stack, ROOT, DELTA, trajectories, ARMS, dump


def main():
    d = stack(sorted(ROOT.glob("dream_*_*.npz")))
    branches = {k: trajectories(d, (d["driver"] == k) & (d["policy"] == "sample")) for k in ARMS}
    base = branches["native"]
    for k, j in branches.items():
        for name in ("episode", "seed", "action", "h", "actual"):
            assert np.array_equal(d[name][base], d[name][j])
    moves = {k: d["step"][j] for k, j in branches.items()}
    eye = {k: d["fix"][j] for k, j in branches.items()}
    different = (moves["native"] != moves["spatial"]).any(2)
    gaze = (eye["native"] != eye["spatial"]).any(2)
    until = (different.cumsum(1) == 1) & different
    out = {}
    for h in (15, 32):
        now = np.arange(32) < h
        s = {}
        for conflict in ("primary", "same_gaze_so_far"):
            keep = now & until
            # The physical image is generated before choosing the look at the current step.
            if conflict != "primary":
                keep &= (gaze.cumsum(1) - gaze) == 0
            tab = {}
            for lead, other in [("native", "spatial"), ("spatial", "native")]:
                sel = branches[lead][keep]
                forced = moves[lead][keep]
                proposed = moves[other][keep]
                result = {}
                for arm in ARMS:
                    tok = DELTA[d[arm + "_tok"][sel]]
                    cls = DELTA[d[arm + "_cls"][sel]]

                    def agree(x):
                        return (tok == x).all(-1) & (cls == x).all(-1)

                    result[arm] = {
                        "follows_supplied": int(agree(forced).sum()),
                        "follows_other": int(agree(proposed).sum()),
                        "total": len(sel),
                    }
                tab[lead] = result
            s[conflict] = tab
        s["all_branches"] = len(base)
        s["n_games_disagree"] = len(np.unique(d["episode"][base[now & until]]))
        s["same_movement_whole_path"] = int((~(now & different).any(1)).sum())
        s["same_movement_native_correction"] = int(
            (~(now & (moves["native"] != moves["correction"]).any(2)).any(1)).sum()
        )
        out[h] = s
    dump(ROOT / "first_disagreement.json", out)
    for h in out:
        print(h, out[h]["n_games_disagree"], out[h]["same_movement_native_correction"], out[h]["primary"])


if __name__ == "__main__":
    main()
