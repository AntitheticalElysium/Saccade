"""Availability bound for entity continuity before corruption. Consecutive active slots only."""

import numpy as np, json
from pathlib import Path

R = Path(__file__).resolve().parent


def main():
    data = np.load(R.parents[1] / "eda/s0/s0_dev_labels.npz")
    n = data["ep_T"]
    first = np.zeros(sum(n + 1), bool)
    first[np.r_[0, (n + 1).cumsum()[:-1]]] = True
    p = data["s_pos"]
    out = {}
    names = ["zombies", "cows", "skeletons", "arrows"]
    for key in names:
        xy = data["s_" + key + "_p"]
        active = data["s_" + key + "_m"].astype(bool)
        delta = xy - p[:, None]
        vis = active & (np.abs(delta) <= np.array([3, 4])).all(2) & (delta != 0).any(2)
        a = np.arange(len(vis))[:, None]
        # Discontinuity breaks identity. Simultaneous slot reuse is indistinguishable unless it jumps.
        jump = np.abs(xy - np.roll(xy, 1, 0)).sum(2) > 1
        gap = (~active) | first[:, None] | jump
        last_gap = np.maximum.accumulate(np.where(gap, a, -1), axis=0)
        earlier = np.maximum.accumulate(np.where(vis, a, -1), axis=0)
        now = vis & ~first[:, None]

        def prev(d):
            t = np.maximum(a[:, 0] - d, 0)
            return np.where((a >= d) & (earlier[t] >= last_gap), earlier[t], -1)

        age = np.where(prev(1) >= 0, a - prev(1), -1)
        meaningful = now & (age > 0)
        counts = dict(
            total=int(now.sum()),
            new=int((now & (age == -1)).sum()),
            one=int((now & (age == 1)).sum()),
            recent=int((now & (age > 0) & (age <= 4)).sum()),
            gap5_8=int((now & (age > 4) & (age <= 8)).sum()),
            past8=int((now & (age > 8)).sum()),
            past32=int((now & (age > 32)).sum()),
            past64=int((now & (age > 64)).sum()),
            older_visible=int((now & (prev(5) >= 0)).sum()),
            after_erasing4=int((now & (prev(5) >= 0) & (a - prev(5) <= 8)).sum()),
        )
        assert sum(counts[k] for k in ["new", "recent", "gap5_8", "past8"]) == counts["total"]
        out[key] = counts
    out["overall"] = {k: sum(v[k] for v in out.values()) for k in out[names[0]]}
    print(out, flush=True)
    (R / "visibility.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
