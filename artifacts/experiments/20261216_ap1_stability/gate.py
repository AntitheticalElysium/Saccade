"""Matched candidate versus incumbent using the actual reciprocal monitor design."""

import numpy as np
import json
from pathlib import Path
import sys

HERE = Path(__file__).parent
OUT = HERE / "run"


def contrast(candidate, incumbent):
    a, b = [np.load(OUT / f"monitor_{name}.npz") for name in (candidate, incumbent)]
    for k in ["episode", "rw", "end", "ending"]:
        np.testing.assert_array_equal(a[k], b[k])

    def summary(x, ep):
        ids, idx = np.unique(ep, return_inverse=True)
        n = len(ids)
        sums = np.bincount(idx, x)
        count = np.bincount(idx)
        rng = np.random.default_rng(1210)
        g = rng.integers(0, n, (4000, n))
        interval = sums[g].sum(1) / count[g].sum(1)
        return dict(
            mean=float(x.mean()),
            lower=float(np.quantile(interval, 0.05)),
            ci95=np.quantile(interval, [0.025, 0.975]).tolist(),
            n=len(x),
            games=n,
        )

    rw = a["rw"]
    live = ~a["end"]
    normal = ~a["ending"]
    episodes = a["episode"]
    per = np.broadcast_to(episodes[:, None], live.shape)
    info = {}
    for name, k, sub, ep in [
        ("visual", "visual", normal, episodes),
        ("ending_visual", "visual", ~normal, episodes),
        ("reward", "lp", live & (rw == 0), per),
        ("changed_reward", "lp", live & (rw != 0), per),
        ("continued", "cl", live, per),
        ("termination", "cl", ~live, per),
        ("joint", "joint", np.ones_like(live), per),
    ]:

        def score(s):
            return (s["lp"] + s["cl"] if k == "joint" else s[k])[sub]

        info[name] = summary(score(a) - score(b), ep[sub])
        if k != "joint":
            for x, tag in [(a, candidate), (b, incumbent)]:
                meta = json.loads((HERE / f"monitor_{tag}.json").read_text())[name]
                r = summary(score(x), ep[sub])
                assert (
                    r["n"] == meta["events"]
                    and abs(r["lower"] - meta["lower"]) < 1e-6
                    and abs(r["mean"] - meta["mean"]) < 1e-6
                )
    print(candidate, [(k, round(x["mean"], 6), np.round(x["ci95"], 5)) for k, x in info.items()])
    (HERE / f"{candidate}_vs_{incumbent}.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    contrast(*sys.argv[1:])
