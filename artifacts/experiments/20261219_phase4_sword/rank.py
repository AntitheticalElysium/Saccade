"""Train the earlier, diagnostic, pre-look projection on earlier worlds only."""

from worlds import STUDY, HERE, RUN
import json, sys
import numpy as np
from grade import estimates


def fit():
    d = np.load(STUDY / "canonical/paired.npz")
    f = np.load(STUDY / "run/canonical/features.npz")["features"].astype(float)
    s = d["sites"]
    use = np.isin(s["tag"], ["return", "cross"])
    x = f[use, 0] - f[use, 1]
    y = (d["score"][use, :, 1, 1].astype(float) - d["score"][use, :, 0, 1].astype(float)).mean(1)
    gram = x @ x.T
    w = x.T @ np.linalg.solve(gram + np.eye(len(gram)) * gram.diagonal().mean(), y)
    assert int(s["w"].max()) < 408
    np.savez(HERE / "ranker.npz", w=w)
    print(len(y), w.shape, float(w @ w))


def test():
    f = dict(np.load(RUN / "features.npz"))
    d = np.load(HERE / "paired.npz")
    s = d["sites"]
    assert min(s["w"]) == 408 and max(s["w"]) == 503
    x = f["features"].astype(float)
    w = np.load(HERE / "ranker.npz")["w"]
    sign = np.sign((x[:, 0] - x[:, 1]) @ w)
    scores = d["score"].astype(float)
    out = {"reproduced": int(f["reproduced"].sum()), "total": len(s)}
    for name, tags in [
        ("ordinary", ["32", "64", "128"]),
        ("return", ["return", "cross"]),
        ("change", ["change"]),
        ("earlier", ["cross"]),
        ("same", ["return"]),
        ("immediate", ["4", "8"]),
        ("later", ["later"]),
    ]:
        use = np.isin(s["tag"], tags)
        diff = scores[use, :, 1] - scores[use, :, 0]
        a = sign[use, None]
        vals = {"switch": a[:, 0] < 0}
        for j, k in [(0, "whole"), (1, "cell"), (3, "sharp"), (4, "joint")]:
            if j == 1 and name in ["immediate", "ordinary", "later"]:
                continue
            v = diff[:, :, j] * (1 if j < 2 else -1)
            vals[k + "_coin"] = (v * a / 2).mean(1)
            vals[k + "_published"] = (v * (a - 1) / 2).mean(1)
            vals[k + "_first"] = v[:, 0] * (a[:, 0] - 1) / 2
            vals[k + "_second"] = v[:, 1] * (a[:, 0] - 1) / 2
        out[name] = estimates(s["w"][use], vals)
        print(name, out[name].get("cell_published", out[name]["whole_published"]))
    (HERE / "ranking.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
