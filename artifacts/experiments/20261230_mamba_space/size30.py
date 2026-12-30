"""Read the predeclared size statistic on the 12 private measurement dates and separate within-walk information."""

from score30_base import OLD, HERE, sha, write
import orders30 as O
from score29 import selection
from pathlib import Path
import json, sys, numpy as np


def corr(a, b):
    x = a - a.mean(1, keepdims=True)
    y = b - b.mean(1, keepdims=True)
    return O.band(
        (x * y).sum(1)
        / np.maximum(1.0e-10, np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    )


def get(name):
    p = HERE / "run" / ("ridge_" + name + ".npz")
    d = json.loads((HERE / ("ridge_" + name + ".json")).read_text())
    assert sha(p) == d["data"]
    with np.load(p) as f:
        truth = f["target"][..., 14].astype(float)
        raw = {k: f[k][..., 14] for k in ["h", "current", "carry"]}
    detail = HERE / f"component_{name}.json"
    sub = json.loads(detail.read_text())
    matrices = HERE / f"run/component_{name}.npz"
    assert sha(matrices) == sub["responses"]
    with np.load(matrices) as f:
        raw.update({k: f[k][..., 14] for k in ("long", "runner")})
    if name != "reservoir":
        k = name if name.startswith("development-") else "study-" + name
        root = (HERE if k == name else OLD) / "run" / "evaluation-dev" / k
        ticks = np.arange(256, 961, 64)
        scalar = []
        for m in ("clean", "good", "poor"):
            a = []
            for g, j in selection("dev"):
                with np.load(root / f"{m}-{g}-{j}.npz") as f:
                    assert json.loads(str(f["header"]))["checkpoint"] == d["model"]
                    v = f["risk"].astype(float)
                    total = v.cumsum(0)
                    sd = (
                        np.maximum(total[ticks - 1] - total[ticks - 256], 0.0) + 0.0001
                    ) ** 0.5
                    a.append(np.stack([np.log(v[ticks - 1]), np.log(sd)], 0))
            scalar.append(a)
        rate, path = np.stack(scalar, 1).transpose(2, 0, 1, 3)
        raw.update(rate=rate, path=path)
    ans = dict(required=O.order(truth))
    for item, v in raw.items():
        ans[item] = dict(
            order=O.order(v), within=[corr(v[:, i], truth[:, i]) for i in (1, 2)]
        )
    print(
        name,
        [
            (
                k,
                round(a["order"]["severe_above_mild"][0], 3),
                round(a["within"][1][0], 3),
            )
            for k, a in ans.items()
            if k != "required"
        ],
        flush=True,
    )
    return dict(model=d["model"], source=sha(p), results=ans)


if __name__ == "__main__":
    z = {s: get(s) for s in sys.argv[1:]}
    write("size_diagnostic", dict(code=sha(__file__), measurements=z))
