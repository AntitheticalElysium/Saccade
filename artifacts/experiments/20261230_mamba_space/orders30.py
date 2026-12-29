"""Diagnostic disambiguation of the error at one lag and a sum of small uncertainty signals."""

from pathlib import Path
import numpy as np, json, sys
from score30_base import OLD, HERE, sha, write
from score29 import boots, ci, selection


def band(x):
    x = np.asarray(x, float)
    assert x.shape == (96,)
    return [float(x.mean()), *ci(boots(len(x)) @ x / len(x))]


def order(y):
    def rank(a, b):
        return band(((a > b) + 0.5 * (a == b)).mean(1))

    return {
        "mild_above_clean": rank(y[:, 1], y[:, 0]),
        "severe_above_mild": rank(y[:, 2], y[:, 1]),
        "severe_above_clean": rank(y[:, 2], y[:, 0]),
    }


def report(key):
    title = f"readable_study-{key}"
    stored = OLD / "run" / (title + ".npz")
    doc = json.loads((OLD / (title + ".json")).read_text())
    assert sha(stored) == doc["data"]
    with np.load(stored) as f:
        target = f["y"]
        y = target[..., 8]
        native = f["native"][..., 4:6]
        grades = {k: order(f[k][..., 8]) for k in ("ridge_h", "4507_h", "6104_h", "ridge_current")}
    grades["measured"] = order(y)
    cols = []
    for m in ("clean", "good", "poor"):
        rows = []
        for g, j in selection("dev"):
            c = OLD / f"run/evaluation-dev/study-{key}/{m}-{g}-{j}.npz"
            with np.load(c) as f:
                assert json.loads(str(f["header"]))["checkpoint"] == doc["model"]
                t = np.arange(256, 960, 16) + (g * 24 + j) % 16
                q = f["risk"].astype(float)
                prefix = q.cumsum(0)
                s = (prefix[t - 1] - prefix[t - 256] + 1.0e-4) ** 0.5
                rows.append(np.stack([q[t - 1], s], 1))
        cols.append(rows)
    rate, scale = np.stack(cols, 1).transpose(3, 0, 1, 2)
    grades["one_rate"] = order(rate)
    grades["actual_scale"] = order(scale)
    residual = np.linalg.norm(native - target[..., 4:6], axis=-1)

    def rho(pred, truth):
        a = pred - pred.mean(1, keepdims=True)
        b = truth - truth.mean(1, keepdims=True)
        corr = (a * b).sum(1) / np.maximum(1.0e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        return band(corr)

    for j, m in enumerate(("clean", "good", "poor")):
        d = grades[m] = dict(
            mean=band(scale[:, j].mean(1)),
            average_error=band(residual[:, j].mean(1)),
            coverage=band((residual[:, j] <= np.sqrt(4 * (np.sqrt(20) - 1)) * scale[:, j]).mean(1)),
        )
        if j > 0:
            d["within_raw_r"] = rho(np.log(scale[:, j]), y[:, j])
            d["within_remaining_r"] = rho(np.log(scale[:, j]), np.log(0.01 + residual[:, j]))
    print(
        key,
        {
            k: np.round(z["severe_above_mild"], 4)
            for k, z in grades.items()
            if k in ("ridge_h", "4507_h", "one_rate", "actual_scale")
        },
    )
    write("ordering_" + key, dict(tape=sha(stored), source=sha(Path(__file__)), results=grades))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        report(key)
