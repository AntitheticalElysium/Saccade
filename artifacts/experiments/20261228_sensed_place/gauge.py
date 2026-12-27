"""Distinguish precision within a self-created map from accuracy relative to the initial origin."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np

from grade import ci
from data_view import HOME

CACHE = Path.home() / ".cache/saccade_runs/20261228_motion_teaches_sight"


def rotation(x, a):
    r, s = x[..., 0], x[..., 1]
    return np.stack([np.cos(a) * r - np.sin(a) * s, np.sin(a) * r + np.cos(a) * s], -1)


def align(x, y, stop):
    old = x[:, :stop]
    target = y[:, :stop]
    c = old.mean(1, keepdims=True)
    d = target.mean(1, keepdims=True)
    p = old - c
    q = target - d
    cross = (p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(1)
    dot = (p * q).sum((1, 2))
    ang = np.arctan2(cross, dot)
    return rotation(x - c, ang[:, None]) + d


def analyse(name):
    fn = CACHE / ("walk-" + name + ".npz")
    with np.load(fn) as f:
        est = f["path"][4:].astype(float)
        true = f["true"][4:].astype(float)
        sd = f["sigma"][4:].astype(float)
    assert est.shape == (20, 1001, 3)
    assert np.max(abs(est[:, 0] - true[:, 0])) < 0.001
    results = {"source": hashlib.sha256(fn.read_bytes()).hexdigest()}

    def stats(a):
        return ci(a.mean(1))

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    def grade(x, y, scale):
        error = norm(x - y)
        return dict(
            error=stats(error),
            reported=stats(scale),
            inside_gauss=stats(error < 2.45 * scale),
            inside_student=stats(error < np.sqrt(5 * (0.05 ** (-0.4) - 1)) * scale),
            median_ratio=ci(np.median(error / scale.clip(min=1e-6), axis=1)),
        )

    for method, k in [("reported", 0), ("fit_initial_200", 200), ("fit_full", 1001)]:
        q = align(est[..., :2], true[..., :2], k) if k else est[..., :2]
        results[method] = grade(q[:, 200:], true[:, 200:, :2], sd[:, 200:, 0])
    for n in [8, 64, 256]:
        i = np.arange(max(n, 200), 1001)

        def vec(a):
            return a[:, i, :2] - a[:, i - n, :2]

        def local(a):
            return rotation(vec(a), -a[:, i - n, 2])

        pair_sd = np.hypot(sd[:, i, 0], sd[:, i - n, 0])
        results["relative" + str(n)] = grade(local(est), local(true), pair_sd)
    print(
        name,
        *[
            (k, round(v["error"][0], 3), round(v["inside_gauss"][0], 3), round(v["inside_student"][0], 3))
            for k, v in results.items()
            if isinstance(v, dict)
        ],
    )
    return results


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        (HOME / ("gauge-" + tag + ".json")).write_text(
            json.dumps(analyse(tag), allow_nan=False, indent=1) + "\n"
        )
