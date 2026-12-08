"""Paired turn-straight gap of pilot arms against the matched control (probe_key's tau 0 lambdas on the 96 sealed
roots), bootstrap over roots.
PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.paired ARM [ARM ...]"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "run"


def gap(name):
    rows = json.loads((R / f"probe_key_v2_{name}.json").read_text())
    t, s = (np.array([r[f"lambda_{k}_tau0"] for r in rows]) for k in ("TT", "SS"))
    return t - s, t, s


if __name__ == "__main__":
    c = gap("pilot_control")[0]
    rng = np.random.default_rng(0)
    for arm in sys.argv[1:]:
        g, t, s = gap(arm)
        d = g - c
        b = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
        print(f"{arm}: turn {t.mean():.3f} straight {s.mean():.3f} gap {g.mean():.3f}  vs control {d.mean():+.3f} "
              f"[{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]  roots improved {(d > 0).sum()}/96")
