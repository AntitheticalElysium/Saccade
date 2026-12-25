"""Common-unit clocking by component. No first/cold step is used for a steady-state rate."""

import json, numpy as np
from pathlib import Path

folder = Path(__file__).resolve().parent


def analyze():
    data = {}
    for file in sorted(folder.glob("*.json")):
        d = json.load(open(file))
        if not isinstance(d, dict) or "history" not in d or "params" not in d:
            continue
        p = d["params"]
        points = d["history"][1:]
        if not points:
            continue
        n = p["l"] * p["b"]
        arr = {
            k: np.array([u[k] for u in points])
            for k in ["total", "gaze", "world", "teach", "optimizer", "peak"]
        }
        rate = {k: float(v.mean() * 1000 / n) for k, v in arr.items() if k != "peak"}
        total = 25.6e6 * rate["total"] / 3600 / 1000
        data[file.stem] = dict(
            frames_per_update=n,
            milliseconds_per_frame=rate,
            train_hours_at_this_rate=total,
            peak=max(arr["peak"]),
            warm=len(points),
            complete=len(points) + 1 == p["n"],
        )
        print(
            file.stem,
            len(points),
            round(arr["total"].mean(), 3),
            round(arr["peak"].max(), 2),
            *[round(rate[k], 3) for k in ("gaze", "world", "teach", "total")],
            round(total, 2),
        )
    (folder / "benchmarks.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    analyze()
