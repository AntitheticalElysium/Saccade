"""Candidate counts under the exact learned camera, independent of any implementation or timing assumptions."""

from exposure import layout, ROOT, D
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json


def census(w):
    z = layout.lane(*divmod(w, 24))
    d, _ = layout.inventory(z)
    prior = d["amount"].sum(1)
    times = np.arange(len(prior))
    ok = (times - d["first"] >= 8) & z["anchor"] & ~z["done"] & ~z["final"]
    gap = d["gap"] > 8
    return np.stack(
        [times[ok], prior[ok], (d["amount"] * gap).sum(1)[ok], gap.sum(1)[ok], np.full(ok.sum(), z["eps"])], 1
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        values = np.concatenate(list(pool.map(census, D.TEST)))

    def describe(x):
        if not len(x):
            return None
        return dict(
            n=len(x), mean=float(x.mean()), percentiles=np.percentile(x, [50, 90, 95, 99, 100]).tolist()
        )

    info = {}
    for label, sel in [
        ("all", values[:, 0] >= 0),
        ("last_1000", values[:, 0] >= 4000),
        ("first_1000", values[:, 0] < 1000),
        ("expert10", np.isclose(values[:, 4], 0.1)),
        ("random", np.isclose(values[:, 4], 1)),
    ]:
        rows = values[sel]
        info[label] = dict(
            matched=describe(rows[:, 1]),
            only_returning=describe(rows[:, 2]),
            newly_visible_slots=describe(rows[:, 3]),
        )
    (ROOT / "workload.json").write_text(json.dumps(info, indent=1) + "\n")
    print(info["all"])
