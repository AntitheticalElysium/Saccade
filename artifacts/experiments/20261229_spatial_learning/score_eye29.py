"""Separate natural-eye transfer check. Same targets and uniforms across models.
The actual gaze histories can differ. Do not treat it as an estimate of eye value.
"""

from score29 import RUN, fixed, result, write
import sys, json
import numpy as np
from collections import defaultdict


def score(study, agent, modes):
    report = {}
    for mode in modes:
        pairs = defaultdict(list)
        identities = {}
        maximum = 0.0
        for key in (agent, "parent"):
            records = set()
            parent = "study" if key == "parent" else study
            folder = RUN / f"eye-{parent}-{key}"
            for g in range(2, 6):
                for j in (1, 5, 9, 13, 18, 22):
                    with np.load(folder / f"{mode}-{g}-{j}.npz") as data:
                        t, label = fixed()[g, j]
                        assert np.array_equal(data["times"][:8], t)
                        assert np.array_equal(data["labels"], label)
                        records.add(str(data["source"]))
                        maximum = max(maximum, float(data["discrepancy"]))
                        pairs[key + "eye"].append(data["focus"])
                        pairs[key + "uniform"].append(data["other"])
                        for name, avg in zip(data["order"], data["scores"], strict=True):
                            for typ, rows in (
                                ("return", avg[:8][label == 4]),
                                ("recent", avg[:8][label == 2]),
                                ("all", avg[:8]),
                                ("ordinary", avg[8:]),
                            ):
                                pairs[key + "-" + name + "-" + typ].append([rows.size, rows.sum(dtype=float)])
            assert len(records) == 1
            identities[key] = json.loads(records.pop())
        p = {k: np.stack(v) for k, v in pairs.items()}
        assert all(len(z) == 24 for z in p.values())
        assert np.array_equal(p["parentuniform"], p[agent + "uniform"])
        mismatch = lambda x, y: int((p[x] != p[y]).any(-1).sum())
        summary = report[mode] = dict(
            sources=identities,
            delta=maximum,
            steps=int(np.prod(p["parenteye"].shape[:-1])),
            focus_changes=mismatch("parenteye", agent + "eye"),
            parent_off_random=mismatch("parenteye", "parentuniform"),
            off_random=mismatch(agent + "eye", agent + "uniform"),
        )
        for typ in ("return", "recent", "all", "ordinary"):
            left = p[agent + "-full-" + typ]
            summary[typ] = {
                right: result(left, p[right + "-" + typ])
                for right in (agent + "-weight", agent + "-off", agent + "-file", "parent-file", "parent-off")
            }
        assert summary["return"]["parent-file"]["cases"] == 1910
        if study == "historical":
            assert summary["focus_changes"] == 0
        print(
            mode,
            summary["focus_changes"],
            summary["steps"],
            {k: round(v["relative"][0] * 100, 3) for k, v in summary["return"].items()},
        )
    write(f"natural_eye_{study}_{agent}", report)


if __name__ == "__main__":
    score(*sys.argv[1:3], sys.argv[3].split(","))
