"""Price the measured CPU/GPU update including live gaze, differentiated world, eye fit and optimizer."""

from pathlib import Path
import json, numpy as np
from collections import Counter

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / f"{name}.json").read_text())


def run():
    logged = [
        json.loads(x)
        for x in (root.parents[1] / "saccade_ap1/p1_world1/predictive_gaze.jsonl").read_text().splitlines()
    ]
    rows = [a for a in logged if "chunk_frames" in a]
    print("updates", len(rows))
    assert len(rows) == 15625
    ii = np.arange(len(rows))
    served = np.asarray([r["learned_fraction"] > 0 for r in rows])
    taught = np.diff(np.r_[0, [r["labels"] for r in rows]]) > 0
    assert np.array_equal(served, ii >= 5000)
    groups = [(0, 5000), (5000, 12500), (12500, 15625)]
    h = []
    for i, j in groups:
        h.append(
            dict(
                count=j - i,
                teach=int(taught[i:j].sum()),
                eye=int((served | taught)[i:j].sum()),
                active=int(served[i:j].sum()),
            )
        )
    assert h[0]["active"] == 0
    print(h)
    old = read("actual")
    clock = dict(stages=h, overhead=old["release_hours"])
    (root / "schedule.json").write_text(json.dumps(clock, indent=1) + "\n")


if __name__ == "__main__":
    run()
