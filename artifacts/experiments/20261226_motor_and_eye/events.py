"""Select TRAIN sites with the instructor's redrawn instruction and pre-specified opportunities."""

from labels import scheduled, make, np, HERE
import json


def manifest(n=512):
    d = []
    for i, e in make(n):
        rows = scheduled(e, i)
        assert len(rows) == 4
        d.append([i, e.shard, e.slot, rows])
    assert len(d) == n
    dst = HERE / "run" / "fit_scenes.json"
    dst.write_text(json.dumps(d, default=lambda q: q.tolist()) + "\n")
    return d


if __name__ == "__main__":
    a = manifest()
    print(len(a), np.bincount([j for _, g, k, r in a for j, t, h in r]))
