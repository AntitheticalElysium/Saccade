"""Check the units of the renderer against raycasts on existing recordings before any new grading."""

import json
from collections import defaultdict
import long_collect as H
import numpy as np
from pathlib import Path


def inspect(z, cam, rot, depth):
    # Same judge for the fresh 4,000 action walks.
    eps = []
    raw = []
    for t in range(97, len(cam), 32):
        x, geom, _ = H.P.surface(z, cam[t], rot[t], H.CELL)
        old = cam[t] + (H.P.RAY[H.CELL] @ rot[t].T) * depth[t, :, None]
        at = (geom >= 0) & (depth[t] < 25)
        absolute = np.linalg.norm(x - old, axis=1)
        axial = (x - cam[t]) @ (-rot[t, :, 2])
        relative = abs(axial / depth[t] - 1)
        eps.extend(absolute[at])
        raw.extend(relative[at])
    return {
        "abs": np.percentile(eps, [50, 95, 99]).tolist(),
        "rel": np.percentile(raw, [50, 95, 99]).tolist(),
        "count": len(eps),
        "under6cm": float((np.array(eps) < 0.06).mean()),
    }


if __name__ == "__main__":
    results = {}
    # Same duration sampled as in the new test where available. Recorded TRAIN scenes.
    for g, j in [(10, 1), (11, 2), (11, 4), (12, 7), (13, 8), (11, 0)]:
        z, kind = H.P.scene(g, j)
        with np.load(H.S.RAW / f"raw-{g:05}.npz") as f:
            source = lambda k: f[f"{j}_{k}"]
            a = inspect(z, source("cam"), source("rot").reshape(-1, 3, 3), source("depth").reshape(-1, 81))
        print(g, j, a, flush=True)
        results[f"{g}-{j}"] = a
        z.env.close()
    (Path(__file__).parent / "optical_check.json").write_text(json.dumps(results, indent=1) + "\n")
