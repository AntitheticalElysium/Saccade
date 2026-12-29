"""The maps of the official mazes 9,000,000 + k, for reading the games (stuck.py). No player sees them.

    ~/.cache/sims/memory-maze-venv/bin/python maps.py SIZE LAST        # -> OUT/maps-SIZE.npz
"""
import os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
OUT = Path.home() / ".cache/saccade_runs/20261229_motor_diagnosis"


def one(a):
    import teacher as K
    z = K.C.Maze(K.Q.MAKE[a[0]], 9_000_000 + a[1])
    out = z.layout.astype(np.uint8), z.d.geom_xpos[z.geoms].astype(np.float64)
    z.env.close()
    return out


if __name__ == "__main__":
    size, last = map(int, sys.argv[1:3])
    with Pool(4, maxtasksperchild=2) as pool:
        maps = pool.map(one, [(size, k) for k in range(last)], chunksize=1)
    np.savez(OUT / f"maps-{size}.npz", **{f"{k}_{name}": v for k, m in enumerate(maps) for name, v in zip(("layout", "objects"), m)})
