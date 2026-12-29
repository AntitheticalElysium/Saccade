"""Build a separate camera judge using the locked simulator ray tests. No call to its production join."""

import importlib.util, sys, time, json
from pathlib import Path
import recolour as R
from recolour import HERE, OUT, S
import numpy as np
from unittest.mock import patch

JUDGE = HERE.parent / "20261223_maze_judge/panel.py"
spec = importlib.util.spec_from_file_location("independent_judge", JUDGE)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
ROOT = OUT / "fresh"
GROUP = (140, 141, 130, 131)


def run():
    ROOT.mkdir(exist_ok=True)
    tic = time.monotonic()
    with patch.object(P, "OUT", ROOT), patch.dict(P.SPLITS, {"turns": ()}):
        for g in GROUP:
            f = ROOT / f"cells-{g:05d}.npz"
            if not f.exists():
                P.cells(g)
            with np.load(f) as h:
                assert (h["batch"] == g).all() and len(h["cell"]) == 24 * 48 * 81
                print(
                    "complete", g, int((h["label"] == 4).sum()), round(time.monotonic() - tic, 2), flush=True
                )


if __name__ == "__main__":
    run()
