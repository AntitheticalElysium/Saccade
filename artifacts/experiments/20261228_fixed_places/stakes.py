"""What drift costs Codex's joint world, and how much of it sight wins back: its 72 walks, from its saved replays and mine (run/).   CUDA_VISIBLE_DEVICES= .venv/bin/python stakes.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORLD = HERE.parent / "20261228_camera_world"
sys.path[:0] = [str(WORLD), str(HERE.parent / "20261228_maze_clock")]
import cross
import numpy as np
from expected import judge as J

CASES = {"exact movement, counted": WORLD / "run/pilotcue72-clean_count.npz", "poor movement, counted": WORLD / "run/pilotcue72-count.npz",
         "poor, sight as AP1.6 trains it": HERE / "run/pilot-second-plain-corrected-intact.npz", "... old places left as filed": HERE / "run/pilot-second-plain-fixed-intact.npz",
         "poor, both extra corrections": WORLD / "run/pilotprotectedslope72-intact.npz", "... old places left as filed ": HERE / "run/pilot-second-both-fixed-intact.npz", "... another maze's map": WORLD / "run/pilotprotectedslope72-foreign.npz",
         "exact, sight as AP1.6 trains it": HERE / "run/pilot-second-plain-corrected-clean.npz", "exact, both extra corrections": WORLD / "run/pilotprotectedslope72-clean.npz"}

with cross.extra():
    _, ix, maze, t, s, slot, target = J.eligible()
    order, latest = np.lexsort((slot, s, ix)), np.full(len(t), -1)
    latest[ix[order]] = order
    use = latest >= 0
    known, collect = np.bincount(maze[use], minlength=J.N), lambda v: np.bincount(maze, v * use, minlength=J.N)
    got = {}
    for name, path in CASES.items():
        with np.load(path) as f:
            hits = J.addresses.project(f["sources"], f["prior"][maze[ix], t[ix]], target[ix])
            got[name] = collect(hits[latest]), collect(np.bincount(ix, hits, minlength=len(t)) > 0), collect(f["weighted"]), f["g1"][:, 1:].mean(1)
    best = got["exact movement, counted"]
    for name, (new, some, cell, g1) in got.items():
        a, b = (100 * (np.array(J.bootratio(x, y)) - 1) for x, y in ((cell, best[2]), (g1, best[3])))
        print(f"{name:34s} newest sighting in the right cell {100 * new.sum() / known.sum():5.1f}%, any {100 * some.sum() / known.sum():5.1f}%;  the world's error against exact movement: where it returns {a[0]:+.2f}% [{a[1]:+.2f}, {a[2]:+.2f}], everywhere {b[0]:+.2f}% [{b[1]:+.2f}, {b[2]:+.2f}]")
