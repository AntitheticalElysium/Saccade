"""How often does a random draw of memories hold the thing asked for? (To set how many the motor is offered: aw16.yaml, entries.) On the 96 held-out DEV mazes, every 25 steps, for each thing that
the teacher has noticed and that isn't in view: how many stored cells show it, among all that the maze has shown; and how likely a draw is to hold at least one of them, or eight.

    CUDA_VISIBLE_DEVICES= nice -n 19 python census.py          # about a minute, on the processor; no model
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261227_ap16_mazes"))
from base import D, TR, torch
from saccade import space as SP

RADIUS, FAR = .6, 95.                                                    # metres: a thing is a ball of 0.6 (20261224_maze_teacher/teacher.py); beyond 95 m, the sky
facts = torch.load(Path.home() / ".cache/saccade_runs/20261224_maze_motor/facts.pt")
rows = []
for ep in D.load_split(TR.load_cfg())["dev"]:
    f, x = facts[ep.key], SP.point(D.episode_fields(ep)["geometry"].float())                                              # [T + 1, 81, 4]
    things = f["objects"].float()
    on = (torch.cdist(x[..., :3].flatten(0, 1), things) < RADIUS + .1).unflatten(0, x.shape[:2])                            # which cells show which thing [T + 1, 81, things]
    seen, sky = on.sum(1).cumsum(0), (x[..., 3] >= FAR).sum(1).cumsum(0)
    big = len(f["layout"]) > 9 if "layout" in f else len(things) > 3                                                        # (three things in a small maze, six in a large one)
    for t in range(50, ep.T, 25):
        for o in range(len(things)):
            if f["noticed"][t, o] and not f["shown"][t, o]:
                rows.append((big, t, int(seen[t - 1, o]), t * 81, int(sky[t - 1])))
r = np.array(rows, float)
print(f"{len(r)} moments; the sky is {100 * (r[:, 4] / r[:, 3]).mean():.0f}% of the stored cells")
for name, on in (("small mazes", r[:, 0] == 0), ("large mazes", r[:, 0] == 1), ("... after step 500", (r[:, 0] == 1) & (r[:, 1] > 500))):
    k, n = r[on, 2], r[on, 3]
    print(f"{name:20s} {on.sum():6d} moments; cells that show the thing: median {np.median(k):.0f}, a tenth of the time under {np.quantile(k, .1):.0f}; share of the memory: median {100 * np.median(k / n):.2f}%")
    for E in (2048, 5120, 8192, 20480):
        mean = E * k / n
        eight = np.exp(-mean) * sum(mean ** j / np.math.factorial(j) if hasattr(np, "math") else mean ** j / __import__("math").factorial(j) for j in range(8))
        print(f"   {E:6d} drawn: expected {np.median(mean):5.1f} of them (median); none in {100 * np.exp(-mean).mean():4.1f}% of the moments, fewer than eight in {100 * eight.mean():4.1f}%")
# In the official large maze, 4,000 steps long, at the same share of the memory
k = r[(r[:, 0] == 1) & (r[:, 1] > 500)]
print("at step 4,000, if a thing were never seen again after step 1,000:", {E: f"none in {100 * np.exp(-E * k[:, 2] / (4000 * 81)).mean():.0f}%" for E in (5120, 8192, 20480)})
