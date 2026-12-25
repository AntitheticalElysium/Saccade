"""Some mazes, one step at a time, for play.py (the simulator has its own Python). Beside each, the teacher says what it would do for every thing in it.

    sim.py SOCKET SIZE:SEED [SIZE:SEED ...]
"""
import sys
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
import teacher as K

with Client(sys.argv[1], "AF_UNIX") as line:
    line.send(sys.argv[2:])                                              # who is calling
    mazes = [K.C.Maze(K.Q.MAKE[int(size)], int(seed)) for size, seed in (a.split(":") for a in sys.argv[2:])]
    beside, paid = [K.Every(z) for z in mazes], [(0., 0, 0)] * len(mazes)
    line.send([z.colours for z in mazes])
    t = 0
    while True:
        rows = []
        for z, every, (reward, wall, touched) in zip(mazes, beside, paid):
            cam, rot = z.pose()
            image, depth, shown = z.look()
            pixels = K.fills(shown, z)
            advice = np.full((6, 3), (6, 0, 0), np.uint8)                # up to six things: command (6: no lesson), noticed, in view
            for o, (do, lesson, noticed) in enumerate(every(t, cam, rot.reshape(3, 3), pixels)):
                advice[o] = do if lesson else 6, noticed, pixels[o] >= K.NOTICE
            rows.append((image, depth.astype(np.float32), cam, rot, z.goal, reward, touched, advice))
        line.send(rows)
        do, t = line.recv(), t + 1
        if do is None:
            break
        paid = [z.step(a) for z, a in zip(mazes, do)]
