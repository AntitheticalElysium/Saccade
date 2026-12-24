"""Some of the official large mazes, one step at a time, for play.py (the simulator has its own Python).    sim.py SOCKET MAZE [MAZE ...]"""
import sys
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
import teacher as K

C = K.C

with Client(sys.argv[1], "AF_UNIX") as line:
    ids = [int(k) for k in sys.argv[2:]]
    mazes = [C.Maze(C.tasks.memory_maze_15x15, 9_000_000 + k) for k in ids]
    line.send((ids, np.stack([z.colours for z in mazes]).astype(np.float32).tobytes()))
    paid, beside = [0.] * len(mazes), [K.Teacher(z, 0., 0) for z in mazes]              # a teacher that sees what the motor sees, and says what it would do
    t = 0
    while True:
        rows = []
        for z, r, a in zip(mazes, paid, beside):
            cam, rot = z.pose()
            image, depth, shown = z.look()
            a.aim = None
            _, advice, lesson, knows = a.command(t, cam, rot.reshape(3, 3), K.fills(shown, z))
            rows.append((image.tobytes(), depth.astype(np.float32).tobytes(), cam.tobytes(), rot.tobytes(), int(z.goal), float(r), int(advice) if lesson else 6, bool(knows)))
        t += 1
        line.send(rows)
        do = line.recv()
        if do is None:
            break
        paid = [z.step(a)[0] for z, a in zip(mazes, do)]
