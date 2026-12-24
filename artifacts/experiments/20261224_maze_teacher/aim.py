"""Does the teacher play as well if, exploring, it chooses its next square afresh at every step? The first 1,000 steps of the scored mazes, without random commands.

    ~/.cache/sims/memory-maze-venv/bin/python aim.py SIZE FIRST LAST        # per maze: rewards when it holds its aim, and when it doesn't (aim.txt)
"""
import sys

import numpy as np

import teacher as K

size, first, last = map(int, sys.argv[1:4])
for k in range(first, last):
    row = []
    for fresh in (False, True):
        z, total = K.C.Maze(K.Q.MAKE[size], 9_000_000 + k), 0.
        player = K.Teacher(z, 0., k)
        for t in range(1000):
            cam, mat = z.pose()
            seg = z.cam.render(segmentation=True)[:63, :63]
            on = np.where(seg[..., 1] == K.C.mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)[..., None] == z.geoms
            if fresh:
                player.aim = None
            total += z.step(player.command(t, cam, mat.reshape(3, 3), K.fills(np.where(on.any(-1), on.argmax(-1) + 1, 0), z))[0])[0]
        z.env.close()
        row.append(total)
    print("AIM", size, k, *row, flush=True)
