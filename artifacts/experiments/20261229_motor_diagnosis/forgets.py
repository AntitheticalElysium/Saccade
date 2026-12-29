"""The teacher with one defect: on its way to a thing whose place it knows, it forgets every wall that it hasn't seen in its last N steps (0: all but those in view). Everything else is
as it was: it remembers the things, and which squares it has searched, and explores like the teacher. No network. Does this alone make it hesitate where the motor hesitates?

    ~/.cache/sims/memory-maze-venv/bin/python forgets.py SIZE LAST N [N ...]        # official mazes 9,000,000 .. + LAST - 1 -> OUT/forgets_N-SIZE.npz (N = all: the teacher itself)
"""
import os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
OUT = Path.home() / ".cache/saccade_runs/20261229_motor_diagnosis"


def play(a):
    import teacher as K
    size, k, n = a

    class Forgets(K.Teacher):
        def act(self, t, cam, forward):
            self.memory = "all" if n == "all" or self.there[self.z.goal] < 0 else ("all", n)
            return super().act(t, cam, forward)

    z = K.C.Maze(K.Q.MAKE[size], 9_000_000 + k)
    player, says = Forgets(z, 0., k), K.Every(z)
    row = {q: [] for q in ("a", "y", "known", "shown", "goal", "r", "xy", "yaw")}
    for t in range(K.Q.STEPS[size]):
        (cam, mat), goal = z.pose(), z.goal
        rot = mat.reshape(3, 3)
        seg = z.cam.render(segmentation=True)[:63, :63]
        on = np.where(seg[..., 1] == K.C.mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)[..., None] == z.geoms
        pixels = K.fills(np.where(on.any(-1), on.argmax(-1) + 1, 0), z)
        done, *_ = player.command(t, cam, rot, pixels)
        word, lesson, noticed = says(t, cam, rot, pixels)[goal]
        for q, v in zip(row, (done, word if lesson else 6, noticed, pixels[goal] >= K.NOTICE, goal, 0, cam[:2].copy(), np.arctan2(-rot[1, 2], -rot[0, 2]))):
            row[q].append(v)
        row["r"][-1] = z.step(done)[0]
    cam, mat = z.pose()
    row["xy"].append(cam[:2].copy()), row["yaw"].append(np.arctan2(-mat.reshape(3, 3)[1, 2], -mat.reshape(3, 3)[0, 2]))
    z.env.close()
    return {f"{k}_{q}": np.array(v) for q, v in row.items()}


if __name__ == "__main__":
    size, last = map(int, sys.argv[1:3])
    for n in (a if a == "all" else int(a) for a in sys.argv[3:]):
        with Pool(4, maxtasksperchild=2) as pool:
            out = {q: v for part in pool.imap_unordered(play, [(size, k, n) for k in range(last)]) for q, v in part.items()}
        np.savez_compressed(OUT / f"forgets_{n}-{size}.npz", **out)
        print(f"{size}x{size}, forgets walls after {n} steps: {np.mean([out[f'{k}_r'].sum() for k in range(last)]):.1f} rewards over {last} mazes", flush=True)
