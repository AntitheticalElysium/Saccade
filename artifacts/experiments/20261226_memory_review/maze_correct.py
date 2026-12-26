"""Independent CPU-only reconstruction of the judge and training teacher. No rendering."""

import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["MUJOCO_GL"] = "disable"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from dm_control.mujoco import engine

D = Path(__file__).resolve().parent
ROOT = D.parent
R = D / "run"
ST = Path.home() / ".cache/saccade_runs"


# The task's reset includes a camera observation which the offline teacher never reads.
# Do not create a rendering context. The exact target pixels come from the existing records.
def blank_frame(self, *args, height=64, width=64, **kwargs):
    return np.zeros((height, width, 3), dtype=np.uint8)


engine.Physics.render = blank_frame
sys.path.insert(0, str(ROOT / "20261224_maze_teacher"))
import teacher as T

C, Q = T.C, T.Q
# collect.Maze creates a separate camera after reset for stepping and rendering. No calls to it here.
C.engine.Camera = lambda *a, **kw: None
x = dict(np.load(D / "maze_metadata.npz"))


def run(i):
    g, j = int(x["g"][i]), int(x["j"][i])
    with np.load(ST / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
        start = int(z[f"{j}_seed"])
        cam, rot, count, layout, objects = [
            z[f"{j}_{k}"] for k in ("cam", "rot", "shown_pixels", "layout", "objects")
        ]
    env = C.Maze(Q.MAKE[15], start)
    try:
        assert (
            env.cam is None
            and np.array_equal(layout, env.layout)
            and np.allclose(objects, env.d.geom_xpos[env.geoms])
        )
        eyes = T.Teacher(env, 0.0, 0)
        # Old labels preserve one aim for each goal, therefore require all goals each step.
        # For the fresh actors, stuck and last depend only on the camera path.
        agents = {}
        for kind, mode in enumerate(("all", (64, "all"), ("all", 64), 64)):
            for key in list(range(6)) + ["new"] if kind < 3 else ["new"]:
                a = T.Teacher(env, 0.0, 0)
                a.memory = mode
                a.open, a.searched, a.wall = eyes.open, eyes.searched, eyes.wall
                agents[kind, key] = a
        a = np.full((1000, 7), 6, dtype=np.int8)
        for t in range(1000):
            pose = cam[t]
            mat = rot[t].reshape(3, 3)
            fwd = -mat[:2, 2]
            eyes.notice(t, pose, mat, count[t].astype(int))
            cur = int(x["goal"][i, t])
            for (k, key), b in agents.items():
                if key == "new":
                    b.aim = None
                    o = cur
                else:
                    o = key
                env.task._current_target_ix = o
                b.there = eyes.there
                act = b.act(t, pose, fwd)
                if o == cur:
                    a[t, k + (3 if key == "new" else 0)] = 6 if b.lost else act
        for k, name in enumerate(("old", "thing", "wall", "teacher")):
            if not np.array_equal(a[:, k], x[name][i]):
                ids = np.flatnonzero(a[:, k] != x[name][i])
                raise AssertionError((i, name, len(ids), ids[:10]))
        return a
    finally:
        env.env.close()


if __name__ == "__main__":
    tic = time.monotonic()
    pick = np.linspace(0, 119, 48).astype(int)
    selection = pick[: int(sys.argv[1])] if len(sys.argv) > 1 else pick
    vals = []
    for i in selection:
        f = R / f"advice{i}.npy"
        if not f.is_file():
            a = run(int(i))
            with f.with_suffix(".part").open("wb") as dst:
                np.save(dst, a)
            f.with_suffix(".part").replace(f)
        vals.append(np.load(f))
        print(int(i), len(vals), round(time.monotonic() - tic, 2), flush=True)
    if len(selection) == 48:
        np.savez_compressed(
            D / "maze_advice.npz",
            ids=selection,
            y=np.stack(vals),
            names=[
                "keep",
                "keep_target64",
                "keep_layout64",
                "fresh",
                "fresh_target64",
                "fresh_layout64",
                "fresh_both64",
            ],
        )
