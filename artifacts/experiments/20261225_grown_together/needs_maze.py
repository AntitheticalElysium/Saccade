"""The mazes' answers for the exam, from the teacher who gave the lessons. A correction of 26 December: exam.py compared the motor with an earlier version of him, who keeps the aim of
earlier steps when he explores (../20261225_free_questions/labels.py). The lessons' chooses afresh at every step (../20261224_maze_teacher/teacher.py, Every): an aim that he holds in secret
can't be learned. Found by Codex (../20261226_memory_review/MAZE.md); recomputed here.

    ~/.cache/sims/memory-maze-venv/bin/python needs_maze.py G [G ...]     # -> any/labels-G.npz: J_any [steps, 6 things x (nothing forgotten, things, walls and squares forgotten after 64)];
                                                                          # 6: no lesson. The large mazes only; from their poses and what was in view, no picture is drawn
"""
import os, sys, time
from pathlib import Path

os.environ["MUJOCO_GL"] = "disable"
import numpy as np
from dm_control.mujoco import engine

engine.Physics.render = lambda self, *a, height=64, width=64, **k: np.zeros((height, width, 3), np.uint8)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
import teacher as K

K.C.engine.Camera = lambda *a, **k: None
RAW, OUT = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw", Path.home() / ".cache/saccade_runs/20261225_grown_together/any"
OUT.mkdir(parents=True, exist_ok=True)
for g in map(int, sys.argv[1:]):
    path, raw, out, tic = OUT / f"labels-{g:05d}.npz", np.load(RAW / f"raw-{g:05d}.npz"), {}, time.time()
    if path.exists():
        continue
    for j in range(24):
        if int(raw[f"{j}_size"]) != 15:
            continue
        cam, rot, pixels = (raw[f"{j}_{k}"] for k in ("cam", "rot", "shown_pixels"))
        z = K.C.Maze(K.Q.MAKE[15], int(raw[f"{j}_seed"]))
        assert np.array_equal(z.layout, raw[f"{j}_layout"]) and np.allclose(z.d.geom_xpos[z.geoms], raw[f"{j}_objects"])
        eyes, each = K.Teacher(z, 0., 0), [[K.Teacher(z, 0., 0) for _ in z.targets] for _ in range(3)]
        for kind, m in zip(each, ("all", (64, "all"), ("all", 64))):
            for a in kind:
                a.memory, a.open, a.wall, a.searched = m, eyes.open, eyes.wall, eyes.searched        # they see the same, and forget
        rows = np.zeros((1000, 18), np.uint8)
        for t in range(1000):
            R = rot[t].reshape(3, 3)
            eyes.notice(t, cam[t], R, pixels[t].astype(int))
            for i, a in enumerate(a for kind in each for a in kind):
                z.task._current_target_ix, a.there, a.aim = i % 6, eyes.there, None
                act = a.act(t, cam[t], -R[:2, 2])
                rows[t, i] = 6 if a.lost else act
        z.env.close()
        out[f"{j}_any"] = rows
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    print(g, len(out), "mazes", round(time.time() - tic), "s", flush=True)
