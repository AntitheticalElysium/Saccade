"""The teacher's command at every step of recorded large mazes, and what two forgetful teachers would do at the same moments (PLAN.md).

    ~/.cache/sims/memory-maze-venv/bin/python labels.py G [G ...]     # -> OUT/labels-G.npz: J_any, its command if asked for each of the six things (then,
                                                                      # for the judge's mazes, the two forgetful teachers' commands)
                                                                      # (6: that isn't a lesson), J_seen, which of them it has noticed; J_teach, J_taught, J_knows, J_things (things forgotten
                                                                      # after 64 steps), J_layout (walls and open squares forgotten after 64);
                                                                      # for the judge's mazes, J_other, the full teacher asked for another thing
                                                                      # it has noticed, J_asked (255: none)
"""
import os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
import teacher as K

RAW, OUT = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw", Path.home() / ".cache/saccade_runs/20261225_free_questions/any"
for g in map(int, sys.argv[1:]):
    path, raw, out, tic = OUT / f"labels-{g:05d}.npz", np.load(RAW / f"raw-{g:05d}.npz"), {}, time.time()
    if path.exists():
        continue
    for j in range(24):
        if int(raw[f"{j}_size"]) != 15:
            continue
        cam, rot, goal, pixels = (raw[f"{j}_{k}"] for k in ("cam", "rot", "goal", "shown_pixels"))
        z = K.C.Maze(K.Q.MAKE[15], int(raw[f"{j}_seed"]))
        assert np.array_equal(z.layout, raw[f"{j}_layout"])
        full = K.Teacher(z, 0., 0)
        forget = [K.Teacher(z, 0., 0) for _ in range(2)]
        for f, m in zip(forget, ((64, "all"), ("all", 64))):
            f.memory, f.open, f.wall, f.searched = m, full.open, full.wall, full.searched   # they see the same, and forget
        rows, swap = [], K.Teacher(z, 0., 0)
        swap.open, swap.wall, swap.searched = full.open, full.wall, full.searched
        each = [[K.Teacher(z, 0., 0) for _ in z.targets] for _ in range(3 if g >= 132 else 1)]   # one per thing: the same moment, any goal
        for kind, m in zip(each, ("all", (64, "all"), ("all", 64))):
            for f in kind:
                f.memory, f.open, f.wall, f.searched = m, full.open, full.wall, full.searched
        for t in range(1000):
            z.task._current_target_ix = int(goal[t])
            R = rot[t].reshape(3, 3)
            _, own, taught, knows = full.command(t, cam[t], R, pixels[t].astype(int))
            row = [own, taught, knows]
            for f in forget:
                f.there = full.there
                row.append(f.act(t, cam[t], -R[:2, 2]))
            if g >= 132:
                other = [o for o in np.roll(np.arange(len(z.targets)), -int(goal[t]) - 1) if full.there[o] >= 0 and o != goal[t]]
                z.task._current_target_ix, swap.there = int(other[0]) if other else int(goal[t]), full.there
                row += [swap.act(t, cam[t], -R[:2, 2]), other[0] if other else 255]
            any_ = []
            for kind in each:
                for o, f in enumerate(kind):
                    z.task._current_target_ix, f.there = o, full.there
                    a = f.act(t, cam[t], -R[:2, 2])
                    any_.append(6 if f.lost else a)
            rows.append(row + [any_, full.there >= 0])
        z.env.close()
        out.update({f"{j}_{k}": np.asarray(v, np.uint8) for k, v in zip(("teach", "taught", "knows", "things", "layout", *(("other", "asked") if g >= 132 else ()), "any", "seen"), zip(*rows))})
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    print(g, round(time.time() - tic), "s", flush=True)
