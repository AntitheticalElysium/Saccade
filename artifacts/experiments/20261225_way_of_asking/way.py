"""When old walls decide the way, how many steps of asking does it take, each depending on the one before? And how far does one volley get? No model: the
scripted teacher's map (20261224_maze_teacher), on 120 held-out recorded large mazes, for every thing noticed before and out of view.

    V=~/.cache/sims/memory-maze-venv/bin/python; seq 132 141 | xargs -P 3 -I G $V way.py G; $V way.py      # from this folder -> way.txt

In steps: plan the way with the walls of the last 64 steps, then look up in memory the squares it crosses. If one is a wall, plan again, and so on.
One volley: every old wall within R squares of the body, or of the straight line to the thing, all asked for at once.
"""
import ctypes, fcntl, gc, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261224_maze_teacher"))
import teacher as K

RUNS, NEVER, NEAR = Path.home() / ".cache/saccade_runs", K.Q.NEVER, (2, 3, 4, 6)
yx = np.indices((15, 15))


def maze(job):
    g, j = job
    raw, rows = np.load(RUNS / f"20261223_maze_judge/raw/raw-{g:05d}.npz"), []
    q = lambda k: raw[f"{j}_{k}"]
    with open("/tmp/way.turn", "w") as turn:                             # one at a time: a maze takes three times its memory while it is made
        fcntl.flock(turn, fcntl.LOCK_EX)
        z = K.C.Maze(K.Q.MAKE[15], int(q("seed")))
        gc.collect(), ctypes.CDLL(None).malloc_trim(0)
    eyes, mind = K.Teacher(z, 0., 0), K.Teacher(z, 0., 0)
    cam, rot, pixels = q("cam"), q("rot").reshape(-1, 3, 3), q("shown_pixels").astype(int)

    def command(blocked, o, t):
        mind.open, mind.wall = np.full((15, 15), NEVER), np.where(blocked, t, NEVER)
        mind.aim, mind.stuck, mind.last = None, 0, None
        z.task._current_target_ix = o
        return mind.act(t, cam[t], -rot[t][:2, 2])
    for t in range(1000):
        eyes.notice(t, cam[t], rot[t], pixels[t])
        if t < 100 or t % 10:
            continue
        mind.there, mind.searched = eyes.there, eyes.searched
        every, late = (eyes.wall >= 0) & (eyes.open < 0), (eyes.wall >= t - 64) & (eyes.open < t - 64)
        here = eyes.square(cam[t][:2])
        for o in range(6):
            if eyes.there[o] < 0 or pixels[t][o] >= K.NOTICE:
                continue
            true = command(every, o, t)
            if mind.lost:
                continue
            goal = np.zeros((15, 15), bool)
            goal[eyes.squares[o]] = True
            known, said = late.copy(), []
            for _ in range(30):
                said.append(command(known, o, t))
                way = K.Q.way(known & ~((yx[0] == here[0]) & (yx[1] == here[1])), here, goal)
                more = [s for s in way or [] if every[s] and not known[s] and s != here]
                if not more:
                    break
                for s in more:
                    known[s] = True
            settled = next(i for i in range(len(said)) if all(c == true for c in said[i:])) if said[-1] == true else 99
            a, b = np.array(here, float), np.array(eyes.squares[o], float)
            u = np.clip(((yx[0] - a[0]) * (b - a)[0] + (yx[1] - a[1]) * (b - a)[1]) / max(((b - a) ** 2).sum(), 1), 0, 1)
            line, body = np.hypot(yx[0] - a[0] - u * (b - a)[0], yx[1] - a[1] - u * (b - a)[1]), np.hypot(yx[0] - a[0], yx[1] - a[1])
            volley = [command(late | (every & (d <= r)), o, t) == true for d in (body, line) for r in NEAR]
            rows.append([g * 100 + j, said[0] == true, len(said) - 1, settled, int((every & ~late).sum()), *volley, np.abs(a - b).sum()])
    z.env.close()
    return rows


if __name__ == "__main__":
    OUT = RUNS / "20261225_way_of_asking"
    if len(sys.argv) > 1:
        g, OUT = int(sys.argv[1]), OUT.mkdir(exist_ok=True) or OUT
        raw = np.load(RUNS / f"20261223_maze_judge/raw/raw-{g:05d}.npz")
        np.save(OUT / f"way-{g}.npy", np.concatenate([np.array(maze((g, j)), float) for j in range(24) if int(raw[f"{j}_size"]) == 15]))
        sys.exit()
    r = np.concatenate([np.load(OUT / f"way-{g}.npy") for g in range(132, 142)])
    w = r[r[:, 1] == 0]
    pc = lambda x: f"{100 * np.mean(x):.0f}%"
    out = [f"{len(r)} moments with the thing noticed before and out of view, {len(np.unique(r[:, 0]))} mazes; old walls decide the command in {100 * len(w) / len(r):.1f}% ({len(w)})",
           f"in those, {np.median(w[:, 4]):.0f} old walls are remembered (median), the thing is {np.median(w[:, -1]):.0f} squares away",
           "in steps, the command is right for good after: " + ", ".join(f"{k} step{'s' * (k > 1)} {pc(w[:, 3] <= k)}" for k in (1, 2, 3, 4, 6, 8, 12)),
           "   and the whole way is free after: " + ", ".join(f"{k} step{'s' * (k > 1)} {pc(w[:, 2] <= k)}" for k in (1, 2, 3, 4, 6, 8, 12)),
           "one volley, every old wall within R squares of the body: " + ", ".join(f"{k}: {pc(w[:, 5 + i])}" for i, k in enumerate(NEAR)),
           "one volley, within R squares of the straight line to the thing (its place must be known first): " + ", ".join(f"{k}: {pc(w[:, 9 + i])}" for i, k in enumerate(NEAR)),
           "does a volley spoil a command that recent walls had right? within 3 squares of the body: " + pc(r[r[:, 1] == 1][:, 6] == 0)]
    print("\n".join(out)), (HERE / "way.txt").write_text("\n".join(out) + "\n")
