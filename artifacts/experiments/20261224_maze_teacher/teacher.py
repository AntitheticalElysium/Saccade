"""The teacher for the maze motor: it goes for the object asked for if it has seen it, and explores otherwise, using only what its own camera has
shown it since the start of the maze. It is 20261224_maze_score/players.py's player that remembers everything, with two changes:

    sight      it notices an object only once it fills NOTICE pixels of a picture. Below that Saccade's memory rarely holds it either
               (31% found between 25 and 35 pixels, none below 15, 99% above 100), and a teacher must not know what its pupil can't. A
               square is searched only once seen from where an object would be noticed
    noise      a share of the commands is random, so that the pupil also sees how to recover. Every step still carries the teacher's own
               command (`teach`); `taught` is 0 where it had none (lost, or held by a corner)

    V=~/.cache/sims/memory-maze-venv/bin/python
    $V teacher.py check SIZE FIRST LAST             # it can't be using what it hasn't seen
    $V teacher.py score SIZE FIRST LAST OUT.json    # what it scores in the official game, on the mazes of 20261224_maze_score, without random commands
    $V teacher.py batch G [G ...]       # -> RAW/raw-G.npz, 24 mazes of 1,000 steps it plays, in the corpus's format (collect.py) plus the labels
    $V teacher.py label FOLDER G [G ...]            # -> LABELS/label-G.npz: what it would do at every step of games already recorded, whoever played, if
                                        #    asked for each of the maze's things in turn: J_teach, J_taught, J_noticed [steps, things]. It needs their poses and
                                        #    what was in view; no picture is drawn. Its next command only: later ones follow from its own (Codex, 20261224_maze_motor_review)

Why every thing: the recorded players knew the maze, so where they were heading gave the answer away. A pupil without any memory matched the teacher in 55% of the
lessons that need one (20261225_free_questions). Drawing the goal apart from the player removes that.
When it explores, a label is the way to the nearest square it hasn't searched, chosen afresh at every step: an aim held since some earlier step would be a
secret from the pupil. It plays as well so (aim.txt).
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_score"))
import players as Q

C = Q.C
RAW, SEED = Path.home() / ".cache/saccade_runs/20261224_maze_teacher/raw", 20261224
LABELS = RAW.parent / "labels"
N, T, NOTICE = 24, 1000, 25
EPS = np.repeat([0., 0.05, 0.1, 0.25], [6, 8, 6, 4])                     # the world corpus's shares of random commands
Q.STRAIGHT, Q.SHARP, Q.ROOM = np.radians(9), 1.3, 0.18                   # half a turning command; the others from 16 spare mazes


class Teacher(Q.Player):
    reach = 0.6 * 32 / np.tan(np.radians(40)) * (np.pi / NOTICE) ** 0.5   # where a ball of 0.6 m fills NOTICE pixels: 8.1 m

    def __init__(self, z, eps, seed):
        super().__init__(z, "all")
        self.eps, self.noise = eps, np.random.default_rng(seed)
        for i in range(z.m.ngeom):
            if z.m.geom(i).name.startswith("walker/"):
                z.m.geom_group[i] = 5                                    # its own body never hides the view

    def notice(self, t, cam, rot, pixels):
        known = self.there.copy()
        self.see(t, cam, rot)
        self.there = np.where(pixels >= NOTICE, t, known)

    def command(self, t, cam, rot, pixels):
        """pixels: how many of the picture's each object fills. -> what is done, what it would do, whether that is a lesson, whether it knows where to go."""
        self.notice(t, cam, rot, pixels)
        own = self.act(t, cam, -rot[:2, 2])
        done = int(self.noise.integers(6)) if self.noise.random() < self.eps else own
        return done, own, not self.lost, self.there[self.z.goal] >= 0


def fills(shown, z):
    return np.bincount(shown.ravel(), minlength=len(z.targets) + 1)[1:]


def play(z, teacher, steps):
    row = {k: [] for k in ("image", "depth", "shown", "cam", "rot", "goal", "action", "who", "reward", "wall", "touched", "teach", "taught", "knows")}
    for t in range(steps + 1):
        cam, mat = z.pose()
        img, depth, shown = z.look()
        for k, v in zip(("image", "depth", "shown", "cam", "rot", "goal"), (img, depth, shown, cam, mat, z.goal)):
            row[k].append(v)
        if t < steps:
            done, own, taught, knows = teacher.command(t, cam, mat.reshape(3, 3), fills(shown, z))
            for k, v in zip(("action", "teach", "taught", "knows", "who", "reward", "wall", "touched"),
                            (done, own, taught, knows, C.PATH if done == own else C.NOISE, *z.step(done))):
                row[k].append(v)
    return row


def new(g, j):
    size = (9, 15)[(g + j) % 2]
    seed = int(np.random.default_rng([SEED, g, j]).integers(1, 2 ** 31))
    z = C.Maze(Q.MAKE[size], seed)
    return z, Teacher(z, EPS[j], [SEED, g, j, 1]), size, seed


def batch(g):
    path = RAW / f"raw-{g:05d}.npz"
    if path.exists():
        return
    tic, out = time.monotonic(), {}
    for j in range(N):
        z, teacher, size, seed = new(g, j)
        out[f"{j}_objects"] = z.d.geom_xpos[z.geoms].astype(np.float64)
        row = play(z, teacher, T)
        out[f"{j}_shown_pixels"] = np.stack([fills(s, z) for s in row.pop("shown")]).astype(np.uint16)
        out.update({f"{j}_{k}": np.asarray(v, C.TYPES.get(k, np.uint8)) for k, v in row.items()})
        out.update({f"{j}_layout": z.layout.astype(np.uint8), f"{j}_colours": z.colours, f"{j}_size": size, f"{j}_eps": EPS[j], f"{j}_bursts": False,
                    f"{j}_turns": False, f"{j}_seed": seed})
        z.env.close()
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    mean = lambda k: float(np.mean([out[f"{j}_{k}"].mean() for j in range(N)]))
    print(json.dumps(dict(g=g, seconds=round(time.monotonic() - tic, 1), rewards=float(np.mean([out[f"{j}_reward"].sum() for j in range(N)])), taught=mean("taught"), knows=mean("knows"))), flush=True)


class Every:
    """What it would do at each moment if asked for each of the maze's things in turn, with one memory of the maze for all."""

    def __init__(self, z):
        self.z, self.eyes, self.each = z, Teacher(z, 0., 0), [Teacher(z, 0., 0) for _ in z.targets]
        for a in self.each:
            a.open, a.wall, a.searched = self.eyes.open, self.eyes.wall, self.eyes.searched

    def __call__(self, t, cam, rot, pixels):
        """-> per thing: the command, whether it is a lesson, whether the thing has been noticed. The game's own goal is left as it was."""
        self.eyes.notice(t, cam, rot, pixels)
        task, row = self.z.task, []
        asked = task._current_target_ix
        for o, a in enumerate(self.each):
            task._current_target_ix, a.there, a.aim = o, self.eyes.there, None
            row.append((a.act(t, cam, -rot[:2, 2]), not a.lost, self.eyes.there[o] >= 0))
        task._current_target_ix = asked
        return row


def label(folder, g, mazes=N):
    path = LABELS / f"label-{Path(folder).parent.name}-{g:05d}.npz"
    if path.exists():
        return
    tic, raw, out = time.monotonic(), np.load(Path(folder) / f"raw-{g:05d}.npz"), {}
    for j in range(mazes):
        q = lambda k: raw[f"{j}_{k}"]
        z = C.Maze(Q.MAKE[int(q("size"))], int(q("seed")))
        assert np.array_equal(z.layout, q("layout")) and np.allclose(z.d.geom_xpos[z.geoms], q("objects"))
        every, cam, rot, pixels = Every(z), q("cam"), q("rot").reshape(-1, 3, 3), q("shown_pixels").astype(int)
        rows = [every(t, cam[t], rot[t], pixels[t]) for t in range(len(q("action")))]
        z.env.close()
        out.update({f"{j}_{k}": v for k, v in zip(("teach", "taught", "noticed"), np.array(rows, np.uint8).transpose(2, 0, 1))})
    LABELS.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    mean = lambda k: float(np.mean([v.mean() for n, v in out.items() if n.endswith(k)]))
    print(json.dumps(dict(g=g, seconds=round(time.monotonic() - tic, 1), taught=mean("taught"), noticed=mean("noticed"))), flush=True)


def score(size, first, last, out):
    rows = []
    for k in range(first, last):
        z = C.Maze(Q.MAKE[size], 9_000_000 + k)
        teacher, total = Teacher(z, 0., k), []
        for t in range(Q.STEPS[size]):
            cam, mat = z.pose()
            seg = z.cam.render(segmentation=True)[:63, :63]
            on = np.where(seg[..., 1] == C.mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)[..., None] == z.geoms
            done, *_ = teacher.command(t, cam, mat.reshape(3, 3), fills(np.where(on.any(-1), on.argmax(-1) + 1, 0), z))
            total.append(z.step(done)[0])
        z.env.close()
        rows.append([float(np.sum(total)), *(float(q.sum()) for q in np.array_split(np.array(total), 4))])
        Path(out).write_text(json.dumps(rows))


def check(size, first, last, steps=500):
    for k in range(first, last):
        runs = []
        for lie in (False, True):                                        # the second time, all that it hasn't noticed is a lie
            z = C.Maze(Q.MAKE[size], 7_000_000 + k)
            teacher = Teacher(z, 0.1, k)
            true, rng, row = list(teacher.squares), np.random.default_rng(k), []
            if lie:
                z.layout = np.zeros_like(z.layout)                       # the map it must not read
            for t in range(steps):
                cam, mat = z.pose()
                pixels = fills(z.look()[2], z)
                if lie:
                    noticed = (teacher.there >= 0) | (pixels >= NOTICE)
                    teacher.squares = [q if ok else tuple(rng.integers(1, size - 1, 2).tolist()) for q, ok in zip(true, noticed)]
                done, own, taught, knows = teacher.command(t, cam, mat.reshape(3, 3), pixels)
                row.append((done, own, taught, knows, z.step(done)[0]))
            z.env.close()
            runs.append(np.array(row, float))
        assert (runs[0] == runs[1]).all(), (size, k, int((runs[0] != runs[1]).any(1).argmax()))
        print(f"{size}x{size}, maze {k}: {steps} steps the same when all it hasn't noticed is a lie; knows where to go {100 * runs[0][:, 3].mean():.0f}% of the time, "
              f"lost {100 * (1 - runs[0][:, 2].mean()):.1f}%, rewards {runs[0][:, 4].sum():.0f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(*map(int, sys.argv[2:5]))
    elif sys.argv[1] == "score":
        score(*map(int, sys.argv[2:5]), sys.argv[5])
    elif sys.argv[1] == "label":
        for g in sys.argv[3:]:
            label(sys.argv[2], int(g))
    else:
        for g in sys.argv[2:]:
            batch(int(g))
