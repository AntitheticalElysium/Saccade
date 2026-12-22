"""The Memory Maze corpus, second form (PLAN.md). The official environment (memory-maze 1.0.3, 9x9 and 15x15), 1,000 steps per maze:
its physics, rewards and pictures, without the prompt painted on them. The first form is 20261222_maze_3d/collect.py.

    V=~/.cache/sims/memory-maze-venv/bin/python
    $V collect.py check                 # against the official environment and itself: pictures, poses, rewards, prompts, forks
    $V collect.py batch G [G ...]       # -> RAW/raw-G.npz, 24 mazes each. G 0-1 monitor, 2-5 DEV, 6-9 FINAL, 10-129 TRAIN;
                                        # 130-131 every player turns round, 132-141 for probes: held out, never trained on

DEV and FINAL also get forks: every fourth step, all six commands from the same state, with walls and with walls that let the body
through; and 24 of those moments drawn, all six next pictures each. The judge reads them; no model is trained on them.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "2")                       # Mesa's software renderer: the GPU stays free
os.environ.setdefault("LP_NUM_THREADS", "1")
import json, sys, time
from pathlib import Path

import mujoco
import numpy as np
from dm_control.mujoco import engine
from memory_maze import tasks
from memory_maze.oracle import breadth_first_search

RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
N, T, SEED = 24, 1000, 20261223
EPS = np.repeat([0., 0.05, 0.1, 0.25], [6, 8, 6, 4])                     # random share of the commands, per maze of a batch
BURSTS = np.isin(np.arange(N), [0, 1, 6, 7, 14, 21])                     # a quarter of the mazes, at every random share and in both sizes
BURST, START = 8, 0.02                                                   # eight forward commands, begun at 2% of decisions (20261222_camera_transfer)
TURNS = np.isin(np.arange(N), [2, 3, 8, 9, 15, 22])                      # from batch 20 on (the user, 23 December), another quarter looks around:
ROUND, BEGIN = 20, 0.005                                                 # 20 turning commands to one side, once round, begun at 0.5% of decisions
SIZES = ((tasks.memory_maze_9x9, 9), (tasks.memory_maze_15x15, 15))      # the two sizes of the offline benchmark, half each
DEPTH = (0.1, 100.)                                                      # metres: the image's 4th channel, log depth in 8 bits
CELL = 7 * np.arange(9) + 3                                              # each 7-pixel cell's centre pixel: its exact depth
FORK, DRAWN = 4, 24                                                      # a fork every 4 steps; 24 of them drawn per maze
PATH, NOISE, FORCED = 0, 1, 2                                            # who chose a command


def depth_code(d):
    return np.round(255 * np.log(np.clip(d, *DEPTH) / DEPTH[0]) / np.log(DEPTH[1] / DEPTH[0])).astype(np.uint8)


class Maze:
    """One episode, stepped directly, every physics substep checked for contacts."""

    def __init__(self, make, seed):
        self.env = make(global_observables=True, image_only_obs=False, target_color_in_image=False, seed=seed)
        self.obs = self.env.reset().observation
        inner = self.env
        while not hasattr(inner, "physics"):
            inner = inner.env
        self.inner, self.task, ph = inner, inner.task, inner.physics
        self.m, self.d = ph.model.ptr, ph.data.ptr
        self.targets = self.task._targets
        self.geoms = np.array([t._geom_id for t in self.targets])
        self.walls = np.array([self.m.geom(i).name.startswith("wall") for i in range(self.m.ngeom)])
        self.actions, self.sub = self.env.action_set, self.task.physics_steps_per_control_step
        self.cam_id = next(i for i in range(self.m.ncam) if "egocentric" in ph.model.id2name(i, "camera"))
        self.cam = engine.Camera(ph, 64, 64, self.cam_id)
        arena = self.task._maze_arena
        self.layout, self.scale = np.asarray(self.obs["maze_layout"]), arena.xy_scale
        self.centre = np.array([arena.maze.width - 2., arena.maze.height - 2.]) / 2
        self.colours = np.array(self.task._target_colors[:len(self.targets)], np.float32)

    @property
    def goal(self):
        return self.task._current_target_ix

    def physics(self, action):
        """One command. -> substeps with a wall in contact, and a bit for each object touched."""
        self.task.before_step(self.inner.physics, self.actions[action], self.inner._random_state)
        wall, touched = 0, 0
        for _ in range(self.sub):
            mujoco.mj_step2(self.m, self.d), mujoco.mj_step1(self.m, self.d)
            if self.d.ncon:
                g = self.d.contact.geom
                wall += bool(self.walls[g].any())
                for i in np.flatnonzero(np.isin(self.geoms, g)):
                    touched |= 1 << int(i)
        return wall, touched

    def step(self, action):
        wall, touched = self.physics(action)
        for i, t in enumerate(self.targets):
            if touched >> i & 1:
                t._activated = True                                      # what its _update_activation does, but for hiding it until after_step
        self.task.after_step(self.inner.physics, self.inner._random_state)
        return self.task.get_reward(self.inner.physics), wall, touched

    def pose(self):
        return self.d.cam_xpos[self.cam_id].copy(), self.d.cam_xmat[self.cam_id].copy()

    def look(self):
        """The clean picture, depth (metres along the optical axis), and the object each pixel shows (0: none)."""
        rgb, depth, seg = (self.cam.render(**k).copy()[:63, :63] for k in ({}, {"depth": True}, {"segmentation": True}))
        shown = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)[..., None] == self.geoms
        shown = np.where(shown.any(-1), shown.argmax(-1) + 1, 0)
        return np.dstack([rgb, depth_code(depth)]), np.minimum(depth[np.ix_(CELL, CELL)], DEPTH[1]), shown.astype(np.uint8)

    def place(self, xy):
        return xy / self.scale + self.centre                             # metres -> maze squares, as AgentPositionWrapper

    def state(self):
        s = np.empty(mujoco.mj_stateSize(self.m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.m, self.d, s, mujoco.mjtState.mjSTATE_INTEGRATION)
        return s

    def restore(self, s):
        mujoco.mj_setState(self.m, self.d, s, mujoco.mjtState.mjSTATE_INTEGRATION), mujoco.mj_step1(self.m, self.d)

    def passable(self, on):
        """Walls that the body passes through (still drawn), or the real ones again."""
        if on:
            self.solid = self.m.geom_contype.copy(), self.m.geom_conaffinity.copy()
            self.m.geom_contype[self.walls] = self.m.geom_conaffinity[self.walls] = 0
        else:
            self.m.geom_contype[:], self.m.geom_conaffinity[:] = self.solid


def motion(a, b):
    """Forward, left (metres) and turn to the left (radians), from pose a to pose b, in a's own axes."""
    f, g = (-q[1].reshape(3, 3)[:2, 2] for q in (a, b))
    f, g, s = f / np.linalg.norm(f), g / np.linalg.norm(g), (b[0] - a[0])[:2]
    return [f @ s, f[0] * s[1] - f[1] * s[0], np.arctan2(f[0] * g[1] - f[1] * g[0], f @ g)]


class Player:
    """Shortest paths to a goal: half the time the prompted object, else a random free square; and a habit, in some mazes: bursts of
    forward commands ("bursts"), or turning once round on the spot ("turns")."""

    def __init__(self, maze, eps, habit, seeds):
        self.z, self.eps, self.habit, self.goal, self.left, self.forced = maze, eps, habit, None, 0, []
        self.rng, self.burst = (np.random.default_rng(s) for s in seeds)
        self.free = np.argwhere(maze.layout > 0)[:, ::-1]

    def act(self, pos, forward):
        a, who = self.path(pos, forward)
        if self.habit and not self.forced and self.burst.random() < (START if self.habit == "bursts" else BEGIN):
            self.forced = [1] * BURST if self.habit == "bursts" else [int(self.burst.integers(2, 4))] * ROUND
        return (self.forced.pop(), FORCED) if self.forced else (a, who)

    def path(self, pos, forward):
        z, here = self.z, self.z.place(pos[:2])
        square = tuple(np.clip(here.astype(int), 0, len(z.layout) - 1))
        if self.goal is None or square == self.goal or self.left <= 0:
            if self.rng.random() < 0.5:
                self.goal = tuple(np.clip(z.place(z.d.geom_xpos[z.geoms[z.goal], :2]).astype(int), 0, len(z.layout) - 1))
            else:
                self.goal = tuple(self.free[self.rng.integers(len(self.free))])
            self.left = 200
        self.left -= 1
        if self.rng.random() < self.eps:
            return int(self.rng.integers(6)), NOISE
        path = breadth_first_search(z.layout, square, self.goal) if z.layout[square[1], square[0]] else None
        if not path or len(path) < 2:
            self.goal = None if path else self.goal
            return int(self.rng.integers(1, 6)), NOISE
        want = np.array(path[1]) + 0.5 - here
        turn = np.arctan2(forward[0] * want[1] - forward[1] * want[0], forward @ want)     # positive: to the left
        if abs(turn) > 0.6:
            return (2 if turn > 0 else 3), PATH
        return (1 if abs(turn) < 0.12 else (4 if turn > 0 else 5)), PATH


def play(z, player, steps, fork=False):
    row = {k: [] for k in ("image", "depth", "shown", "cam", "rot", "goal", "action", "who", "reward", "wall", "touched")}
    states = []
    for t in range(steps + 1):
        (img, depth, shown), (pos, mat) = z.look(), z.pose()
        for k, v in zip(("image", "depth", "shown", "cam", "rot", "goal"), (img, depth, shown, pos, mat, z.goal)):
            row[k].append(v)
        if t < steps:
            if fork and t % FORK == 0 and t >= 8:
                states.append((t, z.state()))
            a, who = player.act(pos, -mat.reshape(3, 3)[:2, 2])
            for k, v in zip(("action", "who", "reward", "wall", "touched"), (a, who, *z.step(a))):
                row[k].append(v)
    return row, states


def forks(z, states, rng):
    """All six commands from each kept state. Run after the episode, so that the episode cannot be disturbed."""
    out = {k: [] for k in ("t", "motion", "motion_no_walls", "wall", "touched")}
    for t, s in states:
        rows = {k: [] for k in out}
        for a in range(6):
            for free in (False, True):
                z.restore(s)
                before = z.pose()
                if free:
                    z.passable(True)
                wall, touched = z.physics(a)
                rows["motion_no_walls" if free else "motion"].append(motion(before, z.pose()))
                if free:
                    z.passable(False)
                else:
                    rows["wall"].append(wall), rows["touched"].append(touched)
        rows["t"] = t
        for k in out:
            out[k].append(rows[k])
    out = {k: np.asarray(v) for k, v in out.items()}
    effect = np.linalg.norm(out["motion"][..., :2] - out["motion_no_walls"][..., :2], axis=-1) > 0.05
    walls = np.flatnonzero(effect.any(1))                                # half of the drawn moments where a wall changes some command
    first = rng.permutation(walls)[:DRAWN // 2]
    rest = rng.permutation(np.setdiff1d(np.arange(len(states)), first))[:DRAWN - len(first)]
    drawn, pictures = np.sort(np.concatenate([first, rest])), {k: [] for k in ("image", "depth", "cam", "rot")}
    for i in drawn:
        for a in range(6):
            z.restore(states[i][1]), z.physics(a)
            for k, v in zip(pictures, (*z.look()[:2], *z.pose())):
                pictures[k].append(v)
    return {**out, "drawn": drawn, **{f"drawn_{k}": np.asarray(v).reshape(len(drawn), 6, *np.shape(v[0])) for k, v in pictures.items()}}


TYPES = dict(image=np.uint8, depth=np.float32, shown=np.uint8, cam=np.float64, rot=np.float64, goal=np.uint8, action=np.uint8, who=np.uint8,
             reward=np.float32, wall=np.uint8, touched=np.uint8, t=np.int16, motion=np.float64, motion_no_walls=np.float64, drawn=np.int16)


def new(g, j):
    make, size = SIZES[(g + j) % 2]
    seed = int(np.random.default_rng([SEED, g, j]).integers(1, 2 ** 31))
    z = Maze(make, seed)
    habit = "turns" if g in (130, 131) else "bursts" if BURSTS[j] else "turns" if TURNS[j] and g >= 20 else None
    return z, Player(z, EPS[j], habit, ([SEED, g, j, 1], [SEED, g, j, 2])), size, seed


def batch(g):
    path = RAW / f"raw-{g:05d}.npz"
    if path.exists():
        return
    tic, out, held = time.monotonic(), {}, 2 <= g < 10
    for j in range(N):
        z, player, size, seed = new(g, j)
        out[f"{j}_objects"] = z.d.geom_xpos[z.geoms].astype(np.float64)
        row, states = play(z, player, T, held)
        out[f"{j}_shown_pixels"] = np.stack([np.bincount(s.ravel(), minlength=len(z.targets) + 1)[1:] for s in row["shown"]]).astype(np.uint16)
        if held:
            row.update({f"fork_{k}": v for k, v in forks(z, states, np.random.default_rng([SEED, g, j, 3])).items()})
        elif g < 130:                                                    # (the held-out ones keep which object each pixel shows)
            del row["shown"]
        for k, v in row.items():
            out[f"{j}_{k}"] = np.asarray(v, TYPES[k.replace("fork_", "").replace("drawn_", "") if k != "fork_drawn" else "drawn"])
        out.update({f"{j}_layout": z.layout.astype(np.uint8), f"{j}_colours": z.colours, f"{j}_size": size, f"{j}_eps": EPS[j],
                    f"{j}_bursts": BURSTS[j], f"{j}_turns": player.habit == "turns", f"{j}_seed": seed})
        z.env.close()
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    print(json.dumps(dict(g=g, seconds=round(time.monotonic() - tic, 1), rewards=float(np.mean([out[f"{j}_reward"].sum() for j in range(N)])),
                          walls=float(np.mean([(out[f"{j}_wall"] > 0).mean() for j in range(N)])))), flush=True)


def check(steps=300):
    for (make, size), g in zip(SIZES, (2, 3)):
        z, player, _, seed = new(g, 0)                                   # a maze with bursts
        official = make(global_observables=True, image_only_obs=False, target_color_in_image=False, seed=seed)
        ts = official.reset()
        inner = official
        while not hasattr(inner, "physics"):
            inner = inner.env
        worst, total = 0, 0
        states, poses = [], []
        for t in range(steps):
            (img, _, _), (pos, mat) = z.look(), z.pose()
            worst = max(worst, int(np.abs(img[..., :3].astype(int) - ts.observation["image"][:63, :63].astype(int)).max()))
            assert np.allclose(pos, inner.physics.data.ptr.cam_xpos[z.cam_id], atol=1e-9), t
            assert np.allclose(ts.observation["target_color"], z.colours[z.goal]), t
            states.append((t, z.state())), poses.append((pos, mat))
            a, _ = player.act(pos, -mat.reshape(3, 3)[:2, 2])
            (r, _, touched), goal, ts = z.step(a), z.goal, official.step(a)
            assert r == ts.reward, (t, r, ts.reward)
            total += r
            states[-1] += (a, touched)
        poses.append(z.pose())
        f = forks(z, [s[:2] for s in states[8::FORK]], np.random.default_rng(0))
        at = np.arange(8, steps, FORK)
        did, real = np.array([states[t][2] for t in at]), np.array([motion(poses[t], poses[t + 1]) for t in at])
        gap = np.abs(f["motion"][np.arange(len(at)), did] - real).max()
        assert gap < 1e-9 and (f["touched"][np.arange(len(at)), did] == [states[t][3] for t in at]).all(), gap
        free = f["wall"] == 0
        assert np.abs(f["motion"] - f["motion_no_walls"])[free].max() < 1e-9, "walls that weren't touched must not matter"
        print(f"{size}x{size}: {steps} steps: poses, rewards ({total:.0f}) and prompts equal the official ones, largest pixel difference {worst}; "
              f"forks repeat the recorded step to {gap:.0e}; a wall changes {100 * (~free).mean():.1f}% of forked commands")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        for g in sys.argv[2:]:
            batch(int(g))
