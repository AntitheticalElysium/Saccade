"""The Memory Maze corpus (PLAN.md): the official environment (memory-maze 1.0.3, 9x9 and 15x15), 1,000 steps per maze as its
offline dataset (Pasukonis et al. 2023, section 3.2), with each frame's camera pose and depth. Physics, rewards, targets and
images are the official ones; only its slow Python loops are replaced (`check` compares the two step for step).
Player, as theirs: shortest paths to random points under action noise; here half the goals are the prompted object, so that
rewards occur, and the share of random actions is one of EPS, per maze.

    V=~/.cache/sims/memory-maze-venv/bin/python
    $V collect.py check                                       # official against fast: images, poses, rewards
    $V collect.py batch G [G ...]                             # -> STORE/raw-G.npz, 24 mazes each
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "2")                       # Mesa's software renderer: the GPU stays free. Against the
os.environ.setdefault("LP_NUM_THREADS", "1")                             # GPU's images: 0.2 of 255 apart on average, same depth
import json, sys, time
from pathlib import Path

import mujoco
import numpy as np
from dm_control.mujoco import engine
from memory_maze import tasks
from memory_maze.oracle import breadth_first_search

STORE = Path.home() / ".cache/saccade_runs/20261222_maze_3d/raw"
N, T, SEED = 24, 1000, 20261222
EPS = np.repeat([0., 0.05, 0.1, 0.25], [6, 8, 6, 4])                     # random share of the actions, per maze of a batch
SIZES = ((tasks.memory_maze_9x9, 9), (tasks.memory_maze_15x15, 15))      # the two sizes of the offline benchmark, half each
REACH = 3.0                                                               # metres: a step moves at most about 0.6, a touch needs 1.2
DEPTH = (0.1, 100.)                                                      # metres: the image's 4th channel, log depth in 8 bits
CENTRE = 7 * np.arange(9) + 3                                            # each 7-pixel cell's centre pixel: its exact depth


def depth_code(d):
    return np.round(255 * np.log(np.clip(d, *DEPTH) / DEPTH[0]) / np.log(DEPTH[1] / DEPTH[0])).astype(np.uint8)


class Maze:
    """One episode, stepped directly: the official task's per-substep contact test and end-of-step reward."""

    def __init__(self, make, seed):
        self.env = make(global_observables=True, image_only_obs=False, seed=seed)
        self.obs = self.env.reset().observation
        inner = self.env
        while not hasattr(inner, "physics"):
            inner = inner.env
        self.inner, self.task, ph = inner, inner.task, inner.physics
        self.m, self.d = ph.model.ptr, ph.data.ptr
        self.targets = self.task._targets
        self.geoms = np.array([t._geom_id for t in self.targets])
        self.actions, self.sub = self.env.action_set, self.task.physics_steps_per_control_step
        name = [ph.model.id2name(i, "camera") for i in range(self.m.ncam)]
        self.cam_id = next(i for i, n in enumerate(name) if "egocentric" in n)
        self.cam = engine.Camera(ph, 64, 64, self.cam_id)
        self.arena = self.task._maze_arena
        layout = np.asarray(self.obs["maze_layout"])
        self.layout, self.scale = layout, self.arena.xy_scale
        self.centre = np.array([self.arena.maze.width - 2., self.arena.maze.height - 2.]) / 2

    def step(self, action):
        ph, rng = self.inner.physics, self.inner._random_state
        self.task.before_step(ph, self.actions[action], rng)
        far = np.linalg.norm(self.d.geom_xpos[self.geoms, :2] - self.d.cam_xpos[self.cam_id, :2], axis=1).min() > REACH
        if far and not any(t.activated for t in self.targets):           # no target can be touched in this step
            mujoco.mj_step2(self.m, self.d), mujoco.mj_step(self.m, self.d, self.sub - 1), mujoco.mj_step1(self.m, self.d)
        for _ in range(0 if far else self.sub):
            mujoco.mj_step2(self.m, self.d), mujoco.mj_step1(self.m, self.d)
            if self.d.ncon:
                touched = np.isin(self.geoms, self.d.contact.geom)
                for i in np.nonzero(touched)[0]:
                    if not self.targets[i].activated:
                        self.targets[i]._update_activation(ph)
        self.task.after_step(ph, rng)
        return self.task.get_reward(ph)

    def look(self):
        """The official 64 x 64 image with the prompted colour as its border, depth (metres along the optical axis) and pose."""
        rgb = self.cam.render().copy()
        c = self.task._target_colors[self.task._current_target_ix] * 255 * 0.7
        rgb[:, :2], rgb[:, -2:], rgb[:2], rgb[-2:] = c, c, c, c
        depth = self.cam.render(depth=True)
        return rgb, depth, self.d.cam_xpos[self.cam_id].copy(), self.d.cam_xmat[self.cam_id].copy()

    def place(self, xy):
        return xy / self.scale + self.centre                              # metres -> maze squares, as AgentPositionWrapper


def check(steps=400):
    for make, size in SIZES:
        fast = Maze(make, 5)
        official = make(global_observables=True, image_only_obs=False, seed=5)
        ts = official.reset()
        inner = official
        while not hasattr(inner, "physics"):
            inner = inner.env
        worst, total, player = 0, 0, Player(fast, 0.05, np.random.default_rng(0))
        for t in range(steps):
            img, _, pos, mat = fast.look()
            worst = max(worst, int(np.abs(img.astype(int) - ts.observation["image"].astype(int)).max()))
            assert np.allclose(pos, inner.physics.data.ptr.cam_xpos[fast.cam_id], atol=1e-9), t
            a = player.act(pos, -mat.reshape(3, 3)[:2, 2])
            r, ts = fast.step(a), official.step(a)
            assert r == ts.reward, (t, r, ts.reward)
            total += r
        print(f"{size}x{size}: {steps} steps, poses and rewards equal ({total:.0f} rewards), largest pixel difference {worst}")


class Player:
    """Shortest paths to a goal: half the time the prompted object, else a random free square."""

    def __init__(self, maze, eps, rng):
        self.z, self.eps, self.rng, self.goal, self.left = maze, eps, rng, None, 0
        self.free = np.argwhere(maze.layout > 0)[:, ::-1]

    def act(self, pos, forward):
        z, here = self.z, self.z.place(pos[:2])
        square = tuple(np.clip(here.astype(int), 0, len(z.layout) - 1))
        if self.goal is None or square == self.goal or self.left <= 0:
            if self.rng.random() < 0.5:
                i = self.z.task._current_target_ix
                xy = np.array(z.inner.physics.bind(z.targets[i].geom).xpos[:2])
                self.goal = tuple(np.clip(z.place(xy).astype(int), 0, len(z.layout) - 1))
            else:
                self.goal = tuple(self.free[self.rng.integers(len(self.free))])
            self.left = 200
        self.left -= 1
        if self.rng.random() < self.eps:
            return int(self.rng.integers(6))
        path = breadth_first_search(z.layout, square, self.goal) if z.layout[square[1], square[0]] else None
        if not path or len(path) < 2:
            self.goal = None if path else self.goal
            return int(self.rng.integers(1, 6))
        want = np.array(path[1]) + 0.5 - here
        turn = np.arctan2(forward[0] * want[1] - forward[1] * want[0], forward @ want)     # positive: to the left
        if abs(turn) > 0.6:
            return 2 if turn > 0 else 3
        return 1 if abs(turn) < 0.12 else (4 if turn > 0 else 5)


def batch(g):
    path = STORE / f"raw-{g:05d}.npz"
    if path.exists():
        return
    tic, rng, out = time.monotonic(), np.random.default_rng([SEED, g]), {}
    for j in range(N):
        make, size = SIZES[(g + j) % 2]
        z = Maze(make, int(rng.integers(1, 2 ** 31)))
        p = Player(z, EPS[j], rng)
        row = {k: [] for k in ("image", "depth", "cam", "rot", "action", "reward")}
        for t in range(T + 1):
            img, depth, pos, mat = z.look()
            row["image"].append(np.dstack([img[:63, :63], depth_code(depth[:63, :63])]))
            row["depth"].append(np.minimum(depth[np.ix_(CENTRE, CENTRE)], DEPTH[1]))
            row["cam"].append(pos), row["rot"].append(mat)
            if t < T:
                a = p.act(pos, -mat.reshape(3, 3)[:2, 2])
                row["action"].append(a), row["reward"].append(z.step(a))
        dtype = dict(image=np.uint8, depth=np.float32, cam=np.float32, rot=np.float32, action=np.uint8, reward=np.float32)
        for k, v in row.items():
            out[f"{j}_{k}"] = np.asarray(v, dtype[k])
        out[f"{j}_layout"] = z.layout.astype(np.uint8)
        out[f"{j}_targets"] = np.array([z.place(np.array(z.inner.physics.bind(t.geom).xpos[:2])) for t in z.targets], np.float32)
        out[f"{j}_size"], out[f"{j}_eps"] = size, EPS[j]
        z.env.close()
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    rewards = [out[f"{j}_reward"].sum() for j in range(N)]
    print(json.dumps(dict(g=g, seconds=round(time.monotonic() - tic, 1), rewards_9=float(np.mean([r for j, r in enumerate(rewards) if (g + j) % 2 == 0])),
                          rewards_15=float(np.mean([r for j, r in enumerate(rewards) if (g + j) % 2 == 1])))), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        for g in sys.argv[2:]:
            batch(int(g))
