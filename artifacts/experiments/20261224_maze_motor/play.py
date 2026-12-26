"""Saccade plays the maze, one step at a time: its eye looks, its motor asks the store and gives the command. The simulator runs in its own Python (sim.py)
and says, beside the pictures, what the teacher would have done: lessons if the game is one of its own, a reading if it is an official one.

    PYTHONPATH=.:../20261222_maze_3d python -P play.py CHECKPOINT [HOW ...]      # the official score -> CHECKPOINT-play.json
        HOW  64: its motor remembers the last 64 steps only.  other: it reads another maze's memory.  wrong: its motor is told of another thing.
             drawn: its commands are drawn, as in its own games, not the likeliest
    python -P play.py serve SOCKET              # train.py's player: it plays each round it is asked for, in a process of its own. A live step is hundreds of
                                                # small operations, a lesson a few large ones: together they leave the GPU less idle than one after the other
"""
import json, os, subprocess, sys, tempfile, time
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np
import torch
import yaml

from saccade import space as SP
from lessons import NONE, keep
from motor import Motor
from world import DEV, Life, World

HERE = Path(__file__).resolve().parent
FOCAL, CENTRE = 32 / np.tan(np.radians(40)), 32.                          # the corpus's camera (20261222_maze_3d/convert.py)
WORKERS, AT_ONCE = 6, 500_000                                            # simulator processes, and memories read at once (0.4 GB): beside the lessons. `main` has the machine to itself


class Simulators:
    """Some mazes (size, seed) played side by side, in WORKERS processes."""

    def __init__(self, mazes):
        path, names = door(), [f"{a}:{b}" for a, b in mazes]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
        with Listener(path, "AF_UNIX", backlog=WORKERS) as at:
            self.jobs = [subprocess.Popen([str(Path.home() / ".cache/sims/memory-maze-venv/bin/python"), str(HERE / "sim.py"), path, *names[w::WORKERS]],
                                          env=env, stderr=subprocess.DEVNULL) for w in range(min(WORKERS, len(names)))]
            self.lines = [at.accept() for _ in self.jobs]
        which = [[names.index(k) for k in line.recv()] for line in self.lines]
        self.order, self.sizes = np.argsort(np.concatenate(which)), [len(w) for w in which]      # they answer in the order they called
        self.back, self.colours = np.concatenate(which), self.rows()
        os.unlink(path + ".turn")                                        # (they made their mazes in turn: sim.make)

    def rows(self):
        rows = [r for line in self.lines for r in line.recv()]
        return [rows[i] for i in self.order]

    def step(self, commands):
        """One command per maze. None: it is over."""
        todo = None if commands is None else [commands[i] for i in self.back]
        for line, n in zip(self.lines, self.sizes):
            line.send(None if todo is None else [todo.pop(0) for _ in range(n)])
        if commands is None:
            for job in self.jobs:
                job.wait()


class Play:
    """Some mazes played side by side, one step per call. how: what is taken from the motor (above). drawn: its commands are drawn from its distribution."""

    def __init__(self, world, depths, mazes, steps, how="", drawn=False):
        self.world, self.steps, self.how, self.drawn, self.n, self.t = world, steps, how, drawn, len(mazes), 0
        self.sims, self.life, self.past, self.pose, self.log = Simulators(mazes), Life(world, self.n, steps), None, (None,) * 3, []
        self.things = torch.tensor([len(c) for c in self.sims.colours], device=DEV)
        self.colours = torch.tensor(np.stack([np.pad(c, ((0, 6 - len(c)), (0, 0))) for c in self.sims.colours]), device=DEV)
        self.looks = world.picture(self.colours.flatten(0, 1), depths).view(self.n, 6, -1)
        self.did = torch.full((self.n,), -1, device=DEV)
        self.table = None                                                # what each stored cell holds, as the motor writes it (Motor.contents)

    def frame(self):
        """The simulators' word on this step: the frame's facts [n, 1, ..] for the world, and what is asked."""
        images, depth, cam, rot, goal, paid, touched, advice = (np.stack(z) for z in zip(*self.sims.rows()))
        if self.log:
            self.log[-1]["advice"] = advice                              # (the teacher's word on a frame comes with the next one: sim.py)
        last, self.pose = self.pose, (cam, rot.reshape(-1, 3, 3), depth.reshape(self.n, 81).astype(np.float64))
        where = np.stack([SP.camera(*(np.stack([q[i] for q in both if q is not None]) for both in zip(last, self.pose)), FOCAL, CENTRE, 7)[-1] for i in range(self.n)])
        self.log.append(dict(observations=images, geometry=where, goal=goal, reward=paid, touched=touched))
        on = lambda x, t=None: torch.as_tensor(x, device=DEV, dtype=t)[:, None]
        g, one = torch.as_tensor(goal.astype(np.int64), device=DEV), torch.ones(self.n, 1, dtype=torch.long, device=DEV)
        facts = dict(frames=on(images), prev_action=self.did[:, None], reward=on(paid, torch.float32), terminated=one == 0, first=(one == 1) & (self.t == 0), episode=one, world=one,
                     position=on(where), felt=torch.cat([on(where[:, -SP.MOTION:]), self.colours[torch.arange(self.n), g][:, None]], 2))
        return facts, g

    @torch.no_grad()
    def step(self, motor):
        """-> False once the games are over."""
        facts, g = self.frame()
        if self.t == self.steps:
            self.sims.step(None)
            return False
        seen, store, each, t = self.life.see(facts), self.life.store, torch.arange(self.n, device=DEV), self.t
        if self.table is None:
            self.table = torch.zeros(self.n, self.steps, 81, motor.key.in_features + sum(motor.asks["0"].sizes), device=DEV, dtype=torch.float16)
        elif t:
            self.table[:, t - 1:t] = motor.contents(store, t - 1, t)     # (the last frame has become a memory)
        if self.how == "wrong":
            g = (g + 1) % self.things
        k, told, past = max(1, AT_ONCE // (81 * (t + 1))), [], []
        for a in range(0, self.n, k):                                    # a few games at a time once their pasts are long
            i, cut = each[a:a + k], slice(a, a + k)
            own = (store, self.table, (i + 1) % self.n) if self.how == "other" else (store.lanes(cut), self.table[cut], None)
            logits, _, p = motor(seen.lanes(a, a + k), own[0], self.looks[i, g[i]][:, None], self.past and [tuple(z[cut] for z in q) for q in self.past], every=True,
                                 since=64 if self.how == "64" else None, whose=own[2], table=own[1])
            told.append(logits[:, 0]), past.append(p)
        self.past = [tuple(torch.cat(z) for z in zip(*layer)) for layer in zip(*past)]
        told = torch.cat(told)
        self.did = torch.multinomial(told.softmax(-1), 1, generator=self.world.gen)[:, 0] if self.drawn else told.argmax(-1)
        self.life.act(self.did)
        did = self.did.tolist()
        self.sims.step(did)
        self.log[-1]["action"] = np.array(did)
        self.t += 1
        return True

    def games(self):
        """Once over: per maze, the game in the corpus's form (fields), and what the teacher said (facts)."""
        whole = {k: torch.as_tensor(np.stack([q[k] for q in self.log if k in q], 1)) for k in self.log[0]}
        no, colours, out = torch.zeros(self.steps, dtype=torch.bool), self.colours.cpu(), []
        for i in range(self.n):
            q = {k: v[i].clone() for k, v in whole.items()}
            advice = q["advice"]
            out.append(dict(fields=dict(observations=q["observations"], actions_taken=q["action"].long(), rewards=q["reward"].float()[1:], terminated=no, truncated=no.clone(),
                                        geometry=q["geometry"], asked=colours[i][q["goal"].long()]),
                            facts=dict(teach=advice[..., 0], noticed=advice[..., 1], shown=advice[..., 2], touched=q["touched"][1:], colours=colours[i], goal=q["goal"])))
        return out


def play(world, motor, *a, **k):
    p = Play(world, *a, **k)
    while p.step(motor):
        pass
    return p.games()


def reading(rows):
    """A game in a few numbers: rewards, by quarter, how often it did what the teacher would have, and how many squares of 2 m it stood in."""
    out = []
    for r in rows:
        f, q = r["facts"], r["fields"]
        a = f["teach"][torch.arange(len(f["teach"])), f["goal"][:-1].long()]
        out.append(dict(score=float(q["rewards"].sum()), quarters=[float(x.sum()) for x in q["rewards"].tensor_split(4)], like_teacher=float((a == q["actions_taken"])[a < NONE].float().mean()),
                        squares=len((q["geometry"][:, -SP.MOTION - 3:-SP.MOTION - 1] // 2).unique(dim=0))))
    return out


def door():
    return tempfile.mktemp(prefix="maze-", dir=os.environ.get("XDG_RUNTIME_DIR", "/tmp"))


class Player:
    """train.py's side of `serve`."""

    def __init__(self):
        path = door()
        with Listener(path, "AF_UNIX") as at:
            self.job = subprocess.Popen([sys.executable, "-P", str(HERE / "play.py"), "serve", path])
            self.line = at.accept()

    def ask(self, *what):
        """checkpoint, mazes, steps, seed, folder -> `answer`, once they are in the folder: (their reading, the seconds they took)."""
        self.line.send(what)

    def answer(self):
        return self.line.recv()


def serve(path):
    cfg = yaml.safe_load((HERE / "motor.yaml").read_text())
    torch.cuda.set_per_process_memory_fraction(cfg["own_games"]["gpu_share"])
    world, line = World(cfg["world"]["checkpoint"], 0), Client(path, "AF_UNIX")
    motor = Motor(cfg, world.cfg).to(DEV).eval()
    while True:
        try:
            checkpoint, mazes, steps, seed, folder = line.recv()
        except (EOFError, ConnectionResetError):                         # train.py is gone
            return
        tic = time.time()
        motor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["motor"])
        world.gen.manual_seed(seed)
        rows = play(world, motor, cfg["motor"]["goal_depths"], mazes, steps, drawn=True)
        keep(rows, Path(folder))
        line.send((reading(rows), time.time() - tic))


def main():
    global WORKERS, AT_ONCE
    cfg = yaml.safe_load((HERE / "motor.yaml").read_text())
    WORKERS, AT_ONCE = cfg["judge"]["workers"], cfg["judge"]["memories"]
    ck, j = torch.load(sys.argv[1], map_location="cpu", weights_only=False), cfg["judge"]
    world = World(cfg["world"]["checkpoint"], j["first_seed"])
    motor = Motor(cfg, world.cfg).to(DEV)
    motor.load_state_dict(ck["motor"])
    out = Path(sys.argv[1] + "-play.json")
    done = json.loads(out.read_text()) if out.exists() else {}
    for how in sys.argv[2:] or [""]:
        for size, steps in j["steps"].items():
            tic, rows = time.time(), []
            for a in range(0, j["mazes"], j["at_once"]):
                rows += reading(play(world, motor, cfg["motor"]["goal_depths"], [(size, j["first_seed"] + k) for k in range(a, min(a + j["at_once"], j["mazes"]))], steps, how, how == "drawn"))
            done[f"{size} {how}".strip()] = rows
            out.write_text(json.dumps(done))
            score = np.array([r["score"] for r in rows])
            b = score[np.random.default_rng(0).integers(len(score), size=(10000, len(score)))].mean(1)
            print(f"{size}x{size} {how or 'as it is':8s} {score.mean():5.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}] over {steps} steps, worst {score.min():.0f}, best {score.max():.0f}; "
                  f"by quarter {np.mean([r['quarters'] for r in rows], 0).round(1).tolist()}; like the teacher {100 * np.mean([r['like_teacher'] for r in rows]):.0f}%; "
                  f"{np.mean([r['squares'] for r in rows]):.0f} squares  ({time.time() - tic:.0f} s)", flush=True)


if __name__ == "__main__":
    serve(sys.argv[2]) if sys.argv[1] == "serve" else main()
