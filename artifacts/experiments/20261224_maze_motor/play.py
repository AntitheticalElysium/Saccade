"""Saccade plays the maze, one step at a time: its eye looks, its motor asks the store and gives the command. The simulator runs in its own Python (sim.py)
and says, beside the pictures, what the teacher would have done: lessons if the game is one of its own, a reading if it is an official one.

    PYTHONPATH=.:../20261222_maze_3d python -P play.py CHECKPOINT [HOW ...]      # the official score -> CHECKPOINT-play.json
        HOW  64: its motor remembers the last 64 steps only.  other: it reads another maze's memory.  wrong: its motor is told of another thing.
             drawn: its commands are drawn, as in its own games, not the likeliest
"""
import json, os, subprocess, sys, tempfile, time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
import yaml

from saccade import space as SP
from lessons import NONE
from motor import Motor
from world import DEV, World

HERE = Path(__file__).resolve().parent
FOCAL, CENTRE, WORKERS = 32 / np.tan(np.radians(40)), 32., 4             # the corpus's camera (20261222_maze_3d/convert.py)
AT_ONCE = 1_000_000                                                      # memories read at once (6 GB card)


class Simulators:
    """Some mazes (size, seed) played side by side, in WORKERS processes."""

    def __init__(self, mazes):
        path, names = tempfile.mktemp(prefix="maze-", dir=os.environ.get("XDG_RUNTIME_DIR", "/tmp")), [f"{a}:{b}" for a, b in mazes]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
        with Listener(path, "AF_UNIX", backlog=WORKERS) as door:
            self.jobs = [subprocess.Popen([str(Path.home() / ".cache/sims/memory-maze-venv/bin/python"), str(HERE / "sim.py"), path, *names[w::WORKERS]],
                                          env=env, stderr=subprocess.DEVNULL) for w in range(min(WORKERS, len(names)))]
            self.lines = [door.accept() for _ in self.jobs]
        which = [[names.index(k) for k in line.recv()] for line in self.lines]
        self.order, self.sizes = np.argsort(np.concatenate(which)), [len(w) for w in which]      # they answer in the order they called
        self.back, self.colours = np.concatenate(which), self.rows()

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


def each_part(past, cut):
    """The motor's own keys and values of the last frames [streams, ..], cut to some streams; or (cut None) put together again from several such cuts."""
    if past is None:
        return None, None
    if cut is None:
        return [[tuple(torch.cat(z) for z in zip(*layer)) for layer in zip(*(p[k] for p in past))] for k in range(2)]
    return [[tuple(cut(z) for z in layer) for layer in p] for p in past]


@torch.no_grad()
def play(world, motor, depths, mazes, steps, how="", drawn=False):
    """drawn: its commands are drawn from its distribution, not the likeliest. -> per maze, the game in the corpus's form (fields) and what the teacher said (facts)."""
    sims, n, P, s, past = Simulators(mazes), len(mazes), world.P, world.begin(len(mazes), steps + 1), None
    things = [len(c) for c in sims.colours]
    colours = torch.tensor(np.stack([np.pad(c, ((0, 6 - len(c)), (0, 0))) for c in sims.colours]), device=DEV)
    looks = torch.stack([world.picture(c, depths) for c in colours])
    z = lambda *shape, t=torch.long, fill=0: torch.full((n, P + 1, *shape), fill, device=DEV, dtype=t)
    c = dict(frames=z(63, 63, 4, t=torch.uint8), action=z(), prev_action=z(fill=-1), reward=z(t=torch.float32), terminated=z(t=torch.bool, fill=False), first=z(t=torch.bool, fill=False),
             episode=z(), valid=z(t=torch.bool, fill=False), fixation=z(2, fill=1), world=z(fill=-1), position=z(SP.SIZE, t=torch.float32), felt=z(SP.MOTION + 3, t=torch.float32))
    log, did, pose, each, me = [], torch.full((n,), -1, device=DEV), None, torch.arange(n, device=DEV), motor.training
    motor.eval()
    for t in range(steps + 1):
        rows = sims.rows()
        images, depth, cam, rot, goal, paid, touched, advice = (np.stack([r[i] for r in rows]) for i in range(8))
        last, pose = pose, (cam, rot.reshape(-1, 3, 3), depth.reshape(n, 81).astype(np.float64))
        where = np.stack([SP.camera(*(np.stack([q[i] for q in both if q is not None]) for both in zip(last or (None,) * 3, pose)), FOCAL, CENTRE, 7)[-1] for i in range(n)])
        log.append(dict(observations=images, geometry=where, goal=goal, reward=paid, touched=touched, advice=advice))
        if t == steps:
            break
        g = torch.as_tensor(goal.astype(np.int64), device=DEV)
        new = dict(frames=torch.as_tensor(images, device=DEV), action=torch.zeros_like(did), prev_action=did, reward=torch.as_tensor(paid, device=DEV, dtype=torch.float32),
                   terminated=torch.zeros(n, dtype=torch.bool, device=DEV), first=torch.full((n,), t == 0, device=DEV), episode=torch.ones_like(did), valid=torch.ones(n, dtype=torch.bool, device=DEV),
                   fixation=torch.ones(n, 2, dtype=torch.long, device=DEV), world=torch.ones_like(did), position=torch.as_tensor(where, device=DEV),
                   felt=torch.cat([torch.as_tensor(where[:, -SP.MOTION:], device=DEV), colours[each, g]], 1))
        c = {k: torch.cat([v[:, 1:], new[k][:, None]], 1) for k, v in c.items()}
        c["fixation"][:, -1:] = world.choose(c, s)
        seen = world(c, s)
        if how == "wrong":
            g = (g + 1) % torch.tensor(things, device=DEV)
        k, parts = max(1, AT_ONCE // (81 * (t + 1))), []
        for a in range(0, n, k):
            i = each[a:a + k]
            parts.append(motor(seen.lanes(a, a + k), s.store if how == "other" else s.store.lanes(slice(a, a + k)), looks[i, g[i]][:, None], each_part(past, lambda v: v[a:a + k]),
                               every=True, since=64 if how == "64" else None, whose=(i + 1) % n if how == "other" else None))
        past = each_part([q[2] for q in parts], None)
        logits = torch.cat([q[0] for q in parts])[:, 0]
        did = torch.multinomial(logits.softmax(-1), 1, generator=world.gen)[:, 0] if drawn else logits.argmax(-1)
        world.act(c, s, did)
        log[-1]["action"] = did.cpu().numpy()
        sims.step(did.tolist())
    sims.step(None)
    motor.train(me)
    whole = lambda k, i: torch.as_tensor(np.stack([q[k][i] for q in log if k in q]))
    out = []
    for i in range(n):
        reward, advice, no = whole("reward", i).float()[1:], whole("advice", i)[:-1], torch.zeros(steps, dtype=torch.bool)
        out.append(dict(fields=dict(observations=whole("observations", i), actions_taken=whole("action", i).long(), rewards=reward, terminated=no, truncated=no.clone(),
                                    geometry=whole("geometry", i), asked=colours[i].cpu()[whole("goal", i).long()]),
                        facts=dict(teach=advice[..., 0], noticed=advice[..., 1], shown=advice[..., 2], touched=whole("touched", i)[1:], colours=colours[i].cpu(), goal=whole("goal", i))))
    return out


def reading(rows):
    """A game in a few numbers: rewards, by quarter, how often it did what the teacher would have, and how many squares of 2 m it stood in."""
    out = []
    for r in rows:
        f, q = r["facts"], r["fields"]
        a = f["teach"][torch.arange(len(f["teach"])), f["goal"][:-1].long()]
        out.append(dict(score=float(q["rewards"].sum()), quarters=[float(x.sum()) for x in q["rewards"].tensor_split(4)], like_teacher=float((a == q["actions_taken"])[a < NONE].float().mean()),
                        squares=len((q["geometry"][:, -SP.MOTION - 3:-SP.MOTION - 1] // 2).unique(dim=0))))
    return out


def main():
    cfg = yaml.safe_load((HERE / "motor.yaml").read_text())
    ck, j = torch.load(sys.argv[1], map_location="cpu", weights_only=False), cfg["judge"]
    world = World(cfg["world"]["checkpoint"], j["first_seed"])
    motor = Motor(cfg, world.cfg).to(DEV)
    motor.load_state_dict(ck["motor"])
    out = Path(sys.argv[1] + "-play.json")
    done = json.loads(out.read_text()) if out.exists() else {}
    for how in sys.argv[2:] or [""]:
        for size, steps in j["steps"].items():
            tic, rows = time.time(), []
            for a in range(0, j["mazes"], cfg["own_games"]["games"]):
                rows += reading(play(world, motor, cfg["motor"]["goal_depths"], [(size, j["first_seed"] + k) for k in range(a, min(a + cfg["own_games"]["games"], j["mazes"]))], steps, how, how == "drawn"))
            done[f"{size} {how}".strip()] = rows
            out.write_text(json.dumps(done))
            score = np.array([r["score"] for r in rows])
            b = score[np.random.default_rng(0).integers(len(score), size=(10000, len(score)))].mean(1)
            print(f"{size}x{size} {how or 'as it is':8s} {score.mean():5.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}] over {steps} steps, worst {score.min():.0f}, best {score.max():.0f}; "
                  f"by quarter {np.mean([r['quarters'] for r in rows], 0).round(1).tolist()}; like the teacher {100 * np.mean([r['like_teacher'] for r in rows]):.0f}%; "
                  f"{np.mean([r['squares'] for r in rows]):.0f} squares  ({time.time() - tic:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
