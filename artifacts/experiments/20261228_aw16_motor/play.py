"""The agent plays mazes, one step at a time (live.py). The simulator runs in its own Python (20261224_maze_motor/sim.py, rendering on the processor) and says, beside the pictures, what the teacher
would have done for every thing in the maze.

    play.py round K       # its own games, for the lessons -> OWN/round-K: what they looked like, and what the teacher said of each moment. From the training's last save (train.py)
    play.py official      # the game's score, on the official mazes and lengths, from the finished run -> play.json
"""
import json, os, shutil, subprocess, sys, tempfile, time
from multiprocessing.connection import Listener
from pathlib import Path

from aw16 import BASE, HERE, M, MO, OUT, OWN, SET, SP, TR, np, settings, torch
from live import Agent, Eye
from saccade.watch import MAZE_LOST as LOST                              # the teacher's word when he has none

FOCAL, CENTRE = 32 / np.tan(np.radians(40)), 32.                         # the corpus's camera (20261222_maze_3d/convert.py)
SIMULATOR = HERE.parent / "20261224_maze_motor/sim.py"


class Simulators:
    """Some mazes (size, seed) side by side, in `workers` processes (from 20261224_maze_motor/play.py)."""

    def __init__(self, mazes, workers):
        path, names = tempfile.mktemp(prefix="maze-", dir=os.environ.get("XDG_RUNTIME_DIR", "/tmp")), [f"{a}:{b}" for a, b in mazes]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
        with Listener(path, "AF_UNIX", backlog=workers) as at:
            self.jobs = [subprocess.Popen([str(Path.home() / ".cache/sims/memory-maze-venv/bin/python"), str(SIMULATOR), path, *names[w::workers]], env=env, stderr=subprocess.DEVNULL)
                         for w in range(min(workers, len(names)))]
            self.lines = [at.accept() for _ in self.jobs]
        which = [[names.index(k) for k in line.recv()] for line in self.lines]
        self.order, self.sizes, self.back = np.argsort(np.concatenate(which)), [len(w) for w in which], np.concatenate(which)      # they answer in the order in which they called
        self.colours = self.rows()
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


def play(agent, sims, steps, pictures=True):
    """-> per maze, the game as the corpus keeps its own (fields; pictures: with its pictures, 16 MB per 1,000 steps), and what the teacher said of it (facts: lessons.py)."""
    n, pose, log, dev = agent.n, (None,) * 3, [], agent.dev
    colours = np.stack([np.pad(c, ((0, 6 - len(c)), (0, 0))) for c in sims.colours])
    for t in range(steps + 1):
        images, depth, cam, rot, goal, paid, touched, advice = (np.stack(z) for z in zip(*sims.rows()))
        if t:
            log[-1]["advice"] = advice                                   # (the teacher speaks while the agent thinks, and is heard with the next frame)
        last, pose = pose, (cam, rot.reshape(-1, 3, 3), depth.reshape(n, 81).astype(np.float64))
        where = np.stack([SP.camera(*(np.stack([q[i] for q in both if q is not None]) for both in zip(last, pose)), FOCAL, CENTRE, 7)[-1] for i in range(n)])
        log.append(dict(**(dict(observations=images) if pictures else {}), geometry=where, goal=goal, reward=paid, touched=touched))
        if t < steps:
            on = lambda x, kind=None: torch.as_tensor(x, dtype=kind, device=dev)
            command = agent.step(on(images), on(paid, torch.float32), on(where), on(colours[np.arange(n), goal.astype(int)], torch.float32))[0].tolist()
            log[-1]["action"] = np.array(command)
            sims.step(command)
    sims.step(None)
    whole, still, out = {k: torch.as_tensor(np.stack([q[k] for q in log if k in q], 1)) for k in log[0]}, torch.zeros(steps, dtype=torch.bool), []
    for i in range(n):
        q, seen = {k: v[i].clone() for k, v in whole.items()}, torch.as_tensor(colours[i])
        out.append(dict(fields=dict(observations=q.get("observations"), actions_taken=q["action"].long(), rewards=q["reward"].float()[1:], terminated=still.clone(), truncated=still.clone(),
                                    geometry=q["geometry"], asked=seen[q["goal"].long()]),
                        facts=dict(teach=q["advice"][..., 0], noticed=q["advice"][..., 1], shown=q["advice"][..., 2], touched=q["touched"][1:], colours=seen, goal=q["goal"])))
    return out


def reading(games):
    """Each game in a few numbers: rewards, by quarter; how often it did what the teacher would have; how often it turned back on itself (left, then right, or the reverse) without a step; and the
    squares of 2 m that it stood in."""
    out = []
    for g in games:
        f, q = g["facts"], g["fields"]
        a, did = f["teach"][torch.arange(len(f["teach"])), f["goal"][:-1].long()], q["actions_taken"]
        out.append(dict(score=float(q["rewards"].sum()), quarters=[float(x.sum()) for x in q["rewards"].tensor_split(4)], like_teacher=float((a == did)[a < LOST].float().mean()),
                        wavers=float((((did[1:] == 2) & (did[:-1] == 3)) | ((did[1:] == 3) & (did[:-1] == 2))).float().mean()),
                        squares=len((q["geometry"][:, -SP.MOTION - 3:-SP.MOTION - 1] // 2).unique(dim=0))))
    return out


def made(checkpoint, dev="cuda"):
    """The agent's parts, from a save of train.py: the world, the motor and the eye."""
    ck, cfg = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True), settings()
    assert ck["cfg"] == cfg, "another configuration"
    model = M.M0(cfg)
    model.load_state_dict(ck["model"])
    model.to(dev).eval().requires_grad_(False)
    motor = MO.Motor(cfg, sum(model.denoiser.place.fields.moments.values()))
    motor.load_state_dict(ck["motor"]["motor"])
    return model, cfg, motor.to(dev).eval().requires_grad_(False), Eye(model, cfg, ck["fixation_controller"])


def played(folder, last):
    """Whether a round is there, whole, and was played by this very save (Codex's review: a round of a later one, left on the disk by a run that has gone back, must not teach an earlier motor)."""
    kept = folder / "manifest.json"
    return kept.exists() and json.loads(kept.read_text())["actor"] == TR.file_sha256(last)


def own_round(k):
    """Its own games: fresh mazes, half of each size, under commands drawn as it draws them. A round that this save has played, or has learned from, isn't played again."""
    s, folder, part, last, tic = SET["own_games"], OWN / f"round-{k:02d}", OWN / "playing", BASE / "latest.pt", time.time()
    if str(folder) in torch.load(last, map_location="cpu", weights_only=False, mmap=True)["streams"]["rounds"] or played(folder, last):
        return
    shutil.rmtree(folder, ignore_errors=True), shutil.rmtree(part, ignore_errors=True)
    parts, mazes = made(last), [((9, 15)[i % 2], s["first_seed"] + 1000 * k + i) for i in range(s["games"])]
    games = play(Agent(*parts, len(mazes), s["steps"], s["first_seed"] + k), Simulators(mazes, s["workers"]), s["steps"])
    part.mkdir(parents=True)
    torch.save({"episodes": [g["fields"] for g in games]}, part / "games.pt"), torch.save([g["facts"] for g in games], part / "facts.pt")
    r = reading(games)
    (part / "reading.json").write_text(json.dumps(r)), (part / "manifest.json").write_text(json.dumps({"shards": [{"file": "games.pt"}], "actor": TR.file_sha256(last)}))
    part.rename(folder)                                                  # a round is there whole, or not at all
    print(f"round {k}: {np.mean([q['score'] for q in r]):.1f} rewards a game, like the teacher {100 * np.mean([q['like_teacher'] for q in r]):.0f}%, wavers {100 * np.mean([q['wavers'] for q in r]):.0f}%, "
          f"{time.time() - tic:.0f} s", flush=True)


def official():
    j, parts, done = SET["judge"], made(BASE / "latest.pt"), {}
    for size, steps in j["steps"].items():
        rows, tic = [], time.time()
        for a in range(0, j["mazes"], j["games"]):
            mazes = [(size, j["first_seed"] + k) for k in range(a, min(a + j["games"], j["mazes"]))]
            rows += reading(play(Agent(*parts, len(mazes), steps, a), Simulators(mazes, j["workers"]), steps, pictures=False))
        done[size], score = rows, np.array([r["score"] for r in rows])
        (OUT / "play.json").write_text(json.dumps(done))
        b = score[np.random.default_rng(0).integers(len(score), size=(10000, len(score)))].mean(1)
        print(f"{size} x {size}, {steps} steps: {score.mean():.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}], worst {score.min():.0f}, best {score.max():.0f}; by quarter "
              f"{np.mean([r['quarters'] for r in rows], 0).round(1).tolist()}; like the teacher {100 * np.mean([r['like_teacher'] for r in rows]):.0f}%, wavers "
              f"{100 * np.mean([r['wavers'] for r in rows]):.0f}% ({time.time() - tic:.0f} s)", flush=True)


if __name__ == "__main__":
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(.868)
    own_round(int(sys.argv[2])) if sys.argv[1] == "round" else official()
