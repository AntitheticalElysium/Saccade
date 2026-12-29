"""December's finished motor (20261224_maze_motor, the pilot) plays again, with one thing changed in what it does, never in what it thinks (PLAN.md).

    ./run.sh SIZE FIRST LAST CHANGE [CHANGE ...]       # the official mazes 9,000,000 + FIRST .. LAST - 1 -> OUT/CHANGE-SIZE-FIRST.pt
    ./run.sh check                                     # nothing changed: the games it played on 25 December, command by command
    MOTOR=NAME ./run.sh ...                            # another motor's: OUT/NAME/ckpt.pt, and its games beside it

    as it is     nothing is changed: its likeliest command
    drawn        its command is drawn from its own probabilities
    holds        once it has begun to turn on the spot, it can't turn the other way before it has gone half a metre or is asked for something else: the
                 likeliest of its other commands is given. It is told nothing about the maze
    holds 2 m    the same, but until it has gone two metres, a whole square
    told         when it and the teacher both turn, it turns to the teacher's side; whether it also goes forward stays its own choice. (A flawed instrument, stopped:
                 facing the right way it may still turn away, is turned back, turns away again, for ever.)
    hidden       the teacher's command while the thing asked for has been noticed and is out of view
      detours    ... only where the way there starts 60 degrees or more from the thing's own direction (by the true map)
      no detours ... only where it starts less than 60 degrees from it
    explores     the teacher's command while the thing asked for hasn't been noticed yet
"""
import gc, os, sys, time
from pathlib import Path

import numpy as np
import torch
import yaml

import play as P
from motor import Motor
from stuck import geometry, wrap
from world import DEV, World

HERE = Path(__file__).resolve().parent
RUNS = Path.home() / ".cache/saccade_runs"
OUT = RUNS / "20261229_motor_diagnosis" / os.environ.get("MOTOR", "")
PILOT = OUT if "MOTOR" in os.environ else RUNS / "20261224_maze_motor/first"
SIDE, OTHER, FREE = np.array([0, 0, 1, -1, 1, -1]), [0, 1, 3, 2, 5, 4], 0.5             # commands: none, forward, left, right, forward + left, forward + right
P.HERE, P.WORKERS, P.AT_ONCE = HERE, 12, 2_000_000


class Simulators(P.Simulators):
    def rows(self):
        rows = super().rows()
        if isinstance(rows[0], tuple):                                   # a frame (the first call brings the things' colours)
            self.word, rows = np.stack([r[-1] for r in rows]), [r[:-1] for r in rows]
        return rows


P.Simulators = Simulators


class Play(P.Play):
    def __init__(self, change, motor, *a):
        super().__init__(*a, drawn=change == "drawn")
        self.change, self.p, self.words, give = change, [], [], self.life.act
        self.held, self.since, self.asked = np.zeros(self.n, int), np.zeros((self.n, 2)), np.full(self.n, -1)
        self.life.act = lambda did: give(did.copy_(self.steer(did.cpu().numpy())))      # in place: the simulators and the log are given the same
        self.hook = motor.register_forward_hook(lambda m, i, o: self.p.append(o[0][:, 0].softmax(-1).cpu().numpy()))

    def steer(self, did):
        """Its commands [n] -> those that are given."""
        assert len(self.p) == self.t + 1, "all mazes in one call"
        goal, here = self.log[-1]["goal"], self.pose[0][:, :2]
        word = self.sims.word[np.arange(self.n), goal].astype(int)
        teach, noticed, shown = word.T
        self.words.append(word)
        lesson, out = teach < P.NONE, did.copy()
        if self.change.startswith("holds"):
            self.held[(np.linalg.norm(here - self.since, axis=1) > (2. if "2 m" in self.change else FREE)) | (goal != self.asked)] = 0
            for i in np.flatnonzero(self.held):
                out[i] = np.where(SIDE == -self.held[i], 0, self.p[-1][i]).argmax()
            new = (self.held == 0) & np.isin(did, (2, 3))
            self.held[new], self.since[new], self.asked = SIDE[did[new]], here[new], goal.copy()
        elif self.change == "told":
            wrong = lesson & (SIDE[did] * SIDE[np.minimum(teach, 5)] < 0)
            out[wrong] = np.array(OTHER)[did[wrong]]
        elif self.change != "as it is" and self.change != "drawn":
            on = lesson & (shown == 0) & (noticed == (self.change != "explores"))
            if "detours" in self.change:
                on = on & ((self.around(goal, here) >= np.pi / 3) == (self.change == "detours"))
            out[on] = teach[on]
        return torch.as_tensor(out, device=DEV)

    def around(self, goal, here):
        """How far the way to the thing starts from the thing's own direction, in each maze (radians)."""
        ahead, out = -self.pose[1][:, :2, 2], []
        for i, (L, objects) in enumerate(self.maps):
            g = geometry(dict(a=np.zeros(1, int), xy=here[i:i + 1], yaw=np.arctan2(ahead[i:i + 1, 1], ahead[i:i + 1, 0]), goal=goal[i:i + 1].astype(int)), L, objects)
            out.append(abs(wrap(g["way"] - g["thing"])[0]))
        return np.array(out)

    def games(self):
        self.hook.remove()
        out, p, words = [], np.stack(self.p, 1), np.stack(self.words, 1)
        for i, g in enumerate(super().games()):
            f, q = g["fields"], g["facts"]
            assert np.array_equal(words[i, :, 0], q["teach"][torch.arange(self.steps), q["goal"][:-1].long()])
            out.append(dict(a=f["actions_taken"].numpy(), r=f["rewards"].numpy(), geometry=f["geometry"].numpy(), goal=q["goal"].numpy(), touched=q["touched"].numpy(), word=words[i], p=p[i]))
        return out


def start(seed):
    ck = torch.load(PILOT / "ckpt.pt", map_location="cpu", weights_only=False)
    world = World(ck["cfg"]["world"]["checkpoint"], seed)
    motor = Motor(ck["cfg"], world.cfg).to(DEV).eval()
    motor.load_state_dict(ck["motor"])
    return world, motor, ck["cfg"]["motor"]["goal_depths"]


def games(change, world, motor, depths, mazes, steps):
    p = Play(change, motor, world, depths, mazes, steps)
    if "detours" in change:
        maps = np.load(RUNS / f"20261229_motor_diagnosis/maps-{mazes[0][0]}.npz")
        p.maps = [(maps[f"{seed - 9_000_000}_layout"], maps[f"{seed - 9_000_000}_objects"]) for _, seed in mazes]
    while p.step(motor):
        pass
    return p.games()


def main(size, first, last, *changes, at_once=12):
    OUT.mkdir(parents=True, exist_ok=True)
    world, motor, depths = start(0)
    steps = yaml.safe_load((Path(P.__file__).parent / "motor.yaml").read_text())["judge"]["steps"][size]
    for change in changes:
        for a in range(first, last, at_once):
            to = OUT / f"{change.replace(' ', '_')}-{size}-{a}.pt"
            if to.exists():
                continue
            tic = time.time()
            world.gen.manual_seed(9_000_000 + a)                         # the same looks and noise for each change, until its commands differ
            world.looks = 0
            rows = games(change, world, motor, depths, [(size, 9_000_000 + k) for k in range(a, min(a + at_once, last))], steps)
            gc.collect()                                                 # (a game and its hook hold each other: without this, their memories stay on the card)
            torch.save(rows, to)
            print(f"{size} {change:10s} mazes {a}-{a + len(rows) - 1}: {[int(g['r'].sum()) for g in rows]}  ({time.time() - tic:.0f} s)", flush=True)


def check(steps=250):
    """The first eight games of 25 December (official-9.pt), with this server and these hooks."""
    old = torch.load(PILOT / "official-9.pt", weights_only=False)[:8]
    new = games("as it is", *start(9_000_000), [(9, 9_000_000 + k) for k in range(8)], steps)
    for k, (a, b) in enumerate(zip(old, new)):
        same = a["fields"]["actions_taken"].numpy()[:steps] == b["a"]
        print(f"maze {k}: the same command in {same.sum()} of {steps} steps" + ("" if same.all() else f"; the first other one at {same.argmin()}"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "recorded":
        import recorded
        for ck in sorted(PILOT.glob("ckpt*.pt")):                        # (the copies kept on the way too: watch_only.py)
            if not (to := PILOT / f"recorded-dev{ck.stem[4:]}.pt").exists():
                recorded.answers(ck, to)
    else:
        check() if sys.argv[1] == "check" else main(*map(int, sys.argv[1:4]), *sys.argv[4:])
