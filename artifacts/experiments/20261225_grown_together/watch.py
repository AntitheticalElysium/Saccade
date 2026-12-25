"""What the motor watches: the games that the world learns from, the same ones in the same order, with the command to imitate at every frame.

    Craftax   the command given, where it was the corpus's own expert's choice; its random ones are left out (AGENT.md, AW1). Single lives: the collector's random draws, as
              regenerated in artifacts/eda/s0 (saccade/eval/labels.py). Persistent worlds: the flag that the corpus keeps.
    mazes     what a player who remembers would do next (../20261224_maze_teacher), for the thing asked for. The recorded players knew the maze and went for what they were
              asked, which gave the answer away; so the instruction is drawn again, by the game's own rule, and the world and its eye live the game under it
              (../20261224_maze_motor/lessons.py, from where this comes).
"""
import functools
from pathlib import Path

import numpy as np
import torch

from saccade import data as D

FACTS = Path.home() / ".cache/saccade_runs/20261224_maze_motor/facts.pt"
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "third_party").exists())
MAZE_LOST = 6                                                            # the teacher's word when it was lost itself, or the game was over


@functools.cache
def facts():
    """Per recorded maze: what the teacher would do for each thing, which it has noticed, which are in view, what was touched, the things' colours and places."""
    return torch.load(FACTS)


@functools.cache
def random_draws(split):
    """The single lives' commands that weren't the expert's: {(shard, slot): [T] bool}."""
    z = np.load(ROOT / f"artifacts/eda/s0/s0_{split}_labels.npz")
    at, flags = np.r_[0, np.cumsum(z["ep_T"])], z["t_exogenous"]
    return {(int(a), int(b)): flags[at[i]:at[i + 1]] for i, (a, b) in enumerate(zip(z["ep_shard"], z["ep_slot"]))}


def exogenous(ep):
    """[T] bool: which commands of a Craftax life were drawn at random."""
    f = D.episode_fields(ep)
    if "exogenous" in f:
        return f["exogenous"].numpy()
    return random_draws("dev" if f["split"] == "dev" else "train")[ep.shard, ep.slot]


def asked(touched, things, first, dice):
    """The official game's rule: a thing touched while it is asked for is a reward, and another is asked for, not one being touched.
    touched [T]: a bit per thing. -> what is asked at each frame [T + 1], and the reward that arrives with it [T + 1]."""
    goal, reward = np.full(len(touched) + 1, first), np.zeros(len(touched) + 1, np.float32)
    for t in np.flatnonzero(touched):
        if touched[t] >> goal[t] & 1:
            reward[t + 1], goal[t + 1:] = 1, dice.choice([o for o in range(things) if not touched[t] >> o & 1])
    return goal, reward


class Lessons(D.Streams):
    """data.Streams, chunk for chunk, with `teach` [n, L]: the command to imitate at each frame (NONE: no lesson there). In the mazes also `known` and `shown`: whether the
    teacher has noticed the thing asked for, and sees it now; and the instruction and its rewards are the redrawn ones. redraw: False leaves every game as it was."""

    def __init__(self, episodes, n, prefix, seed, sensor, corpora=None, redraw=True):
        self.maze, self.redraw, self.dice, self.visits = episodes[0].store.startswith("artifacts/maze"), redraw, np.random.default_rng([seed, 1]), {}
        self.none = 6 if self.maze else 17
        super().__init__(episodes, n, prefix, seed, sensor, corpora)

    def _pull(self, k):
        w, uid = super()._pull(k)
        self.visits[uid] = v = {"lives": self.pools[k][w]}
        if self.maze:
            ep = self.eps[v["lives"][0]]
            f = facts()[ep.key]
            if self.redraw:
                things = int((f["teach"] < MAZE_LOST).any(0).sum())
                v["goal"], v["reward"] = asked(f["touched"].numpy(), things, self.dice.integers(things), self.dice)
            else:
                v["goal"], v["reward"] = f["goal"].numpy().astype(np.int64), np.r_[np.float32(0), D.episode_fields(ep)["rewards"].numpy()]
        return w, uid

    def next(self, steps):
        c = super().next(steps)
        c["teach"] = np.full(c["ts"].shape, self.none)
        if self.maze:
            c |= {k: np.zeros(c["ts"].shape, np.int64) for k in ("known", "shown")}
        for i in range(len(c["world"])):
            for life in np.unique(c["episode"][i][c["valid"][i]]):
                on = c["valid"][i] & (c["episode"][i] == life)
                v, ep, t = self.visits[int(life) // D.LIVES], None, c["ts"][i, on]
                ep = self.eps[v["lives"][int(life) % D.LIVES]]
                assert ep.life == int(life) % D.LIVES
                u, playing = np.minimum(t, ep.T - 1), t < ep.T           # (a life's last frame is followed by no command)
                if self.maze:
                    f, goal = facts()[ep.key], v["goal"][t]
                    c["felt"][i, on, -3:], c["reward"][i, on] = f["colours"].numpy()[goal], v["reward"][t]
                    c["teach"][i, on] = np.where(playing, f["teach"].numpy()[u, goal], self.none)
                    c["known"][i, on], c["shown"][i, on] = f["noticed"].numpy()[u, goal], f["shown"].numpy()[u, goal]
                else:
                    c["teach"][i, on] = np.where(playing & ~exogenous(ep)[u], D.episode_fields(ep)["actions_taken"].numpy()[u], self.none)
        alive = {uid for _, uid in self.cur} | {r[1] for h in self.hist for r in h}
        self.visits = {u: v for u, v in self.visits.items() if u in alive}
        return c

    def state(self):
        return {**super().state(), "dice": self.dice.bit_generator.state, "visits": {u: dict(v) for u, v in self.visits.items()}}

    def load_state(self, s):
        super().load_state(s)
        self.dice.bit_generator.state, self.visits = s["dice"], {u: dict(v) for u, v in s["visits"].items()}
