"""Lessons for the motor: games, each frame with the teacher's next command for the thing asked for.

    PYTHONPATH=.:../20261222_maze_3d python -P lessons.py      # once: the facts of the recorded games -> OUT/facts.pt

Recorded games (artifacts/maze_v2) are asked again for something else. Their players knew the maze and headed for what they were asked, so the way they went
gave the answer away (20261225_free_questions). Here the first thing is drawn at random; when the game's own player touches it, that is a reward, and the next
thing is drawn, by the official rule. It is the same walk under another instruction, and the world and its eye live it as such.

The motor's own games (play.py) keep what they were asked the first time they are read: they are its life, and only the teacher's word on it is added. Read
again, they are asked again. Each is read `reads` times, as soon as it is there, and when none is left its streams read recorded games: drawn at random from all
of them, the first games, an untrained motor's, would have been read 25 times and the last ones once.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D

OUT = Path.home() / ".cache/saccade_runs/20261224_maze_motor"
CORPUS = "artifacts/maze_v2"
NONE = 6                                                                 # no lesson: the teacher itself was lost, or the game was over


def facts():
    """Per recorded game: what the teacher would do for each thing, which it has noticed, which are in view, what was touched, their colours."""
    runs, out = Path.home() / ".cache/saccade_runs", {}
    for path in sorted((runs / "20261224_maze_teacher/labels").glob("label-20261223_maze_judge-*.npz")):
        g = int(path.stem[-5:])
        raw, lab = np.load(runs / f"20261223_maze_judge/raw/raw-{g:05d}.npz"), np.load(path)
        for j in range(24):
            n = len(raw[f"{j}_colours"])
            wide = lambda x, fill: np.concatenate([x, np.full((len(x), 6 - n), fill, x.dtype)], 1)
            out[f"maze-v2:{g}:{j}"] = {k: torch.as_tensor(v) for k, v in dict(
                teach=wide(np.where(lab[f"{j}_taught"] > 0, lab[f"{j}_teach"], NONE).astype(np.uint8), NONE), noticed=wide(lab[f"{j}_noticed"], 0),
                shown=wide((raw[f"{j}_shown_pixels"][:-1] >= 25).astype(np.uint8), 0), touched=raw[f"{j}_touched"], colours=raw[f"{j}_colours"], goal=raw[f"{j}_goal"],
                objects=raw[f"{j}_objects"].astype(np.float32)).items()}   # (where things stand: for reading its questions, never a lesson)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT / "facts.pt")
    print(len(out), "games", sum(int((f["teach"] < NONE).sum()) for f in out.values()), "lessons")


def asked(touched, things, first, dice):
    """The official game's rule: a thing touched while it is asked for is a reward, and another is asked for, not one being touched.
    touched [T]: a bit per thing. -> what is asked at each frame [T + 1], and the reward that arrives with it [T + 1]."""
    goal, reward = np.full(len(touched) + 1, first), np.zeros(len(touched) + 1, np.float32)
    for t in np.flatnonzero(touched):
        if touched[t] >> goal[t] & 1:
            reward[t + 1], goal[t + 1:] = 1, dice.choice([o for o in range(things) if not touched[t] >> o & 1])
    return goal, reward


class Lessons(D.Streams):
    """n streams of games, whole and in order (data.Streams), with what is asked and the teacher's command."""

    def __init__(self, episodes, facts, n, prefix, seed, again=True, spread=None):
        """again: False leaves every game as it was. spread: every stream leaves its first game at another moment, stream i after (i + spread) / n of it. Recorded
        games all last 1,000 steps, and streams that begin together stay together: 88% of one batch's lessons were exploring, and none of another's."""
        self.facts, self.again, self.games, self.dice, self.known, self.guests = dict(facts), again, {}, np.random.default_rng([seed, 1]), set(), len(episodes)
        super().__init__(list(episodes), n, prefix, seed, None)
        self.leave = {} if spread is None else {i: round((i + spread) / n * self.eps[0].T) for i in range(n)}

    def _pull(self, k):
        if not self.queue[k]:                                            # every recorded game once, in a new order
            self.queue[k] = self.rng.permutation(self.guests).tolist()
        w, uid = super()._pull(k)
        ep = self.eps[self.pools[k][w][0]]
        f = {q: v.numpy() for q, v in self.facts[ep.key].items()}
        if self.again and (ep.store == CORPUS or ep.key in self.known):
            things = int((f["teach"] < NONE).any(0).sum())
            goal, reward = asked(f["touched"], things, self.dice.integers(things), self.dice)
        else:
            goal, reward = f["goal"].astype(np.int64), np.concatenate([[0.], D.episode_fields(ep)["rewards"].numpy()])
        self.known.add(ep.key)
        self.games[uid] = dict(f, goal=goal, reward=reward, key=ep.key, own=ep.store != CORPUS)
        return w, uid

    def add(self, games, reads):
        """The motor's own games [(episode, facts)]: next in the queue, each of them once, then each again."""
        new = range(len(self.pools[0]), len(self.pools[0]) + len(games))
        for ep, facts in games:
            self.eps.append(ep), self.pools[0].append([len(self.eps) - 1])
            self.facts[ep.key] = facts
        self.queue[0] += [new[i] for _ in range(reads) for i in self.rng.permutation(len(new))]

    def next(self, steps):
        """data.gather's chunk, with teach (the command to imitate), known and shown (whether the teacher has noticed the thing, and sees it now), and whether the
        game is the motor's own."""
        for i, last in list(self.leave.items()):
            if self.at[i][1] >= last:                                    # its first game ends here (`spread`)
                self.cur[i], self.at[i] = self._pull(0), (0, 0)
                del self.leave[i]
        c = super().next(steps)
        c |= {k: np.full(c["ts"].shape, fill) for k, fill in (("teach", NONE), ("known", 0), ("shown", 0), ("own", 0))}
        for i, row in enumerate(c["world"]):
            for uid in np.unique(row[row >= 0]):
                on, f = row == uid, self.games[int(uid)]
                t = c["ts"][i, on]
                goal, u = f["goal"][t], np.minimum(t, len(f["teach"]) - 1)
                c["felt"][i, on, -3:], c["reward"][i, on] = f["colours"][goal], f["reward"][t]
                c["teach"][i, on] = np.where(t < len(f["teach"]), f["teach"][u, goal], NONE)
                c["known"][i, on], c["shown"][i, on], c["own"][i, on] = f["noticed"][u, goal], f["shown"][u, goal], f["own"]
        alive = {u for _, u in self.cur} | {r[1] for h in self.hist for r in h}
        self.games = {u: g for u, g in self.games.items() if u in alive}
        return c


def recorded(cfg, split):
    """The recorded games of a split, and their facts."""
    return D.load_split(cfg)[split], torch.load(OUT / "facts.pt")


def keep(rows, path):
    """Games just played (play.py's rows), saved as the corpus keeps its own, with their facts. After a crash a round is played again, and replaced."""
    path.mkdir(parents=True, exist_ok=True)
    torch.save({"episodes": [r["fields"] for r in rows]}, path / "games.pt")
    torch.save([r["facts"] for r in rows], path / "facts.pt")
    (path / "manifest.json").write_text(json.dumps({"shards": [{"file": "games.pt"}]}))


def kept(path):
    """-> their (episode, facts)."""
    return [(D.Episode(str(path), 0, i, len(f["teach"]), f"{path.name}:{i}"), f) for i, f in enumerate(torch.load(path / "facts.pt"))]


if __name__ == "__main__":
    facts()
