"""What the motor watches: the world's own games, in the order in which AP1.6 left them, each asked again for something else; and its own games, once it has played some (play.py).

Asked again, because the recorded players knew the maze, and the way they went gave away what they were asked: a motor with no memory was right in 55% of the lessons that need one
(20261225_free_questions). The thing asked for is drawn at random; when the game's own player happens to touch it, that is a reward, and another is drawn: the official rule. It is the same walk under
another instruction, and the world and its eye live it as such.

The lesson, at every moment: the next command of a teacher who knows no more than what the camera has shown since the start of the maze (20261224_maze_teacher). His next command only: what he would do
later depends on his having done that one. -1: no lesson, because he was lost himself, or the game is over.
"""
from pathlib import Path

from aw16 import D, np, torch
from saccade.watch import MAZE_LOST as LOST, asked, facts


class Lessons(D.Streams):
    """data.Streams, chunk for chunk, with `teach` [n, L]. Each maze is a world of one life, so a world's number is its episode's."""

    def __init__(self, episodes, n, prefix, seed, sensor, corpora=None):
        self.seed, self.recorded, self.own, self.rounds = seed, len(episodes), {}, []
        self.anew()
        super().__init__(list(episodes), n, prefix, seed, sensor, corpora)

    def anew(self):
        """No game yet, and its own dice: those of the world's order and looks are left alone."""
        self.dice, self.visits, self.lived, self.leave = np.random.default_rng([self.seed, 16]), {}, set(), {}

    def known(self, w):
        """What the teacher says of game w for each thing, the things' colours, and what its player touched."""
        ep = self.eps[w]
        return self.own[w] if w >= self.recorded else {k: v.numpy() for k, v in facts()[ep.key].items()}

    def _pull(self, k):
        if not self.queue[k]:                                            # the recorded games once more, in a new order (its own were read as soon as they were there)
            self.queue[k] = self.rng.permutation(self.recorded).tolist()
        w, uid = super()._pull(k)
        f = self.known(w)
        if w < self.recorded or w in self.lived:
            things = int((f["teach"] < LOST).any(0).sum())
            goal, reward = asked(f["touched"], things, self.dice.integers(things), self.dice)
        else:                                                            # its own game, the first time: under the instruction it was played for
            goal, reward = f["goal"].astype(np.int64), np.r_[np.float32(0), D.episode_fields(self.eps[w])["rewards"].numpy()]
            self.lived.add(w)
        self.visits[uid] = w, goal, reward
        return w, uid

    def next(self, steps):
        for i, (uid, last) in list(self.leave.items()):                  # its first game ends here (load_state)
            if self.cur[i][1] == uid and self.at[i][1] >= last:
                self.cur[i], self.at[i] = self._pull(self.pool[i]), (0, 0)
            if self.cur[i][1] != uid:
                del self.leave[i]
        c = super().next(steps)
        c["teach"] = np.full(c["ts"].shape, -1)
        for i, row in enumerate(c["world"]):
            for uid in np.unique(row[row >= 0]).tolist():
                if uid not in self.visits:                               # AP1.6's last game, still in the context of the first lessons: as it was
                    continue
                on, (w, goal, reward) = row == uid, self.visits[uid]
                f, t = self.known(w), c["ts"][i, on]
                T, thing = len(f["teach"]), goal[t]
                said = np.where(t < T, f["teach"][np.minimum(t, T - 1), thing], LOST).astype(np.int64)
                c["felt"][i, on, -3:], c["reward"][i, on], c["teach"][i, on] = f["colours"][thing], reward[t], np.where(said < LOST, said, -1)
        alive = {uid for _, uid in self.cur} | {r[1] for h in self.hist for r in h}
        self.visits = {u: v for u, v in self.visits.items() if u in alive}
        return c

    # ---- its own games

    def register(self, folder):
        """A round of its own games (play.py), known from now on. -> their numbers."""
        new = []
        for i, f in enumerate(torch.load(Path(folder) / "facts.pt")):
            new.append(len(self.eps))
            self.own[new[-1]] = {k: v.numpy() for k, v in f.items()}
            self.eps.append(D.Episode(str(folder), 0, i, len(f["teach"]), f"{Path(folder).name}:{i}")), self.pools[0].append([new[-1]])
        self.rounds.append(str(folder))
        return new

    def join(self, folder, reads):
        """... and next in the queue: each of them once, as it was lived, then each again, asked for something else."""
        new = self.register(folder)
        self.queue[0] += [new[i] for _ in range(reads) for i in self.rng.permutation(len(new))]

    # ---- its state

    def state(self):
        return {**super().state(), "dice": self.dice.bit_generator.state, "visits": dict(self.visits), "lived": set(self.lived), "leave": dict(self.leave), "rounds": list(self.rounds)}

    def load_state(self, s):
        """Its own state; or AP1.6's, whose order goes on. Then every stream leaves the game that AP1.6 was in, and its next one after another share of its length: recorded games all last 1,000 steps, and
        streams that begin together stay together (exploring was 83% of one batch's lessons, and 6% of another's: 20261224_maze_motor)."""
        for folder in s.get("rounds", ())[len(self.rounds):]:
            self.register(folder)
        super().load_state(s)
        self.anew()
        if "visits" in s:
            self.visits, self.lived, self.leave = dict(s["visits"]), set(s["lived"]), dict(s["leave"])
            self.dice.bit_generator.state = s["dice"]
        else:
            n = len(self.cur)
            self.cur, self.at = [self._pull(k) for k in self.pool], [(0, 0)] * n
            self.leave = {i: (uid, round((i + .5) / n * self.eps[w].T)) for i, (w, uid) in enumerate(self.cur)}
