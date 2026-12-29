"""The control training (20261229_motor_diagnosis/watch_only.py: recorded walks only) with one thing changed: each lesson is the teacher's next eight commands, not one (plans.py).

    ./run.sh train [--updates N]        # -> ~/.cache/saccade_runs/20261229_motor_diagnosis/eight_commands/ckpt.pt, log.jsonl, ahead.jsonl
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import watch_only as W                                                   # December's train.py, its own games thrown away
from motor import STEPS

T, L, NONE = W.T, W.T.L, W.T.L.NONE
RUNS = Path.home() / ".cache/saccade_runs"
PLANS, OUT = RUNS / "20261229_eight_commands", RUNS / "20261229_motor_diagnosis"


class Lessons(L.Lessons):
    """The same streams, walk by walk and frame by frame, with the teacher's plan at each frame. The plans were made for a training that nothing interrupts (reading_order.py)."""

    def __init__(self, episodes, facts, n, prefix, seed, again=True, spread=None):
        self.plans, self.numbers, self.visits = {}, None, None
        if spread is not None:                                           # (the exam's streams have none: only the next command is examined)
            self.visits = dict(np.load(PLANS / "visits.npz"))
            self.numbers = {int(u): k for k, (s, u) in enumerate(zip(self.visits["set"], self.visits["uid"])) if s * 7919 == seed}
            assert self.numbers, "no plans for these streams: a training that has been interrupted can't go on"
        super().__init__(episodes, facts, n, prefix, seed, again, spread)

    def _pull(self, k):
        w, uid = super()._pull(k)
        if self.numbers and uid in self.numbers:
            i, f = self.numbers[uid], self.games[uid]
            assert self.visits["key"][i] == f["key"] and np.array_equal(self.visits["goal"][i], f["goal"][:1000]), "another walk, or another request"
            self.plans[uid] = np.load(PLANS / f"plans/{i:04d}.npy")
        return w, uid

    def next(self, steps):
        c = super().next(steps)
        c["plan"] = np.full((*c["ts"].shape, STEPS), NONE)
        if self.numbers:
            for i, row in enumerate(c["world"]):
                for uid in np.unique(row[row >= 0]).tolist():
                    on, p = row == uid, self.plans[uid]
                    t = c["ts"][i, on]
                    c["plan"][i, on] = np.where((t < len(p))[:, None], p[np.minimum(t, len(p) - 1)], NONE)
            assert np.array_equal(c["plan"][..., 0], c["teach"]), "the first command of a plan is the lesson of December"
            self.plans = {u: p for u, p in self.plans.items() if u in self.games}
        return c


class Course(T.Course):
    """T.Course, whose loss is the mean over all the commands that a plan holds: each distance counts alike (Eq. 9)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.updates, self.tally = 0, np.zeros((3, STEPS))

    def __call__(self, motor, learn=True):
        P, chunks, out = self.world.P, [q.next(self.steps) for q in self.sets], []
        c = T.tensors({k: np.concatenate([q[k] for q in chunks]) for k in chunks[0]})
        labels = int((c["plan"][:, P:] < NONE).sum())
        for a, few, seen, store in self.world.lessons(c, self.state, self.at_once):
            with torch.set_grad_enabled(learn):
                logits, guess, self.past[a] = motor(seen, store, T.goals(self.world, few, self.cfg["motor"]["goal_depths"]), self.past.get(a))
                teach, plan, said = few["teach"][:, P:], few["plan"][:, P:], torch.cat([logits[:, :, None], motor.ahead], 2)                 # [B, S, 8, commands]
                loss = F.cross_entropy(logits.flatten(0, 1), teach.flatten(), ignore_index=NONE, reduction="none")
                if learn:
                    each = F.cross_entropy(said.flatten(0, 2), plan.flatten(), ignore_index=NONE, reduction="none").view_as(plan)
                    (each.sum() / max(labels, 1)).backward()
                    n = plan < NONE
                    self.tally += torch.stack([x.flatten(0, 1).sum(0) for x in (n, (said.argmax(-1) == plan) & n, each.detach())]).cpu().numpy()
            out.append((loss.detach().view_as(teach), logits.argmax(-1) == teach, guess.argmax(-1) == teach))
        look = iter(c["fixation"][:, -P:].tolist())
        for q in self.sets:                                              # the frames kept as context keep their looks
            q.hist = [[(*r[:3], *xy) for r, xy in zip(h, next(look), strict=True)] for h in q.hist]
        if learn:
            self.updates += 1
            if self.updates % 25 == 0:
                n, right, nats = self.tally
                with (OUT / f"{NAME}/ahead.jsonl").open("a") as f:
                    f.write(json.dumps(dict(update=self.updates, right=(right / n).round(4).tolist(), nats=(nats / n).round(4).tolist(), labels=int(n.sum()))) + "\n")
                self.tally[:] = 0
        return [torch.cat(q) for q in zip(*out)], {k: v[:, P:] for k, v in c.items() if k in ("teach", "known", "shown", "own")}


NAME = "eight_commands"
T.L.Lessons, T.Course = Lessons, Course

if __name__ == "__main__":
    sys.argv[1:1] = [NAME, "0", "--out", str(OUT)]
    T.main()
