"""The corpus as training streams (saccade/design/CURRICULUM.md section 1).

A corpus is a store of episodes: manifest.json and memory-mapped shards (collect_support's format). A stream plays
episodes in order in consecutive chunks; a chunk carries the previous P frames of its stream as context only. Per
frame t (CURRICULUM section 1, alignment): the percept o_t arrives with the reward and termination of the transition
t-1 -> t (0 / False at an episode's first frame); a_t is the action taken at t (0 at an episode's last frame, which has
none: its output is never used, the next frame starts a new episode from the zero belief); prev_action = a_{t-1}
(-1 at a first frame: DreamerV3's reset, a zero action input).
"""
import functools, hashlib, json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GRID = 9


@dataclass(frozen=True)
class Episode:
    store: str                                                           # its corpus, relative to the repository
    shard: int
    slot: int
    T: int                                                               # actions; frames 0..T
    key: str = ""


@functools.cache
def manifest(store: str) -> dict:
    return json.loads((ROOT / store / "manifest.json").read_text())


@functools.cache
def shard(store: str, i: int) -> list:
    return torch.load(ROOT / store / manifest(store)["shards"][i]["file"], weights_only=False, mmap=True)["episodes"]


def episode_fields(ep: Episode) -> dict:
    return shard(ep.store, ep.shard)[ep.slot]


def load_split(cfg) -> dict:
    """train / monitor / dev / final episode lists in manifest order. Monitor = a fixed fraction of train episodes chosen
    by the sha256 of the episode id: the same for every run and seed (CURRICULUM, Budgets)."""
    store, frac = cfg["data"]["corpus"], cfg["data"]["monitor_fraction"]
    out = {"train": [], "monitor": [], "dev": [], "final": []}
    for sh in range(len(manifest(store)["shards"])):
        for slot, e in enumerate(shard(store, sh)):
            ep, split = Episode(store, sh, slot, len(e["actions_taken"]), e["episode_id"]), e["split"]
            if split == "train" and int(hashlib.sha256(ep.key.encode()).hexdigest(), 16) % 10_000 < frac * 10_000:
                split = "monitor"
            out[split].append(ep)
    return out


def fixation_prior(rng, shape) -> np.ndarray:
    """Window centres uniform over the 49 positions of a 3x3 window on the 9x9 screen, HUD included (STEP_SPEC 7)."""
    return rng.integers(1, GRID - 1, size=(*shape, 2))


@functools.cache
def _sensor(directory: str):
    """The S0 labels' player positions (TRAIN, monitor and DEV episodes) and each episode's first row."""
    rows, pos, n = {}, [], 0
    for name in ("s0_train_labels.npz", "s0_dev_labels.npz"):
        with np.load(ROOT / directory / name) as a:
            first = n + np.r_[0, np.cumsum(a["ep_T"] + 1)][:-1]
            rows.update({(int(s), int(l)): int(f) for s, l, f in zip(a["ep_shard"], a["ep_slot"], first)})
            pos.append(a["s_pos"].astype(np.int64))
            n += len(pos[-1])
    return rows, np.concatenate(pos)


def position(sensor: str, ep: Episode, ts) -> np.ndarray:
    """The place memory's motion sensor (AGENT.md decision 6): the integrated displacement of frames ts since the
    episode's first frame [len(ts), 2], from the S0 labels' positions (their differences only; 20261125_place_memory)."""
    rows, pos = _sensor(sensor)
    first = rows[ep.shard, ep.slot]
    return pos[first + np.asarray(ts)] - pos[first]


class Streams:
    """n episode streams. A finished episode is followed by the next one of a shared queue, reshuffled at each pass
    (no padding). A fixation is drawn once per emitted frame and kept with it, so a frame reused as context keeps
    the glimpse its memory was computed with. Deterministic given the seed and the call sequence. sensor: the motion
    sensor's labels (position)."""

    def __init__(self, episodes, n, prefix, seed, sensor):
        self.eps, self.prefix, self.sensor = episodes, prefix, sensor
        self.rng, self.queue, self.uid = np.random.default_rng(seed), [], 0
        self.cur = [self._pull() for _ in range(n)]
        self.t = [0] * n
        self.hist = [[] for _ in range(n)]                               # the last `prefix` emitted records

    def _pull(self):
        if not self.queue:
            self.queue = self.rng.permutation(len(self.eps)).tolist()
        self.uid += 1
        return self.queue.pop(), self.uid

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "queue": list(self.queue), "uid": self.uid, "cur": list(self.cur),
                "t": list(self.t), "hist": [list(h) for h in self.hist]}

    def load_state(self, s):
        self.rng.bit_generator.state = s["rng"]
        self.queue, self.uid, self.cur, self.t = list(s["queue"]), s["uid"], [tuple(c) for c in s["cur"]], list(s["t"])
        self.hist = [[tuple(r) for r in h] for h in s["hist"]]

    def next(self, steps: int) -> dict:
        """The next chunk of every stream: arrays [n, prefix + steps, ...] (gather)."""
        recs = []
        for i in range(len(self.cur)):
            new = []
            for _ in range(steps):
                (e, uid), t = self.cur[i], self.t[i]
                new.append((e, uid, t, *(int(x) for x in fixation_prior(self.rng, ()))))
                if t == self.eps[e].T:
                    self.cur[i], self.t[i] = self._pull(), 0
                else:
                    self.t[i] = t + 1
            pad = [None] * (self.prefix - len(self.hist[i]))
            recs.append(pad + self.hist[i] + new)
            self.hist[i] = (self.hist[i] + new)[-self.prefix:]
        return gather(self.eps, recs, self.sensor)


def gather(episodes, recs, sensor) -> dict:
    """Records (episode index, uid, t, fixation row, fixation col) or None (no frame) -> chunk arrays; ts = each frame's
    time in its episode, position = the motion sensor's (position). episode = the frame's life, world = the world it is
    lived in (-1: no frame), whose memory it can read: here every episode is its own world."""
    n, L = len(recs), len(recs[0])
    s = episode_fields(episodes[next(r for row in recs for r in row if r is not None)[0]])["observations"].shape[1]
    c = {"frames": np.zeros((n, L, s, s, 3), np.uint8), "action": np.zeros((n, L), np.int64),
         "prev_action": np.full((n, L), -1, np.int64), "reward": np.zeros((n, L), np.float32),
         "terminated": np.zeros((n, L), bool), "first": np.zeros((n, L), bool), "episode": np.zeros((n, L), np.int64),
         "valid": np.zeros((n, L), bool), "fixation": np.ones((n, L, 2), np.int64),
         "ts": np.zeros((n, L), np.int64), "world": np.full((n, L), -1, np.int64), "position": np.zeros((n, L, 2), np.int64)}
    for i, row in enumerate(recs):
        j = 0
        while j < L:
            if row[j] is None:
                j += 1
                continue
            e, uid, t0 = row[j][:3]
            k = j
            while k + 1 < L and row[k + 1] is not None and row[k + 1][1] == uid:
                k += 1
            ts = np.array([r[2] for r in row[j:k + 1]])
            ep = episodes[e]
            f = episode_fields(ep)
            acts, rew, term = (f[x].numpy() for x in ("actions_taken", "rewards", "terminated"))
            c["frames"][i, j:k + 1] = f["observations"][ts[0]:ts[-1] + 1].numpy()
            c["action"][i, j:k + 1] = np.where(ts < ep.T, acts[np.minimum(ts, ep.T - 1)], 0)
            has_prev = ts > 0
            c["prev_action"][i, j:k + 1] = np.where(has_prev, acts[np.maximum(ts - 1, 0)], -1)
            c["reward"][i, j:k + 1] = np.where(has_prev, rew[np.maximum(ts - 1, 0)], 0.0)
            c["terminated"][i, j:k + 1] = has_prev & term[np.maximum(ts - 1, 0)]
            c["first"][i, j:k + 1] = ts == 0
            c["episode"][i, j:k + 1] = c["world"][i, j:k + 1] = uid
            c["valid"][i, j:k + 1] = True
            c["fixation"][i, j:k + 1] = [r[3:5] for r in row[j:k + 1]]
            c["ts"][i, j:k + 1] = ts
            c["position"][i, j:k + 1] = position(sensor, ep, ts)
            j = k + 1
    return c


def select(chunk: dict, rows) -> dict:
    return {k: v[rows] for k, v in chunk.items()}
