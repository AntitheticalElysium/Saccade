"""The corpus as training streams (saccade/design/WORLD.md, Training).

A corpus is a store of episodes: manifest.json and memory-mapped shards (collect_support's format). An episode is one life; a
world holds one or several, in order. A stream plays the worlds of one corpus, life after life, in consecutive chunks; a chunk
carries the previous P frames of its stream as context only. Per frame t: the percept o_t arrives with the reward and termination of the transition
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
LIVES = 4096                                                             # life ids per world visit (gather)


@dataclass(frozen=True)
class Episode:
    store: str                                                           # its corpus, relative to the repository
    shard: int
    slot: int
    T: int                                                               # actions; frames 0..T
    key: str = ""
    world: str = ""                                                      # the world it is lived in ("": its own)
    life: int = 0                                                        # its place among that world's lives


@functools.cache
def manifest(store: str) -> dict:
    return json.loads((ROOT / store / "manifest.json").read_text())


@functools.cache
def shard(store: str, i: int) -> list:
    return torch.load(ROOT / store / manifest(store)["shards"][i]["file"], weights_only=False, mmap=True)["episodes"]


def episode_fields(ep: Episode) -> dict:
    return shard(ep.store, ep.shard)[ep.slot]


def load_split(cfg) -> dict:
    """train / monitor / dev / final episode lists, corpus by corpus in manifest order. A corpus of several lives per world
    names its monitor worlds; in one of single lives, a fixed fraction of the train episodes, chosen by the sha256 of the
    episode id: the same for every run and seed."""
    out = {"train": [], "monitor": [], "dev": [], "final": []}
    for store in (c["store"] for c in cfg["data"]["corpora"]):
        for sh in range(len(manifest(store)["shards"])):
            for slot, e in enumerate(shard(store, sh)):
                split, world = e["split"], str(e.get("world", ""))
                ep = Episode(store, sh, slot, len(e["actions_taken"]), e["episode_id"], world, e.get("life", 0))
                draw = int(hashlib.sha256(ep.key.encode()).hexdigest(), 16) % 10_000
                if split == "train" and not world and draw < cfg["data"]["monitor_fraction"] * 10_000:
                    split = "monitor"
                out[split].append(ep)
    return out


def worlds(episodes) -> list:
    """The episodes' indices, world by world, each world's lives in order."""
    out = {}
    for i, ep in enumerate(episodes):
        out.setdefault((ep.store, ep.world or i), []).append(i)
    return list(out.values())


@functools.cache
def _annotations(path) -> dict:
    """A label file's lives: {(shard, slot): which commands were drawn at random, and which were given asleep [T]}."""
    with np.load(ROOT / path) as z:
        at, random, asleep = np.r_[0, np.cumsum(z["ep_T"])], z["t_exogenous"].astype(bool), z["s_sleep"].astype(bool)
        return {(int(g), int(k)): (random[a:b], asleep[a + i:b + i]) for i, (g, k, a, b) in enumerate(zip(z["ep_shard"], z["ep_slot"], at[:-1], at[1:]))}


def own(ep: Episode) -> np.ndarray:
    """[T] bool: the commands that a life's player chose, which AW1 imitates: neither those that its collector drew at random, nor those given asleep, which the game ignores
    (Codex, 20261226_motor_and_eye/awake.py). The corpus's annotations; nothing else of the simulator is read."""
    single = f"artifacts/eda/s0/s0_{'dev' if episode_fields(ep)['split'] == 'dev' else 'train'}_labels.npz"
    random, asleep = _annotations(f"{ep.store}/labels/batch-{ep.shard:06d}.npz" if ep.world else single)[ep.shard, ep.slot]
    return ~random & ~asleep


def fixation_prior(rng, shape) -> np.ndarray:
    """Window centres uniform over the 49 positions of a 3x3 window on the 9x9 screen, HUD included."""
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
    """The place memory's motion sensor (AGENT.md decision 6): the integrated displacement of frames ts since the world's
    first frame [len(ts), 2]: the corpus's own where it records one (every life starts at home, 20261222_persistent_corpus),
    else from the S0 labels' positions (their differences only; 20261125_place_memory)."""
    if "position" in episode_fields(ep):
        return episode_fields(ep)["position"].numpy()[np.asarray(ts)]
    rows, pos = _sensor(sensor)
    first = rows[ep.shard, ep.slot]
    return pos[first + np.asarray(ts)] - pos[first]


class Streams:
    """n streams of worlds. A finished life is followed by its world's next one, a finished world by the next one of its
    corpus's queue, reshuffled at each pass (no padding). corpora: the configuration's, each with its share of the streams,
    interleaved so that a microbatch holds them all (None: every episode in one queue). A fixation is drawn once per
    emitted frame and kept with it, so a frame reused as context keeps the glimpse its memory was computed with.
    Deterministic given the seed and the call sequence. sensor: the motion sensor's labels (position). lessons: with the
    command to imitate at each frame (gather's `teach`); the chunks are the same."""

    def __init__(self, episodes, n, prefix, seed, sensor, corpora=None, lessons=False):
        self.eps, self.prefix, self.sensor, self.lessons = episodes, prefix, sensor, lessons
        every = worlds(episodes)
        self.pools = [every] if corpora is None else [[w for w in every if episodes[w[0]].store == c["store"]] for c in corpora]
        shares, self.pool = [1.] if corpora is None else [c["share"] for c in corpora], []
        for i in range(n):                                               # the corpus furthest below its share
            self.pool.append(max(range(len(shares)), key=lambda k: shares[k] * (i + 1) - self.pool.count(k)))
        self.rng, self.queue, self.uid = np.random.default_rng(seed), [[] for _ in self.pools], 0
        self.cur = [self._pull(k) for k in self.pool]                    # (world, its uid)
        self.at = [(0, 0)] * n                                           # (life, frame)
        self.hist = [[] for _ in range(n)]                               # the last `prefix` emitted records

    def _pull(self, k):
        if not self.queue[k]:
            self.queue[k] = self.rng.permutation(len(self.pools[k])).tolist()
        self.uid += 1
        return self.queue[k].pop(), self.uid

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "queue": [list(q) for q in self.queue], "uid": self.uid,
                "cur": list(self.cur), "at": list(self.at), "hist": [list(h) for h in self.hist]}

    def load_state(self, s):
        self.rng.bit_generator.state = s["rng"]
        self.queue, self.uid = [list(q) for q in s["queue"]], s["uid"]
        self.cur, self.at = ([tuple(c) for c in s[k]] for k in ("cur", "at"))
        self.hist = [[tuple(r) for r in h] for h in s["hist"]]

    def next(self, steps: int) -> dict:
        """The next chunk of every stream: arrays [n, prefix + steps, ...] (gather)."""
        recs = []
        for i in range(len(self.cur)):
            new = []
            for _ in range(steps):
                (w, uid), (life, t) = self.cur[i], self.at[i]
                lives = self.pools[self.pool[i]][w]
                new.append((lives[life], uid, t, *(int(x) for x in fixation_prior(self.rng, ()))))
                if t < self.eps[lives[life]].T:
                    self.at[i] = life, t + 1
                elif life + 1 < len(lives):
                    self.at[i] = life + 1, 0
                else:
                    self.cur[i], self.at[i] = self._pull(self.pool[i]), (0, 0)
            pad = [None] * (self.prefix - len(self.hist[i]))
            recs.append(pad + self.hist[i] + new)
            self.hist[i] = (self.hist[i] + new)[-self.prefix:]
        return gather(self.eps, recs, self.sensor, self.lessons)


def gather(episodes, recs, sensor, lessons=False) -> dict:
    """Records (episode index, uid, t, fixation row, fixation col) or None (no frame) -> chunk arrays; ts = each frame's
    time in its life, position = the motion sensor's (position). world = uid, this visit of a world, whose memory the frame
    can read (-1: no frame); episode = the frame's life in it. lessons: also teach, the command given at the frame where its
    player chose it (own), else -1."""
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
            while k + 1 < L and row[k + 1] is not None and row[k + 1][:2] == (e, uid):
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
            c["world"][i, j:k + 1], c["episode"][i, j:k + 1] = uid, uid * LIVES + ep.life
            c["valid"][i, j:k + 1] = True
            c["fixation"][i, j:k + 1] = [r[3:5] for r in row[j:k + 1]]
            c["ts"][i, j:k + 1] = ts
            c["position"][i, j:k + 1] = position(sensor, ep, ts)
            if lessons:
                c.setdefault("teach", np.full((n, L), -1, np.int64))[i, j:k + 1] = np.where((ts < ep.T) & own(ep)[np.minimum(ts, ep.T - 1)], c["action"][i, j:k + 1], -1)
            j = k + 1
    return c


def select(chunk: dict, rows) -> dict:
    return {k: v[rows] for k, v in chunk.items()}
