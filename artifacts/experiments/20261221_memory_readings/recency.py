"""Does the outcome stream of a persistent world reward recency? Data only, no model. For every later-life step, the
next outcome (reward on a 0.1 grid, death separate) is predicted from the world's earlier outcomes in the same coarse
situation (light bin x asleep), visible after the memory's five-step delay, weighted by exp(-age / tau). If no finite tau
beats tau = infinity, the outcome job has no use for forgetting in this corpus. Law-study corpus, batches 28-40."""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
TAUS = [25, 100, 400, 1600, 6400, np.inf]
DELAY, ALPHA = 5, 0.05


def world_streams():
    for g in range(28, 41):
        m, b = np.load(DATA / f"meta{g}.npz"), json.load(open(DATA / f"batch{g}.json"))
        ok = m["valid"] & ~m["first"]
        a, t = np.where(ok)
        sh = lambda x: x.reshape(24, -1)
        r, d, life = sh(m["reward"][a, t]), sh(m["done"][a, t]), sh(m["life"][a, t])
        light, sleep = sh(m["light"][a, t - 1]), sh(m["sleeping"][a, t - 1])
        cat = np.where(d, 0, 1 + np.clip(np.round(r * 10), -10, 11).astype(int) + 10)        # 0 = death, else reward grid
        strat = np.minimum((light * 3).astype(int), 2) * 2 + sleep.astype(int)               # 3 light bins x asleep
        yield g, cat, strat, life, np.array([bool(x) for x in b["rules"]])


def score(cat, strat, life, tau):
    W, T = cat.shape
    C, S = 23, 6
    counts = np.zeros((W, S, C))
    keep = 1.0 if np.isinf(tau) else np.exp(-1.0 / tau)
    later = life > life.min(1, keepdims=True)
    loss = np.zeros((W, T))
    w = np.arange(W)
    for i in range(T):
        if i >= DELAY:
            j = i - DELAY
            counts *= keep
            counts[w, strat[:, j], cat[:, j]] += 1.0
        c = counts[w, strat[:, i]] + ALPHA
        loss[:, i] = -np.log(c[w, cat[:, i]] / c.sum(-1))
    return loss, later


res = {"tau": [str(t) for t in TAUS], "worlds": 0}
acc = {k: {str(t): [] for t in TAUS} for k in ("standard", "varied")}
for g, cat, strat, life, varied in world_streams():
    for tau in TAUS:
        loss, later = score(cat, strat, life, tau)
        for k, sel in (("standard", ~varied), ("varied", varied)):
            acc[k][str(tau)].append((loss[sel][later[sel]].sum(), later[sel].sum()))
    res["worlds"] += len(varied)
for k in acc:
    res[k] = {t: float(sum(a for a, _ in v) / sum(n for _, n in v)) for t, v in acc[k].items()}
(HERE / "recency.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
