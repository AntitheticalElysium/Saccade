"""Which walks the control training (20261229_motor_diagnosis/watch_only.py) reads, what each is asked, and how far: its own streams, run without their pictures. -> OUT/visits.npz

    PYTHONPATH=../20261224_maze_motor:../20261222_maze_3d python -P reading_order.py        # a minute, no GPU
"""
import os
from pathlib import Path

import numpy as np
import torch
import yaml

import lessons as L

OUT = Path.home() / ".cache/saccade_runs/20261229_eight_commands"
ROOT = Path(__file__).resolve().parents[3]


def bare(episodes, recs, sensor):
    """data.gather, but for what a frame holds: only which frame it is."""
    shape = len(recs), len(recs[0])
    c = dict(ts=np.zeros(shape, np.int64), world=np.full(shape, -1, np.int64), felt=np.zeros((*shape, 6), np.float32), reward=np.zeros(shape, np.float32))
    for i, row in enumerate(recs):
        for j, r in enumerate(row):
            if r is not None:
                c["world"][i, j], c["ts"][i, j] = r[1:3]
    return c


def streams(cfg, recorded, facts, make=L.Lessons, P=8, seed=0):
    """train.py's two sets of streams, as they begin."""
    n, own = cfg["lessons"]["streams"], round(cfg["lessons"]["streams"] * cfg["lessons"]["own_share"])
    return [make(recorded, facts, n, P, seed + 7919 * i, spread=(0.25, 0.75)[i]) for i, n in enumerate((n - own, own))]


def main():
    cfg = yaml.safe_load((ROOT / "artifacts/experiments/20261224_maze_motor/motor.yaml").read_text())
    world = torch.load(ROOT / cfg["world"]["checkpoint"], map_location="cpu", weights_only=False, mmap=True)["cfg"]
    assert world["data"]["context_prefix"] == 8
    recorded, facts = L.recorded(world, "train")
    L.D.gather, seen = bare, {}

    class Lessons(L.Lessons):
        def _pull(self, k):
            w, uid = super()._pull(k)
            seen[id(self), uid] = [self.games[uid]["key"], self.games[uid]["goal"][:1000].astype(np.uint8), -1]
            return w, uid

    sets = streams(cfg, recorded, facts, Lessons)
    for u in range(1, cfg["optimizer"]["updates"] + 1):
        for q in sets:
            c = q.next(cfg["lessons"]["steps"])
            for uid in np.unique(c["world"][:, 8:]).tolist():
                seen[id(q), uid][2] = max(seen[id(q), uid][2], int(c["ts"][:, 8:][c["world"][:, 8:] == uid].max()))
        if u % cfg["own_games"]["every"] == 0:
            sets[1].add([], cfg["own_games"]["reads"])                   # (as watch_only.py: nothing joins)
    rows = [(i, uid, *seen[id(q), uid]) for i, q in enumerate(sets) for uid in sorted(u for s, u in seen if s == id(q)) if seen[id(q), uid][2] >= 0]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "visits.npz", set=[r[0] for r in rows], uid=[r[1] for r in rows], key=[r[2] for r in rows], goal=np.stack([r[3] for r in rows]), last=[r[4] for r in rows])
    print(len(rows), "readings of", len({r[2] for r in rows}), "walks;", sum(min(r[4] + 1, 1000) for r in rows), "lessons")


if __name__ == "__main__":
    main()
