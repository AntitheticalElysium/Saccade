"""Does Craftax ask Mamba for one past event? An achievement pays once a life. `Did this already happen?` could be answered by a sum over the past; `did it
happen since I was reborn?` can't: earlier lives in the same world are matches that mislead. We count both kinds in the persistent corpus, from its labels.

    python -P lives.py      # from this folder -> lives.txt
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

STORE = Path(__file__).resolve().parents[2] / "craftax_persistent_v1"
NAMES = "drink eat wake sapling wood stone coal iron diamond".split()


def batch(path):
    z, rows = dict(np.load(path)), []
    split = SPLIT[int(path.stem[-6:])]
    s0 = np.r_[0, np.cumsum(z["ep_T"] + 1)]
    past = {}
    clock = {}
    for e in range(len(z["ep_T"])):
        w, T, s = int(z["ep_world"][e]), int(z["ep_T"][e]), slice(s0[e], s0[e + 1])
        body, inv, sleep = z["s_body"][s], z["s_inv"][s], z["s_sleep"][s]
        new = [np.diff(body[:, 2]) > 0, np.diff(body[:, 1]) > 0, sleep[:-1] & ~sleep[1:]]
        new += [np.diff(inv[:, i]) > 0 for i in ITEMS]
        begin = clock.get(w, 0)
        for k, on in enumerate(new):
            t = np.flatnonzero(on)
            for i, u in enumerate(t):
                rows.append((split, k, int(z["ep_life"][e]), u - t[0] if i else -1, begin + u - past[w, k] if (w, k) in past else -1, begin + u))
        for k, on in enumerate(new):
            if on.any():
                past[w, k] = begin + np.flatnonzero(on)[-1]
        clock[w] = begin + T
    return rows


SPLIT = [{"train": 0, "monitor": 1, "dev": 2, "final": 3}[s["split"]] for s in json.loads((STORE / "manifest.json").read_text())["shards"]]
ITEMS = [2, 0, 1, 3, 4, 5]                                              # craftax_classic Inventory: wood, stone, coal, iron, diamond, sapling, ...
if __name__ == "__main__":
    from craftax.craftax_classic.envs.craftax_state import Inventory
    fields = list(Inventory.__dataclass_fields__)
    ITEMS[:] = [fields.index(n) for n in ("sapling", "wood", "stone", "coal", "iron", "diamond")]
    with ProcessPoolExecutor(6) as pool:
        r = np.concatenate([np.array(x) for x in pool.map(batch, sorted((STORE / "labels").glob("batch-*.npz")))])
    out = [f"{'what':8s} | training: {'repeat, first paid >64 steps ago':>34s} {'of these in a later life':>26s} {'new this life, an earlier life had it':>38s} {'new in this world':>18s}  | held out (dev): the same four"]
    tot = np.zeros((2, 4), int)
    for k, n in enumerate(NAMES):
        cells = []
        for a, sp in enumerate((0, 2)):
            q = r[(r[:, 0] == sp) & (r[:, 1] == k)]
            old = q[:, 3] > 64
            c = [old.sum(), (old & (q[:, 2] > 0)).sum(), ((q[:, 3] < 0) & (q[:, 4] >= 0)).sum(), ((q[:, 3] < 0) & (q[:, 4] < 0)).sum()]
            tot[a] += c
            cells.append([int(x) for x in c])
        out.append(f"{n:8s} | {cells[0][0]:44d} {cells[0][1]:26d} {cells[0][2]:38d} {cells[0][3]:18d}  | {cells[1]}")
    out.append(f"{'all':8s} | {tot[0][0]:44d} {tot[0][1]:26d} {tot[0][2]:38d} {tot[0][3]:18d}  | {tot[1].tolist()}")
    print("\n".join(out)), Path("lives.txt").write_text("\n".join(out) + "\n")
