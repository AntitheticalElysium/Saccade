"""Pre-fit inventory. No model behavior. Total disjoint-location strip chains."""

from pathlib import Path
from collections import defaultdict
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent


def worlds(mode):
    if mode in ("dev", "train"):
        d = np.load(Path("artifacts/eda/s0") / f"s0_{mode}_labels.npz")
        pos = d["s_pos"].astype(int)
        views = d["s_view"]
        for k in ("arrows", "cows", "skeletons", "zombies"):
            delta = d["s_" + k + "_p"].astype(int) - pos[:, None]
            a, b = np.where((abs(delta) <= [3, 4]).all(-1) & d["s_" + k + "_m"])
            views[a, delta[a, b, 0] + 3, delta[a, b, 1] + 4] |= 32
        rows = np.r_[0, np.cumsum(d["ep_T"] + 1)]
        for j, (a, b) in enumerate(zip(rows, rows[1:])):
            yield j, pos[a:b], views[a:b], np.zeros(b - a, int)
    else:
        for i in range(4):
            f = f"{mode}_{i}_{int(mode == 'yield')}_1.npz"
            tr = np.load(P / "20261217_memory_design_review" / "run" / f)
            pos = tr["pos"].astype(int)
            life = np.r_[np.zeros((1, 128), int), tr["dead"][:-1].cumsum(0)]
            v = np.load(P / "20261217_revision_design" / "run" / f)["packed"]
            for j in range(128):
                yield i * 128 + j, pos[:, j], v[j].reshape(-1, 7, 9), life[:, j]


def candidates(p):
    by = defaultdict(list)
    for t, (x, y) in enumerate(p.tolist()):
        by[x, y].append(t)
    for (x, y), left in by.items():
        for r in [-1, 1]:
            if (x, y + 6 * r) not in by:
                continue
            right = by[x, y + 6 * r]
            b = next((v for v in right if v >= left[0] + 5), None)
            if b is None:
                continue
            # For full in-view A and no part of B, center at y-3*r (A is at avatar).
            q = next((v for v in by.get((x, y - 3 * r), []) if v >= b + 9), None)
            after = next((v for v in right if q is not None and v > q), None)
            yield x, y, r, left[0], b, q, after, np.array(right)


def measure(mode):
    counts = []
    for e, p, v, life in worlds(mode):
        n = np.zeros(9, int)
        for x, y, r, a, b, q, last, trail in candidates(p):
            n[0] += 1
            prior = slice(0, 3) if r == 1 else slice(6, 9)
            far = slice(6, 9) if r == 1 else slice(0, 3)
            mid = v[a, :, far]
            if q is not None:
                n[1] += 1
            if last is not None:
                n[2] += 1
                n[3] += life[q] != life[b]
            if len(trail) < 2:
                continue
            # Find updates at earlier anchor with unchanged B, changed at least one clear C.
            zz = trail[trail >= b + 5]
            if not len(zz):
                continue
            same = np.all(v[zz, :, prior] == v[b, :, prior], (1, 2))
            prior_c = v[b, :, far]
            curr_c = v[zz, :, far]
            changed = np.any(
                (curr_c != prior_c) & (curr_c < 32) & (prior_c < 32) & (prior_c > 1) & (curr_c > 1), (1, 2)
            )
            k = np.flatnonzero(same & changed)
            if len(k) == 0:
                continue
            n[4] += 1
            upd = zz[k[0]]
            if np.all(v[b, :, prior] == mid):
                n[5] += 1
            if np.min((p[b : upd + 1, 1] - y) * r) < 3:
                continue
            n[6] += 1
            if q is not None and q > upd + 8:
                n[7] += 1
                if last is not None:
                    n[8] += 1
        counts.append(n)
    d = np.array(counts)
    print(mode, len(d), d.sum(0), (d > 0).sum(0), flush=True)
    return dict(n=len(d), counts=d.sum(0).tolist(), worlds=(d > 0).sum(0).tolist())


if __name__ == "__main__":
    data = {k: measure(k) for k in ["train", "dev", "origin", "yield"]}
    (ROOT / "support.json").write_text(json.dumps(data, indent=2) + "\n")
