"""Will World-T3's memory fit AP1? Part 1, the data at its granularity (CPU, no model).

World-T3 writes one key-value pair per generated block as the block leaves the recent window, keyed by its camera
pose; it reads the memory at the target block's pose. Our generation unit is one frame and the view only translates,
so a frame's pose is the player position: a stored view is the frame evicted from the recent window (W = 8, the
native temporal reach; W = 2, the guaranteed recent frames). The same counts for the nine view-aligned blocks of the
granularity test (rows 0-1, 2-3, 4-6 x thirds of the columns), keyed by their world placement and shape.
For every frame that needs the memory (some visible cell seen before but not in the last W frames):
- is the frame's exact pose already stored (what a pose-keyed read can return as is)?
- the best single stored view's coverage of the frame's archived cells (what a view memory could supply if the
  reader learned to align a shifted view), and the gap to the nearest stored pose;
- the number of stored keys at that moment (the patterns the fixed-size state must hold);
- for blocks, the share of archived cells whose own block placement is already stored.
    JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python artifacts/experiments/20261128_memory_fit/views.py
"""
import json, time
from collections import Counter
from pathlib import Path
import numpy as np

import importlib
P1 = importlib.import_module("artifacts.experiments.20261128_memory_fit.places")
HERE = Path(__file__).resolve().parent
KR, KC, SIZE, WINDOWS, NH = P1.KR, P1.KC, P1.SIZE, (2, 8), P1.NH
ROWS, COLS = np.arange(63) // 9, np.arange(63) % 9
BAND = np.where(ROWS < 2, 0, np.where(ROWS < 4, 1, 2))
BLOCK = (COLS // 3) * 3 + BAND                                       # the granularity test's nine map blocks
ANCHOR = {b: (int(KR[BLOCK == b].min()), int(KC[BLOCK == b].min())) for b in range(9)}
SHAPE = {b: 1 if (BLOCK == b).sum() == 9 else 0 for b in range(9)}   # 3x3 or 2x3


def episode(pos, w):
    last = np.full((SIZE, SIZE), -1, np.int64)
    stored_pose, stored_block = {}, set()
    out = []
    for t in range(len(pos)):
        if t - w - 1 >= 0:                                              # frame t-w-1 leaves the recent window now
            q = (int(pos[t - w - 1, 0]), int(pos[t - w - 1, 1]))
            stored_pose[q] = t - w - 1
            for b in range(9):
                stored_block.add((SHAPE[b], q[0] + ANCHOR[b][0], q[1] + ANCHOR[b][1]))
        r, c = pos[t, 0] + KR, pos[t, 1] + KC
        inb = (r >= 0) & (r < SIZE) & (c >= 0) & (c < SIZE)
        prev = np.where(inb, last[r.clip(0, SIZE - 1), c.clip(0, SIZE - 1)], -1)
        arch = inb & (prev >= 0) & (t - prev > w)
        if arch.any():
            p = (int(pos[t, 0]), int(pos[t, 1]))
            exact = p in stored_pose
            cnt = Counter()
            for a, b in zip(r[arch], c[arch]):                         # stored poses whose view contains cell (a, b)
                for dr, dc in zip(KR, KC):
                    q = (int(a - dr), int(b - dc))
                    if q in stored_pose:
                        cnt[q] += 1
            best = max(cnt.values()) if cnt else 0
            near = min((max(abs(q[0] - p[0]), abs(q[1] - p[1])) for q in stored_pose), default=-1)
            blk = [(SHAPE[BLOCK[k]], p[0] + ANCHOR[BLOCK[k]][0], p[1] + ANCHOR[BLOCK[k]][1]) in stored_block
                   for k in np.flatnonzero(arch)]
            out.append((int(arch.sum()), exact, best / arch.sum(), near, len(stored_pose), len(stored_block),
                        sum(blk), t - stored_pose[p] if exact else -1))
        last[r[inb], c[inb]] = t
    return out, len(stored_pose), len(stored_block)


def quant(x):
    return P1.quant(x)


def split(name):
    L = dict(np.load(P1.PR.S.LABELS / f"s0_{name}_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    res = {}
    for w in WINDOWS:
        rows, poses, blocks = [], [], []
        for e in range(len(L["ep_T"])):
            s, T = so[e], int(L["ep_T"][e])
            o, npose, nblock = episode(L["s_pos"][s:s + T + 1].astype(np.int64), w)
            rows += o; poses.append(npose); blocks.append(nblock)
        a = np.array(rows, dtype=np.float64)
        cells, exact, best, near, spose, sblock, bexact, gap = a.T
        res[f"window_{w}"] = {
            "frames_needing_memory": int(len(a)),
            "archived_cells": int(cells.sum()),
            "exact_pose_stored_frames": float(exact.mean()),
            "exact_pose_stored_cells": float((cells * exact).sum() / cells.sum()),
            "exact_pose_gap_since_written": quant(gap[exact > 0]),
            "best_single_view_full_cover_frames": float((best >= 1).mean()),
            "best_single_view_cover_cells": float((best * cells).sum() / cells.sum()),
            "nearest_stored_pose_chebyshev_when_not_exact": quant(near[(exact == 0) & (near >= 0)]),
            "stored_views_at_need": quant(spose),
            "stored_views_per_episode": quant(poses),
            "need_frames_with_views_at_most": {n: float((spose <= n).mean()) for n in NH},
            "block_key_stored_cells": float(bexact.sum() / cells.sum()),
            "stored_blocks_at_need": quant(sblock),
            "stored_blocks_per_episode": quant(blocks),
            "need_frames_with_blocks_at_most": {n: float((sblock <= n).mean()) for n in NH}}
    return res


def main():
    t0 = time.time()
    out = {name: split(name) for name in ("train", "dev")}
    out["seconds"] = time.time() - t0
    (HERE / "views.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["dev"]["window_8"], indent=1), flush=True)


if __name__ == "__main__":
    main()
