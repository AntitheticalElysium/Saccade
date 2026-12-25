"""Corpus design reading 2: how many distinct maps does the terrain need? Data only, AP1's original corpus (S0
labels: every state's 7 x 9 block view, one map per episode). For held-out DEV states, the share of their local
terrain patches (3 x 3, 5 x 5, the whole 7 x 9 view) already seen in the training views of the first N maps, N from
64 to all 8,069. Every 4th state is used. If coverage saturates by a few hundred maps, the world's terrain does not
need thousands; if it keeps rising, map count matters."""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
S0 = Path("artifacts/eda/s0")
NS = [64, 128, 256, 512, 1024, 2048, 4096, 8069]
SIZES = {"3x3": (3, 3), "5x5": (5, 5), "7x9": (7, 9)}


def episodes(name):
    a = np.load(S0 / name)
    first = np.r_[0, np.cumsum(a["ep_T"] + 1)][:-1]
    return a["s_view"].astype(np.int64), first, a["ep_T"] + 1


def codes(views, h, w):
    """Patch codes: block ids (< 32) packed 5 bits each; the 7 x 9 view hashed by bytes."""
    out = []
    for i in range(7 - h + 1):
        for j in range(9 - w + 1):
            p = views[:, i:i + h, j:j + w].reshape(len(views), -1)
            if h * w * 5 <= 62:
                c = np.zeros(len(views), np.int64)
                for k in range(p.shape[1]):
                    c = (c << 5) | p[:, k]
                out.append(c)
            else:
                out.append(np.array([hash(r.tobytes()) for r in p.astype(np.int8)], np.int64))
    return np.concatenate(out)


tv, tf, tl = episodes("s0_train_labels.npz")
dv, df, dl = episodes("s0_dev_labels.npz")
order = np.random.default_rng(0).permutation(len(tf))
pick = lambda v, f, l, eps: v[np.concatenate([np.arange(f[e], f[e] + l[e], 4) for e in eps])]
dev = pick(dv, df, dl, range(len(df)))
res = {"dev_states": int(len(dev)), "train_maps": NS, "coverage": {}}
for name, (h, w) in SIZES.items():
    dcodes = codes(dev, h, w)
    cov = []
    seen = np.empty(0, np.int64)
    prev = 0
    for n in NS:
        new = pick(tv, tf, tl, order[prev:n])
        seen = np.union1d(seen, codes(new, h, w))
        prev = n
        hit = np.isin(dcodes, seen)
        cov.append(dict(maps=n, patch_share=float(hit.mean()), distinct_dev_patterns_seen=float(np.isin(np.unique(dcodes), seen).mean()),
                        distinct_train_patterns=int(len(seen))))
        print(name, n, round(cov[-1]["patch_share"], 4), round(cov[-1]["distinct_dev_patterns_seen"], 4), len(seen), flush=True)
    res["coverage"][name] = cov
(HERE / "corpus_maps.json").write_text(json.dumps(res, indent=1) + "\n")
