import argparse
import json
from pathlib import Path
import numpy as np
import lightgbm as lgb

from . import audit as m

parser = argparse.ArgumentParser()
parser.add_argument("raw", type=Path)
parser.add_argument("normalized", type=Path)
args = parser.parse_args()
res = {}
for tag, path in [("raw", args.raw), ("normalized", args.normalized)]:
    m.NORMALIZED = tag == "normalized"
    S = m.S
    with np.load(S.LABELS / "s0_dev_labels.npz") as L:
        eps = S.episodes(L)
    test_ids = np.arange(4, len(eps), 5)
    sel = np.random.default_rng(15).choice(test_ids, 40, replace=False)
    xs, ys = [], []
    sample = np.random.default_rng(55)
    for eid in np.sort(sel):
        ee = eps[eid]
        f = m.D.RP.episode_fields(ee.shard, ee.slot)
        x, y, _ = m.bundle(
            f["observations"].numpy(), np.r_[f["actions_taken"].numpy(), 0]
        )
        ids = sample.choice(y.size, min(3000, y.size), replace=False)
        xs.append(x.reshape(-1, x.shape[-1])[ids])
        ys.append(y.ravel()[ids])
    x, y = np.concatenate(xs), np.concatenate(ys)
    p = lgb.Booster(model_file=str(path / "full.txt")).predict(x, num_threads=2)
    age = x[:, -1].copy()
    x[:, -1] = np.minimum(age, 7)
    b = lgb.Booster(model_file=str(path / "short.txt")).predict(x, num_threads=2)
    z = {}
    for tag, test in [("all", np.ones(len(y), bool)), ("persistent_subset", age >= 7)]:

        def score(s):
            return float(
                (-np.where(y[test], np.log(s[test]), np.log1p(-s[test]))).mean()
            )

        z[tag] = {
            "rows": int(test.sum()),
            "prevalence": float(y[test].mean()),
            "short_ap": m.ap(y[test], b[test]),
            "duration_ap": m.ap(y[test], p[test]),
            "short_nll": score(b),
            "duration_nll": score(p),
        }
    res[tag] = z
print(json.dumps(res, indent=2))
(args.raw / "general.json").write_text(json.dumps(res, indent=2))
