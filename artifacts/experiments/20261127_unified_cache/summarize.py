import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "run"
native = np.load(ROOT/'native_dev.npz')
cluster, inv = np.unique(native['episode'], return_inverse=True)
rng = np.random.default_rng(62711)
bs = rng.integers(0, len(cluster), size=(2000, len(cluster)))
keys = ('full','previous','recent_revisit','archive_revisit','new','hud','glimpse','lighting')
res = {'requests': len(inv), 'episodes': len(cluster), 'cells': {k: int(native[f'count_{k}'].sum()) for k in keys if f'count_{k}' in native}}
for arm in sys.argv[1:]:
    cand = np.load(ROOT/f'{arm}.npz')
    for k in ('episode','target_time', *(f'count_{k}' for k in res['cells'])):
        assert np.array_equal(native[k], cand[k]), k
    res[arm] = {}
    for prefix in ('','s0_'):
        for kind in keys:
            k = prefix+kind
            d = np.bincount(inv, weights=cand[k]-native[k]); b = np.bincount(inv, weights=native[k])
            interval = np.quantile((100*d[bs].sum(1)/b[bs].sum(1).clip(1e-12)), [.025,.975]).tolist()
            res[arm][k] = [100*float(d.sum()/b.sum()), *interval]
print(json.dumps(res, indent=2))
(ROOT/'paired_dev.json').write_text(json.dumps(res, indent=2)+'\n')
