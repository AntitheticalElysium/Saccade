"""Paired summary of the routed-training test (routed.py), on the poolable DEV requests (granularity's store-reset
exclusion), episode bootstrap.

    python -m artifacts.experiments.20261127_cache_free.routed_summary
"""
import json

import numpy as np

from . import cache_free as C

OUT = C.OUT
FILES = {'start, rule': 'ctl800_r2_k4', 'start, routed': 'eval_ctl800_routed',
         'routed-trained, routed': 'eval_routed', 'rule-trained, rule': 'eval_entering2',
         'routed-trained, rule': 'eval_routed_rule', 'rule-trained, routed': 'eval_entering2_routed'}
PAIRS = (('routed-trained, routed', 'rule-trained, rule'),      # the decision: each arm read its own way
         ('routed-trained, routed', 'start, routed'),           # what training did to the routed model
         ('rule-trained, rule', 'start, rule'),                 # ordinary continued training
         ('start, routed', 'start, rule'),                      # frozen routing at the start (union gather)
         ('routed-trained, rule', 'rule-trained, rule'),        # the routed-trained read under the rule
         ('rule-trained, routed', 'rule-trained, rule'))        # frozen routing on the rule-trained read
KEYS = ('full', 's0_full', 'previous_still', 'previous_moved', 'archived_return', 'recent_return', 'new', 'hud', 'glimpse', 'lighting')


def main():
    rows = {k: np.load(OUT / f'{f}.npz') for k, f in FILES.items() if (OUT / f'{f}.npz').exists()}
    flags = np.load(OUT / 'gran_slice_diag.npz')
    ok = flags['poolable'].astype(bool)
    ref = rows['start, rule']
    for k, r in rows.items():
        assert np.array_equal(r['ep'], ref['ep']) and np.array_equal(r['time'], ref['time']), k
    assert np.array_equal(flags['time'], ref['time'])
    eps, group = np.unique(ref['ep'][ok], return_inverse=True)
    ids = np.random.default_rng(1129).integers(len(eps), size=(2000, len(eps)))

    def ratio(x, y):
        d, b = np.bincount(group, weights=(x - y)[ok]), np.bincount(group, weights=y[ok])
        draws = 100 * d[ids].sum(1) / b[ids].sum(1).clip(1e-12)
        return [round(100 * d.sum() / b.sum(), 3), *np.quantile(draws, (.025, .975)).round(3).tolist()]
    out = {'requests': int(ok.sum()), 'episodes': len(eps), 'comparisons': {}}
    for a, b in PAIRS:
        if a in rows and b in rows:
            out['comparisons'][f'{a} vs {b}'] = {k: ratio(rows[a]['intact/' + k], rows[b]['intact/' + k]) for k in KEYS}
    for name in ('block_routed', 'entering2'):
        p = OUT / name / 'train.json'
        if p.exists():
            st = json.loads(p.read_text())
            sec = np.diff([0.] + [s['seconds'] for s in st])
            out[f'train_{name}'] = {'updates': len(st), 'seconds': st[-1]['seconds'],
                                    'median_s_per_update_after_10': float(np.median(sec[10:])) if len(sec) > 10 else None}
    (OUT / 'routed_summary.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, v in out['comparisons'].items():
        print(name.ljust(48), '  '.join(f"{k}={v[k][0]:+.2f}[{v[k][1]:+.2f},{v[k][2]:+.2f}]" for k in ('full', 's0_full', 'previous_moved', 'archived_return', 'hud', 'lighting')))
    print({k: v for k, v in out.items() if k.startswith('train_')})


if __name__ == '__main__':
    main()
