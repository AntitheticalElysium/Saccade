"""Split a fetch policy's loss change by whether its fetch held the latest frame (Claude, 11-27).

The entering rank scores the latest frame zero by construction (its entering share is the drawn view minus what the
previous frame shows, frames.py FrameMemory.facts), so without a guarantee it enters only on ties. This separates the
two readings of a zero-guarantee penalty: a reader thrown by an unfamiliar fetch (penalty also where the latest frame
is present) versus information withheld (penalty only where it is missing). Paired by request, episode bootstrap.

    python -m artifacts.experiments.20261127_cache_free.latest_split
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'run'
PAIRS = (('408: 0+8 vs 4+4', 'budget_long0', 'budget_long4'),
         ('800 zero-trained: 0+8 vs 4+4', 'u800_r0_k8', 'u800_r4_k8'),
         ('800 control: 0+8 vs 4+4', 'ctl800_r0_k8', 'ctl800_r4_k8'),
         ('800 zero-trained 0+8 vs 800 control 4+4', 'u800_r0_k8', 'ctl800_r4_k8'),
         ('800 zero-trained 4+4 vs 800 control 4+4', 'u800_r4_k8', 'ctl800_r4_k8'),
         ('800 control 4+4 vs 408 4+4', 'ctl800_r4_k8', 'budget_long4'),
         ('800 zero-trained 0+8 vs 408 0+8', 'u800_r0_k8', 'budget_long0'))
KEYS = ('full', 's0_full', 'previous_moved', 'previous_still', 'archived_return', 'hud', 'lighting')


def ratio(a, b, mask, group, ids):
    d = np.bincount(group, weights=(a - b) * mask, minlength=ids.shape[1])
    s = np.bincount(group, weights=b * mask, minlength=ids.shape[1])
    if s.sum() <= 0:
        return None
    draws = 100 * d[ids].sum(1) / s[ids].sum(1).clip(1e-12)
    return [round(100 * d.sum() / s.sum(), 3), *np.quantile(draws, (.025, .975)).round(3).tolist()]


def main():
    out = {}
    for label, fa, fb in PAIRS:
        if not all((OUT / f'{f}.npz').exists() for f in (fa, fb)):
            continue
        a, b = (np.load(OUT / f'{f}.npz') for f in (fa, fb))
        assert np.array_equal(a['ep'], b['ep']) and np.array_equal(a['time'], b['time'])
        eps, group = np.unique(a['ep'], return_inverse=True)
        ids = np.random.default_rng(1127).integers(len(eps), size=(2000, len(eps)))
        zero = a if 'r0' in fa or fa == 'budget_long0' else b                # the side whose fetch may lack the latest
        has = zero['has_latest'].astype(bool)
        row = {'requests': int(len(has)), 'latest_missing': int((~has).sum())}
        for key in KEYS:
            x, y = a['intact/' + key], b['intact/' + key]
            tot = (x - y).sum()
            row[key] = {'all': ratio(x, y, np.ones_like(x), group, ids), 'latest_fetched': ratio(x, y, has, group, ids),
                        'latest_missing': ratio(x, y, ~has, group, ids),
                        'share_from_missing': None if tot == 0 else round(float(((x - y) * ~has).sum() / tot), 3)}
        out[label] = row
        print(label, {k: (row[k]['all'][0], row[k]['latest_fetched'][0] if row[k]['latest_fetched'] else None,
                          row[k]['latest_missing'][0] if row[k]['latest_missing'] else None) for k in KEYS[:3]}, flush=True)
    (OUT / 'latest_split.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
