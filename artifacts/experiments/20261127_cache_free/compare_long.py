"""Paired loss trajectory for C's longer continuation."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'run'
labels = ('native', 'cold', 'step60', 'trained', 'fixed', 'long_mid', 'long_final')
rows = {a: np.load(OUT / f'{a}.npz') for a in labels}
base = rows['native']
for row in rows.values():
    for field in ('ep', 'time', *(k for k in base.files if k.startswith('count_'))):
        assert np.array_equal(base[field], row[field]), field
episodes, e = np.unique(base['ep'], return_inverse=True)
idx = np.random.default_rng(408729).integers(0, len(episodes), (2000, len(episodes)))


def paired(row, ref, signal):
    v = ref['intact/' + signal]
    b = np.bincount(e, weights=v)
    d = np.bincount(e, weights=row['intact/' + signal] - v)
    interval = np.quantile(100 * d[idx].sum(1) / b[idx].sum(1).clip(1e-12), [0.025, 0.975])
    return [100 * float(d.sum() / b.sum()), *interval.tolist()]


signals = ('full', 's0_full', 'previous', 'recent_return', 'archived_return', 'new', 'hud', 'glimpse', 'lighting')
obj = {'requests': len(e), 'episodes': len(episodes), 'vs_native': {}, 'vs_c168': {}}
for label, row in rows.items():
    obj['vs_native'][label] = {sig: paired(row, base, sig) for sig in signals}
    if label in ('long_mid', 'long_final'):
        obj['vs_c168'][label] = {sig: paired(row, rows['fixed'], sig) for sig in signals}

dream = OUT / 'long_dream/dream_2000_smoke.json'
if dream.exists():
    native = OUT.parents[1] / '20261127_unified_cache/run/native_dream/dream_2000_smoke.json'
    def counts(path):
        return {(band, ep): (hits, n)
                for arm, band, ep, hits, n in json.loads(path.read_text())['by_episode'] if arm == 'recorded'}
    a, b = counts(native), counts(dream)
    assert a.keys() == b.keys()
    obj['fixed_motion_dreams'] = {}
    for band in ('le16', '17-64', '65+'):
        keys = sorted(k for k in a if k[0] == band)
        x, y = (np.array([d[k] for k in keys]) for d in (a, b))
        assert np.array_equal(x[:,1], y[:,1])
        ns = x[:,1]
        diff = 100 * (y[:,0] - x[:,0])
        bi = np.random.default_rng(4572).integers(0,len(keys),(2000,len(keys)))
        interval = np.quantile(diff[bi].sum(1) / ns[bi].sum(1), [0.025, 0.975])
        obj['fixed_motion_dreams'][band] = {'native':float(x[:,0].sum()/ns.sum()), 'C408':float(y[:,0].sum()/ns.sum()),
                                           'delta_pp':float(diff.sum()/ns.sum()), 'ci95':interval.tolist(),
                                           'episodes':len(keys), 'draw_cells':int(ns.sum())}
(OUT / 'long_comparison.json').write_text(json.dumps(obj, indent=2) + '\n')
for label in labels:
    print(label, {k: round(v[0], 3) for k, v in obj['vs_native'][label].items()})
