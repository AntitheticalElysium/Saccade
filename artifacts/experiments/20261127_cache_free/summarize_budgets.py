"""Paired slot-budget and age-allocation summaries on a fixed DEV panel."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'run'


labels = ('budget_cold4', 'budget_120_4', 'budget_long4', 'budget_long2', 'budget_long0', 'budget_learned0')
rows = {label: np.load(OUT / f'{label}.npz') for label in labels}
ref = rows['budget_long4']
for row in rows.values():
    for field in ('ep', 'time', *(k for k in ref.files if k.startswith('count_'))):
        assert np.array_equal(row[field], ref[field]), field
for label in ('budget_cold4', 'budget_120_4'):
    assert np.array_equal(rows[label]['ages'], ref['ages'])
    assert np.array_equal(rows[label]['valid'], ref['valid'])

episodes, inv = np.unique(ref['ep'], return_inverse=True)
idx = np.random.default_rng(72932).integers(0, len(episodes), (2000, len(episodes)))


def delta(a, b):
    d = np.bincount(inv, weights=a - b)
    v = np.bincount(inv, weights=b)
    draws = 100 * d[idx].sum(1) / v[idx].sum(1).clip(1e-9)
    return [100 * float(d.sum() / v.sum()), *np.quantile(draws, [0.025, 0.975]).tolist()]


result = {'requests': len(inv), 'episodes': len(episodes), 'arms': {}}
for label, row in rows.items():
    ages, valid = row['ages'], row['valid']
    a = {'mean_candidate_age': float(ages[valid].mean()), 'median_candidate_age': float(np.median(ages[valid])),
         'mean_recent_slots': float(((ages <= 4) & valid).sum(axis=1).mean()),
         'latest_available': float(row['has_latest'].mean()), 'loss_change': {}, 'attention': {}, 'coverage': {}}
    for kind in ('full', 's0_full', 'previous_still', 'previous_moved', 'recent_return', 'archived_return', 'new', 'hud', 'glimpse', 'lighting'):
        a['loss_change'][kind] = delta(row['intact/' + kind], ref['intact/' + kind])
        if kind in ('full', 's0_full'):
            continue
        recent = row[kind + '_recent_mass'].sum()
        old = row[kind + '_old_mass'].sum()
        null = row[kind + '_null'].sum()
        a['attention'][kind] = {'recent_nonnull_share': float(recent / max(recent + old, 1e-9)),
                                'old_nonnull_share': float(old / max(recent + old, 1e-9)),
                                'null_share': float(null / max(recent + old + null, 1e-9)),
                                'weighted_age_when_read': float(row[kind + '_age_mass'].sum() / max(recent + old, 1e-9))}
        if 'shown_' + kind in row:
            a['coverage'][kind] = float(row['shown_' + kind].sum() / row['count_' + kind].sum())
    result['arms'][label] = a

# Pair the learned attention allocation across the same eight donor IDs. The
# P1-style history is identical here, so this measures use, apart from nomination.
result['trained_minus_cold_old_share_pp'] = {}
for kind in ('previous_still', 'previous_moved', 'recent_return', 'archived_return', 'hud', 'glimpse', 'lighting'):
    totals = []
    for row in (rows['budget_cold4'], ref):
        old = np.bincount(inv, weights=row[kind + '_old_mass'])
        used = old + np.bincount(inv, weights=row[kind + '_recent_mass'])
        totals.append((old, used))
    cold, warm = totals
    diff = 100 * (warm[0][idx].sum(1) / warm[1][idx].sum(1).clip(1e-9)
                  - cold[0][idx].sum(1) / cold[1][idx].sum(1).clip(1e-9))
    mean = 100 * (warm[0].sum() / warm[1].sum() - cold[0].sum() / cold[1].sum())
    result['trained_minus_cold_old_share_pp'][kind] = [float(mean), *np.quantile(diff, [0.025, 0.975]).tolist()]
(OUT / 'budget_summary.json').write_text(json.dumps(result, indent=2) + '\n')
for name, a in result['arms'].items():
    print(name, a['mean_recent_slots'], a['median_candidate_age'], a['latest_available'],
          {k: round(v[0], 3) for k, v in a['loss_change'].items()}, a['coverage'])
