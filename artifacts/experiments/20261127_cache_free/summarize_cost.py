"""Report prototype timings and extrapolate matched differences over the P1 schedule."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'run'
obj = {'updates': {}, 'streaming': {}, 'training_delta_hours': {}}
for steps in (64, 256):
    trial = {}
    for arm in ('native', 'memory', 'c'):
        path = OUT / f'full_update_{steps}_{arm}.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if 'status' in data:
            trial[arm] = data
            continue
        row = data[str(steps)][arm]
        totals = [r['total_s'] for r in row['updates']]
        trial[arm] = {'median': row['median'], 'micro_batches': row['micro_batches'], 'range_total_s': [min(totals), max(totals)]}
    obj['updates'][str(steps)] = trial
for arm in ('c', 'memory'):
    path = OUT / f'streaming_{arm}.json'
    if path.exists():
        obj['streaming'][arm] = json.loads(path.read_text())
for ref in ('memory', 'native'):
    if all(k in obj['updates'][str(steps)] and 'median' in obj['updates'][str(steps)][k]
           for steps in (64, 256) for k in ('c', ref)):
        obj['training_delta_hours'][f'c_minus_{ref}'] = sum(
            count * (obj['updates'][str(steps)]['c']['median']['total_s'] -
                     obj['updates'][str(steps)][ref]['median']['total_s'])
            for steps, count in ((64, 12500), (256, 3125))) / 3600
(OUT / 'cost_summary.json').write_text(json.dumps(obj, indent=2) + '\n')
for step, rows in obj['updates'].items():
    print(step, {k: (round(v['median']['total_s'], 3), v['range_total_s']) if 'median' in v else v['status'] for k, v in rows.items()})
for arm, row in obj['streaming'].items():
    print(arm, row['median_ms'])
print('P1 schedule delta hours', obj['training_delta_hours'])
