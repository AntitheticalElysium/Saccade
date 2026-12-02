"""Readings of the eight-, four- and two-store runs side by side (CPU; no model loaded): training cost, training curves
(losses, gates, write weights, gradient norms), and the paired DEV and dream comparisons of store_count.json."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = {8: 'main8', 4: 'main', 2: 'main2'}
FIELDS = ('full', 'archived', 'archived_exact_pose', 'archived_unseen_pose', 'new', 'recent_return', 'previous_moved',
          'glimpse', 'hud', 'lighting', 's0_archived', 's0_new')


def window(log, u, key, half=50):
    rows = [r[key] for r in log if abs(r['update'] - u) <= half and key in r]
    return float(np.mean(rows, axis=0)) if rows and np.ndim(rows[0]) == 0 else (np.mean(rows, axis=0).tolist() if rows else None)


def main():
    out = {'timing': {}, 'curves': {}}
    for n, folder in ARMS.items():
        run = HERE / 'run' / folder
        if (run / 'timing.json').exists():
            out['timing'][n] = json.loads((run / 'timing.json').read_text())
        if (run / 'train_log.json').exists():
            log = json.loads((run / 'train_log.json').read_text())
            out['curves'][n] = {u: {k: window(log, u, k) for k in ('g1', 'tsp', 'rec', 'reward', 'cont', 'grad_norm',
                                                                  'grad_norm_memory', 'grad_norm_backbone', 'gate_norm',
                                                                  'write_weight_mean_std_p05_p50_p95', 'sec_per_update')}
                                for u in (100, 500, 1000, 2000, 2950)}
    if (HERE / 'store_count.json').exists():
        sc = json.loads((HERE / 'store_count.json').read_text())
        out['paired'] = {}
        for reading, row in sc.items():
            out['paired'][reading] = {cmp: {f: v[f] for f in FIELDS if f in v} if reading != 'dream' else v
                                      for cmp, v in row.items()}
    (HERE / 'dissection.json').write_text(json.dumps(out, indent=1) + '\n')
    for n, t in out['timing'].items():
        print(f'stores {n}: warm {t["warm_mean"]:.3f} s/update, peak {t["peak_gib"]:.2f} GiB, carry {t["state_bytes"] / 2**20:.1f} MiB,'
              f' compile {t["compiled_seconds"]:.0f} s')
    for reading, row in out.get('paired', {}).items():
        print('\n==', reading)
        for cmp, v in row.items():
            if reading == 'dream':
                print(f'  {cmp:16s}', {k: [round(x, 2) for x in val] for k, val in v.items()})
            else:
                print(f'  {cmp:16s}', {k: [round(x, 2) for x in val] for k, val in v.items() if k in ('full', 'archived', 'archived_exact_pose', 'archived_unseen_pose', 'new', 'recent_return', 'hud', 'lighting')})


if __name__ == '__main__':
    main()
