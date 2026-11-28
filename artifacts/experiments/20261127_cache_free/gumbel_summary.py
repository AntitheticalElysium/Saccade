"""Paired comparison of the Gumbel-patch run (gumbel_patch.py eval) on the DEV panel: granularity's poolable requests,
episode bootstrap. The learned retrieval against the same weights read by the 2+2 rule, over training, and against the
C-800 control (rule-trained C) and the native temporal world (window + frame read) as context.

    python -m artifacts.experiments.20261127_cache_free.gumbel_summary
"""
import json

import numpy as np

from .cache_free import OUT

KEYS = ('full', 's0_full', 'previous_still', 'previous_moved', 'archived_return', 'recent_return', 'new', 'hud', 'glimpse', 'lighting')
FILES = {'learned_500': 'gp_model_500_learned', 'rule_500': 'gp_model_500_rule', 'learned_1000': 'gp_model_1000_learned',
         'rule_1000': 'gp_model_1000_rule', 'c800_rule': 'gran_entering', 'native_window': 'native',
         'random_keep_1000': 'gp_model_1000_random_keep', 'random_pool_1000': 'gp_model_1000_random_pool',
         'pool_all_1000': 'gp_model_1000_pool_all'}
PAIRS = [('learned_500', 'rule_500'), ('learned_1000', 'rule_1000'), ('learned_1000', 'learned_500'),
         ('pool_all_1000', 'rule_1000'), ('learned_1000', 'pool_all_1000'), ('learned_1000', 'random_keep_1000'), ('learned_1000', 'random_pool_1000'), ('random_keep_1000', 'random_pool_1000'),
         ('learned_1000', 'c800_rule'), ('rule_1000', 'c800_rule'), ('learned_1000', 'native_window'), ('c800_rule', 'native_window')]


def main():
    rows = {k: np.load(OUT / f'{f}.npz') for k, f in FILES.items() if (OUT / f'{f}.npz').exists()}
    ok = np.load(OUT / 'gran_slice_diag.npz')['poolable'].astype(bool)
    ref = rows['c800_rule']
    for k, r in rows.items():
        assert np.array_equal(r['ep'], ref['ep']) and np.array_equal(r['time'], ref['time']), k
    eps, g = np.unique(ref['ep'][ok], return_inverse=True)
    draw = np.random.default_rng(112806).integers(len(eps), size=(2000, len(eps)))

    def ratio(x, y):
        d, b = np.bincount(g, weights=(x - y)[ok]), np.bincount(g, weights=y[ok])
        v = 100 * d[draw].sum(1) / b[draw].sum(1).clip(1e-12)
        return [round(100 * d.sum() / b.sum(), 3), *np.quantile(v, (.025, .975)).round(3).tolist()]
    out = {'requests': int(ok.sum()), 'episodes': len(eps), 'comparisons': {}}
    for a, b in PAIRS:
        if a in rows and b in rows:
            out['comparisons'][f'{a} vs {b}'] = {k: ratio(rows[a]['intact/' + k], rows[b]['intact/' + k]) for k in KEYS}
    for f in ('gp_model_500_learned_picks', 'gp_model_1000_learned_picks', 'gp_model_1000_random_keep_picks', 'gp_model_1000_random_pool_picks', 'gp_model_1000_pool_all_picks'):
        p = OUT / f'{f}.json'
        if p.exists():
            d = json.loads(p.read_text())
            out[f] = {'kept_show_own_place': d['own'] / max(d['kept_map'], 1), 'pool_show_own_place': d['pool_own'] / max(d['pool_map'], 1),
                      'kept_show_place_recent_frames_miss': d['unseen'] / max(d['kept_map'], 1),
                      'pool_show_place_recent_frames_miss': d['pool_unseen'] / max(d['pool_map'], 1),
                      'groups_needing_history_served': d['groups_needing_served'] / max(d['groups_needing'], 1),
                      'kept_age_mean': d['age_sum'] / max(d['kept'], 1), 'kept_age_le8': d['young8'] / max(d['kept'], 1),
                      'kept_age_hist_3-4_5-8_9-16_17-32_33-64_65-128_129-256_257+': [round(x / max(d['kept'], 1), 3) for x in d['age_hist']]}
    (OUT / 'gumbel_summary.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, v in out['comparisons'].items():
        print(name.ljust(30), '  '.join(f"{k}={v[k][0]:+.2f}[{v[k][1]:+.2f},{v[k][2]:+.2f}]" for k in ('full', 's0_full', 'previous_moved', 'archived_return', 'new', 'hud', 'lighting')))
    for f in ('gp_model_500_learned_picks', 'gp_model_1000_learned_picks', 'gp_model_1000_random_keep_picks', 'gp_model_1000_random_pool_picks', 'gp_model_1000_pool_all_picks'):
        if f in out:
            print(f, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[f].items()}))


if __name__ == '__main__':
    main()
