"""Tables of the eye fine-tune's readings (CPU): training curves of both arms, the fixed P1 monitor by checkpoint, where
each arm's gaze goes, and the habituation probes. Writes summary.json and prints the tables."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL = HERE / 'run' / 'eval'


def curve(arm):
    path = HERE / 'run' / arm / 'train_log.json'
    if not path.exists():
        return None
    log = json.loads(path.read_text())
    keys = ('sec_per_update', 'look_pass_s', 'look_backward_s', 'world_s', 'entropy', 'max_prob', 'reward_mean', 'scale',
            'clip_rate', 'grad_gaze_look_params', 'grad_gaze_shared', 'grad_world', 'grad_norm_total_preclip', 'g1', 'tsp',
            'rec', 'reward', 'gaze_forecast', 'peak_gib')
    out = {}
    for u in (10, 500, 1000, 1500, 2000, 2500, 3000):
        rows = [r for r in log if abs(r['update'] - u) <= 50]
        if rows:
            out[u] = {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys if any(k in r for r in rows)}
    return out


def read(name):
    path = EVAL / name
    return json.loads(path.read_text()) if path.exists() else None


def main():
    summary = {'curves': {arm: curve(arm) for arm in ('eye', 'chooser')}}
    summary['monitor'] = {label: (lambda r: r and {'g1': r['g1'], 'g1_by_level': r['g1_by_level']})(read(f'monitor_{label}.json'))
                          for label in ('start', 'eye_500', 'eye_1000', 'eye_2000', 'eye_3000', 'chooser_500', 'chooser_1000',
                                        'chooser_2000', 'chooser_3000')}
    summary['readout'] = {label: read(f'readout_{label}.json') for label in ('start', 'eye_500', 'eye_1000', 'eye_2000', 'eye_3000',
                                                                           'chooser_500', 'chooser_1000', 'chooser_2000',
                                                                           'chooser_3000')}
    summary['habituation'] = {label: read(f'habituation_{label}.json') for label in ('start', 'eye_1000', 'eye_3000')}
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for arm, c in summary['curves'].items():
        if c:
            print(f'\n== {arm} training (means over +-50 updates)')
            for u, r in c.items():
                print(u, {k: round(v, 4) for k, v in r.items()})
    print('\n== monitor G1 (fixed windows, fixations and noise)')
    for label, r in summary['monitor'].items():
        if r:
            print(f'{label:14s} {r["g1"]:.6f}', [round(x, 6) for x in r['g1_by_level']])
    print('\n== readout')
    for label, r in summary['readout'].items():
        if r:
            for period in ('day', 'night'):
                p = r[period]
                print(f'{label:13s} {period:5s} creature mass {p["creature_mass_when_in_view"]:.3f} (uniform {p["creature_uniform_when_in_view"]:.3f})'
                      f' lift c/f/h {p["creature_lift"]:.2f}/{p["free_lift"]:.2f}/{p["hud_lift"]:.2f}'
                      f' argmax-on-creature {p["argmax_on_creature_when_in_view"]:.3f} entropy {p["entropy"]:.3f}'
                      + (f' drive c/f/h {p["drive_by_chosen_category"]}' if 'drive_by_chosen_category' in p else ''))
    print('\n== habituation (B: looked elsewhere at t; A: looked at w; positive = less interest / less information after looking)')
    for label, r in summary['habituation'].items():
        if r:
            print(label, 'probes', r['probes'])
            for name, v in r.items():
                if name != 'probes' and v['policy_mass_on_w']:
                    m, d = v['policy_mass_on_w'], v['drive_at_w']
                    o = v.get('log_odds_of_w')
                    print(f'  {name:18s} n {m["n"]:4d}  mass B-A {m["b_minus_a"]:+.5f} {np.round(m["ci95"], 5).tolist()}'
                          f'  drive B-A {d["b_minus_a"]:+.4f} {np.round(d["ci95"], 4).tolist()} (A {d["a_mean"]:.3f})'
                          + (f'  log-odds B-A {o["b_minus_a"]:+.3f} {np.round(o["ci95"], 3).tolist()} (A {o["a_mean"]:.2f})' if o else ''))


if __name__ == '__main__':
    main()
