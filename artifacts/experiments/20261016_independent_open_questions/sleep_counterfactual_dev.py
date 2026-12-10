"""Existing-data-only sleep counterfactual coverage: historical DEV and diagnosis.

No new simulator/world calls, GPU, training, or sealed-data access. DEV has
paired 17-action/32-key H16 death labels but no saved attack cooldown. Diagnosis
has exact root cooldown and four paired one-step keys, but its H16 futures are
only the recorded continuation, not paired alternative first actions.
"""
import collections
import json
from pathlib import Path

import numpy as np
import torch

from sleep_coverage import ROOT, OUT, ADJ, load, sha, health_templates


def flags(visible, hidden=None):
    v = visible.float()
    mob = v[1071:1512].reshape(63, 7)
    adjacent = mob[ADJ, 0] > 0
    out = dict(asleep=bool(v[1520]), adjacent_zombie=bool(adjacent.any()),
               energy=float(v[1515] * 9), health=float(v[1512] * 9),
               sleep_eligible=bool(v[1515] * 9 < 8.99),
               n_adjacent_zombies=int(adjacent.sum()))
    if hidden is not None:
        cd = hidden.float()[:315].reshape(63, 5)[ADJ, 0] * 5
        out['adjacent_zombie_ready'] = bool((adjacent & (cd <= 0)).any())
        out['adjacent_zombie_cooldown'] = cd[adjacent].tolist()
    return out


def paired_summary(rows, key, horizons=(1, 2, 4, 8, 16)):
    if not rows:
        return dict(roots=0, episodes=0)
    p = torch.stack([r[key] for r in rows]).float()
    ans = dict(roots=len(rows), episodes=len({r['seed'] for r in rows}), by_horizon={})
    for h in horizons:
        ph = p[:, :, h-1]
        d = ph[:, 6] - ph[:, 0]
        dm = ph[:, 6] - ph[:, 1:5].min(1).values
        ans['by_horizon'][str(h)] = dict(
            sleep_minus_noop_mean=float(d.mean()),
            sleep_worse_than_noop=int((d > 0).sum()),
            sleep_better_than_noop=int((d < 0).sum()), equal=int((d == 0).sum()),
            sleep_minus_best_move_mean=float(dm.mean()),
            sleep_worse_than_best_move=int((dm > 0).sum()),
            mean_sleep_death=float(ph[:,6].mean()), mean_noop_death=float(ph[:,0].mean()),
            delta_histogram=dict(collections.Counter(round(float(x), 6) for x in d)))
    return ans


def main():
    torch.set_num_threads(2)
    templates = health_templates().astype(np.int16)
    dev = []
    # Only historical readout-ladder fit-dev seeds. Never touch judgement stores.
    for f in sorted((ROOT / 'artifacts/eda/deeppanel_dev_v1').glob('seed-*.pt')):
        for r in load(f):
            z = dict(seed=int(r['seed']), step=int(r['step']), **flags(r['visible']))
            z['dv16_eligible'] = bool((r['p_dead_by']['recorded'][:,15].max() >
                                      r['p_dead_by']['recorded'][:,15].min()) and
                                      not (r['led_to_action'][1:] >= 17).any())
            z['recorded'], z['noop'] = r['p_dead_by']['recorded'], r['p_dead_by']['noop']
            if z['adjacent_zombie']:
                hud = r['depth_frames'][:, :, 49:56, :7].numpy().astype(np.int16)
                dist = np.abs(hud[:, :, None] - templates[None, None]).sum((3,4,5))
                assert not dist.min(2).any(), 'DEV health pixels do not exactly match native templates'
                z['depth_displayed_health'] = dist.argmin(2).tolist()
                z['depth_dead'] = r['depth_dead'].tolist()
            dev.append(z)
    eligible = [r for r in dev if r['dv16_eligible']]
    pick = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(20261030))[:200].tolist()
    selected = {id(eligible[i]) for i in pick}
    for r in dev:
        r['dv16_selected_200'] = id(r) in selected
    def group(rows):
        result = {cont: paired_summary(rows, cont) for cont in ('recorded', 'noop')}
        if rows and 'depth_displayed_health' in rows[0]:
            hp = np.array([r['depth_displayed_health'] for r in rows])
            result['single_paired_key_health'] = {
                str(h): dict(sleep_minus_noop_mean=float((hp[:,6,i]-hp[:,0,i]).mean()),
                             sleep_lower_than_noop=int((hp[:,6,i]<hp[:,0,i]).sum()),
                             sleep_higher_than_noop=int((hp[:,6,i]>hp[:,0,i]).sum()))
                for i,h in enumerate((1,2,4,8,16))}
        return result
    groups = {
        'all': dev,
        'awake_adjacent': [r for r in dev if not r['asleep'] and r['adjacent_zombie']],
        'awake_adjacent_energy_below9': [r for r in dev if not r['asleep'] and r['adjacent_zombie'] and r['sleep_eligible']],
        'asleep_adjacent': [r for r in dev if r['asleep'] and r['adjacent_zombie']],
        'dv16_200_awake_adjacent_energy_below9': [r for r in dev if r['dv16_selected_200'] and not r['asleep'] and r['adjacent_zombie'] and r['sleep_eligible']],
        'dv16_200_asleep_adjacent': [r for r in dev if r['dv16_selected_200'] and r['asleep'] and r['adjacent_zombie']],
    }
    diag = []
    for f in sorted((ROOT / 'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt')):
        for r in load(f):
            z = dict(seed=int(r['seed']), step=int(r['step']), **flags(r['root_visible'], r['root_hidden']))
            # Exact health vector, averaged over the four matched keys per action.
            hv = (r['onestep_visible'][...,1512].float() * 9)
            z['sleep_minus_noop_health_by_key'] = (hv[:,6]-hv[:,0]).tolist()
            z['sleep_dead_by_key'] = r['onestep_dead'][:,6].tolist()
            z['noop_dead_by_key'] = r['onestep_dead'][:,0].tolist()
            z['sleeping_after_sleep_by_key'] = r['onestep_visible'][:,6,1520].bool().tolist()
            z['future_actions'] = r['future_actions'].tolist()
            diag.append(z)
    def dsumm(rows):
        return dict(roots=len(rows), episodes=len({r['seed'] for r in rows}),
                    sleep_minus_noop_health_histogram=dict(collections.Counter(round(h,5) for r in rows for h in r['sleep_minus_noop_health_by_key'])),
                    sleep_deaths=sum(sum(r['sleep_dead_by_key']) for r in rows),
                    noop_deaths=sum(sum(r['noop_dead_by_key']) for r in rows),
                    successful_sleep_initiation_keys=sum(sum(r['sleeping_after_sleep_by_key']) for r in rows),
                    recorded_first_action_sleep=sum(r['future_actions'][0] == 6 for r in rows))
    dgroups = {
        'all': diag,
        'awake_adjacent': [r for r in diag if not r['asleep'] and r['adjacent_zombie']],
        'awake_adjacent_ready': [r for r in diag if not r['asleep'] and r['adjacent_zombie_ready']],
        'awake_adjacent_ready_energy_below9': [r for r in diag if not r['asleep'] and r['adjacent_zombie_ready'] and r['sleep_eligible']],
        'asleep_adjacent': [r for r in diag if r['asleep'] and r['adjacent_zombie']],
        'asleep_adjacent_ready': [r for r in diag if r['asleep'] and r['adjacent_zombie_ready']],
    }
    result = dict(schema='independent_existing_sleep_counterfactual_v1', cpu_only=True,
        dev=dict(groups={k:group(v) for k,v in groups.items()}, eligible_dv16=len(eligible),
                 exact_cooldown_available=False,
                 note='Same root and 32 shared key sequences per first action; either all NOOP or recorded common open-loop continuation. DEV stores visible state but no root cooldown. Sampled frames/death trajectory are key0 of recorded continuation.'),
        diagnosis=dict(groups={k:dsumm(v) for k,v in dgroups.items()},
                       paired_multistep=False,
                       note='Four matched one-step keys over 17 actions include exact visible+hidden root state. Five H16 futures use only the single stored action sequence, so do not compare alternative first actions.'),
        causal_identification='DEV can measure the simulator first-action SLEEP effect under its stored continuations, stratified on visible adjacency/sleep/energy, but cannot condition on exact readiness or identify the causal effect of TRAIN exposure on world errors. Diagnosis can stratify readiness exactly but has no paired H16 first-action comparison.',
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'artifacts/experiments/20260927_levers/deeppanel.py',ROOT/'artifacts/experiments/20260921_readout_ladder/observe.py',ROOT/'artifacts/experiments/20261015_whiteboard/dv16.py')})
    (OUT / 'sleep_counterfactual_dev.json').write_text(json.dumps(result,indent=1)+'\n')
    # Exclude large tensors, preserve exact root IDs and paired per-root values.
    for r in dev:
        for k in ('recorded','noop'):
            r[k] = r[k][:,[0,1,3,7,15]].tolist()
    (OUT / 'sleep_counterfactual_dev_roots.json').write_text(json.dumps(dev,indent=1)+'\n')
    (OUT / 'sleep_counterfactual_diagnosis_roots.json').write_text(json.dumps(diag,indent=1)+'\n')
    print(json.dumps({'dev': {k: {'roots':len(v), 'episodes':len({r['seed'] for r in v})} for k,v in groups.items()}, 'diagnosis':{k:dsumm(v) for k,v in dgroups.items()}},indent=1),flush=True)


if __name__ == '__main__':
    main()
