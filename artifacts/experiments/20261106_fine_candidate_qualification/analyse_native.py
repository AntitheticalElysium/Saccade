"""Summarize fixed native comparisons; no new forecasts or parameter fits."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def interval(values, seed=61206, hierarchical=False):
    """Paired Monte Carlo interval conditional on the tested source/render bank."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if x.ndim == 1:
        x = x[None]
    groups, draws = x.shape
    ids = rng.integers(0, draws, (6000, groups, draws))
    means = x[np.arange(groups)[None, :, None], ids].mean(-1)
    if hierarchical:
        rows = rng.integers(0, groups, (len(means), groups))
        means = means[np.arange(len(means))[:, None], rows]
    lo, hi = np.quantile(means.mean(-1), [.025, .975])
    return {'mean': float(x.mean()), 'mc95_conditional': [float(lo), float(hi)]}


def wilson(success, total):
    p, z = success / total, 1.959963984540054
    den = 1 + z*z/total
    center = (p + z*z/(2*total)) / den
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / den
    return [float(max(0, center-half)), float(min(1, center+half))]


def rates(rows, condition, field='events'):
    return np.array([r['draws'][condition][field] for r in rows], dtype=float)


def main():
    rows = json.loads((HERE/'native_results.json').read_text())
    confirm = json.loads((HERE/'native_confirmation.json').read_text())
    status = json.loads((HERE/'NATIVE_STATUS.json').read_text())
    assert status['phase'] == 'complete' and len(rows) == 32 and len(confirm) == 20
    result = {'status': status, 'controls': {}, 'primary': {}, 'limitations':
              'Two exploratory sources, four render keys. MC intervals are not independent-world or architecture-seed intervals. Finite readers and counterfactual source pairs do not prove ideal coarse-history insufficiency.'}
    rng = np.random.default_rng(61206)
    for world in ('f2','f3'):
        result['controls'][world] = {}
        result['primary'][world] = {}
        for kind in ('zombies','skeletons'):
            cc = [r for r in rows if r['world']==world and r['role']=='control' and r['meta']['kind']==kind]
            present = rates(cc,0).mean(-1)
            absent = 1-rates(cc,1).mean(-1)
            b = rng.integers(0,len(cc),(6000,len(cc)))
            case_ci = np.quantile(present[b].mean(-1),[.025,.975]).tolist()
            rr = [r for r in confirm if r['world']==world and r['index'] in [a['index'] for a in cc]]
            result['controls'][world][kind] = {'cases': len(cc), 'generated_present_mean': float(present.mean()),
                'generated_present_case_bootstrap95': case_ci, 'generated_absent_specificity': float(absent.mean()),
                'reader_on_real_present_mean': float(np.mean([r['confirmation']['real_successor_reader_event'][0] for r in rr])),
                'world_event_mean': float(np.mean([r['confirmation']['real_world_event'][0] for r in rr])),
                'capability_at_75pct_both_branches': bool(present.mean()>=.75 and absent.mean()>=.75),
                'per_case': [{'index':r['index'],'episode':r['meta']['e'],'time':r['meta']['t'],
                              'present':float(p),'absent_specificity':float(a)} for r,p,a in zip(cc,present,absent)]}
        for index in (20,27):
            rr = sorted([r for r in rows if r['world']==world and r['index']==index],key=lambda r:r['render_index'])
            assert len(rr)==4
            source = next(r['confirmation'] for r in confirm if r['world']==world and r['index']==index)
            entry = {'meta': rr[0]['meta'], 'independent_source_confirmation': source, 'conditions': {}, 'contrasts': {},
                     'per_render': [], 'stages': [r['stages'] for r in rr]}
            for condition in range(6):
                v = rates(rr,condition)
                entry['conditions'][rr[0]['draws'][condition]['condition']] = {'events':int(v.sum()),'draws':int(v.size),
                    'event_rate':float(v.mean()),'event_rate_wilson95_conditional':wilson(v.sum(),v.size),
                    'reader_score_mean':float(rates(rr,condition,'scores').mean())}
            for key,a,b in [('present_fine_effect',0,4),('removed_fine_insertion_effect',5,1),
                            ('natural_present_focus_minus_off',0,2),('natural_removed_focus_minus_off',1,3),
                            ('full_scene_focus_present_minus_removed',0,1)]:
                v = rates(rr,a)-rates(rr,b)
                e = interval(v)
                e['source_render_and_mc95'] = interval(v,hierarchical=True)['mc95_conditional']
                e['reader_score_delta'] = interval(rates(rr,a,'scores')-rates(rr,b,'scores'))
                e['positive_pairs'] = int((v>0).sum())
                e['negative_pairs'] = int((v<0).sum())
                e['discordant_pairs'] = int((v!=0).sum())
                # A degenerate empirical bootstrap is NOT a zero-width
                # population-effect confidence interval when no flips occur.
                e['zero_flip_mean_probability_upper95'] = float(-np.log(.05)/v.size) if not (v!=0).any() else None
                entry['contrasts'][key] = e
            for r in rr:
                j = r['render_index']
                entry['per_render'].append({'render_index':j,
                    'fine_present_correct':source['fine']['choices'][0][j]==0,
                    'fine_removed_correct':source['fine']['choices'][1][j]==1,
                    'tsp_present_correct':source['tsp']['choices'][0][j]==0,
                    'rates':{r['draws'][c]['condition']:r['draws'][c]['event_rate'] for c in range(6)}})
            result['primary'][world][str(index)] = entry
    (HERE/'NATIVE_SUMMARY.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for world in ('f2','f3'):
        print(world,'CONTROLS')
        for kind,v in result['controls'][world].items():
            print(kind,'generated',v['generated_present_mean'],'real reader',v['reader_on_real_present_mean'],
                  'capability pass',v['capability_at_75pct_both_branches'])
        for index,v in result['primary'][world].items():
            print('PRIMARY',index,v['meta']['kind'],{k:round(x['event_rate'],4) for k,x in v['conditions'].items()})
            print('FINE EFFECT',v['contrasts']['present_fine_effect'])
            print('INSERT EFFECT',v['contrasts']['removed_fine_insertion_effect'])
            print('CONFIRM', {k:x for k,x in v['independent_source_confirmation'].items() if k not in ('fine','tsp')},
                  'fine present',v['independent_source_confirmation']['fine']['present_choice'],
                  'tsp present',v['independent_source_confirmation']['tsp']['present_choice'])


if __name__=='__main__':
    main()
