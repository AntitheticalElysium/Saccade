"""CPU audit of G's saved landscapes and inference rules. Logical checks are not learned-policy experiments."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
GG=importlib.import_module('artifacts.experiments.20261031_learned_fixation_sweep.landscape')
DATA=ROOT/'artifacts/experiments/20261031_learned_fixation_sweep/landscape'


def main():
    out={'scope':'CPU instrument/logic audit; existing G continues unchanged; no learned chooser evaluated.'}
    z=np.zeros(49)
    out['constant_rank_counterexample']={'current_spearman':GG.spearman(z,z),'correct_spearman':None,
        'reason':'Zero variance has no rank correlation; argsort twice assigns artificial ranks to ties.'}
    assert out['constant_rank_counterexample']['current_spearman']>.999
    # Marginally flat, perfectly context-predictable window choice.
    lp=np.eye(49)
    out['conditional_flat_counterexample']={'class_mean_spread':float(lp.mean(0).std()),
        'contextual_mean_gain':float(lp.max(1).mean()),'any_fixed_window_mean_gain':float(lp.mean(0).max()),
        'interpretation':'Class-average landscape can be flat while a context-aware chooser has 49x the gain.'}
    # A lagged error estimator can move while the world producing errors is entirely frozen.
    now,old=0.,0.;false=[]
    for _ in range(100):
        now+=.2*(1-now);old=.99*old+.01*now;false.append(abs(now-old))
    out['frozen_world_estimator_counterexample']={'true_world_error_before':1.,'true_world_error_after':1.,
        'max_estimated_progress':max(false),'after_100_updates':false[-1],
        'interpretation':'Progress of an error estimator is not necessarily progress of the world model.'}
    out['moving_input_counterexample']={'true_error':1.,'current_head_on_current_basis':1.,
        'past_head_on_current_basis':2.,'apparent_progress':1.,
        'construction':'b_old=(1,0), w_old=(1,2); b_new=(0,1), w_new=(2,1). Both own-time predictions are 1; applying old head to new basis gives 2.'}
    # Raw error and actual progress can correlate perfectly for wholly learnable examples.
    err=np.arange(1.,50.)
    out['learnable_error_tracking_counterexample']={'all_errors_reduce_by_fraction':.5,
        'rho_error_progress':float(spearmanr(err,.5*err).statistic),
        'interpretation':'Error-progress correlation alone is not evidence of unlearnable noise.'}
    if (DATA/'labels.npz').exists():
        lab=np.load(DATA/'labels.npz');ep,cls=lab['ep'],lab['cls'];odd=ep%2==1
        out['saved_landscapes']={};out['actual_rank_differences']=[]
        for world in ('w1','p1f'):
            files=sorted(DATA.glob(f'{world}_ckpt_*.npz'))
            out['saved_landscapes'][world]=[p.name for p in files]
            for pa,pb in zip(files,files[1:]):
                a,b=np.load(pa),np.load(pb)
                for key in GG.INSTR:
                    delta=a[key]-b[key]
                    for c in np.unique(cls):
                        m=cls==c;u=delta[m&odd].mean(0);v=delta[m&~odd].mean(0)
                        old=GG.spearman(u,v)
                        new=None if u.std()==0 or v.std()==0 else float(spearmanr(u,v).statistic)
                        if new is None or abs(old-new)>1e-6:
                            out['actual_rank_differences'].append({'world':world,'interval':[pa.stem,pb.stem],
                                'instrument':key,'class':str(c),'current':old,'tie_aware':new,
                                'changes_structure_bar':(old>=.5)!=(new is not None and new>=.5)})
        out['actual_rank_difference_count']=len(out['actual_rank_differences'])
        out['actual_structure_decision_changes']=sum(r['changes_structure_bar'] for r in out['actual_rank_differences'])
    ll=[json.loads(x) for x in (ROOT/'artifacts/experiments/20261101_beta_tsp/run/log.jsonl').read_text().splitlines()]
    cp=[r for r in ll if 'checkpoint' in r]
    out['actual_checkpoint_intervals']=[{'interval':[a['checkpoint'],b['checkpoint']],
        'frames':b['frames']-a['frames'],'updates':b['update']-a['update']} for a,b in zip(cp,cp[1:])]
    (HERE/'g_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    if (DATA/'summary.json').exists():
        d=json.loads((DATA/'summary.json').read_text())
        snap={'scope':'Descriptive completed G maps; no causal effect of a chooser is identified.',
              'sha256':{},'p1f':{}}
        for name in ('summary.json','meta.json','labels.npz'):
            with (DATA/name).open('rb') as f:snap['sha256'][name]=hashlib.file_digest(f,'sha256').hexdigest()
        for c in ('drink','wood','sapling','stone','coal','iron','random'):
            x=snap['p1f'][c]={}
            for inst in GG.INSTR:
                vals=[v[inst] for k,v in d['p1f'][c]['intervals'].items() if int(k.split('-')[0])>=2]
                x[inst]={'structured_intervals_after_1_2':sum(v['split_half_rho']>=.5 for v in vals),
                         'intervals':len(vals),'positive_consequence_3se':sum(
                             v.get('consequence_excess',{'est':0,'se':1})['est']>
                             3*v.get('consequence_excess',{'est':0,'se':1})['se'] for v in vals)}
                if c=='drink' and inst=='view':
                    x[inst]['examples']={k:v[inst] for k,v in d['p1f'][c]['intervals'].items()
                                         if k in ('2-3','5-6','6-7','9-10')}
        labels=np.load(DATA/'labels.npz');mask=labels['cls']=='random'
        z=np.load(DATA/'p1f_ckpt_09.npz')['view'][mask]-np.load(DATA/'p1f_ckpt_10.npz')['view'][mask]
        snap['signed_absolute_example']={
            'population':'P1-F random frames, view instrument, checkpoints 9 to 10',
            'mean_signed':float(z.mean()),'mean_absolute':float(abs(z).mean()),
            'mean_abs_of_window_mean':float(abs(z.mean(0)).mean()),
            'note':'Distinct summaries: G ranks signed average changes; the proposed chooser uses absolute estimated changes.'}
        (HERE/'g_completed_snapshot.json').write_text(json.dumps(snap,indent=2)+'\n')
    print('saved',HERE/'g_checks.json','actual changed flags',out.get('actual_structure_decision_changes'))


if __name__=='__main__':main()
