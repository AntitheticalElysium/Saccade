"""Fixed held-out scoring, first run only after all fixed fits complete."""
import json, math
from pathlib import Path
import numpy as np
import torch
from study import HERE,SEEDS,load,sha,write
from target_learnability import restore as query_restore,predict
from continuous_controls import ARMS,restore as control_restore

def bce(p,y):
    p=np.clip(p.astype(float),1e-12,1-1e-12)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def mutual_information(bit,code):
    # Empirical plug-in MI, evaluation labels only. No reader fitted on TEST.
    table=np.zeros((2,2),float)
    for a in (0,1):
        for z in (0,1):table[a,z]=np.mean((bit==a)&(code==z))
    denom=table.sum(0,keepdims=True)*table.sum(1,keepdims=True)
    use=table>0
    return float(np.sum(table[use]*np.log(table[use]/denom[use])))

def metric(q,data,audit):
    s=audit['s'];truth=np.where(np.arange(2)[None,:]==s[:,None],.9,.1)
    a=q.argmax(1);wrong=(a!=s).astype(float)
    native=data['fork_counts'].astype(float)/64
    fork=bce(q,native).mean(1);exact=bce(q,truth).mean(1)
    out=dict(fork_logloss=float(fork.mean()),expected_logloss=float(exact.mean()),
             logloss_by_action=bce(q,native).mean(0).tolist(),
             action_accuracy=float(1-wrong.mean()),rare_state_accuracy=float((a[s==1]==1).mean()),
             common_state_accuracy=float((a[s==0]==0).mean()),regret=float(.8*wrong.mean()),
             forecast_probability_rmse=float(np.sqrt(np.mean((q-truth)**2))),
             information_S_nats=mutual_information(s,a),
             information_N_nats=[mutual_information(audit['nuisance'][:,j],a) for j in (0,1)],
             rare_roots=int((s==1).sum()))
    return out,dict(fork_logloss=fork,expected_logloss=exact,regret=.8*wrong,action_accuracy=1-wrong)

def bootstrap(v):
    # Conditional on these three fixed fits; each independent episode is a unit.
    rng=np.random.default_rng(2026101959);n=len(v);est=[]
    for _ in range(0,2000,20):
        ix=rng.integers(n,size=(20,n));est.extend(v[ix].mean(1).tolist())
    return dict(mean=float(v.mean()),ci95=np.quantile(est,[.025,.975]).tolist(),
                unit='independent TEST episode; conditional on the three fitted seeds')

def evaluate():
    torch.set_num_threads(2)
    for seed in SEEDS:
        for name in ('history','last'):assert (HERE/f'query_runs/{name}_seed{seed}/complete.json').exists()
        for arm in ARMS:assert (HERE/f'continuous_runs/{arm}_seed{seed}/complete.json').exists()
    manifest=json.loads((HERE/'data_manifest.json').read_text())
    for v in manifest.values():
        for file,h in v['sha256'].items():assert sha(HERE/'data'/file)==h
    allresults={};rootvalues={};arrays={};models={}
    for seed in SEEDS:
        models[('native_profile',seed)]=query_restore(True,seed)
        models[('no_history',seed)]=query_restore(False,seed)
        for arm in ARMS:models[(arm,seed)]=control_restore(arm,seed)
    for split in ('test16','test32'):
        data=load(split);audit=dict(np.load(HERE/f'data/{split}_audit.npz'))
        allresults[split]={};rootvalues[split]={}
        for (name,seed),model in models.items():
            q=predict(model,data);metrics,roots=metric(q,data,audit)
            erase=predict(model,data,'erase');swap=predict(model,data,'swap');visible=predict(model,data,'visible')
            controls={}
            for label,values in [('erase_cue',erase),('swap_nuisance',swap),('cue_visible_now',visible)]:
                controls[label]=metric(values,data,audit)[0]
            metrics['controls']=controls
            metrics['nuisance_swap_probability_rmse']=float(np.sqrt(np.mean((swap-q)**2)))
            metrics['action_changes_under_swap']=int((q.argmax(1)!=swap.argmax(1)).sum())
            if name!='no_history':
                with torch.no_grad():
                    attention=[]
                    for start in range(0,len(data['x']),1024):
                        h=model.frame(2*torch.tensor(data['x'][start:start+1024],dtype=torch.float32)-1)
                        attention.append(model.attention(h).softmax(1)[:,0,0].numpy())
                    metrics['attention_mass_on_historical_cue']=float(np.concatenate(attention).mean())
            allresults[split][f'{name}_seed{seed}']=metrics
            rootvalues[split][(name,seed)]=roots
            arrays[f'{split}_{name}_seed{seed}']=q
    summary={};paired={}
    for split,rows in allresults.items():
        summary[split]={}
        for name in ('predictive','sum','constrained','native_profile','no_history'):
            results=[rows[f'{name}_seed{s}'] for s in SEEDS]
            summary[split][name]={key:float(np.mean([r[key] for r in results])) for key in
                ('fork_logloss','expected_logloss','action_accuracy','rare_state_accuracy','regret',
                 'forecast_probability_rmse','information_S_nats','nuisance_swap_probability_rmse')}
        paired[split]={}
        for treatment,control in [('sum','predictive'),('constrained','predictive'),('constrained','sum'),('native_profile','no_history')]:
            label=f'{treatment}_minus_{control}';paired[split][label]={}
            for key in ('fork_logloss','regret','action_accuracy'):
                diffs=np.mean([rootvalues[split][(treatment,s)][key]-rootvalues[split][(control,s)][key] for s in SEEDS],axis=0)
                paired[split][label][key]=bootstrap(diffs)
    cal=json.loads((HERE/'continuous_calibration.json').read_text());threshold=np.array(cal['threshold_by_action'])
    satisfaction={}
    for s in SEEDS:
        score=np.array(allresults['test16'][f'constrained_seed{s}']['logloss_by_action'])
        satisfaction[str(s)]=dict(score=score.tolist(),threshold=threshold.tolist(),satisfies=bool((score<=threshold).all()))
    # Verify the analytic regret bound on exact expected scores, independent of fork sampling.
    h=-.1*math.log(.1)-.9*math.log(.9);coefficient=.8/(math.log(2)-h)
    bound={}
    for split,rows in allresults.items():
        bound[split]={}
        for label,values in rows.items():
            rhs=coefficient*(values['expected_logloss']-h)
            assert values['regret']<=rhs+1e-10
            bound[split][label]=dict(actual_regret=values['regret'],upper_bound=rhs)
    write(HERE/'test_results.json',allresults);write(HERE/'aggregate.json',summary)
    write(HERE/'paired_intervals.json',paired);write(HERE/'constraint_satisfaction.json',satisfaction)
    write(HERE/'bound_verification.json',bound)
    np.savez_compressed(HERE/'test_predictions.npz',**arrays)
    print(json.dumps(dict(summary=summary,constraint_satisfaction=satisfaction)),flush=True)

if __name__=='__main__':evaluate()
