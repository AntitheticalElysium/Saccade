"""Episode-clustered counterfactual consequence scores, with named estimands."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json
import numpy as np
import torch
from binary_metrics import roc_auc_score,average_precision_score,checks as metric_checks
from common import *
import sys
sys.path.insert(0,str(ROOT))

WEIGHTS={}
def summary(values,seeds,mask):
    matrix=np.stack([torch.as_tensor(v).double().numpy() for v in values.values()],1);keys=list(values)
    out={};profiles={}
    for j,k in enumerate(keys):
        valid=np.asarray(mask)&np.isfinite(matrix[:,j]);profiles.setdefault(tuple(np.flatnonzero(valid)),[]).append(j)
    for indices,cols in profiles.items():
        ix=np.array(indices,dtype=int)
        if not len(ix):
            for j in cols:out[keys[j]]=dict(mean=None,low=None,high=None,roots=0,episodes=0)
            continue
        if indices not in WEIGHTS:
            chosen=seeds[ix];u,group=np.unique(chosen,return_inverse=True);G=len(u)
            rng=np.random.default_rng(2026101808);take=rng.integers(G,size=(4000,G))
            count=np.bincount((np.arange(4000)[:,None]*G+take).ravel(),minlength=4000*G).reshape(4000,G)
            denominator=count@np.bincount(group,minlength=G)
            WEIGHTS[indices]=(count[:,group]/denominator[:,None],G)
        W,G=WEIGHTS[indices];v=matrix[ix][:,cols];means=v.mean(0);b=W@v;lo,hi=np.quantile(b,[.025,.975],axis=0)
        for c,j in enumerate(cols):out[keys[j]]=dict(mean=float(means[c]),low=float(lo[c]),high=float(hi[c]),roots=len(ix),episodes=G)
    return out

def choice_probability(p):
    mask=p==p.amin(1,keepdim=True);return mask.double()/mask.sum(1,keepdim=True)

def action_metrics(p,y):
    p=p.double();y=y.double();R,A=p.shape
    less=y[:,:,None]>y[:,None,:];difference=p[:,:,None]-p[:,None,:]
    score=(difference>0).double()+.5*(difference==0).double();den=less.sum((1,2))
    auc=(score*less).sum((1,2))/den;auc[den==0]=float('nan')
    choose=choice_probability(p);risk=(choose*y).sum(1)
    effects=(p-p.mean(1,keepdim=True))-(y-y.mean(1,keepdim=True))
    q=p.clamp(1e-9,1-1e-9)
    result=dict(excess_Brier=(p-y).square().mean(1),Bernoulli_Brier=((p-y).square()+y*(1-y)).mean(1),
        Bernoulli_NLL=-(y*q.log()+(1-y)*torch.log1p(-q)).mean(1),
        action_centered_MSE=effects.square().mean(1),mean_root_pair_AUC=auc,
        expected_safe=1-risk,regret_to_label_oracle=risk-y.amin(1),predicted_death_mean=p.mean(1),
        true_death_mean=y.mean(1),predicted_action_spread=p.amax(1)-p.amin(1),all_actions_tied=(p.amax(1)==p.amin(1)).double())
    if A==17:
        predicted=p[:,6]-p[:,0];actual=y[:,6]-y[:,0]
        result.update(sleep_selected=choose[:,6],sleep_minus_noop_prediction=predicted,sleep_minus_noop_truth=actual,
            sleep_minus_noop_error=predicted-actual,sleep_minus_noop_squared_error=(predicted-actual).square())
    return result

def reward_metrics(p,y,probability,centers):
    from d4mj.agent import twohot,_symlog
    p=p.double();y=y.double();difference=p[:,:,None]-p[:,None,:];less=y[:,:,None]>y[:,None,:]
    den=less.sum((1,2));auc=(((difference>0).double()+.5*(difference==0).double())*less).sum((1,2))/den
    auc[den==0]=float('nan');choose=choice_probability(-p)
    effect=(p-p.mean(1,keepdim=True))-(y-y.mean(1,keepdim=True))
    target=twohot(_symlog(y.float()),centers.float()).double()
    assert (probability.sum(-1)-1).abs().max()<1e-5
    return dict(reward_MSE=(p-y).square().mean(1),reward_MAE=(p-y).abs().mean(1),
        reward_action_centered_MSE=effect.square().mean(1),reward_mean_root_pair_AUC=auc,
        selected_native_reward=(choose*y).sum(1),regret_to_single_branch_oracle=y.amax(1)-(choose*y).sum(1),
        canonical_mixture_CE=-(target*probability.double().clamp_min(1e-12).log()).sum(-1).mean(1),
        predicted_reward_mean=p.mean(1),actual_reward_mean=y.mean(1))

def ordering_metrics(risk,y):
    risk=risk.double();y=y.double();less=y[:,:,None]>y[:,None,:];d=risk[:,:,None]-risk[:,None,:]
    den=less.sum((1,2));auc=(((d>0).double()+.5*(d==0).double())*less).sum((1,2))/den;auc[den==0]=float('nan')
    choose=choice_probability(risk);selected=(choose*y).sum(1)
    return dict(mean_root_pair_AUC=auc,expected_safe=1-selected,regret_to_label_oracle=selected-y.amin(1),sleep_selected=choose[:,6])

def statistics_checks():
    p=torch.tensor([[.1,.2],[.4,.4]],dtype=torch.float64);y=torch.tensor([[.2,.8],[0.,1.]],dtype=torch.float64)
    v=action_metrics(p,y)
    assert torch.allclose(v['expected_safe'],torch.tensor([.8,.5],dtype=torch.float64))
    assert torch.allclose(v['mean_root_pair_AUC'],torch.tensor([1.,.5],dtype=torch.float64))
    assert torch.allclose(v['Bernoulli_Brier'],(p.square()-2*p*y+y).mean(1))
    # Explicitly verify unequal episode sizes against direct cluster resampling.
    seeds=np.array([1,1,2]);z=torch.tensor([1.,1.,-1.]);r=summary({'x':z},seeds,np.ones(3,bool))['x']
    g=np.random.default_rng(2026101808);take=g.integers(2,size=(4000,2))
    direct=np.array([np.concatenate([z.numpy()[seeds==j+1] for j in row]).mean() for row in take])
    assert abs(r['low']-np.quantile(direct,.025))<1e-7 and abs(r['high']-np.quantile(direct,.975))<1e-7
    WEIGHTS.clear()
    return dict(ties=True,within_root_AUC=True,full_Brier_identity=True,unequal_cluster_bootstrap=True)

def run(partial=False):
    torch.set_num_threads(4);checks={**statistics_checks(),**metric_checks()};dev=load(OUT/'dev.pt');P=dev['P'].double();seeds=dev['seeds'].numpy()
    reward_data=load(OUT/'reward_dev.pt')
    from d4mj.config import config_from_dict
    from d4mj.agent import _centers
    centers=_centers(config_from_dict(load(ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt')['config']))
    from decision_proxies import hud_health
    bank_path=ROOT/'artifacts/eda/oracle_v1/snap_bank_readers.pt';bank=load(bank_path)
    h0=hud_health(dev['tokens'][:,-1].float(),bank['heads']['hud']).double()
    visible=dev['visible'];z=visible[:,1071:1512].reshape(200,63,7)[:,:,0]>0
    adjacent=z[:,[22,30,32,40]].any(1);asleep=visible[:,1520].bool()
    masks=dict(all=np.ones(200,bool),root_sleeping=asleep.numpy(),root_zombie_adjacent=adjacent.numpy(),
        awake_adjacent_sleep_eligible=((~asleep)&adjacent&(visible[:,1515]*9<8.99)).numpy(),
        awake_sleep_ineligible=((~asleep)&(visible[:,1515]*9>=8.99)).numpy())
    raw={};sources=[OUT/'reward_dev.pt',bank_path];real_quality={};complete=[]
    # Trivial and FIT-only baselines distinguish probability/decision skill from
    # sparse-event accuracy. These have no learned world or DEV calibration.
    train=load(OUT/'train_tape.pt');fit=torch.tensor([i for i,s in enumerate(train['split']) if s=='FIT'])
    w=train['weight'][fit].double();dead=train['dead'][fit].double();action=train['action'][fit]
    action_prior=torch.tensor([float(((w*dead)[action==a].sum()+.5)/(w[action==a].sum()+1)) for a in range(17)],dtype=torch.float64)
    tapes=torch.stack([torch.stack([torch.cat([torch.tensor([a]),r['rec']]) for a in range(17)]) for r in dev['roots']])
    prior_death=1-(1-action_prior[tapes]).cumprod(-1)
    for H in (1,4,8,16):
        raw[f'baseline/no_death/H{H}']=action_metrics(torch.zeros(200,17),P[:,:,H-1])
        raw[f'baseline/FIT_action_hazard/H{H}']=action_metrics(prior_death[:,:,H-1],P[:,:,H-1])
    from d4mj.agent import twohot
    zero=torch.zeros_like(reward_data['reward']);zero_probability=twohot(zero,centers)
    raw['baseline/zero_reward/H1']=reward_metrics(zero,reward_data['reward'],zero_probability,centers)
    sources.append(OUT/'train_tape.pt')
    for name in NAMES:
        path=OUT/f'evaluation_{name}.pt'
        if not path.exists():
            assert partial,f'missing evaluation: {name}'
            continue
        e=load(path);sources.append(path);complete.append(name);assert e['real_context']==15
        for route in ROUTES:
            for seed in READER_SEEDS:
                key=f'{route}_r{seed}';logit=e['outputs'][key]['logit_alive'].double();cal=e['reader_metadata'][key]['calibration']
                for mode,scale,offset in [('calibrated',cal['scale'],cal['intercept']),('raw',1.,0.)]:
                    survival=torch.sigmoid(logit*scale+offset).cumprod(-1);paths=1-survival
                    for M in ([1] if e['M']==1 else [1,4,8]):
                        forecast=paths[:,:,:M].mean(2)
                        for H in (1,4,8,16):
                            label=f'{name}/{key}/{mode}/M{M}/H{H}'
                            v=action_metrics(forecast[:,:,H-1],P[:,:,H-1]);raw[label]=v
                            if mode=='calibrated' and M==e['M']:raw[label+'/escape5']=action_metrics(forecast[:,:5,H-1],P[:,:5,H-1])
                    cold_logit=e['cold8_H1'][key]['logit_alive'].double()
                    cold_forecast=(1-torch.sigmoid(cold_logit*scale+offset)).mean(2)
                    raw[f'{name}/{key}/{mode}/cold8_H1']=action_metrics(cold_forecast,P[:,:,0])
                native_reward=e['outputs'][key]['reward'][:,:,:,0].double().mean(2)
                raw[f'{name}/{key}/reward_forecast_H1']=reward_metrics(native_reward,reward_data['reward'],e['reward_H1_mixture'][key],centers)
                if route=='post':
                    observed=e['real_post_H1'][key]['logit_alive'].double()
                    p=1-torch.sigmoid(observed*cal['scale']+cal['intercept']);truth=dev['dead_key0'][:,:,0].double()
                    label=f'{name}/{key}/observed_key0_H1'
                    other=(32*P[:,:,0]-truth)/31;assert (other>=-1e-8).all() and (other<=1+1e-8).all()
                    rows=action_metrics(p,other);raw[label]=rows
                    pred=p.flatten().numpy();target=truth.flatten().numpy()
                    real_quality[label]=dict(classification_Brier=float((p-truth).square().mean()),
                        classification_AUROC=roc_auc_score(target,pred),classification_AP=average_precision_score(target,pred),
                        actual_dead=int(truth.sum()),examples=truth.numel(),
                        role='post-state reader classification on actual key0 successors; chooser judged on other31 keys, not a calibrated prior forecast')
                    for group,mask in [('SLEEP_action',torch.ones(200,dtype=torch.bool)),('awake_adjacent_sleep_eligible',torch.from_numpy(masks['awake_adjacent_sleep_eligible']))]:
                        pp=p[mask,6];yy=truth[mask,6]
                        if len(pp):real_quality[label+'/'+group]=dict(classification_Brier=float((pp-yy).square().mean()),
                            classification_AUROC=roc_auc_score(yy.numpy(),pp.numpy()),classification_AP=average_precision_score(yy.numpy(),pp.numpy()),
                            actual_dead=int(yy.sum()),examples=len(yy),role='matching observed key0 SLEEP successor classification, not readiness labels')
                    fork=e['real_fork_post_H1'][key];raw[f'{name}/{key}/observed_fork_reward_H1']=reward_metrics(fork['reward'],reward_data['reward'],fork['reward_probability'],centers)
                    fd=1-torch.sigmoid(fork['logit_alive'].double()*cal['scale']+cal['intercept']);fy=reward_data['terminated'].double()
                    real_quality[f'{name}/{key}/observed_fork_H1']=dict(classification_Brier=float((fd-fy).square().mean()),
                        classification_AUROC=roc_auc_score(fy.flatten().numpy(),fd.flatten().numpy()),
                        classification_AP=average_precision_score(fy.flatten().numpy(),fd.flatten().numpy()),actual_dead=int(fy.sum()),examples=fy.numel(),
                        role='post-state reader classification on the native-reward fork successor; correct fork terminal labels')
        for seed in READER_SEEDS:
            q=e['reward_only_H1'][f'r{seed}'];key=f'{name}/reward_only_r{seed}'
            raw[key+'/generated_H1']=reward_metrics(q['reward'].double().mean(2),reward_data['reward'],q['reward_probability'],centers)
            raw[key+'/observed_H1']=reward_metrics(q['real_reward'],reward_data['reward'],q['real_probability'],centers)
        # Existing HD/HL risks are only used for ordering/selection, never death calibration.
        old=ROOT/f'artifacts/eda/whiteboard/dv16_{name}.pt';history=load(old);sources.append(old)
        for kind in ('HD','HL'):
            risk=torch.stack([r[kind] for r in history]).double();choose=choice_probability(risk)
            raw[f'{name}/historical_{kind}/H16']=dict(expected_safe=1-(choose*P[:,:,15]).sum(1),
                regret_to_label_oracle=(choose*P[:,:,15]).sum(1)-P[:,:,15].amin(1),sleep_selected=choose[:,6])
        health=e['health'].double();drop=(health<=h0[:,None,None,None]-.5).any(-1).double().mean(2)
        loss=(h0[:,None,None,None]-health).clamp_min(0).amax(-1).mean(2)
        raw[f'{name}/same15_HUD_HD/H16']=ordering_metrics(drop,P[:,:,15])
        raw[f'{name}/same15_HUD_HL/H16']=ordering_metrics(loss,P[:,:,15])
    assert len(complete)==len(NAMES) or partial
    summarized={name:{group:summary(v,seeds,mask) for group,mask in masks.items()} for name,v in raw.items()}
    paired={}
    for pi in ('pi_s1','pi_s2'):
        if pi not in complete or 'D_parent_ref' not in complete:continue
        for seed in READER_SEEDS:
            a=f'{pi}/reward_only_r{seed}/generated_H1';b=f'D_parent_ref/reward_only_r{seed}/generated_H1'
            delta={k:raw[a][k]-raw[b][k] for k in raw[a]};paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
            for route in ROUTES:
                a=f'{pi}/{route}_r{seed}/reward_forecast_H1';b=f'D_parent_ref/{route}_r{seed}/reward_forecast_H1'
                delta={k:raw[a][k]-raw[b][k] for k in raw[a]};paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
                for H in (1,4,8,16):
                    a=f'{pi}/{route}_r{seed}/calibrated/M8/H{H}';b=f'D_parent_ref/{route}_r{seed}/calibrated/M1/H{H}'
                    delta={k:raw[a][k]-raw[b][k] for k in raw[a]};paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
                    a+='/escape5';b+='/escape5';delta={k:raw[a][k]-raw[b][k] for k in raw[a]}
                    paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
    for name in complete:
        M=1 if name=='D_parent_ref' else 8
        for seed in READER_SEEDS:
            a=f'{name}/reward_only_r{seed}/generated_H1';b=f'{name}/post_r{seed}/reward_forecast_H1'
            delta={k:raw[a][k]-raw[b][k] for k in raw[a]};paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
            for route in ROUTES:
                a=f'{name}/{route}_r{seed}/calibrated/M{M}/H1';b=f'{name}/{route}_r{seed}/calibrated/cold8_H1'
                delta={k:raw[a][k]-raw[b][k] for k in raw[a]};paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
            a=f'{name}/post_r{seed}/calibrated/M{M}/H16'
            for kind in ('HD','HL'):
                b=f'{name}/same15_HUD_{kind}/H16';delta={k:raw[a][k]-raw[b][k] for k in raw[b]}
                paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
            for H in (1,4,8,16):
                a=f'{name}/belief_r{seed}/calibrated/M{M}/H{H}';b=f'{name}/post_r{seed}/calibrated/M{M}/H{H}'
                delta={k:raw[a][k]-raw[b][k] for k in raw[a]};paired[a+' minus '+b]={group:summary(delta,seeds,mask) for group,mask in masks.items()}
    source=pins([HERE/'analyse_cpu.py',HERE/'binary_metrics.py',HERE/'PROTOCOL.md',HERE/'REWARD_AMENDMENT.md',HERE/'CONTEXT_AMENDMENT.md',HERE/'READER_ADEQUACY_AMENDMENT.md',HERE/'common.py',OUT/'dev.pt',*sources])
    save(OUT/'per_root_scores.pt',dict(values=raw,seeds=dev['seeds'],masks={k:torch.from_numpy(v) for k,v in masks.items()},source_sha256=source))
    write(OUT/'scores.json',dict(complete=len(complete)==len(NAMES),models=complete,statistics_checks=checks,
        roots=200,episodes=143,primary_real_context=15,cold_control='8-frameH1 only; also changes the native time position',
        cohort_counts={k:int(v.sum()) for k,v in masks.items()},summary=summarized,
        paired_comparisons=paired,real_post_H1_classification=real_quality,source_sha256=source,
        interpretation='Exploratory opened opportunity roots; native outcome reader transfer and actor-style survival products, no actor or BC replacement result. Belief/root hazard products beyondH1 do not establish correct chance-terminal coupling.'))
    for name in complete:
        M=1 if name=='D_parent_ref' else 8
        for seed in READER_SEEDS:
            key=f'{name}/post_r{seed}/calibrated/M{M}/H16';print(json.dumps(dict(name=key,summary=summarized[key]['all'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args();run(a.partial)
