"""Paired episode scoring; primary family/endpoints fixed before continuation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import ast
BASE=OUT;OUT=BASE/'corrected_followthrough'
METRIC_SOURCES={
    'auc_tie':ROOT/'artifacts/experiments/20261016_spatial_encoder/spatial_eval_v2.py',
    'grouped_ap':ROOT/'artifacts/experiments/20261017_frozen_state_audit/metric_falsifiers.py',
}

def ranking_metrics():
    # Reuse the already audited tie-safe metrics without importing campaign code.
    # sklearn is absent in the fixed environment; metric definitions are unchanged.
    namespace={'torch':torch}
    for name,path in METRIC_SOURCES.items():
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    auc,ap=namespace['auc_tie'],namespace['grouped_ap']
    for y in (torch.tensor([1,1,0,0]),torch.tensor([0,0,1,1])):
        assert auc(torch.zeros(4),y)==.5 and ap(torch.zeros(4),y)==.5
    s=torch.tensor([.1,.4,.4,.9]);y=torch.tensor([0,1,0,1]).bool()
    pair=s[y,None]-s[None,~y]
    assert auc(s,y)==float(((pair>0).double()+.5*(pair==0)).mean())
    assert abs(ap(s,y)-5/6)<1e-12
    return auc,ap

def run():
    settings();auc,ap=ranking_metrics();reader=json.loads((OUT/'readers/result.json').read_text());assert reader['complete']
    labels=load(OUT/'evaluation/native_labels.pt');src=pins([Path(__file__),HERE/'CORRECTION_03.md',HERE/'FOLLOWTHROUGH_PROTOCOL.md',HERE/'FOLLOWTHROUGH_EVAL_DETAILS.md',
        OUT/'readers/result.json',OUT/'training/result.json',OUT/'evaluation/native_labels.pt',OUT/'calibration.json',
        HERE/'EVAL_ENVIRONMENT_NOTE.md',*METRIC_SOURCES.values()])
    all_scores={};all_results={}
    for subset in ('audit','dev'):
        models={};roots=None;truth=None;ri=None
        for seed in (1,2):
            for arm in ('parent','simple','regret'):
                for condition in ('full','latest'):
                    name=f's{seed}_{arm}_{condition}';q=load(OUT/f'readers/{name}_native.pt');indices=q['root_indices'][subset]
                    if ri is None:ri=indices;truth=labels['y'][ri].float();roots=[labels['roots'][i] for i in ri.tolist()]
                    assert torch.equal(ri,indices)
                    f=load(OUT/f'readers/{name}_future.pt')['scores'][subset]
                    models[name]=dict(pred=q['prediction'][subset],future=f)
        groups={}
        for i,r in enumerate(roots):groups.setdefault(r['episode_id'],[]).append(i)
        def ep(x):return torch.stack([x[ii].mean(0) for ii in groups.values()])
        native_metrics={};future_metrics={};effects={};yc=truth[:,:,:,1].mean(2);yc=yc-yc.mean(1,keepdim=True)
        for name,q in models.items():
            native_metrics[name]={};future_metrics[name]={}
            for family,pred in q['pred'].items():
                err=(pred[:,:,None]-truth[:,:,:,:pred.shape[-1]]).square().mean(2).mean(1)
                action=((pred[:,:,1]-pred[:,:,1].mean(1,keepdim=True)-yc).square()).mean(1)
                entry=dict(risk=dict(zip(labels['names'][:pred.shape[-1]],ep(err).mean(0).tolist())),h4_reward_action_mse=float(ep(action).mean()))
                if family=='linear':
                    event={}
                    for j in range(4,12):
                        yy=(truth[:,:,:,j]<0).flatten();score=(-pred[:,:,j,None].expand(-1,-1,2)).flatten()
                        event[labels['names'][j]]=dict(positive_branches=int(yy.sum()),positive_episodes=sum(bool((truth[ii,:,:,j]<0).any()) for ii in groups.values()),
                            auc=auc(score,yy),ap=ap(score,yy))
                    entry['counter_decrement_ranking']=event
                native_metrics[name][family]=entry;effects[name,family]=dict(risk=err,action=action)
            future_metrics[name]={k:float(ep(v.mean(1)).mean()) for k,v in q['future'].items()}
        all_results[subset]={}
        for family in ('mlp','linear'):
            pairs={};vectors={k:[] for k in ('action_gain','history_gain','real_reward_gain','future_gain','continue_h1_gain','continue_h4_gain')};parent_vectors={}
            for seed in (1,2):
                sf=effects[f's{seed}_simple_full',family];sl=effects[f's{seed}_simple_latest',family]
                rf=effects[f's{seed}_regret_full',family];rl=effects[f's{seed}_regret_latest',family];pf=effects[f's{seed}_parent_full',family]
                def fv(arm):return models[f's{seed}_{arm}_full']['future']['fresh'].mean(1)
                values=dict(action_gain=sf['action']-rf['action'],history_gain=(rl['risk'][:,1]-rf['risk'][:,1])-(sl['risk'][:,1]-sf['risk'][:,1]),
                    real_reward_gain=sf['risk'][:,1]-rf['risk'][:,1],future_gain=fv('simple')-fv('regret'),
                    continue_h1_gain=sf['risk'][:,2]-rf['risk'][:,2],continue_h4_gain=sf['risk'][:,3]-rf['risk'][:,3])
                pairs[str(seed)]={k:bootstrap_mean(ep(v).numpy()) for k,v in values.items()}
                for k,v in values.items():vectors[k].append(ep(v))
                parent_vectors[str(seed)]={}
                for arm in ('simple','regret'):
                    a=effects[f's{seed}_{arm}_full',family]
                    parent_vectors[str(seed)][arm]=dict(action_gain=bootstrap_mean(ep(pf['action']-a['action']).numpy()),
                        real_reward_gain=bootstrap_mean(ep(pf['risk'][:,1]-a['risk'][:,1]).numpy()),future_gain=bootstrap_mean(ep(fv('parent')-fv(arm)).numpy()))
            combined={k:bootstrap_mean(torch.stack(v).mean(0).numpy()) for k,v in vectors.items()}
            direction=all(pairs[str(s)][k]['mean']>0 for s in (1,2) for k in ('action_gain','history_gain','real_reward_gain'))
            ci=all(combined[k]['low']>0 for k in ('action_gain','history_gain','real_reward_gain'))
            no_harm=all(combined[k]['high']>=0 for k in ('future_gain','continue_h1_gain','continue_h4_gain'))
            all_results[subset][family]=dict(seed_pairs=pairs,seed_mean=combined,both_seed_direction_pass=direction,primary_intervals_pass=ci,
                no_resolved_guard_deterioration=no_harm,statistical_retention_support=direction and ci and no_harm,parent_comparisons=parent_vectors)
        baseline=load(OUT/'readers/baselines.pt')['scores'][subset];assert torch.equal(ri,baseline['root_indices']);base_metrics={}
        for name in ('constant','action_only'):
            p=baseline[name];risk=(p[:,:,None]-truth).square().mean(2).mean(1)
            action=((p[:,:,1]-p[:,:,1].mean(1,keepdim=True)-yc).square()).mean(1)
            base_metrics[name]=dict(risk=dict(zip(labels['names'],ep(risk).mean(0).tolist())),action_h4=float(ep(action).mean()))
        pc=load(OUT/'readers/true_future_raw_key0_native.pt');assert torch.equal(ri,pc['root_indices'][subset]);pc_metrics={}
        for family,p in pc['prediction'][subset].items():
            err=(p-truth[:,:,0,:p.shape[-1]]).square().mean(1)
            pc_metrics[family]=dict(risk=dict(zip(labels['names'][:p.shape[-1]],ep(err).mean(0).tolist())),scope='Realized key0 future+current Raw inputs and key0 labels; not a forecast/oracle law')
        reward_ep=sum(bool((truth[ii,:,:,:2]!=0).any()) for ii in groups.values())
        action_ep=sum(bool((truth[ii,:,:,1].mean(2).amax(1)-truth[ii,:,:,1].mean(2).amin(1)>1e-8).any()) for ii in groups.values())
        death_ep=sum(bool((truth[ii,:,:,3]<1).any()) for ii in groups.values())
        support=dict(roots=len(roots),episodes=len(groups),reward_episodes=reward_ep,reward_action_opportunity_episodes=action_ep,terminal_episodes=death_ep,
            reward_endpoint_support_20=reward_ep>=20 and action_ep>=20,continuation_event_support_20=death_ep>=20,
            history_necessary_episode_count='unknown; no inference from event presence alone')
        all_scores[subset]=dict(native=native_metrics,future=future_metrics,baselines=base_metrics,true_future_positive_control=pc_metrics,support=support)
    train=json.loads((OUT/'training/result.json').read_text());ref=json.loads((BASE/'reference/result.json').read_text())
    corrected_calibration=json.loads((OUT/'calibration.json').read_text());cost={}
    for seed in (1,2):
        s=train['timing'][f's{seed}_simple'];r=train['timing'][f's{seed}_regret'];st=s['optimizer_seconds']+s['monitor_seconds'];rt=r['optimizer_seconds']+r['monitor_seconds']
        cost[str(seed)]=dict(simple_optimizer_monitor_seconds=st,regret_optimizer_monitor_seconds=rt,matched_ratio=rt/st,
            matched_ratio_le1p25=rt/st<=1.25,shared_head_warmup_seconds=s['warmup_seconds'],regret_reference_share_seconds=ref['reference_seconds']/2,
            baseline_algebra_share_seconds=corrected_calibration['seconds']/2,
            training_plus_reference_ratio=(rt+(ref['reference_seconds']+corrected_calibration['seconds'])/2+s['warmup_seconds']/2)/(st+s['warmup_seconds']/2))
    result=dict(complete=True,primary_subset='dev',primary_reader='mlp',contrasts=all_results,scores=all_scores,cost=cost,
        reference_history_gate_failed=True,scope='Prospectively specified exploratory comparison after failed original gate; accessible readout retention only, no native world/decision gain',source_sha256=src)
    write(OUT/'result.json',result);log(stage='followthrough_scoring_complete',primary=all_results['dev']['mlp'],support=all_scores['dev']['support'],cost=cost)
    assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
