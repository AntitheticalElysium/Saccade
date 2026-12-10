"""No new fitting: audit the failed fixed gate, support and immutable evidence."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *

def run():
    settings();data=load(OUT/'targets.pt');c=load(OUT/'reference/calibration.pt')
    result=json.loads((OUT/'reference/result.json').read_text());assert result['complete'] and not result['gate_pass']
    roots=data['roots'];n=len(c['fit']);assert n==512
    src=pins([HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),OUT/'targets.pt',OUT/'reference/result.json',OUT/'reference/calibration.pt'])
    assert all(sha(ROOT/p)==h for p,h in result['source_sha256'].items())
    assert not (OUT/'training/result.json').exists() and not list((OUT/'training').glob('*_u1000.pt'))
    types=load(OUT/'bank.pt')['type_names'];V=c['V'];rows={};episode_groups={}
    for subset,mask in [('fit_oof',c['fit']),('cal',c['cal'])]:
        rr=torch.where(mask)[0];mu=data['y'][rr].float();mu2=data['y2'][rr].float()
        pred=dict(history_blind=c['pred0'][rr].float(),copy=data['copy'][rr,None].float().expand(-1,17,-1,-1,-1),
                  full=c['pred_full'][rr].float(),latest=c['pred_latest'][rr].float())
        assert all(torch.isfinite(p).all() for p in pred.values())
        groups={}
        for i,r in enumerate(rr.tolist()):groups.setdefault(roots[r]['episode_id'],[]).append(i)
        def ep(a):return torch.stack([a[ix].mean(0) for ix in groups.values()])
        risks={};actions={}
        yc=mu-mu.mean(1,keepdim=True)
        for name,p in pred.items():
            # Correct individual-key risk includes target variance rather than treating key means as realized states.
            risk=((p.square()-2*p*mu+mu2)/V).mean((1,3,4))
            contrast=((p-p.mean(1,keepdim=True)-yc).square()/V).mean((1,3,4))
            risks[name]=risk;actions[name]=contrast
        rows[subset]=dict(roots=len(rr),episodes=len(groups),
            proper_risk_by_type={name:dict(zip(types,ep(risk).mean(0).tolist())) for name,risk in risks.items()},
            action_contrast_risk_by_type={name:dict(zip(types,ep(risk).mean(0).tolist())) for name,risk in actions.items()},
            full_history_gain_by_type={t:bootstrap_mean(ep(risks['latest']-risks['full'])[:,j].numpy()) for j,t in enumerate(types)},
            post_gate_action_checks={f'{baseline}_minus_full_{h}':bootstrap_mean(ep(actions[baseline]-actions['full'])[:,tt].mean(1).numpy())
                for baseline in ('history_blind','latest') for h,tt in [('h1',[0,2]),('h4',[1,3])]})
    support=c['support'];support_details={}
    for j,t in enumerate(types):
        ss=support[j]
        support_details[t]=dict(total=int(ss.sum()),out_of=int(ss.numel()),map=int(ss[:63].sum()),hud=int(ss[63:].sum()),
            by_scale=ss.reshape(81,3,16).sum((0,2)).tolist(),positions_with_any=int(ss.any(-1).sum()))
    sensitivity={}
    for seed in (1,2):
        a=load(OUT/f'reference/belief_s{seed}_full.pt');b=load(OUT/f'reference/belief_s{seed}_latest.pt')
        sensitivity[str(seed)]=dict(belief_history_rms=float((a['b'].float()-b['b'].float()).square().mean().sqrt()),
            action_token_history_rms=float((a['h'].float()-b['h'].float()).square().mean().sqrt()),
            belief_action_rms=float((a['b'][:,1:].float()-a['b'][:,:1].float()).square().mean().sqrt()))
        del a,b
    native={}
    for subset in ('fit','cal','audit','dev'):
        chosen=[r for r in roots if r['split']==subset];any_reward=set();action_reward=set();health=set();drink=set();death=set();arrivals=set();variability=set()
        root_reward=0;root_action=0
        for r in chosen:
            z=load(OUT/f"native/{r['id']}.pt");rw=z['reward'].float().sum(-1);mean=rw.mean(1);eid=r['episode_id']
            if bool((rw.abs()>1e-8).any()):any_reward.add(eid);root_reward+=1
            if float(mean.max()-mean.min())>1e-8:action_reward.add(eid);root_action+=1
            if bool((z['stats'][:,:,1,0]<z['base'][0]).any()):health.add(eid)
            if bool((z['stats'][:,:,1,2]<z['base'][2]).any()):drink.add(eid)
            if bool(z['dead'][:,:,-1].any()):death.add(eid)
            if bool((z['stats'][:,:,1,15:18]>z['base'][15:18]).any()):arrivals.add(eid)
            if bool((rw[:,0]-rw[:,1]).abs().max()>1e-8):variability.add(eid)
        native[subset]=dict(roots=len(chosen),episodes=len({r['episode_id'] for r in chosen}),reward_episodes=len(any_reward),
            reward_roots=root_reward,action_differentiated_reward_episodes=len(action_reward),action_differentiated_reward_roots=root_action,
            health_drop_episodes=len(health),drink_drop_episodes=len(drink),terminal_episodes=len(death),
            native_mob_count_increase_episodes=len(arrivals),reward_key_variability_episodes=len(variability),
            role='evaluation-only support counts; not used to alter any sampling, targets, reference or gate')
    costs=dict(collection_seconds=json.loads((OUT/'data_manifest.json').read_text())['elapsed_seconds'],
        shared_encoding_seconds=json.loads((OUT/'encoding.json').read_text())['seconds'],reference_seconds=result['reference_seconds'],
        body_continuation_updates=0,head_reference_updates=2400,matched_arm_cost_comparison='not measured; reference gate failed')
    report=dict(complete=True,gate='failed only the history aggregate',risks=rows,support=support_details,
        frozen_input_sensitivity=sensitivity,native_evaluation_support=native,costs=costs,
        source_sha256=src,all_reference_source_pins_unchanged=True,parents_unchanged=True,
        no_continuation_or_actor=True,scope='No fits, no reference changes; post-gate diagnostics only. Scalar-vs-SIMPLE remains untested.')
    write(OUT/'audit.json',report);log(stage='audit_complete',costs=costs)
    assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
