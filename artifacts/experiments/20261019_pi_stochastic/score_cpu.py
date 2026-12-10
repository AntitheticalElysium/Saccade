"""Proper held-out distribution scores and the registered recursion resource gate."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import importlib.util
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261019_pi_failure_localization'))
sp=importlib.util.spec_from_file_location('localization_metrics',ROOT/'artifacts/experiments/20261019_pi_failure_localization/score_cpu.py');MET=importlib.util.module_from_spec(sp);sp.loader.exec_module(MET)
import scroll
def boot(x):
    x=x.double().numpy();g=np.random.default_rng(2026101901);ix=g.integers(len(x),size=(4000,len(x)));v=x[ix].mean(-1)
    return dict(mean=float(x.mean()),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)),episodes=len(x))
def energy(x,y):
    return MET.energy(x,y)*np.sqrt(x.shape[-1]) # unnormalized count-vector energy score.
def ratio(n,d):
    a=n.double().numpy();b=d.double().numpy();g=np.random.default_rng(2026101901);ix=g.integers(len(a),size=(4000,len(a)));den=b[ix].sum(-1);v=a[ix].sum(-1)[den>0]/den[den>0]
    return dict(mean=float(a.sum()/b.sum()) if b.sum() else None,low=float(np.quantile(v,.025)) if len(v) else None,high=float(np.quantile(v,.975)) if len(v) else None,n=int(b.sum()),episodes=int((b>0).sum()))
def run():
    torch.set_num_threads(4);panel=load(BASE/'panel.pt');facts=load(ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1/replayed_truth.pt')['facts'];v=facts['visible'].double();hud=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1)*9
    dy=hud[:,16:32]-hud[:,15:31];truth=panel['layouts'][:,16:32,:,:3].bool().clone();cur=panel['layouts'][:,15:31,:,:3].bool().clone();truth[:,:,31]=False;cur[:,:,31]=False
    tile=v[:,16:32,:1071].reshape(200,16,63,17).argmax(-1);same=(v[:,15:31,:1071].reshape(200,16,63,17).argmax(-1)==tile);same[:,:,31]=False
    pos=facts['position'];dpos=pos[:,16:32]-pos[:,15:31];sh=torch.full((200,16),-1,dtype=torch.long)
    for j,s in enumerate(scroll.SHIFTS):sh[(dpos==torch.tensor(s)).all(-1)]=j
    assert bool((sh>=0).all());fan=load(ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1/simulator_fan.pt')['facts']['mob'].clone();fan[:,:,:,31]=False
    test_contract=BASE/'learned_innovation/eval_u3000_h01/analysis_contract.json';test=json.loads(test_contract.read_text())['TEST'];cohorts=dict(bright=load(ROOT/'artifacts/eda/world_candidate_assessment_v1/targets.pt')['bright'],reader_TEST50=torch.tensor([r['episode_id'] in set(test) for r in panel['roots']]))
    source=pins([*identities(),Path(__file__),Path(MET.__file__),BASE/'panel.pt',ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1/replayed_truth.pt',ROOT/'artifacts/eda/pi_dynamics_diagnosis_v1/simulator_fan.pt',test_contract,ROOT/'artifacts/eda/world_candidate_assessment_v1/targets.pt'])
    report={};raw={};checks=[]
    for seed in (1,2):
        p=OUT/f'evaluation_s{seed}.pt'
        if not p.exists():continue
        z=load(p);assert z['complete'];source.update(pins([p]));native=z['results']['native'];row={};rr={}
        for arm,a in z['results'].items():
            pred=a['hud'].double().mean(1);delta=pred-hud[:,15:31];r=dict(counters={},mobs={},terrain={},camera_accuracy=float((a['shift']==sh[:,None]).double().mean()))
            rr[arm]=dict(mob={},terrain_good=(a['tile']==tile[:,None]).double().mean(1))
            for j,k in enumerate(('health','food','drink','energy')):r['counters'][k]=dict(delta_MSE=float((delta[...,j]-dy[...,j]).square().mean()),mean_delta=float(delta[...,j].mean()),true_delta=float(dy[...,j].mean()),down=MET.discrimination(-delta[...,j],dy[...,j]<=-.5))
            for reader in ('bank','real'):
                x=a['mob'][reader].double();xx=x.permute(0,2,1,3,4).flatten(0,1).flatten(-2);yy=truth.double().flatten(0,1).flatten(-2);es=MET.energy(xx,yy).reshape(200,16)
                counts=x.sum(-2);tc=truth.sum(-2).double();ces=energy(counts.permute(0,2,1,3).flatten(0,1),tc.flatten(0,1)).reshape(200,16)
                # Root H1 branches share the model's exact real history and outgoing action.
                fx=x[:,:,0].flatten(-2);fy=fan[:,:,0].double().flatten(-2);spread=torch.cdist(fx,fx).sum((1,2))/(z['M']*(z['M']-1));fan_es=(torch.cdist(fx,fy).mean((1,2))-.5*spread)/np.sqrt(fx.shape[-1])
                present=x.any(-2).double().mean(1);t=truth.any(-2);corr=present*(1-present)/(z['M']-1);brier=(present-t.double()).square()-corr
                mr=dict(joint_occupancy_ES=float(es.mean()),count_ES=float(ces.mean()),root_fan_ES=float(fan_es.mean()),types={})
                for j,k in enumerate(('zombie','cow','skeleton')):
                    mask=~cur[...,j].any(-1);pany=present[...,j];yt=t[...,j];nr=mask.sum(1);c=(counts[...,j]-tc[:,None,:,j]).abs().mean(1)
                    e1=energy(x[...,j].permute(0,2,1,3).flatten(0,1),truth[...,j].double().flatten(0,1)).reshape(200,16)
                    rr[arm]['mob'][reader+'_'+k+'_ES']=e1.mean(1)
                    absent=MET.discrimination(pany[mask][None],yt[mask][None]);absent.update(episodes=int(mask.any(1).sum()),positive_episodes=int((mask&yt).any(1).sum()),predicted_presence=float(pany[mask].mean()),
                        presence_Brier=ratio((brier[...,j]*mask).sum(1),nr),predicted_count_variance=float(counts[...,j].var(1,unbiased=False)[mask].mean()))
                    mr['types'][k]=dict(occupancy_ES=float(e1.mean()),count_MAE=float(c.mean()),new_type=absent)
                mr['cohorts']={co:dict(episodes=int(mask.sum()),joint_ES=float(es[mask].mean()),count_ES=float(ces[mask].mean())) for co,mask in cohorts.items()}
                r['mobs'][reader]=mr;rr[arm]['mob'][reader+'_joint_ES']=es.mean(1);rr[arm]['mob'][reader+'_count_ES']=ces.mean(1)
            good=rr[arm]['terrain_good'];selected=torch.ones_like(same);selected[:,:,31]=False
            # Correct-next-view accuracy; unchanged-terrain persistence excludes camera moves to avoid screen-coordinate shortcuts.
            stable=same&(sh==0)[...,None]
            r['terrain']['all_next_view']=ratio((good*selected).flatten(1).sum(-1),selected.flatten(1).sum(-1));r['terrain']['no_scroll_unchanged']=ratio((good*stable).flatten(1).sum(-1),stable.flatten(1).sum(-1))
            row[arm]=r
        contrast={};gate=True;reasons=[]
        for base in ('native','mean'):
            c={}
            for reader in ('bank','real'):
                for metric in ('joint_ES','zombie_ES','count_ES'):
                    key=reader+'_'+metric;cc=boot(rr['edm']['mob'][key]-rr[base]['mob'][key]);c[key]=cc
                    if metric in ('joint_ES','zombie_ES') and cc['high']>=0:gate=False;reasons.append(f'{base}:{key}:no_resolved_improvement')
            loss=ratio(((rr[base]['terrain_good']-rr['edm']['terrain_good'])*selected).flatten(1).sum(-1),selected.flatten(1).sum(-1));c['terrain_accuracy_loss']=loss
            if loss['high'] is None or loss['high']>.01:gate=False;reasons.append(f'{base}:terrain_loss_bound')
            contrast[base]=c
        report[str(seed)]=dict(arms=row,paired_EDM_minus=contrast,recursion_gate=gate,gate_failure_reasons=reasons);raw[str(seed)]=rr;checks.append(gate)
    result=dict(complete=len(report)==2,models=report,recursion_authorized_by_registered_gate=len(checks)==2 and all(checks),source_sha256=source)
    write(OUT/'scores.json',result);save(OUT/'score_rows.pt',dict(rows=raw,source_sha256=source));print(json.dumps(dict(complete=result['complete'],recursion_gate=result['recursion_authorized_by_registered_gate'],per_seed={s:r['gate_failure_reasons'] for s,r in report.items()})),flush=True)
if __name__=='__main__':run()
