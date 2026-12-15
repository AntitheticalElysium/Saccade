"""Physical semantic scores and a marginal-preserving temporal falsification."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
import numpy as np
import torch
from shared import HERE,OUT,ALL,CORE,CELLS,ADJ,load,save,write,pins,ci,energy

BOOT={}
def summaries(values,mask):
    keys=list(values);v=torch.stack([values[k] for k in keys],1).double().numpy()[np.asarray(mask)]
    n=len(v)
    if not n:return {k:dict(n=0,mean=None,low=None,high=None) for k in keys}
    assert np.isfinite(v).all()
    if n not in BOOT:
        g=np.random.default_rng(2026101804);ix=g.integers(n,size=(4000,n))
        w=np.bincount((np.arange(4000)[:,None]*n+ix).ravel(),minlength=4000*n).reshape(4000,n)/n
        BOOT[n]=w
    b=BOOT[n]@v;point=v.mean(0);q=np.quantile(b,[.025,.975],axis=0)
    return {k:dict(n=n,mean=float(point[i]),low=float(q[0,i]),high=float(q[1,i])) for i,k in enumerate(keys)}

def shuffled(x):
    r,m,h=x.shape[:3];g=torch.Generator().manual_seed(2026101803)
    ix=torch.stack([torch.stack([torch.randperm(m,generator=g) for _ in range(h)],-1) for _ in range(r)])
    return x[torch.arange(r)[:,None,None],ix,torch.arange(h)[None,None,:]]

def score_checks():
    x=torch.tensor([[[0.,0.],[1.,1.]]]);y=torch.zeros(1,2)
    assert abs(float(energy(x[:,:1],y)))<1e-12
    direct=(torch.linalg.vector_norm(x-y[:,None],dim=-1).double().mean(1)-.5*torch.linalg.vector_norm(x[:,0]-x[:,1],dim=-1))/np.sqrt(2)
    assert torch.allclose(energy(x,y),direct,atol=1e-7,rtol=0)
    a=torch.tensor([[[0.,0.],[1.,1.]]]);b=torch.tensor([[[0.,1.],[1.,0.]]])
    assert torch.equal(a.sum(1),b.sum(1)) and float(energy(b,y)-energy(a,y))>.2
    return dict(deterministic_score_identity=True,off_diagonal_energy_identity=True,
        temporal_control_can_distinguish_equal_marginals=True)

def brier(p,y,M):
    p=p.double();y=y.double();empirical=(p-y).square()
    corrected=empirical-p*(1-p)/(M-1) if M>1 else empirical
    return empirical,corrected

def raw_metrics(z,t,stage):
    true_m=t['mob'][:,1:];true_h=t['hud'][:,1:,0].double();h0=t['hud'][:,0,0].double()
    h=z['hud'][...,0].double();R,M,H=h.shape;out={};horizons=(1,4,8,16)
    # Health is scored in native units; normalization is only for joint ES.
    out['health_bias_d16']=(h[:,:,-1].mean(1)-true_h[:,-1])
    out['health_MSE_d16']=(h[:,:,-1].mean(1)-true_h[:,-1]).square()
    out['health_mean_path_MAE']=(h.mean(1)-true_h).abs().mean(1)
    out['health_predicted_d16']=h[:,:,-1].mean(1)
    prev=torch.cat([h0[:,None,None].expand(-1,M,1),h[:,:,:-1]],2)
    decoded0=t['decoded_real']['hud'][:,0,0].double()
    altprev=torch.cat([decoded0[:,None,None].expand(-1,M,1),h[:,:,:-1]],2)
    hdrop=h<=prev-.5;hdropalt=h<=altprev-.5
    truedrop=true_h<=torch.cat([h0[:,None],true_h[:,:-1]],1)-.5
    out['health_drop_pred_rate']=hdrop.double().mean((1,2))
    out['health_drop_true_rate']=truedrop.double().mean(1)
    out['health_drop_pred_amount']=((prev-h).clamp_min(0)).mean((1,2))
    out['health_drop_true_amount']=(torch.cat([h0[:,None],true_h[:,:-1]],1)-true_h).clamp_min(0).mean(1)
    for HH in horizons:
        if stage=='recursive':out[f'health_sequence_ES_H{HH}']=energy(h[:,:,:HH]/9,true_h[:,:HH]/9)
        for label,ev in [('health_drop',hdrop),('health_drop_decoded_root',hdropalt)]:
            p=ev[:,:,:HH].any(-1).double().mean(1);y=truedrop[:,:HH].any(-1)
            bs,ub=brier(p,y,M);out[f'{label}_Brier_H{HH}']=bs;out[f'{label}_unbiased_Brier_H{HH}']=ub
            out[f'{label}_predicted_P_H{HH}']=p;out[f'{label}_true_P_H{HH}']=y.double()
    for label,m in z['mob'].items():
        xp=m[:,:,:,CELLS,:].double();yp=true_m[:,:,CELLS,:].double()
        bydepth=torch.stack([energy(xp[:,:,k].flatten(2),yp[:,k].flatten(1)) for k in range(H)],1)
        out[f'{label}_mob_frame_ES_mean']=bydepth.mean(1)
        for k in (0,3,7,15):out[f'{label}_mob_frame_ES_d{k+1}']=bydepth[:,k]
        for HH in horizons:
            if stage=='recursive':out[f'{label}_mob_sequence_ES_H{HH}']=energy(xp[:,:,:HH].flatten(2),yp[:,:HH].flatten(1))
        predadj=m[:,:,:,ADJ,0].any(-1);trueadj=true_m[:,:,ADJ,0].any(-1)
        out[f'{label}_zombie_adj_pred_rate']=predadj.double().mean((1,2))
        out[f'{label}_zombie_adj_true_rate']=trueadj.double().mean(1)
        for HH in horizons:
            pp=predadj[:,:,:HH].any(-1).double().mean(1);yy=trueadj[:,:HH].any(-1)
            bs,ub=brier(pp,yy,M);out[f'{label}_zombie_adj_Brier_H{HH}']=bs;out[f'{label}_zombie_adj_unbiased_Brier_H{HH}']=ub
        if stage=='recursive' and M>1:
            s=shuffled(xp)
            assert torch.equal(xp.sum(1),s.sum(1))
            sd=torch.stack([energy(s[:,:,k].flatten(2),yp[:,k].flatten(1)) for k in range(H)],1)
            assert torch.allclose(bydepth,sd,atol=1e-12,rtol=0)
            for HH in horizons:
                sh=energy(s[:,:,:HH].flatten(2),yp[:,:HH].flatten(1))
                out[f'{label}_mob_shuffled_minus_native_ES_H{HH}']=sh-out[f'{label}_mob_sequence_ES_H{HH}']
        # Counts are descriptive only; they cannot certify motion or distributions.
        for j,kind in enumerate(('zombie','cow','skeleton')):
            out[f'{label}_{kind}_count_d16']=m[:,:,-1,:,j].double().sum(-1).mean(1)
    return out

def reader_quality(t,masks):
    out={};true=t['mob'][:,1:];d=t['decoded_real'];hud=t['hud'][:,1:,:]
    for name,rootmask in masks.items():
        select=rootmask[:,None,None].expand(-1,16,63).clone();select[:,:,31]=False
        out[name]=dict(roots=int(rootmask.sum()),hud_MAE={},mob={})
        if not rootmask.any():continue
        for j,counter in enumerate(('health','food','drink','energy')):
            err=d['hud'][:,1:,j]-hud[...,j]
            out[name]['hud_MAE'][counter]=float(err[rootmask].abs().mean())
        for reader,m in d['mob'].items():
            out[name]['mob'][reader]={}
            for j,kind in enumerate(('zombie','cow','skeleton')):
                a=m[:,1:,:,j][select];b=true[...,j][select]
                tp=int((a&b).sum());npred=int(a.sum());ny=int(b.sum())
                out[name]['mob'][reader][kind]=dict(true_cells=ny,predicted_cells=npred,TP=tp,
                    recall=tp/ny if ny else None,precision=tp/npred if npred else None)
    # State-level sleeping readout checks are not forecast-selected strata.
    for state,mask in [('sleeping',t['sleep'][:,1:]),('awake',~t['sleep'][:,1:])]:
        err=d['hud'][:,1:,0]-hud[...,0]
        out['state_'+state]=dict(frames=int(mask.sum()),health_MAE=float(err[mask].abs().mean()) if mask.any() else None)
    return out

def run():
    torch.set_num_threads(4);checks=score_checks();t=load(OUT/'targets.pt')
    masks=dict(all=torch.ones(200,dtype=torch.bool),bright=t['bright'],dark=~t['bright'],
        root_mob_present=t['mob'][:,0].any((-1,-2)),root_zombie_present=t['mob'][:,0,:,0].any(-1),
        root_sleeping=t['sleep'][:,0],root_action_sleep=t['actions'][:,0]==6)
    z0=torch.zeros(200,1,16,63,3,dtype=torch.bool)
    root=t['mob'][:,0,None,None].expand(-1,1,16,-1,-1)
    h0=t['hud'][:,0,None,None].expand(-1,1,16,-1)
    branches={'empty_root_health':dict(mob={'real':z0,'bank':z0},hud=h0),
        'copy_root':dict(mob={'real':root,'bank':root},hud=h0)}
    paths=[]
    for stage,names in [('recursive',ALL),('teacher',CORE)]:
        for name in names:
            p=OUT/f'{stage}_{name}.pt'
            if p.exists():branches[f'{stage}/{name}']=load(p);paths.append(p)
    raw={};summary={}
    for name,z in branches.items():
        stage='teacher' if name.startswith('teacher/') else 'recursive';v=raw_metrics(z,t,stage);raw[name]=v
        summary[name]={group:summaries(v,mask) for group,mask in masks.items()}
        x=summary[name]['all'];print(json.dumps(dict(arm=name,mob_ES16=x.get('real_mob_sequence_ES_H16'),
            mob_frame_ES=x['real_mob_frame_ES_mean'],health_MAE=x['health_mean_path_MAE'])),flush=True)
    comparisons={}
    pairs=[(f'recursive/{x}', 'recursive/D_parent_ref') for x in ALL if x!='D_parent_ref']
    pairs += [(f'recursive/pi_s{s}',f'recursive/ic_s{s}') for s in (1,2)]
    pairs += [(f'recursive/pi_enter_s{s}',f'recursive/pi_s{s}') for s in (1,2)]
    pairs += [(f'recursive/{x}',f'teacher/{x}') for x in CORE]
    for a,b in pairs:
        if a not in raw or b not in raw:continue
        differences={metric:raw[a][metric]-raw[b][metric] for metric in sorted(raw[a].keys()&raw[b].keys())}
        comparisons[f'{a} minus {b}']={group:summaries(differences,mask) for group,mask in masks.items()}
    sources=pins([HERE/'PROTOCOL.md',HERE/'shared.py',HERE/'score_cpu.py',OUT/'targets.pt',*paths])
    save(OUT/'score_per_root.pt',dict(values=raw,masks=masks,source_sha256=sources))
    write(OUT/'scores.json',dict(checks=checks,roots=200,episodes=200,stage='exploratory_existing_DEV',
        lower_score_is_better=True,teacher_joint_forecast=False,reader_quality=reader_quality(t,masks),
        cohort_support={k:int(v.sum()) for k,v in masks.items()},summary=summary,paired_comparisons=comparisons,source_sha256=sources))

if __name__=='__main__':run()
