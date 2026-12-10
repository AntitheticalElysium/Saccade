"""CPU instrument falsification and corpus contract checks. No learned-model changes or GPU work."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json,hashlib
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def adam_delta(g,m,v,step=10000):
    p=torch.nn.Parameter(torch.tensor([1.],dtype=torch.float64))
    o=torch.optim.AdamW([p],lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    o.state[p]={'step':torch.tensor(float(step)),'exp_avg':torch.tensor([m],dtype=torch.float64),
                'exp_avg_sq':torch.tensor([v],dtype=torch.float64)}
    p.grad=torch.tensor([g],dtype=torch.float64)
    torch.nn.utils.clip_grad_norm_([p],1.)
    o.step()
    return float(p.detach()[0]-1)


def optimizer_case(g0,g1,m,v):
    lr,b2,eps,step=1e-4,.999,1e-8,10000
    pre=lr/(np.sqrt(v/(1-b2**step))+eps)
    cu=g0*min(1.,1/abs(g0))
    sat=lr/(np.sqrt((b2*v+(1-b2)*cu**2)/(1-b2**(step+1)))+eps)
    d0,d1=adam_delta(g0,m,v),adam_delta(g1,m,v)
    return dict(uniform_gradient=g0,condition_gradient=g1,m=m,v=v,
                b2_linear_score=pre*(g1-g0),b2_saturating_score=sat*(g1-g0),
                actual_target_loss_improvement=d0-d1,scope='unit counterexample with validation loss L(theta)=theta; not a measured Saccade transfer result')


def main():
    torch.set_num_threads(2)
    out={}
    a=optimizer_case(.5,1.,.001,1e-6)
    assert a['b2_linear_score']>0 and a['b2_saturating_score']>0 and a['actual_target_loss_improvement']<0
    b=optimizer_case(1.,10.,0.,1e-6)
    assert b['b2_saturating_score']>1e-3 and abs(b['actual_target_loss_improvement'])<1e-10
    out['optimizer_counterexamples']={'opposite_sign':a,'clipping_removes_added_update':b}
    rng=np.random.default_rng(610311)
    x=rng.normal(size=(1000,2));A=np.diag([2.,1.]);R=np.array([[0.,-1.],[1.,0.]])
    y=x@A.T;bias=np.array([.1,0.]);old_pred=y+bias;new_x=x@R.T;new_y=y@R.T;new_pred=new_x@A.T+bias
    old_loss=np.mean((old_pred-y)**2);new_loss=np.mean((new_pred-new_y)**2)
    step0=np.mean((y-x)**2);step1=np.mean((new_y-new_x)**2)
    xx=np.concatenate([x,y]);yy=xx@R.T;fit=np.linalg.lstsq(xx[:1000],yy[:1000],rcond=None)[0]
    resid=np.mean((xx[1000:]@fit-yy[1000:])**2)
    rel_step=(step1-step0)/step0;rel_loss=(new_loss-old_loss)/old_loss
    flagged=bool(abs(rel_step)>=.5*abs(rel_loss) or resid>=step1)
    assert not flagged and new_loss>100*old_loss and resid<1e-20
    out['b1_rotation_counterexample']=dict(old_loss=old_loss,new_loss=new_loss,relative_step_change=rel_step,
        linear_drift_residual=resid,flagged_contaminated=flagged,
        scope='Exact representation rotation with unchanged predictor; falsifies a clean-bill interpretation of the flag, not an empirical Saccade result')
    theta=torch.tensor(1.,requires_grad=True);w=torch.tensor(0.,requires_grad=True)
    loss=(w-theta.detach())**2
    derivative=torch.autograd.grad(loss,theta,allow_unused=True)[0]
    changes={str(e):((1+e)**2-1)/e for e in (1e-2,1e-4,1e-6)}
    assert derivative is None and abs(changes['1e-06']-2)<1e-4
    out['detached_target_motion']=dict(autograd_encoder_gradient=0.,actual_loss_change_per_unit_step=changes,
                                     conclusion='Omitting target derivatives can omit a FIRST-order change, not only a second-order effect')
    B=importlib.import_module('artifacts.experiments.20261031_learned_fixation_sweep.progress')
    L=dict(np.load(B.S.LABELS/'s0_train400_labels.npz'));split=B.D.load_split(B.TR.load_cfg())
    where={(e.shard,e.slot) for e in split['train']};keep=np.array([(int(s),int(t)) in where for s,t in zip(L['ep_shard'],L['ep_slot'])])
    part={e:r%6 for r,e in enumerate(np.flatnonzero(keep))}
    out['train_groups']={}
    for c in B.CLASSES:
        rows=B.pick(B.classes_at(L,c,8,7,keep),part,16,6,np.random.default_rng(2031))
        out['train_groups'][c]=[len(r) for r in rows]
    Ld=B.S.first_episodes(dict(np.load(B.S.LABELS/'s0_dev_labels.npz')),150)
    C=B.LA.cell_classes(Ld);so=np.r_[0,np.cumsum(Ld['ep_T']+1)];valid=np.ones(len(C),bool);valid[so[:-1]]=False
    selected=np.zeros(len(C),bool)
    for e,T in enumerate(Ld['ep_T']):
        for start in range(0,int(T)+1-72+1,64):selected[so[e]+start+8:so[e]+start+72]=True
    odd=np.repeat(np.arange(150)%2==1,Ld['ep_T']+1)
    out['b1_populations']={}
    for k,c in enumerate(B.LA.CLASSES[:-2]):
        n=int((C[valid]==k).sum());nsel=int((C[selected]==k).sum());first=int((C[odd&~valid]==k).sum())
        out['b1_populations'][c]=dict(copy_transition_cells=n,loss_window_cells=nsel,loss_coverage=nsel/max(n,1),initial_cells_in_drift=first)
    out['checkpoint_schedule']={}
    for name,folder in [('w1','artifacts/saccade_m0/p1_world1'),('p1f','artifacts/experiments/20261030_p1_guided/run')]:
        logs=[json.loads(x) for x in (ROOT/folder/'log.jsonl').read_text().splitlines()]
        out['checkpoint_schedule'][name]=[(r['checkpoint'],r['update'],r['frames']) for r in logs if 'checkpoint' in r]
    out['source_sha256']=hashlib.sha256((ROOT/'artifacts/experiments/20261031_learned_fixation_sweep/progress.py').read_bytes()).hexdigest()
    (HERE/'checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=='__main__':main()
