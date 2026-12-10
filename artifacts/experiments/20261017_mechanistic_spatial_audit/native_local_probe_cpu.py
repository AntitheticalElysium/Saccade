"""Fixed protocol B2 local linear reader control. Frozen cache, CPU two threads."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import native_probe_cpu as B

HERE=Path(__file__).resolve().parent
OUT=B.OUT
SEED=2026101704
LAMBDAS=B.LAMBDAS


def geometry():
    neigh=torch.zeros(63,5,dtype=torch.int64)
    valid=torch.zeros(63,5)
    basis=torch.ones(63,3)
    for i in range(63):
        r,c=divmod(i,9);basis[i,1]=np.sign(r-3);basis[i,2]=np.sign(c-4)
        for j,(dr,dc) in enumerate(((0,0),(0,-1),(0,1),(-1,0),(1,0))):
            rr,cc=r+dr,c+dc
            if 0<=rr<7 and 0<=cc<9:neigh[i,j]=rr*9+cc;valid[i,j]=1
    return neigh,valid,basis


def local_history(z,prev,geo):
    """z[n,2,63,C] -> [n,63,10*C*3+5+17]."""
    nei,valid,basis=geo
    a=z[:,:,nei,:]*valid[None,None,:,:,None]
    a=a.permute(0,2,1,3,4).flatten(2) # n,query,(time,neighbor,channel)
    a=(a[:,:,None,:]*basis[None,:,:,None]).flatten(2)
    return torch.cat([a,valid[None].expand(len(z),-1,-1),F.one_hot(prev,17).float()[:,None].expand(-1,63,-1)],-1)


def token_parts(part,key,q):
    z=part[key].float()@q
    history=torch.stack([z[:,:2,:63],z[:,1:3,:63]],1).flatten(0,1)
    current=torch.stack([z[:,1,:63],z[:,2,:63]],1).flatten(0,1)
    future=torch.stack([z[:,2,:63],z[:,3,:63]],1).flatten(0,1)
    return history,current,future


def ridge_all(x,y,t,lambdas):
    """Fit-only centering; free intercept; covariance mean-eigenvalue ridge."""
    x,y,t=x.double(),y.double(),t.double()
    mu,ym=x.mean(0),y.mean(0)
    x,y,t=x-mu,y-ym,t-mu
    n,d=x.shape
    scale=float(x.square().sum())/d
    if scale<1e-14:return {l:ym[None].expand(len(t),-1).float() for l in lambdas}
    if n>=d:
        a=x.T@x;v,u=torch.linalg.eigh(a);v=v.clamp_min(0)
        left=t@u;right=u.T@x.T@y
    else:
        a=x@x.T;v,u=torch.linalg.eigh(a);v=v.clamp_min(0)
        left=(t@x.T)@u;right=u.T@y
    return {l:(left@(right/(v[:,None]+l*scale))+ym).float() for l in lambdas}


def group_predictions(x,y,t,actions,at,rows,grouped,lambdas):
    """Each head shares query-cell weights; current action alone chooses its head."""
    result={l:torch.empty(len(t),63,2) for l in lambdas}
    support=[]
    for a in (range(17) if grouped else [-1]):
        i=rows if a==-1 else rows[actions[rows]==a]
        j=torch.arange(len(t)) if a==-1 else torch.nonzero(at==a)[:,0]
        support.append(dict(action=a,fit_frames=len(i),query_frames=len(j)))
        if not len(j):continue
        if not len(i):
            m=y[rows].float().mean((0,1))
            for l in lambdas:result[l][j]=m[None,None]
            continue
        p=ridge_all(x[i].reshape(-1,x.shape[-1]),y[i].reshape(-1,2),t[j].reshape(-1,t.shape[-1]),lambdas)
        for l,pr in p.items():result[l][j]=pr.view(len(j),63,2)
    return result,support


def fit_reader(x,xt,tr,te,fold,grouped):
    cv={str(l):[] for l in LAMBDAS};supports=[]
    start=time.time()
    for f in range(3):
        i=torch.nonzero(fold!=f)[:,0];j=torch.nonzero(fold==f)[:,0]
        pp,sup=group_predictions(x,tr['y'].float(),x[j],tr['act'],tr['act'][j],i,grouped,LAMBDAS)
        supports.append(sup)
        for l,p in pp.items():cv[str(l)].append([B.ap(p[:,:,c],tr['y'][j,:,c]) for c in range(2)])
        print(json.dumps(dict(stage='local_cv_fold',fold=f,grouped=grouped,elapsed=time.time()-start)),flush=True)
    vals={l:float(np.mean(v)) for l,v in cv.items()}
    chosen=max(LAMBDAS,key=lambda l:vals[str(l)])
    p,sup=group_predictions(x,tr['y'].float(),xt,tr['act'],te['act'],torch.arange(len(x)),grouped,[chosen])
    return p[chosen],dict(lambda_selected=chosen,cv_mean_ap=vals,cv_fold_ap=cv,
                          cv_action_support=supports,full_action_support=sup,dimensions=x.shape[-1],
                          current_action='17 independent heads' if grouped else 'omitted',
                          previous_action='one-hot included',position_basis='1,sign(row-3),sign(col-4)',
                          fit_seconds=time.time()-start)


def static(x,xt,y,yt,fold):
    cv={str(l):[] for l in LAMBDAS}
    for f in range(3):
        i=torch.nonzero(fold!=f)[:,0];j=torch.nonzero(fold==f)[:,0]
        pp=ridge_all(x[i].reshape(-1,32),y[i].reshape(-1,2),x[j].reshape(-1,32),LAMBDAS)
        for l,p in pp.items():cv[str(l)].append([B.ap(p[:,c],y[j,:,c]) for c in range(2)])
    vals={l:float(np.mean(v)) for l,v in cv.items()};chosen=max(LAMBDAS,key=lambda l:vals[str(l)])
    p=ridge_all(x.reshape(-1,32),y.reshape(-1,2),xt.reshape(-1,32),[chosen])[chosen].view(-1,63,2)
    return p,dict(lambda_selected=chosen,cv_mean_ap=vals,cv_fold_ap=cv,
                  dev_static_ap={n:B.ap(p[:,:,c],yt[:,:,c]) for c,n in enumerate(('zombie','cow'))},
                  scope='current static readout' if torch.equal(y,B.transitions(DATA['train'])['cur'].float()) else 'real-next static ceiling')


def main():
    global DATA
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    torch.set_float32_matmul_precision('highest')
    start=time.time()
    ids=json.loads((OUT/'native_ids.json').read_text())
    DATA=B.load(OUT/'native_features.pt')
    prior=B.load(OUT/'native_predictions.pt')
    tr,te=B.transitions(DATA['train']),B.transitions(DATA['dev'])
    episodes=[r['episode'] for r in ids['train'] for _ in range(2)]
    fold=B.group_folds(episodes);assert torch.equal(fold,prior['train_fold'])
    q=torch.linalg.qr(torch.randn(192,32,dtype=torch.float64,generator=torch.Generator().manual_seed(SEED)),mode='reduced').Q.float()
    assert torch.allclose(q.T@q,torch.eye(32),atol=1e-6)
    frozen=dict(train=ids['train'],dev=ids['dev'],fold=fold.tolist(),seed=SEED,
                projection_tensor_sha256=B.tensor_digest(q),
                source_sha256={str(p.relative_to(B.ROOT)):B.digest(p) for p in
                               [Path(__file__),HERE/'native_local_protocol.md',HERE/'native_probe_cpu.py',
                                OUT/'native_ids.json',OUT/'native_features.pt',OUT/'native_predictions.pt']},
                no_dev_selection=True)
    p=OUT/'native_local_ids.json'
    if p.exists():assert json.loads(p.read_text())==frozen,'local frozen input/code drift'
    else:B.write('native_local_ids.json',frozen)
    torch.save(q,OUT/'native_local_projection.pt')
    print(json.dumps(dict(stage='local_ids_and_code_frozen',source_id=B.digest(p),code_sha256=B.digest(__file__))),flush=True)
    geo=geometry();pred={};meta={};current={}
    for arm in ('raw','mop'):
        h,cu,fu=token_parts(DATA['train'],arm,q)
        ht,cut,fut=token_parts(DATA['dev'],arm,q)
        x=local_history(h,tr['prev'],geo);xt=local_history(ht,te['prev'],geo)
        assert x.shape==(570,63,982)
        for grouped,tag in [(True,'full'),(False,'no_action')]:
            nm=arm+'_'+tag
            pred[nm],meta[nm]=fit_reader(x,xt,tr,te,fold,grouped)
            print(json.dumps(dict(stage='local_fitted',name=nm,cv=meta[nm]['cv_mean_ap'],elapsed=time.time()-start)),flush=True)
        pred[arm+'_real_next_ceiling'],meta[arm+'_real_next_ceiling']=static(fu,fut,tr['y'].float(),te['y'].float(),fold)
        current[arm],meta[arm+'_current_ceiling']=static(cu,cut,tr['cur'].float(),te['cur'].float(),fold)
        del x,xt,h,ht,cu,cut,fu,fut
    h=tr['lab_history'].reshape(-1,2,63,2);ht=te['lab_history'].reshape(-1,2,63,2)
    x=local_history(h,tr['prev'],geo);xt=local_history(ht,te['prev'],geo)
    assert x.shape[-1]==82
    pred['label_history_action'],meta['label_history_action']=fit_reader(x,xt,tr,te,fold,True)
    pred['copy_exact']=te['cur'].float()
    pred['action_prior']=prior['predictions']['action_prior'].clone()
    meta['action_prior']={'scope':'unchanged B1 current-action map prior, reused without refitting'}
    torch.save(dict(predictions=pred,current_static_predictions=current,target=te['y'],current=te['cur'],fit=meta,
                    train_fold=fold,source_id=B.digest(p),code_sha256=B.digest(__file__)),OUT/'native_local_predictions.pt')
    result=B.report(pred,tr,te,episodes,meta)
    result['static_current']={arm:meta[arm+'_current_ceiling'] for arm in ('raw','mop')}
    result['code_sha256']=B.digest(__file__);result['source_id']=B.digest(p)
    result['elapsed_seconds']=time.time()-start
    result['reader']='B2 translation-sharing local ridge: fixedRP32;5neighborcells×2history;player-relative sign products;17actionheads;982features.'
    result['B1_retained']=str(OUT/'native_result.json')
    result['interpretation_limits'] += ['Post-hoc local reader control justified by B1 TRAIN CV failure; its DEV results were already known. No DEV hyperparameter search.',
                                       'Five-neighbor field can miss combined camera+mob moves beyond one cell;32D projection can drop information;static controls measure this accessibility.']
    B.write('native_local_result.json',result)
    print(json.dumps(dict(stage='local_done',elapsed=time.time()-start,full_ap={n:{c:result['models'][n][c+'/full']['ap'] for c in ('zombie','cow')} for n in pred})),flush=True)


if __name__=='__main__':main()
