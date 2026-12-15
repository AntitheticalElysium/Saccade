"""Use captured context writes, separate normalized ID from continuous reconstruction."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from saccade import model as M,train as T
from .panel import OUT,CK


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)


def gap(scores):
    expected=np.diag(scores).copy()
    rival=scores.copy();np.fill_diagonal(rival,-np.inf)
    return expected-rival.max(1)


def exact_gap(C,V):
    # Appendix A, Remark 40(i), one fixed coefficient matrix independent of binding.
    n=len(V);G=V@V.T
    weights=np.stack([np.sort(np.delete(row,i))[::-1] for i,row in enumerate(C)])
    best=np.inf
    for a in range(n):
        idx=np.arange(n)!=a
        advantage=np.sort((G[a][None,:]-G[idx])[:,idx],axis=1)
        scores=weights@advantage.T+np.diag(C)[:,None]*(1-G[a,idx])[None,:]
        best=min(best,float(scores.min()))
    return best


def dual(k,y,counts,k_query,prior,lam):
    chol=cho_factor(k@k.T+np.diag(lam/counts),lower=True)
    return k_query@prior.T+(k_query@k.T)@cho_solve(chol,y-k@prior.T)


def read(k,vals,weights,codes,prior,lam):
    card=len(k);s=np.bincount(codes,weights=weights,minlength=card)
    means=np.zeros((card,vals.shape[1]));np.add.at(means,codes,vals*weights[:,None]);means/=s[:,None]
    v=normalize(means);u=normalize(k);G=u@u.T
    unit_sum=np.zeros_like(means)
    np.add.at(unit_sum,codes,normalize(vals))
    native=dual(k,means,s,k,prior,lam)
    # Direct 256-by-256 primal used only as a reference for the collapsed formulation.
    A=lam*np.eye(k.shape[1])+k.T@(s[:,None]*k)
    B=cho_solve(cho_factor(A,lower=True),k.T@(s[:,None]*(means-k@prior.T)))
    actual=k@prior.T+k@B
    rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    results={"poses":card,"writes":len(vals),"dual_vs_primal":rel(native,actual),"key_coherence":float(np.max(G-np.eye(card))),
             "mean_directions":float((np.abs(G-np.eye(card))).sum(1).mean()),"methods":{}}
    for name,z,target in (("raw_unit",G@v,v),("unit_repeated",(G*np.bincount(codes)[None,:])@v,v),
                          ("unit_every_write",G@unit_sum,v),("native",native,means),
                          ("native_features_outer",(k@k.T)@(s[:,None]*means),means),("hebb_continuous",G@means,means)):
        scores=normalize(z)@normalize(target).T
        margins=gap(scores)
        results["methods"][name]=dict(top1=float((margins>0).mean()),margin_q10=float(np.quantile(margins,.1)),
                                relative_norm_error=rel(z,target),cosine=float(np.diag(scores).mean()))
    # Small fixed bank of actual learned vectors. Hold the coefficient matrix
    # independent of binding in both cases, fixing unit write weight and zero prior.
    ids=np.random.default_rng(53031).choice(card,min(28,card),replace=False)
    C=G[np.ix_(ids,ids)]
    gram=k[ids]@k[ids].T
    H=cho_solve(cho_factor(gram+lam*np.eye(len(gram)),lower=True),gram).T
    H_unit=cho_solve(cho_factor(C+lam*np.eye(len(C)),lower=True),C).T
    results['oracle']={name:exact_gap(c,v[ids]) for name,c in (('raw',C),('ridge',H),('unit_ridge',H_unit))}
    return results


def main():
    torch.set_num_threads(2)
    world=M.M0(T.load_cfg()).eval().requires_grad_(False)
    world.load_state_dict(torch.load(CK,weights_only=False,map_location='cpu',mmap=True)['model'])
    m=world.denoiser.place;rows=[]
    for panel in ('ordinary','stress'):
        for path in sorted((OUT/'payload').glob(panel+'_*.npz')):
            _,episode,store=path.stem.split('_');store=int(store)
            with np.load(path) as f:
                # End-of-history read: observations t<length-4 have been committed to fast weights.
                stop=len(f['pos'])-m.window
                pos,code=np.unique(f['pos'][:stop],axis=0,return_inverse=True)
                with torch.no_grad():k=m.feature(store,m.location.phase(torch.as_tensor(pos))).numpy().astype(float)
                q=read(k,f['value'][:stop].astype(float),f['weight'][:stop].astype(float),code,
                       m.stores[store].W2_0.detach().numpy().astype(float),m.lam)
            rows.append(dict(panel=panel,episode=int(episode),store=store,**q))
    (OUT/'geometry.json').write_text(json.dumps(rows,indent=2)+'\n')
    for panel in ('ordinary','stress'):
        part=[r for r in rows if r['panel']==panel]
        for mode in part[0]['methods']:
            print(panel,mode,{k:round(float(np.median([r['methods'][mode][k] for r in part])),5) for k in part[0]['methods'][mode]})
        print(panel,'worst dual err',max(r['dual_vs_primal'] for r in part),'oracle',{k:[sum(r['oracle'][k]>0 for r in part),len(part)] for k in ('raw','ridge')})
if __name__=='__main__':main()
