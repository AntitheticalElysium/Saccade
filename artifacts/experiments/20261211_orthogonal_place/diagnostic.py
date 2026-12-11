"""Real continuous payloads with fixed stored cues; controlled code geometry and value centering."""
import json
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .bank import codebook
from .train_arm import HERE,OUT,HIST,load
from saccade import model as M,train as T
import torch

def main():
    torch.set_num_threads(2); cfg=T.load_cfg();world=M.M0(cfg);world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=world.denoiser.place
    books={name:codebook(name,256,'cpu').numpy().astype(float) for name in ('mub','flipped','haar','balanced','root','aliased')}
    geom={}
    for name,c in books.items():
        v=c[256:512]@c[:256].T
        geom[name]=dict(cross_max_abs=float(abs(v).max()),cross_rms=float((v*v).mean()**.5),
                        sum_error=float(abs(c[256:].sum(1)-1).max()))
    rows=[]
    for f in sorted((HERE.parent/'20261211_linear_capacity/run/payload').glob('*_*.npz')):
        panel,e,s=f.stem.split('_');s=int(s)
        with np.load(f) as z:
            n=len(z["pos"])-mem.window
            p,first,inv=np.unique(z['pos'][:n],axis=0,return_index=True,return_inverse=True)
            order=np.argsort(first);idx=np.argsort(order)[inv];pos=p[order]; w=z['weight'][:n].astype(float);v=z['value'][:n].astype(float)
        sw=np.bincount(idx,weights=w);y=np.zeros((len(pos),v.shape[1]));np.add.at(y,idx,v*w[:,None]);y/=sw[:,None]
        with torch.no_grad(): k=mem.feature(s,mem.location.phase(torch.as_tensor(pos))).numpy().astype(float)
        W0=mem.stores[s].W2_0.detach().numpy().astype(float);prior=k@W0.T
        for mode in ('learned','orthogonal',*books):
            if mode=='orthogonal': gram=np.diag((k*k).sum(1))
            else:
                phi=k if mode=='learned' else books[mode][:len(k)]*np.linalg.norm(k,axis=1,keepdims=True)
                gram=phi@phi.T
            C=cho_solve(cho_factor(gram+np.diag(mem.lam/sw),lower=True),gram).T
            estimates=prior+C@(y-prior)
            # Constant-vector and centered residual sensitivity of the complete regression operator.
            Y=y-prior;mu=Y.mean(0,keepdims=True)
            common=(C.sum(1,keepdims=True)-1)*mu
            centered=(C@(Y-mu)-(Y-mu));error=estimates-y
            rel=lambda a:float(np.linalg.norm(a)/np.linalg.norm(y))
            rows.append(dict(panel=panel,episode=int(e),s=s,mode=mode,N=len(k),error=rel(error),centered=rel(centered),
                             common=rel(common),row_sum_rms=float(np.mean((C.sum(1)-1)**2)**.5)))
    summary={}
    for cohort in ('ordinary','stress'):
        summary[cohort]={mode:{k:float(np.median([r[k] for r in rows if r['mode']==mode and r['panel']==cohort]))
                    for k in ('error','common','centered','row_sum_rms')} for mode in ('learned','orthogonal',*books)}
    (OUT/'diagnostic.json').write_text(json.dumps(dict(geometry=geom,summary=summary,rows=rows),indent=2)+'\n')
    print(geom);print(summary)
if __name__=='__main__':main()
