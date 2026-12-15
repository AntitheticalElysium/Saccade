"""Does a write actually worsen reconstruction of observations an older place stored?"""
import json
import numpy as np
from scipy.linalg.blas import dger,sger
import torch
from saccade import model as M,train as T
from .bank import codebook
from .train_arm import HERE,OUT,HIST,load


def risk(current,truth,coefficient,residual):
    # Exact change in squared reconstruction error, normalized by each older
    # place's evidence energy. A change can also improve an old reconstruction.
    old=current-truth
    norm=(truth*truth).sum(1).clip(1e-10)
    rise=(2*coefficient*(old@residual)+coefficient**2*(residual@residual))/norm
    return [float(rise.max(initial=0)),float(rise.mean()),float((rise>0).mean()),
            float(np.maximum(rise,0).mean())]


@torch.no_grad()
def replay(f,mem,s,books,gram):
    with np.load(f) as z:
        cut=-mem.window;pos=z['pos'][:cut];value=z['value'][:cut].astype('f');weight=z['weight'][:cut]
    xy,first,inv=np.unique(pos,axis=0,return_index=True,return_inverse=True);order=first.argsort()
    ids=order.argsort()[inv];n=len(xy)
    k=mem.feature(s,mem.location.phase(torch.as_tensor(xy[order]))).numpy()
    prior=k@mem.stores[s].W2_0.T.numpy();k2=(k*k).sum(-1)
    Q=np.asfortranarray(k.astype(float)@k.astype(float).T/mem.lam);Y=np.array(prior,order='F',copy=True)
    truth=np.zeros_like(prior);mass=np.zeros(n,'f');latest=np.zeros_like(prior)
    state={m:(np.zeros((len(book),prior.shape[1]),'f'),np.full(n,-1,int),np.zeros(len(book),bool)) for m,book in books.items()}
    events={'ridge':[],**{m:[] for m in books}}
    for t,(i,v,w) in enumerate(zip(ids,value,weight)):
        new=t==first[order[i]];test=new and i>=256
        c=Q[:,i].copy();denom=1/float(w)+c[i];gain=c/denom
        residual=v-Y[i]
        if test:events['ridge'].append(risk(Y[:i],truth[:i],gain[:i],residual))
        Q=dger(-1/denom,c,c,a=Q,overwrite_a=1);Y=sger(1.,gain.astype('f'),residual,a=Y,overwrite_a=1)
        mass[i]+=w;eta=w/mass[i]
        truth[i]+=eta*(v-truth[i]);latest[i]=v
        for m,(pred,mapping,used) in state.items():
            if new:
                selected=i
                if i>=256:
                    start=i//256*256;end=min(len(used),start+256)
                    avail=np.flatnonzero(~used[start:end])+start
                    selected=avail[((pred[avail]-v)**2).sum(-1).argmin()]
                mapping[i]=selected;used[selected]=True
            slot=mapping[i];err=(v-pred[slot])*eta;g=gram[m][:,slot]
            if test:
                shrink=mass[:i]*k2[:i]/(mem.lam+mass[:i]*k2[:i]);old=mapping[:i]
                before=(1-shrink[:,None])*prior[:i]+shrink[:,None]*pred[old]
                events[m].append(risk(before,truth[:i],shrink*g[old],err))
            pred+=g[:,None]*err
    final={};shrink=mass*k2/(mem.lam+mass*k2)
    estimates={'ridge':Y}
    for m,(pred,mapping,_) in state.items():
        estimates[m]=(1-shrink[:,None])*prior+shrink[:,None]*pred[mapping]
    for m,x in estimates.items():
        final[m]=[float(np.linalg.norm(x-y)/np.linalg.norm(y)) for y in (truth,latest)]
    return events,final


def main():
    torch.set_num_threads(1);world=M.M0(T.load_cfg());world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=world.denoiser.place;books={m:codebook(m,256,'cpu').numpy() for m in ('mub','balanced')};gram={m:b@b.T for m,b in books.items()}
    series={};end={}
    for f in sorted((HERE.parent/'20261211_linear_capacity/run/payload').glob('stress_*.npz')):
        e,final=replay(f,mem,int(f.stem.rsplit('_',1)[1]),books,gram)
        for m,r in e.items():series[f'{m}_{f.stem}']=np.asarray(r).reshape(-1,4);end[f'{m}_{f.stem}']=final[m]
    np.savez_compressed(OUT/'retained.npz',**series)
    boot=np.random.default_rng(87591).integers(12,size=(5000,12));summary={}
    for ref in ('balanced','ridge'):
        for col,name in [(0,'largest_loss_increase'),(3,'mean_positive_loss_increase')]:
            def sums(m):return np.array([sum(series[f'{m}_stress_{i}_{s}'][:,col].sum() for s in range(4)) for i in range(12)])
            x,y=sums('mub'),sums(ref);samples=100*(x[boot].sum(1)/y[boot].sum(1)-1)
            summary[f'{name}_vs_{ref}']=dict(delta=100*(x.sum()/y.sum()-1),ci=np.quantile(samples,[.025,.975]).tolist())
    summary['terminal_median_relative_errors_mean_and_latest']={m:np.median([v for k,v in end.items() if k.startswith(m+'_')],axis=0).tolist() for m in ('ridge','mub','balanced')}
    (OUT/'retained.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':main()
