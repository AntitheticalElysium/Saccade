"""Paired episode bootstrap for fixed accessibility contrasts, with tied scores."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *

def prep(score,y):
    s=np.asarray(score).reshape(-1);t=np.asarray(y).reshape(-1).astype(np.int64);o=np.argsort(-s,kind='stable');s=s[o];t=t[o]
    return t,o//16,np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]

def weighted(cur,weights):
    t,roots,ends=cur;w=weights[roots];tp=np.cumsum(w*t)[ends];fp=np.cumsum(w*(1-t))[ends];n=tp[-1];m=fp[-1]
    if not n or not m:return np.array([np.nan,np.nan])
    pg=np.diff(np.r_[0,tp]);ng=np.diff(np.r_[0,fp]);precision=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0)
    return np.array([(pg*(m-fp+.5*ng)).sum()/(n*m),(pg*precision).sum()/n])

def run():
    z=load(OUT/'score_rows.pt');truth=z['truth_delta'].numpy();g=np.random.default_rng(2026101901)
    bs=g.integers(200,size=(4000,200));weights=np.stack([np.bincount(x,minlength=200) for x in bs]);report={}
    for name,routes in z['probe_delta'].items():
        report[name]={}
        for j,event in enumerate(('health_down','food_down','drink_down','energy_down','inventory_gain')):
            y=(truth[...,j]<=-.5) if j<4 else (truth[...,4:]>=.5).any(-1)
            scores={q:(-d.numpy()[...,j] if j<4 else d.numpy()[...,4:].max(-1)) for q,d in routes.items() if q in ('belief_pca','belief_full','emitted','native_reader')}
            draws={}
            for q,s in scores.items():
                pp=prep(s,y);draws[q]=np.stack([weighted(pp,w) for w in weights])
            report[name][event]={}
            for q in ('belief_pca','belief_full'):
                report[name][event][q]={}
                for ref in ('emitted','native_reader'):
                    d=draws[q]-draws[ref];ci=np.nanquantile(d,[.025,.975],axis=0);point=weighted(prep(scores[q],y),np.ones(200))-weighted(prep(scores[ref],y),np.ones(200))
                    report[name][event][q][ref]={k:dict(difference=float(point[a]),low=float(ci[0,a]),high=float(ci[1,a]),valid_bootstraps=int(np.isfinite(d[:,a]).sum())) for a,k in enumerate(('AUROC','AP'))}
        print(json.dumps(dict(rank_intervals=name,health=report[name]['health_down']['belief_full']['native_reader'],drink=report[name]['drink_down']['belief_full']['native_reader'])),flush=True)
    write(OUT/'rank_intervals.json',dict(complete=len(report)==3,bootstrap_draws=4000,unit='episode',models=report,source_sha256=pins([Path(__file__),OUT/'score_rows.pt'])))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
