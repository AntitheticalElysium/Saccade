"""Paired held-out differences; episode is the resampling unit across all its queries."""
import argparse
import json
from pathlib import Path
import numpy as np
from .train_arm import OUT

def pairs(alt,ref,name):
    with np.load(alt) as z: a=dict(z)
    with np.load(ref) as z: b=dict(z)
    for k in ['regular','episode','time','n_archive','n_changed']:np.testing.assert_array_equal(a[k],b[k])
    eps=np.unique(a['episode']);boot=np.random.default_rng(67332).integers(len(eps),size=(3500,len(eps)))
    E=a['episode'];group={}
    def ratio(x,y,use,absolute=False,counts=None):
        s=lambda v:np.bincount(E,weights=np.where(use,v,0),minlength=len(eps))
        x,y=s(x),s(y)
        if not absolute:
            if y.sum()<1e-18:return None
            bx=x[boot].sum(1);by=y[boot].sum(1);ok=by>0
            samples=100*(bx[ok]/by[ok]-1);est=100*(x.sum()/y.sum()-1)
            rawA=float(x.sum());rawB=float(y.sum())
        else:
            n=s(counts)
            if not n.sum():return None
            ok=n[boot].sum(1)>0;samples=100*((x-y)[boot].sum(1)[ok]/n[boot].sum(1)[ok]);est=100*(x-y).sum()/n.sum()
            rawA=100*x.sum()/n.sum();rawB=100*y.sum()/n.sum()
        return dict(delta=float(est),ci=np.quantile(samples,[.025,.975]).tolist(),a=float(rawA),b=float(rawB))
    for mask in ('all','archive','exact','shifted','new','changed','unseen_change','stable','over256','under256'):
        k='archive' if mask in ('under256','over256') else mask
        use=a['regular'].copy() if k not in ('changed','unseen_change') else np.ones(len(E),bool)
        if mask=='over256':use&=a['load']>256
        if mask=='under256':use&=a['load']<=256
        n=np.full(len(E),63) if k=='all' else a['n_'+k]
        if not n[use].sum():continue
        row=dict(cells=int(n[use].sum()),episodes=len(np.unique(E[use&(n>0)])),requests=int(use.sum()))
        for measure in ('ref','own','rgb'):
            key=lambda z,arm,lv:z[arm+str(lv)+'_'+measure+'_'+k]
            combined=lambda z,arm: .1*key(z,arm,0)+.55*key(z,arm,4)
            row[measure]=ratio(combined(a,'intact'),combined(b,'intact'),use)
            row[measure+'_empty']=ratio(combined(a,'intact'),combined(a,'empty'),use)
        if k!='all':
            for head in ('intact0','empty0','real'):
                y=head+'_correct_'+k
                row[head+'_accuracy']=ratio(a[y],b[y],use,True,n)
        if k=='changed':
            for head in ('intact0','empty0','real'):
                key=head+'_prefers_latest';row[head+'_latest']=ratio(a[key],b[key],use,True,n)
        group[mask]=row
    return group

def main():
    folder=OUT/'eval';out={}
    for f in sorted(folder.glob('*.npz')):
        bits=f.stem.split('_');index=next(i for i,x in enumerate(bits) if x.isdigit());seed=bits[index];mode='_'.join(bits[:index]);panel='_'.join(bits[index+1:])
        ref=folder/f'ridge_{seed}_{panel}.npz'
        if not ref.exists(): continue
        out[f.stem]=pairs(f,ref,panel)
        if 'archive' in out[f.stem]:
            r=out[f.stem]['archive'];print(f.stem,r['cells'],*(round(r[m]['delta'],3) for m in ('ref','rgb','intact0_accuracy')),flush=True)
    (OUT/'paired.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
