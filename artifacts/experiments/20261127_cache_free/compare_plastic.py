"""Matched continued C comparison with fixed vs trainable upstream belief."""
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent/'run'
base=np.load(OUT/'trained.npz')
f,p=(np.load(OUT/f'{name}.npz') for name in ('fixed','plastic'))
for d in (f,p):
    for k in ('ep','time','different',*(k for k in base.files if k.startswith('count_'))):
        assert np.array_equal(base[k],d[k]),k
rng=np.random.default_rng(27111)

def ratio(diff,den,mask=None):
    m=np.ones(len(den),bool) if mask is None else mask
    ep,e=np.unique(base['ep'][m],return_inverse=True)
    dh,bh=(np.bincount(e,weights=v[m]) for v in (diff,den))
    ix=rng.integers(len(ep),size=(2000,len(ep)))
    ci=np.quantile(100*dh[ix].sum(1)/bh[ix].sum(1).clip(1e-12),(.025,.975))
    return [100*float(dh.sum()/bh.sum()),*ci.tolist()]

res={'requests':len(base['ep']),'episodes':len(np.unique(base['ep'])),'metrics':{}}
for kind in ('full','s0_full','previous','previous_still','previous_moved','recent_return','archived_return','new','hud','glimpse','lighting'):
    row=lambda d,arm='intact':d[f'{arm}/{kind}']
    b,x,y=row(base),row(f),row(p)
    m=base['different']
    v={'fixed_vs_start':ratio(x-b,b),'plastic_vs_start':ratio(y-b,b),'plastic_vs_fixed':ratio(y-x,x)}
    for arm in ('mamba','stale_mamba','no_recent'):
        q,r=row(f,arm),row(p,arm)
        keep=m if arm=='mamba' else None
        v[f'cost_{arm}_fixed']=ratio(q-x,x,keep)
        v[f'cost_{arm}_plastic']=ratio(r-y,x,keep)
        v[f'added_cost_{arm}_plastic']=ratio((r-y)-(q-x),x,keep)
    res['metrics'][kind]=v
(OUT/'plastic_summary.json').write_text(json.dumps(res,indent=2)+'\n')
for k,v in res['metrics'].items(): print(k,{m:round(d[0],3) for m,d in v.items()})
