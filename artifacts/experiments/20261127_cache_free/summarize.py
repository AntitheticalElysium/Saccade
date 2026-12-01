"""Pair forecast and state interventions by request and bootstrap by episode."""
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent/'run'
arms={a:np.load(OUT/f'{a}.npz') for a in ('native','cold','trained')}
a=arms['native']
for other in arms.values():
    for k in ('ep','time','different','count_previous','count_recent_return','count_archived_return','count_new','count_previous_still','count_previous_moved'):
        assert np.array_equal(a[k],other[k]),k

rng=np.random.default_rng(27719)

def measure(diff,base,keep=None):
    keep=np.ones(len(diff),bool) if keep is None else keep
    ep,ix=np.unique(a['ep'][keep],return_inverse=True)
    b=np.bincount(ix,weights=base[keep]); d=np.bincount(ix,weights=diff[keep])
    n=rng.integers(0,len(ep),(2000,len(ep)))
    return [100*float(d.sum()/b.sum()),*np.quantile(100*d[n].sum(1)/b[n].sum(1).clip(1e-12),[.025,.975]).tolist()]

kinds=('full','s0_full','previous','recent_return','archived_return','new','hud','glimpse','lighting','previous_still','previous_moved')
res={'requests':len(a['ep']), 'episodes':int(len(np.unique(a['ep']))), 'state_swap_requests':int(a['different'].sum()),
     'counts':{k:int(a[k].sum()) for k in a.files if k.startswith('count_')}}
for label,x in arms.items():
    s={}
    for k in kinds:
        base=a['intact/'+k];val=x['intact/'+k];keep=a['different']
        vals={'vs_native':measure(val-base,base)}
        for m in ('record','mamba','states','no_recent','no_window','reverse_recent_age','no_history'):
            if f'{m}/{k}' in x:
                vals[m]=measure(x[f'{m}/{k}']-val,base, keep if m in ('record','mamba','states') else None)
        if label!='native':
            st=x['states_no_recent/'+k]-x['no_recent/'+k]
            vals['states_when_recent_masked']=measure(st,base,keep)
            vals['interaction']=measure(st-(x['states/'+k]-val),base,keep)
        s[k]=vals
    res[label]=s
(OUT/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
for label in arms:
    print(label)
    for k in kinds:
        print(k, {m:round(v[0],2) for m,v in res[label][k].items()})
