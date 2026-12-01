"""Pair self-fed terrain errors by episode with the matching frozen native run."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'
base=HERE.parent/'20261127_unified_cache/run/native_dream/dream_2000_smoke.json'
values={k:json.loads(p.read_text()) for k,p in [('native',base),('c',OUT/'c_dream/dream_2000_smoke.json')]}
per={k:{(arm,band,e):(h,n) for arm,band,e,h,n in v['by_episode']} for k,v in values.items()}
assert per['native'].keys()==per['c'].keys()
rng=np.random.default_rng(1245)
r={}
for b in ('le16','17-64','65+'):
    keys=sorted(k for k in per['native'] if k[0]=='recorded' and k[1]==b)
    a,c=(np.array([per[name][k] for k in keys]) for name in ('native','c'))
    assert np.array_equal(a[:,1],c[:,1])
    d=100*(c[:,0]-a[:,0]); n=a[:,1]; inds=rng.integers(0,len(keys),(2000,len(keys)))
    r[b]={'episodes':len(keys),'draw_cells':int(n.sum()),'native':float(a[:,0].sum()/n.sum()),'C':float(c[:,0].sum()/n.sum()),
          'delta_points':float(d.sum()/n.sum()),'ci95':np.quantile(d[inds].sum(1)/n[inds].sum(1),[.025,.975]).tolist()}
result={'recorded_motion_revisits':r,'motion_tracking':{name:v['drawn_shift_follows_told'] for name,v in values.items()}}
(OUT/'dream_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
