import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "run"
files = ['native', 'store', 'shared_native']
r = {}
for arm in files:
    p = ROOT / f'{arm}_dream/dream_2000_smoke.json'
    if p.exists():
        r[arm] = json.loads(p.read_text())
raw = lambda d: {(a,b,int(e)): (h,n) for a,b,e,h,n in d['by_episode']}
res = {'agreement': {a: d['agreement'] for a,d in r.items()},
       'follows_told': {a: d['drawn_shift_follows_told'] for a,d in r.items()}, 'paired_pp': {}}
if 'native' in r:
    old = raw(r['native'])
    for arm in r.keys()-{'native'}:
        new = raw(r[arm]); assert old.keys() == new.keys()
        rng = np.random.default_rng(73254)
        res['paired_pp'][arm] = {}
        for band in ('le16','17-64','65+'):
            keys = sorted(k for k in old if k[0] == 'recorded' and k[1] == band)
            if not keys:
                continue
            a,b = (np.array([d[k] for k in keys]) for d in (new,old))
            assert (a[:,1]==b[:,1]).all()
            bs = rng.integers(0, len(a), size=(2000, len(a)))
            d = 100*(a[:,0]-b[:,0]); n = a[:,1]
            res['paired_pp'][arm][band] = {'cells': int(n.sum()), 'episodes': len(keys), 'pp': float(d.sum()/n.sum()),
                'ci95': np.quantile(d[bs].sum(1)/n[bs].sum(1), [.025,.975]).tolist()}
print(json.dumps(res, indent=2))
(ROOT/'paired_dreams.json').write_text(json.dumps(res, indent=2)+'\n')
