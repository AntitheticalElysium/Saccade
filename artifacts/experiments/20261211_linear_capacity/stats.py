"""Episode bootstrap for identical query times and corruptions."""
import json
import numpy as np
from .panel import OUT

def compare(a,b,ep):
    games,idx=np.unique(ep,return_inverse=True)
    x=np.bincount(idx,weights=a); y=np.bincount(idx,weights=b)
    rng=np.random.default_rng(38152); sample=rng.integers(len(games),size=(4000,len(games)))
    v=100*(x.sum()/y.sum()-1)
    draws=100*(x[sample].sum(1)/y[sample].sum(1)-1)
    return [float(v),*np.quantile(draws,[.025,.975]).tolist()]

def main():
    result={}
    for panel in ('ordinary','stress','confirmation'):
        path=OUT/f'{panel}_native.npz'
        if not path.exists():continue
        with np.load(path) as f: base=dict(f)
        group={}
        for path in sorted(OUT.glob(f'{panel}_*.npz')):
            arm=path.stem.removeprefix(panel+'_');rows={}
            with np.load(path) as z:
                for k in ('ts','ep','archived_count','exact_count','shifted_count','new_count'):
                    np.testing.assert_array_equal(z[k],base[k])
                for k in ('full','archived','exact','shifted','new'):
                    rows[k]=dict(vs_native=compare(z['actual_'+k],base['actual_'+k],z['ep']),
                                 vs_empty=compare(z['actual_'+k],z['empty_'+k],z['ep']))
            group[arm]=rows
            print(panel,arm,'full / archive / shifted / new',[round(rows[k]['vs_native'][0],3) for k in ('full','archived','shifted','new')],flush=True)
        result[panel]=dict(arms=group,queries=len(base['ep']),episodes=len(set(base['ep'])),counts={k:int(base[k+'_count'].sum()) for k in ('archived','exact','shifted','new')})
    (OUT/'paired.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
