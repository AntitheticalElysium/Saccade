"""Locate the self-fed tail errors relative to the earlier one-pass checkpoint."""

import json

import numpy as np

from .dream import evaluate
from .run import HERE, START, T3


if __name__=='__main__':
    prior = evaluate(START,'one_pass_start')
    with np.load(HERE/'dream_rows.npz') as rows:
        ep = rows['original/ep']
        unique, ix = np.unique(ep,return_inverse=True)
        np.testing.assert_array_equal(ep,prior['ep'])
        np.testing.assert_array_equal(rows['original/step'],prior['step'])
        draws = np.random.default_rng(142833).integers(1<<30,size=(6000,len(unique)))
        merged = dict(rows)
        merged.update({'start/'+k:v for k,v in prior.items()})
        fields = ('full','archived','exact','shifted','new')
        result = {}
        for a,b in [('start','original'),('integrated','start'),('native','start')]:
            result[f'{a}_vs_{b}'] = {mode:{k:T3.paired(merged[f'{a}/{mode}/{k}'],merged[f'{b}/{mode}/{k}'],ep,draws)
                                          for k in fields} for mode in ('compiled','empty')}
        summary = {mode:{name:np.bincount(ix,merged[f'{name}/{mode}/full']) for name in ('original','start','native','integrated')}
                   for mode in ('compiled','empty')}
        worst = np.argsort(summary['compiled']['integrated']-summary['compiled']['original'])[::-1][:2]
        result['top_excess_full_episodes'] = [{'ep':int(unique[j]),
                                             'loss':{mode:{tag:float(array[j]) for tag,array in data.items()}
                                                     for mode,data in summary.items()}} for j in worst]
    (HERE/'dream_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
