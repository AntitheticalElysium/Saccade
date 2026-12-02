"""Compare the trained four-store arm with the supported eight-store reference."""

import numpy as np

from .run import CHECKPOINTS, HERE, M, REFERENCE, T3


def compare(new, ref=None):
    fields = ('full','archived','archived_exact_pose','archived_unseen_pose','new','recent_return','glimpse','hud',
              'lighting','previous_moved','s0_new','s0_archived')
    ep = new['ep']
    draws = np.random.default_rng(1202).integers(1<<30,size=(6000,len(np.unique(ep))))
    m = lambda a,arm,k: a[f'{arm}/{k}']
    r = {'four_vs_empty':{k:T3.paired(m(new,'memory',k),m(new,'empty',k),ep,draws) for k in fields}}
    if ref is not None:
        for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new','count_recent_return'):
            np.testing.assert_array_equal(new[k],ref[k])
        r['four_vs_eight'] = {k:T3.paired(m(new,'memory',k),m(ref,'memory',k),ep,draws) for k in fields}
        r['eight_vs_empty'] = {k:T3.paired(m(ref,'memory',k),m(ref,'empty',k),ep,draws) for k in fields}
    return r


if __name__=='__main__':
    root = HERE/'run/eval'
    report = {}
    for u in CHECKPOINTS:
        path = REFERENCE/'eval_clean.npz' if u==3000 else root/f'eval_eight_{u}.npz'
        with np.load(root/f'eval_clean_{u}.npz') as a,np.load(path) as b:
            report[f'clean_{u}'] = compare(a,b)
    for u in (1000,3000):
        with np.load(root/f'eval_noisy_{u}.npz') as a:
            if u==3000:
                with np.load(REFERENCE/'eval_noisy.npz') as b:
                    report[f'noisy_{u}'] = compare(a,b)
            else:
                report[f'noisy_{u}'] = compare(a)
    M.atomic_json(HERE/'comparison.json',report)
