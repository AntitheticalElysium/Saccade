"""Compare the trained four-store arm with the supported eight-store reference."""

import sys

import numpy as np

ARGS = sys.argv[1:]
if __name__=='__main__':
    sys.argv = sys.argv[:1]   # the imported runners parse arguments at import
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


def store_count():
    """Eight, four and two stores, each trained 3,000 updates from P1.5 with the support rule: paired on one panel."""
    fields = ('full','archived','archived_exact_pose','archived_unseen_pose','new','recent_return','glimpse','hud',
              'lighting','previous_moved','s0_new','s0_archived')
    folders = {n:HERE/'run'/('eval' if n==4 else f'eval{n}') for n in (8,4,2)}
    pairs = ((4,8),(2,8),(2,4))
    report = {}
    for writer,updates in (('clean',CHECKPOINTS),('noisy',(1000,3000))):
        for u in updates:
            arms = {}
            for n,folder in folders.items():
                if (folder/f'eval_{writer}_{u}.npz').exists():
                    with np.load(folder/f'eval_{writer}_{u}.npz') as z:
                        arms[n] = dict(z)
            base = next(iter(arms.values()))
            for a in arms.values():
                for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new','count_recent_return'):
                    np.testing.assert_array_equal(a[k],base[k])
            ep = base['ep']
            draws = np.random.default_rng(1202).integers(1<<30,size=(6000,len(np.unique(ep))))
            row = {f'{n}_vs_own_empty':{k:T3.paired(a[f'memory/{k}'],a[f'empty/{k}'],ep,draws) for k in fields}
                   for n,a in arms.items()}
            for x,y in pairs:
                if x in arms and y in arms:
                    row[f'{x}_vs_{y}'] = {k:T3.paired(arms[x][f'memory/{k}'],arms[y][f'memory/{k}'],ep,draws) for k in fields}
            report[f'{writer}_{u}'] = row
    dreams = {n:dict(np.load(f/'dream.npz')) for n,f in folders.items() if (f/'dream.npz').exists()}
    if dreams:
        base = next(iter(dreams.values()))
        for d in dreams.values():
            for k in ('ep','step','count_archived','count_exact','count_shifted','count_new'):
                np.testing.assert_array_equal(d[k],base[k])
        ep = base['ep']
        draws = np.random.default_rng(142833).integers(1<<30,size=(6000,len(np.unique(ep))))
        kinds = ('full','archived','exact','shifted','new')
        row = {f'{n}_vs_own_empty':{k:T3.paired(d['compiled/'+k],d['empty/'+k],ep,draws) for k in kinds} for n,d in dreams.items()}
        for x,y in pairs:
            if x in dreams and y in dreams:
                row[f'{x}_vs_{y}'] = {k:T3.paired(dreams[x]['compiled/'+k],dreams[y]['compiled/'+k],ep,draws) for k in kinds}
        report['dream'] = row
    M.atomic_json(HERE/'store_count.json',report)


if __name__=='__main__' and ARGS==['stores']:
    store_count()
elif __name__=='__main__':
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
