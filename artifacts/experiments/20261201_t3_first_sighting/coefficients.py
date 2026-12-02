"""Audit the native pose read's historical coefficients on frozen writes."""

import importlib
import json
import sys

import numpy as np
import torch
from scipy.linalg import cho_solve, cho_factor

ARGS = sys.argv[1:]
if __name__=='__main__':
    sys.argv = sys.argv[:1]
from .probe import C, HERE, MATCHED, ORIGINAL, T3


K = importlib.import_module('artifacts.experiments.20261130_t3_followup.kernels')


def main(original=False):
    base = (C.HERE/'run/eval_aligned_staged.npz' if original else
            HERE.parent/'20261130_t3_matched/run/eval/eval_clean_3000.npz')
    with np.load(base) as f:
        panel = dict(f)
    cfg = torch.load(T3.ROOT/T3.CFG['start'],weights_only=False,map_location='cpu',mmap=True)['cfg']
    stored = torch.load(ORIGINAL if original else MATCHED,weights_only=True,map_location='cpu',mmap=True)['model']
    e, d = T3.CFG['eval'],T3.CFG['memory']
    dev = [p for p in T3.D.load_split(cfg)['dev'] if p.T>=256]
    selected = np.random.default_rng(e['seed']).choice(len(dev),size=e['episodes'],replace=False)
    episodes = [dev[n] for n in selected]
    _,origin = T3.AU.parts_from_dev(episodes)
    labels = T3.label_tables(episodes,origin,d['window']+1,e['reach'])
    found = {'first_sighting':[], 'written_pose':[]}
    for epi in np.unique(panel['ep']):
        mask = panel['w_ep']==epi
        time = panel['w_ts'][mask]
        order = time.argsort()
        np.testing.assert_array_equal(time[order],np.arange(len(time)))
        wt = panel['w'][mask][order].astype(np.float64).T
        lab = labels[epi]
        pos = lab['pos'][:len(time)]-lab['pos'][0]
        keys = K.keys(stored,pos)
        target = np.flatnonzero((panel['ep']==epi)&(panel['ts']>=24)&(panel['ts']<min(384,len(time))))
        t = panel['ts'][target]
        positions = lab['pos'][t]
        wr = positions[:,0,None]+T3.KR
        wc = positions[:,1,None]+T3.KC
        inmap = (wr>=0)&(wr<64)&(wc>=0)&(wc<64)
        first = ((lab['kind'][t]==3)&inmap).any(-1)
        written = lab['exact_at'][t]>=0
        assert not (first & written).any()
        for mode, eligible in [('first_sighting',first),('written_pose',written)]:
            rows = target[eligible]
            if len(rows):
                rows = rows[np.linspace(0,len(rows)-1,min(5,len(rows)),dtype=int)]
            for i in rows:
                q = int(panel['ts'][i])
                end = q-d['window']
                hist = keys[:,:end]
                gram = hist@hist.transpose(0,2,1)
                cross = (hist@keys[:,q,:,None])[...,0]
                numbers = []
                for bank in range(8):
                    g = gram[bank]
                    g.flat[::end+1] += d['lambda']/wt[bank,:end]
                    alpha = cho_solve(cho_factor(g,check_finite=False),cross[bank],check_finite=False)
                    norm = np.linalg.norm(keys[bank,q])**2
                    mass = np.abs(alpha).sum()
                    unexplained = max(0.,1.-alpha@cross[bank]/norm)
                    numbers.append([mass,np.maximum(-alpha,0.).sum()/max(mass,1e-12),unexplained])
                found[mode].append({'ep':int(epi),'ts':q,'bank':numbers})
    output = {}
    for mode, data in found.items():
        value = np.array([x['bank'] for x in data])
        output[mode] = {'requests':len(data),'episodes':len({x['ep'] for x in data}),
                        **{key:np.quantile(value[...,i],[.1,.5,.9]).tolist() for i,key in enumerate(
                           ('coefficient_l1','negative_mass_fraction','normalised_posterior_variance'))}}
    (HERE/('coefficients_original.json' if original else 'coefficients.json')).write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output),flush=True)


if __name__=='__main__':
    main(ARGS==['original'])
