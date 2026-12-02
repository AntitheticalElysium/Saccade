"""Screen trained T3 geometry sharing on recorded writes and held-out episodes."""

from itertools import combinations
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import cho_factor, cho_solve


ARGS = sys.argv[1:]
if __name__=='__main__':
    sys.argv = sys.argv[:1]
T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HERE = Path(__file__).resolve().parent
I = HERE.parent/'20261130_t3_integrated'


def keys(state, pos):
    base = 'denoiser.t3.'
    phase = torch.from_numpy(pos.astype(np.float32)) @ state[base+'code'].T
    x = torch.cat((phase.cos(),phase.sin()),dim=-1)
    result = []
    for i in range(8):
        p = base+f'banks.{i}.'
        hidden = F.gelu(F.linear(x,state[p+'phi_k.0.weight'],state[p+'phi_k.0.bias']))
        project = F.linear(hidden,state[p+'phi_k.2.weight'],state[p+'phi_k.2.bias'])
        result.append(F.gelu(F.linear(project,state[p+'W1.weight'])).double().numpy())
    return np.stack(result)


def partitions(nodes, size):
    if not nodes:
        yield ()
        return
    for tail in combinations(nodes[1:],size-1):
        group = (nodes[0],*tail)
        remaining = tuple(x for x in nodes if x not in group)
        for rest in partitions(remaining,size):
            yield (group,*rest)


def balanced_groups(cost, group_count):
    choices = []
    for board in partitions(tuple(range(8)),8//group_count):
        reps = np.empty(8,dtype=int)
        total = 0.
        for group in board:
            assn = cost[np.ix_(group,group)].sum(0)
            reps[list(group)] = group[int(assn.argmin())]
            total += assn.min()
        choices.append((total,reps))
    return min(choices,key=lambda pair:pair[0])[1]


def screen(tag):
    panel_path, weights = {
        'integrated':(I/'run/eval/eval_integrated.npz',I/'run/integrated_64_128_host/model_128.pt'),
        'original':(HERE.parent/'20261129_t3_aligned_cost/run/eval_aligned_staged.npz',T3.OUT/'model_3000.pt'),
    }[tag]
    with np.load(panel_path) as f:
        panel = dict(f)
    cfg = torch.load(T3.ROOT/T3.CFG['start'],weights_only=False,map_location='cpu',mmap=True)['cfg']
    saved = torch.load(weights,weights_only=True,map_location='cpu',mmap=True)
    model = saved['model']
    e, d = T3.CFG['eval'],T3.CFG['memory']
    dev = [p for p in T3.D.load_split(cfg)['dev'] if p.T>=256]
    selected = np.random.default_rng(e['seed']).choice(len(dev),size=e['episodes'],replace=False)
    episodes = [dev[n] for n in selected]
    _,origin = T3.AU.parts_from_dev(episodes)
    truth = T3.label_tables(episodes,origin,d['window']+1,e['reach'])
    rows, sim, weight_stats = [], [], []
    for epi in np.unique(panel['ep']):
        mask = panel['w_ep']==epi
        time = panel['w_ts'][mask]
        order = time.argsort()
        np.testing.assert_array_equal(time[order],np.arange(len(time)))
        w = panel['w'][mask][order].astype(np.float64).T
        pos = truth[epi]['pos'][:len(time)] - truth[epi]['pos'][0]
        f = keys(model,pos)
        use = ((panel['ep']==epi)&(panel['ts']>=24)&(panel['ts']<min(320,len(time)))&
               (panel['count_archived']>0))
        tt = panel['ts'][use]
        if not len(tt):
            continue
        tt = tt[np.linspace(0,len(tt)-1,min(4,len(tt)),dtype=int)]
        weight_stats.append(w)
        for t in tt:
            end = int(t) - d['window']
            hist = f[:,:end]
            gram = hist @ hist.transpose(0,2,1)
            centred = gram - gram.mean(1,keepdims=True)-gram.mean(2,keepdims=True)+gram.mean((1,2),keepdims=True)
            flat = centred.reshape(8,-1)
            flat /= np.linalg.norm(flat,axis=1,keepdims=True).clip(1e-12)
            sim.append(flat @ flat.T)
            revisit = T3.oracle_source(truth[epi],int(t),d['window']+1)
            donor = int(revisit[0][1])
            qs = f[:,[t,donor]]
            kp = hist @ qs.transpose(0,2,1)
            alpha = np.empty((8,8,end,2),dtype=np.float64)
            for a in range(8):
                for b in range(8):
                    g = gram[a].copy()
                    g.flat[::end+1] += d['lambda']/w[b,:end]
                    alpha[a,b] = cho_solve(cho_factor(g,check_finite=False),kp[a],check_finite=False)
            error = np.zeros((3,8,8,2),dtype=np.float64)
            norms = np.linalg.norm(alpha[np.arange(8),np.arange(8)],axis=1)
            for i in range(8):
                norm = norms[i].clip(1e-12)
                for j in range(8):
                    for z,(aa,bb) in enumerate(((j,i),(i,j),(j,j))):
                        error[z,i,j] = np.linalg.norm(alpha[aa,bb]-alpha[i,i],axis=0)/norm
            rows.append((int(epi),int(t),error,norms,truth[epi]['exact_at'][t]>=0))
    ep = np.array([r[0] for r in rows])
    errs = np.stack([r[2] for r in rows])
    norm = np.stack([r[3] for r in rows])
    exact = np.array([r[4] for r in rows])
    test = ep%2==1
    means = errs[~test,2].mean((0,3))
    # Exact k-medoids search over the eight layers. Select groups only on even episodes.
    groups, balanced = {}, {}

    def report(reps):
        changed = reps!=np.arange(8)
        held = errs[test,2][:,np.arange(8),reps][:,changed]
        absolute = held * norm[test][:,changed]
        split_read = {}
        for group, select, idx in [('native_exact',exact[test],0),('native_unwritten',~exact[test],0),
                                    ('historical_donor',np.ones(test.sum(),dtype=bool),1)]:
            split_read[group] = {'queries':int(select.sum()),
                                 'relative_median_p90':np.quantile(held[select,:,idx],[.5,.9]).tolist(),
                                 'absolute_median_p90':np.quantile(absolute[select,:,idx],[.5,.9]).tolist()}
        return {'reps':reps.tolist(),'changed_layers':int(changed.sum()),
                'test_changed_layer_rel_l2_p10_p50_p90':np.quantile(held,[.1,.5,.9]).tolist(),
                'test_mean_by_query':held.mean((0,1)).tolist(),'read_slices':split_read}

    for g in (1,2,4):
        medoid = min(combinations(range(8),g),key=lambda ix:means[:,ix].min(1).mean())
        reps = np.asarray(medoid)[means[:,medoid].argmin(1)]
        groups[str(g)] = report(reps)
        balanced[str(g)] = report(balanced_groups(means,g))
    mask = ~np.eye(8,dtype=bool)
    ww = np.concatenate(weight_stats,axis=1)
    quantiles = (0.1,0.5,0.9)
    result = {'panel_requests':len(ep),'panel_episodes':len(np.unique(ep)),'group_test_episodes':len(np.unique(ep[test])),
              'centred_key_gram_CKA_p10_p50_p90':np.quantile(np.stack(sim)[:,mask],quantiles).tolist(),
              'centred_key_gram_mean':np.stack(sim).mean(0).tolist(),
              'write_weight_means':ww.mean(1).tolist(),'write_weight_correlations':np.corrcoef(ww).tolist(),
              'cross_layer_rel_l2_p10_p50_p90':{tag:np.quantile(errs[:,i][:,mask],quantiles).tolist()
                                              for i,tag in enumerate(('keys','write_weights','both'))},
              'group_screen':groups,'balanced_group_screen':balanced}
    (HERE/f'kernels_{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('centred_key_gram_mean','write_weight_correlations')}),flush=True)


if __name__=='__main__':
    screen(ARGS[0] if ARGS else 'integrated')
