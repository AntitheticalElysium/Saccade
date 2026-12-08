"""Replay exact-time interventions into the first-sighting penalty."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
I = importlib.import_module('artifacts.experiments.20261130_t3_integrated.run')
T3, C = I.T3, I.C
HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent/'20261130_t3_matched/run/model_3000.pt'
ORIGINAL = T3.OUT/'model_3000.pt'


class Probe(C.Compare):
    modes = ('compiled', 'target_empty', 'target_only', 'erase_new', 'only_new',
             'half_new', 'erase_inmap_new', 'erase_oob', 'keep_prior_change', 'keep_payload')

    def __init__(self, reduced=False):
        super().__init__('staged')
        self.modes = type(self).modes
        if reduced:
            self.modes = ('compiled', 'erase_new', 'keep_prior_change', 'keep_payload')
        self.counts = {'new':0, 'inmap_new':0, 'out_of_map':0, 'new_routed':0,
                       'inmap_new_routed':0, 'new_at_exact_pose':0}
        self.sums = np.zeros((8,3),dtype=np.float64)

    @torch.autocast('cuda', enabled=False)
    def __call__(self, mem, run, _archive, labels, choices):
        route = C.cached_route(mem,run,choices,self.world_cells,self.null,self.local_reach,self.cache)
        aligned = C.make_reads(mem,run,route,C.grouped_reads)
        a,b = np.asarray(choices,dtype=int).reshape(-1,2).T
        mask = torch.zeros((*run['valid'].shape,T3.SLOTS,1),device=T3.DEV,dtype=torch.bool)
        inmap = mask.clone()
        used = mask.clone()
        if route.rows:
            used[route.lane,route.time,route.dst] = True
        for lane,t in choices:
            lab = labels[int(run['ep'][lane,t])]
            tick = int(run['ts'][lane,t])
            new = lab['kind'][tick]==3
            p = lab['pos'][tick]
            valid_cell = (p[0]+T3.KR>=0)&(p[0]+T3.KR<64)&(p[1]+T3.KC>=0)&(p[1]+T3.KC<64)
            mask[lane,t,:T3.MAP,0] = torch.as_tensor(new,device=T3.DEV)
            inmap[lane,t,:T3.MAP,0] = torch.as_tensor(new & valid_cell,device=T3.DEV)
            self.counts['new_at_exact_pose'] += int(new.sum()) if lab['exact_at'][tick]>=0 else 0
        oob = mask & ~inmap
        fallback = mask & ~used
        for name,val in [('new',mask),('inmap_new',inmap),('out_of_map',oob),('new_routed',mask & used),
                         ('inmap_new_routed',inmap & used)]:
            self.counts[name] += int(val.sum())

        def token_mask(x):
            return mem.tokens(x.expand(-1,-1,-1,mem.c),run['fix'])
        mk, mi, mo, mf = (token_mask(x) for x in (mask,inmap,oob,fallback))
        prior, empty = [], run['empty_reads']
        for i, bank in enumerate(run['bank']):
            q = bank['q']
            state = bank['read_factors']
            base = state['base']
            e = q @ base.T
            # Compute lambda * P_t * q with the original visibility and causal Gram factors.
            # P_t = P_c - U_vis U_vis^T (or I/lambda after an episode reset).
            cov = (mem.lam*(q.double() @ run['state']['P'][:,i])).float()
            cov = torch.where(state['use_carry'][...,None],cov,q)
            weights = (q @ state['up']) * state['visible']
            cov = cov - mem.lam*(weights @ state['up'].transpose(1,2))
            pr = (cov-q) @ base.T
            prior.append(mem.tokens(pr.unflatten(-1,(T3.SLOTS,mem.c)),run['fix']))
            expected = pr.unflatten(-1,(T3.SLOTS,mem.c))
            self.sums[i] += torch.stack(((run['reads_slots'][i] - e.unflatten(-1,(T3.SLOTS,mem.c)))[fallback[...,0]].square().sum(),
                                         expected[fallback[...,0]].square().sum(),
                                         (run['reads_slots'][i] - e.unflatten(-1,(T3.SLOTS,mem.c)) - expected)[fallback[...,0]].square().sum())).double().cpu().numpy()

        extra = {'compiled': aligned}
        def replace(m):
            return [torch.where(m,e,z) for e,z in zip(empty,aligned)]
        if 'target_empty' in self.modes:
            extra.update(target_empty=empty, erase_inmap_new=replace(mi),erase_oob=replace(mo),
                         half_new=[torch.where(mk,e + .5*(z-e),z) for e,z in zip(empty,aligned)])
            def only(target):
                return lambda b,t,get: [torch.cat((get(e)[:,:-1],z[b,t,None]),1) for e,z in zip(empty,target)]
            extra['target_only'] = only(aligned)
            extra['only_new'] = only([torch.where(mk,z,e) for e,z in zip(empty,aligned)])
        extra['erase_new'] = replace(mk)
        extra['keep_prior_change'] = [torch.where(mf,e+p,z) for e,p,z in zip(empty,prior,aligned)]
        extra['keep_payload'] = [torch.where(mf,z-p,z) for p,z in zip(prior,aligned)]
        return extra


def report(label, probe):
    base_dir = HERE.parent/'20261130_t3_matched/run/eval'
    case = {'strong':base_dir/'eval_clean_3000.npz','noisy':base_dir/'eval_noisy_3000.npz',
            'original':C.HERE/'run/eval_aligned_staged.npz'}[label]
    with np.load(T3.OUT/f'eval_{label}.npz') as a,np.load(case) as b:
        for k in ('ep','ts','count_archived','count_new','count_archived_unseen_pose'):
            np.testing.assert_array_equal(a[k],b[k])
        ep = a['ep']
        draws = np.random.default_rng(1201).integers(1<<30,size=(6000,len(np.unique(ep))))
        groups = ('new','full','archived','archived_exact_pose','archived_unseen_pose','s0_new','previous_moved','recent_return','glimpse')
        vs = lambda x,y,src=a: {k:T3.paired(a[x+'/'+k],src[y+'/'+k],ep,draws) for k in groups}
        result = {k:{'vs_empty':vs(k,'empty'),'vs_active':vs(k,'compiled')}
                  for k in ['memory',*probe.modes]}
        result['anchor_match'] = vs('compiled','cached_align' if label=='original' else 'compiled',b)
    out = {'loss':result,'counts':probe.counts,'sum_squares_raw_read':probe.sums.tolist()}
    (HERE/f'{label}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    label = ARGS[0]
    T3.OUT = HERE/'run'
    factory = T3.install
    if label=='noisy':
        N = importlib.import_module('artifacts.experiments.20261130_t3_writer_noise.replay')
        saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',mmap=True,weights_only=False)
        T3.context_pass = N.NoisyContext('ramp',saved)
        del saved
        factory = N.install
    probe = Probe(reduced=label!='strong')
    T3.evaluate(ORIGINAL if label=='original' else MATCHED,label,read_probe=probe,install_fn=factory,
                controls=('memory','empty'))
    report(label,probe)
