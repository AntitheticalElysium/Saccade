"""Check whether fully aligned context eliminates the penalty."""

import importlib
import json
import sys
import weakref

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
from .probe import C, HERE, MATCHED, T3
N = importlib.import_module('artifacts.experiments.20261130_t3_writer_noise.replay')
S = importlib.import_module('artifacts.experiments.20261130_t3_matched.run')


class AlignedWrites:
    def setup(self, den):
        self.model = weakref.ref(den)
        self.router = S.Shards()
        self.router.mem = self
        self.router.start(self)
        self.previous = {}
        self.count = 0

    @torch.autocast('cuda',enabled=False)
    def prepare_route(self, run):
        info = self.model().t3_eval
        mi = info['mi']
        valid = run['valid'].cpu().numpy()
        uid = run['uid'].cpu().numpy()
        old = self.previous.get(mi)
        r = self.router
        r.plans = S.R.Plans(np.arange(T3.M.N),T3.DEV,self.window)
        if old is not None:
            r.prefix(old,{'valid':valid,'episode':uid,'ts':info['ts']})
        r.add(self,run['pos'],uid,info['ts'],valid)
        r.plans.freeze(build_dense=False)
        self.previous[mi] = r.plans
        run['complete_route'] = r.plans.lookup(uid,info['ts'],valid)
        self.count += int(len(run['complete_route'].coords[0])) if run['complete_route'].rows else 0

    def layer(self, i, h, run):
        if i==0:
            self.prepare_route(run)
        p = run['complete_route']
        run['capture_read_factors'] = bool(p.rows)
        m = super().layer(i,h,run)
        if not p.rows:
            return m
        with torch.autocast('cuda',enabled=False):
            values = C.grouped_reads(self,i,run['bank'][i]['read_factors'],p)
        slots = m.unflatten(-1,(T3.SLOTS,self.c)).clone()
        slots[p.lane,p.time,p.dst] = values
        return slots.flatten(-2)


class Deployment(AlignedWrites,T3.Memory):
    def __init__(self, den, cfg):
        super().__init__(den,T3.PL.load()['code'].W,cfg['edm']['shortcut'])
        self.setup(den)


class TrainingLaw(AlignedWrites,N.NoisyBank):
    def __init__(self, den, cfg):
        super().__init__(den,cfg)
        self.setup(den)


class Probe:
    modes = ('erase_new',)

    def __call__(self, mem, run, _archive, labels, choices):
        self.route_count = mem.count
        mask = torch.zeros((*run['valid'].shape,T3.SLOTS,mem.c),device=T3.DEV,dtype=torch.bool)
        for b,t in choices:
            lab = labels[int(run['ep'][b,t])]
            new = lab['kind'][int(run['ts'][b,t])]==3
            mask[b,t,:T3.MAP] = torch.as_tensor(new,device=T3.DEV)[:,None]
        tk = mem.tokens(mask,run['fix'])
        reads = [layer[len(run['valid'])] for layer in run['reads']]
        empty = run['empty_reads']
        return {'erase_new':[torch.where(tk,e,z) for e,z in zip(empty,reads)]}


def run(writer):
    klass = Deployment
    if writer=='noisy':
        saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',mmap=True,weights_only=False)
        T3.context_pass = N.NoisyContext('ramp',saved)
        del saved
        klass = TrainingLaw
    T3.OUT = HERE/'run'
    probe = Probe()
    T3.evaluate(MATCHED,f'context_{writer}',read_probe=probe,controls=('memory','empty'),
                install_fn=lambda model,cfg:T3.install(model,cfg,memory_factory=klass))
    base = HERE.parent/'20261130_t3_matched/run/eval'/f'eval_{writer}_3000.npz'
    with np.load(T3.OUT/f'eval_context_{writer}.npz') as a, np.load(base) as b:
        for k in ('ep','ts','count_archived','count_new'):
            np.testing.assert_array_equal(a[k],b[k])
        ep=a['ep']
        draws=np.random.default_rng(1201).integers(1<<30,size=(6000,len(np.unique(ep))))
        fields=('full','new','archived','archived_unseen_pose','s0_new')
        def pairs(x,y,src=a):
            return {k:T3.paired(a[x+'/'+k],src[y+'/'+k],ep,draws) for k in fields}
        result={'active_vs_empty':pairs('memory','empty'),'erase_vs_active':pairs('erase_new','memory'),
                'erase_vs_empty':pairs('erase_new','empty'),'aligned_context_vs_native_context':pairs('memory','compiled',b),
                'empty_vs_previous_empty':pairs('empty','empty',b),'routes':probe.route_count}
    (HERE/f'context_{writer}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run(ARGS[0])
