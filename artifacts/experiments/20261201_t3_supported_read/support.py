"""Frozen T3 read with a null for unsupported spatial payloads."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__=='__main__':
    sys.argv = sys.argv[:1]
D = importlib.import_module('artifacts.experiments.20261201_t3_first_sighting.context')
C,T3,MATCHED = D.C,D.T3,D.MATCHED
HERE = Path(__file__).resolve().parent
ANCHOR = HERE.parent/'20261130_t3_matched/run/eval'


class WrittenViews:
    def __init__(self):
        self.first = {}

    def supported(self, phase, ids, times, valid, lag):
        """Eligibility is based on the phase key of an actual historical write."""
        known = np.zeros_like(valid,dtype=bool)
        for lane,time in zip(*np.nonzero(valid)):
            ep = int(ids[lane,time])
            tick = int(times[lane,time])
            index = self.first.setdefault(ep,{})
            earlier = index.setdefault(phase[lane,time].tobytes(),tick)
            assert earlier<=tick
            known[lane,time] = earlier <= tick-lag
        return known


@torch.autocast('cuda',enabled=False)
def mask_read(mem, state, ts, choices, world, route):
    phase = (state['pos'].float() @ mem.code.T).cpu().numpy()
    valid = state['valid'].cpu().numpy()
    known = choices.supported(phase,state['uid'].cpu().numpy(),ts,valid,mem.window+1)
    block = torch.as_tensor(valid & ~known,device=T3.DEV)[:,:,None].expand(-1,-1,T3.SLOTS).clone()
    is_world = torch.zeros(T3.SLOTS,device=T3.DEV,dtype=torch.bool)
    is_world[world] = True
    block &= is_world
    if route.rows:
        block[route.lane,route.time,route.dst] = False
    return block


class Target(C.Compare):
    modes = ('compiled','supported')

    def __init__(self):
        super().__init__('staged')
        self.modes = type(self).modes
        self.written = WrittenViews()
        self.counts = np.zeros((5,2),dtype=np.int64)

    def observe(self,mem,run):
        super().observe(mem,run)
        # Warmup observations are visible to both the bank and the justification ledger.
        run['unsupported'] = mask_read(mem,run,run['ts'],self.written,self.cells,C.Packet([],self.offsets.device))

    @torch.autocast('cuda',enabled=False)
    def __call__(self,mem,run,_archive,labels,choices):
        r = C.cached_route(mem,run,choices,self.world_cells,self.null,self.local_reach,self.cache)
        aligned = C.make_reads(mem,run,r,C.grouped_reads)
        block = run['unsupported'].clone()
        if r.rows:
            block[r.lane,r.time,r.dst] = False
        sample = block[:,:,:T3.MAP].cpu().numpy()
        for b,t in choices:
            lab = labels[int(run['ep'][b,t])]
            tick = int(run['ts'][b,t])
            maps = lab['kind'][tick]
            pos = lab['pos'][tick]
            inmap = (pos[0]+T3.KR>=0)&(pos[0]+T3.KR<64)&(pos[1]+T3.KC>=0)&(pos[1]+T3.KC<64)
            for row,m in zip(self.counts,(maps==0,maps==1,maps==2,(maps==3)&inmap,(maps==3)&~inmap)):
                row += (int(m.sum()),int((m&sample[b,t]).sum()))
        tokens = mem.tokens(block[...,None].expand(-1,-1,-1,mem.c),run['fix'])
        reads = [torch.where(tokens,e,v) for e,v in zip(run['empty_reads'],aligned)]
        return {'compiled':aligned,'supported':reads}


class ContextRule:
    def setup(self, den):
        super().setup(den)
        self.written = WrittenViews()

    def prepare_route(self,run):
        super().prepare_route(run)
        run['unsupported'] = mask_read(self,run,self.model().t3_eval['ts'],self.written,
                                       self.router.probe.cells,run['complete_route'])

    def layer(self,i,h,run):
        result = super().layer(i,h,run)
        empty = run['bank'][i]['q'] @ self.banks[i].W2_0.T
        on = result.unflatten(-1,(T3.SLOTS,self.c))
        return torch.where(run['unsupported'][...,None],empty.unflatten(-1,(T3.SLOTS,self.c)),on).flatten(-2)


class Clean(ContextRule,D.Deployment):
    pass


class Noisy(ContextRule,D.TrainingLaw):
    pass


def run(tag):
    T3.OUT = HERE/'run'
    probe = Target() if tag=='target' else None
    maker = T3.install
    if tag!='target':
        klass = Clean if tag=='clean' else Noisy
        maker = lambda model,cfg:T3.install(model,cfg,memory_factory=klass)
        if tag=='noisy':
            saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',mmap=True,weights_only=False)
            T3.context_pass = D.N.NoisyContext('ramp',saved)
            del saved
    T3.evaluate(MATCHED,tag,read_probe=probe,install_fn=maker,controls=('memory','empty'))
    prior = {'target':ANCHOR/'eval_clean_3000.npz','clean':D.HERE/'run/eval_context_clean.npz',
             'noisy':D.HERE/'run/eval_context_noisy.npz'}[tag]
    with np.load(T3.OUT/f'eval_{tag}.npz') as a,np.load(prior) as b:
        for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new','count_recent_return'):
            np.testing.assert_array_equal(a[k],b[k])
        ep = a['ep']
        draws = np.random.default_rng(1201).integers(1<<30,size=(6000,len(np.unique(ep))))
        groups = ('full','archived','archived_exact_pose','archived_unseen_pose','new','s0_new','s0_archived',
                  'previous_moved','previous_still','recent_return','glimpse','hud','lighting')
        new_arm = 'supported' if probe else 'memory'
        previous_arm = 'compiled' if probe else 'memory'
        def delta(x,y,src=b):
            return {k:T3.paired(a[x+'/'+k],src[y+'/'+k],ep,draws) for k in groups}
        report = {'supported_vs_current':delta(new_arm,previous_arm), 'supported_vs_empty':delta(new_arm,'empty',a),
                  'empty_vs_saved_empty':delta('empty','empty')}
        if probe:
            report['anchor_exact'] = all(np.array_equal(a[k],b[k]) for k in a if k.startswith('compiled/'))
            report['cells_total_suppressed'] = dict(zip(('previous','recent_return','archived','new_inmap','out_of_map'),probe.counts.tolist()))
    (HERE/f'{tag}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    run(ARGS[0])
