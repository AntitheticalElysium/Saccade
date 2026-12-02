"""Apply the support rule to the original fixed-motion self-fed replay."""

import importlib
import json

import numpy as np
import torch

from .support import ANCHOR, HERE, MATCHED, T3


D = importlib.import_module('artifacts.experiments.20261130_t3_integrated.dream')


class SupportedStream(D.Stream):
    def __init__(self,model,pos,plan):
        super().__init__(model,pos,plan)
        world = T3.PL.load()['calib'].world.to(T3.DEV)
        self.world = torch.nonzero(world,as_tuple=True)[0]
        with torch.autocast('cuda',enabled=False):
            self.phase = self.pos.float() @ self.mem.code.T

    def read(self,t,fix,mode):
        super().read(t,fix,mode)
        if mode!='compiled':
            return
        with torch.autocast('cuda',enabled=False):
            end = max(t-self.mem.window,0)
            exact = (self.phase[:,t:t+1]==self.phase[:,:end]).all(-1).any(-1)
            block = torch.zeros((len(self.pos),1,T3.SLOTS,1),device=T3.DEV,dtype=torch.bool)
            block[:,:,self.world] = (~exact)[:,None,None,None]
            ep = self.episode.cpu().numpy()
            p = self.plan.lookup(ep,np.full_like(ep,t),np.ones_like(ep,dtype=bool))
            if p.rows:
                block[p.lane,p.time,p.dst] = False
            mask = self.mem.tokens(block.expand(-1,-1,-1,self.mem.c),fix)
            use = self.mem.rollout['reads']
            for i,bank in enumerate(self.mem.banks):
                q = self.mem.feature(i,self.pos[:,t:t+1])
                empty = self.mem.tokens((q @ bank.W2_0.T).unflatten(-1,(T3.SLOTS,self.mem.c)),fix)
                use[i] = torch.where(mask,empty,use[i])


if __name__=='__main__':
    D.Stream = SupportedStream
    new = D.evaluate(MATCHED,'supported_3000')
    np.savez(HERE/'run/dream.npz',**new)
    with np.load(ANCHOR/'dream_3000.npz') as old:
        for k in ('ep','step','count_archived','count_exact','count_shifted','count_new'):
            np.testing.assert_array_equal(new[k],old[k])
        ep = new['ep']
        draws = np.random.default_rng(142833).integers(1<<30,size=(6000,len(np.unique(ep))))
        groups = ('full','archived','exact','shifted','new')
        out = {'supported_vs_current':{k:T3.paired(new['compiled/'+k],old['compiled/'+k],ep,draws) for k in groups},
               'supported_vs_empty':{k:T3.paired(new['compiled/'+k],new['empty/'+k],ep,draws) for k in groups},
               'empty_vs_previous_empty':{k:T3.paired(new['empty/'+k],old['empty/'+k],ep,draws) for k in groups},
               'starts':int(len(np.unique(ep))),'horizon':int(new['step'].max())}
    (HERE/'dream.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
