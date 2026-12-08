"""Grouped supported memory in the matched controlled self-fed replay."""

import importlib
import json
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
if __name__=='__main__':
    sys.argv = sys.argv[:1]
from .run import HERE, REFERENCE, T3, arm, install


D = importlib.import_module('artifacts.experiments.20261130_t3_integrated.dream')


class Supported(D.Stream):
    def __init__(self,model,pos,plan):
        super().__init__(model,pos,plan)
        with torch.autocast('cuda',enabled=False):
            self.phase = self.pos.float() @ self.mem.code.T

    def read(self,t,fix,mode):
        self.selection = None
        return super().read(t,fix,mode)

    def restrict_read(self,t,route,q,bank,values):
        if self.selection is None:
            end = max(t-self.mem.window,0)
            written = (self.phase[:,t:t+1]==self.phase[:,:end]).all(-1).any(-1)
            block = torch.zeros((len(self.pos),1,T3.SLOTS,1),device=T3.DEV,dtype=torch.bool)
            block[:,:,self.mem.world_cells] = (~written)[:,None,None,None]
            if route is not None and route.rows:
                block[route.lane,route.time,route.dst] = False
            self.selection = block
        empty = q @ bank.W2_0.T
        flat = self.selection.expand(-1,-1,-1,self.mem.c).flatten(-2)
        return torch.where(flat,empty,values)


if __name__=='__main__':   # [smoke] [stores]
    D.Stream = Supported
    smoke = 'smoke' in ARGS
    stores = int(next((a for a in ARGS if a.isdigit()),4))
    folder, out = arm(stores)
    path = HERE/'run'/folder/'model_3000.pt'
    if smoke:
        D.EPISODES = 6
        path = HERE/'run/g4-64-value32/model_6.pt' if stores==4 else 'start'
    new = D.evaluate(path,f'store{stores}_dream',install_fn=install(stores))
    if smoke:
        assert all(np.isfinite(v).all() for v in new.values()) and len(np.unique(new['ep']))==6
        np.savez(HERE/'run'/('smoke_eval' if stores==4 else f'smoke_eval{stores}')/'dream.npz',**new)
        sys.exit(0)
    np.savez(HERE/'run'/out/'dream.npz',**new)
    if stores!=4:   # the store-count readout is compare.py's; the four-store arm keeps its original comparison
        sys.exit(0)
    with np.load(REFERENCE/'dream.npz') as old:
        for k in ('ep','step','count_archived','count_exact','count_shifted','count_new'):
            np.testing.assert_array_equal(new[k],old[k])
        ep = new['ep']
        draws = np.random.default_rng(142833).integers(1<<30,size=(6000,len(np.unique(ep))))
        fields = ('full','archived','exact','shifted','new')
        out = {'four_vs_eight':{k:T3.paired(new['compiled/'+k],old['compiled/'+k],ep,draws) for k in fields},
               'four_vs_empty':{k:T3.paired(new['compiled/'+k],new['empty/'+k],ep,draws) for k in fields},
               'starts':int(len(np.unique(ep))),'horizon':int(new['step'].max())}
    (HERE/'dream.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
