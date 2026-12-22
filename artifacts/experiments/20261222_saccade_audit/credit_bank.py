"""World 1 at its 9th checkpoint (23.04 M frames), its weights frozen: fresh credit at 64 sites per chunk and 12 windows
per site, with the features of all 49 windows, from the trainer's own look pass and teacher."""
import numpy as np, torch, time
from pathlib import Path
from saccade import train as TR, gaze_credit as GC, predictive_eye as PE
N,K=80,12
out=Path.home()/'.cache/saccade_runs/audit_w1'; bank=[]; eye={}
sites=PE.select_sites; PE.select_sites=lambda chunk,model,prefix,n,rng:sites(chunk,model,prefix,64,rng)
class Credit(GC.Credit):
    def __init__(self,chunk,s,seed,device,alternatives=4): super().__init__(chunk,s,seed,device,alternatives=K)
    def score(self,model,cfg,check=False):
        order=sorted(self.labels,key=lambda z:(z[1],z[0]))
        q=torch.cat([z[2][2] for z in order]); rows=np.array([z[0] for z in order]); t=np.array([z[1] for z in order])
        x,y=super().score(model,cfg,check)
        rng=np.random.default_rng(self.seed+436); loc=np.stack([rng.permutation(49)[:K] for _ in range(len(rows))])
        assert torch.equal(q.gather(1,torch.as_tensor(loc,device=q.device)[...,None].expand(-1,-1,q.shape[-1])),x)
        bank.append((q.half().cpu(),torch.as_tensor(loc),y.float().cpu(),torch.as_tensor(self.chunk['episode'][rows,t]),
                     torch.as_tensor(self.chunk['reward'][rows,t+1]),torch.as_tensor(self.chunk['terminated'][rows,t+1])))
        return x[:,:4],y[:,:4]
PE.Credit=Credit
load=PE.Controller.load_state
def load_state(self,s): load(self,s); eye.update({k:s[k] for k in ('candidate','published','mean','std','scale','anchor','optimizer')})
PE.Controller.load_state=load_state
TR.lr_factor=lambda *a:0.; TR.monitor=lambda *a,**k:{}
cfg=TR.load_cfg(); ck=torch.load(out/'latest.pt',map_location='cpu',weights_only=False); u=ck['state']['update']; print('from',ck['state'],flush=True)
torch.save({},out/'bank.pt'); eye0=None
TR.p1(ck['cfg'],1,out,updates=u+N,checkpoints=False)
cat=[torch.cat(z) for z in zip(*bank)]
torch.save(dict(zip(('features','loc','credit','episode','reward','end'),cat))|{'eye':{k:v for k,v in ck['fixation_controller'].items() if k in ('candidate','published','mean','std','scale','anchor','optimizer','settings')}},out/'bank.pt')
print('sites',len(cat[0]),'episodes',len(cat[3].unique()))
