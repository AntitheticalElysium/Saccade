"""Existing PI parameters/equations with explicit older-history time indexing."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
from common import *
import pi_model as PI
import pi_train as PT
import direct_train as BT
from torch.nn import functional as F
from d4mj.train import autocast_context

class ContextPI(PI.PIWorld):
    def inputs(self,s,a):
        if s.shape[1]<=16:return super().inputs(s,a)
        assert getattr(self,'delta',None) is None and not hasattr(self,'noise_embed')
        index=(torch.arange(s.shape[1],device=s.device)-s.shape[1]+16).clamp(0,15)
        return torch.cat([self.action(a)[:,:,None],self.embed(s)],2)+self.space+self.time[index,None]

def world(seed,checkpoint=None,device='cuda'):
    w=ContextPI(init_seed={1:7,2:17}[seed])
    w.load_state_dict(load(checkpoint or PARENTS[seed])['world'],strict=True)
    return w.to(device)

class SuffixView:
    def __init__(self,w,b,a):self.w,self.b,self.a=w,b,a
    def __getattr__(self,k):return getattr(self.w,k)
    def backbone_full(self,frames,actions):return self.b,self.a

def losses(w,frames,ac,noise,config,scroll):
    if frames.shape[1]==16:return PT.losses(w,frames,ac,noise,config,scroll)
    with autocast_context(config):b,a=w.backbone_full(frames,ac)
    return PT.losses(SuffixView(w,b[:,-16:],a[:,-16:]),frames[:,-16:].contiguous(),ac[:,-16:].contiguous(),noise,config,scroll)

def settings():
    c=BT.settings()
    assert c.agent.learning_rate==1e-4 and c.agent.warmup==1000 and c.agent.weight_decay==.01 and c.agent.grad_clip==1
    return c

def sources():
    import tworld,transport_model,transport_ic_train,loss_intervention,direct_model,paired_model,spatial
    import d4mj.train,d4mj.mamba_recurrence
    return [HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',HERE/'common.py',Path(__file__),Path(PI.__file__),Path(PT.__file__),
        Path(BT.__file__),*[Path(x.__file__) for x in (tworld,transport_model,transport_ic_train,loss_intervention,direct_model,paired_model,spatial,d4mj.train,d4mj.mamba_recurrence)]]

def groups(w):return {n:bool(getattr(p,'_no_weight_decay',False)) for n,p in w.named_parameters() if p.requires_grad}

def batch(tokens,labels,tape,u,m,arm,device='cuda'):
    rows=tape['rows'][u,m*4:m*4+4].tolist();s=int(tape['starts'][u,m]);lo=s if arm=='short15' else 0
    frames=torch.from_numpy(np.stack([tokens[r,lo:s+16] for r in rows]).copy()).to(device).float()
    ac=F.pad(torch.stack([labels['actions'][r,lo:s+15] for r in rows]).to(device),(0,1))
    assert frames.shape[1]==(16 if arm=='short15' else s+16) and ac.shape==frames.shape[:2]
    return frames,ac
