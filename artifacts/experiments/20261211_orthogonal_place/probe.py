"""Fit per-checkpoint cell decoders to TRAIN-only true terrain and actual encoder latents."""
import hashlib
import numpy as np
import torch
from torch import nn
from saccade import data as D, train as T
from .panels import raw_labels,OFF
from .train_arm import OUT

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(26));self.register_buffer('std',torch.ones(26))
        self.net=nn.Sequential(nn.Linear(26,96),nn.GELU(),nn.Linear(96,32))
    def forward(self,p,v):
        i=torch.arange(63,device=p.device)
        rc=torch.stack((i//9/3-1,i%9/4-1),1)
        x=torch.cat((p[:,:63].float(),v.float()[:,None].expand(-1,63,-1),rc.expand(len(p),-1,-1)),-1)
        return self.net((x-self.mean)/self.std)
def fit(world,cfg,identity):
    path=OUT/'probes'/f'{identity}.pt';path.parent.mkdir(exist_ok=True)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(63819);read=Reader().cuda()
        if path.exists():
            read.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));return read.eval()
        episodes=D.load_split(cfg)['train'];pos,view,offset=raw_labels('train')
        rng=np.random.default_rng(388114)
        X=[];Y=[];rc=np.column_stack((np.arange(63)//9/3-1,np.arange(63)%9/4-1)).astype(np.float32)
        for i in rng.choice(len(episodes),96,replace=False):
            e=episodes[i];times=np.sort(rng.choice(e.T+1,min(32,e.T+1),replace=False))
            raw=torch.from_numpy(D.frames_of(e,int(times[0]),int(times[-1]))[times-times[0]]).cuda()
            with torch.no_grad(),T.autocast(torch.device('cuda'),cfg):
                p,v=world.perception.periphery(raw)
            off=offset[e.shard,e.slot];loc=pos[off+times,None,:].astype(int)+OFF;valid=((loc>=0)&(loc<64)).all(-1)
            X.append(np.concatenate((p[:,:63].float().cpu().numpy(),np.repeat(v.float().cpu().numpy()[:,None],63,1),np.broadcast_to(rc,(len(times),63,2))),-1)[valid])
            Y.append(view[off+times,:63][valid])
        x=torch.from_numpy(np.concatenate(X)).cuda();y=np.concatenate(Y).astype(np.int64)
        assert y.min()>=0 and y.max()<32
        read.mean.copy_(x.mean(0));read.std.copy_(x.std(0).clamp_min(.03));x=(x-read.mean)/read.std
        yy=torch.from_numpy(y).cuda()
        opt=torch.optim.AdamW(read.net.parameters(),lr=.002)
        classes=np.unique(y);rows=[np.flatnonzero(y==c) for c in classes]
        with torch.enable_grad():
            for step in range(460):
                cats=rng.integers(len(classes),size=256)
                balanced=np.array([rows[c][rng.integers(len(rows[c]))] for c in cats])
                ids=np.concatenate((rng.integers(len(y),size=768),balanced)); logits=read.net(x[ids])
                loss=nn.functional.cross_entropy(logits,yy[ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        torch.save(read.state_dict(),path);return read.eval()
