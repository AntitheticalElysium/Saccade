"""A learned lifecycle compatibility score from real observations, used to rank proposals."""
import json

import numpy as np
import torch
from torch import nn

from saccade import data as D

from .motion_rank import DEMO, RUN, V2
from .proposals import displacement


class PhaseTransition(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,3))

    def forward(self,phase,age,previous,next_):
        a=nn.functional.one_hot(phase,3)
        z=torch.stack((age.log1p()/4.,previous.clamp(max=64)/64.,next_.clamp(max=64)/64.,
                       (previous<=12).float(),(next_<=12).float()),-1)
        return self.head(torch.cat((a,z),-1))


def tape(episodes,archive,meta):
    q=np.load(archive); coords,split=q["pos"],q["offsets"]
    names=np.load(meta); ghosts=np.asarray(names["named"]); indices=names["episodes"]
    n=0; traces=[]
    for i in indices:
        lo,hi=split[i:i+2]; z=ghosts[n:n+hi-lo]; n+=hi-lo
        f=D.episode_fields(episodes[i]); p=f["game_state"].numpy()
        p=np.where(p<3,p,-1)
        measure=displacement(torch.as_tensor(coords[lo:hi,None]),torch.as_tensor(z)).norm(dim=-1)
        distance=measure.nan_to_num(nan=64.).min(-1).values.numpy()
        t=np.arange(len(p)); change=np.r_[True,p[1:]!=p[:-1]]
        age=t-np.maximum.accumulate(np.where(change,t,0))
        legal=(p[:-1]>=0)&(p[1:]>=0)
        traces.append(tuple(x[legal] for x in (p[:-1],age[:-1],distance[:-1],distance[1:],p[1:])))
    assert n==len(ghosts)
    return tuple(torch.from_numpy(np.concatenate(x)) for x in zip(*traces,strict=True))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(616)
    eps=D.load_split(V2)
    tr=tape(eps["train"],DEMO.FULL_READER.with_name("tokens_train.npz"),DEMO.FULL_READER.with_name("ghost_labels_fit.npz"))
    dv=tape(eps["dev"],DEMO.FULL_READER.with_name("tokens_dev.npz"),DEMO.FULL_READER.with_name("ghost_labels_dev.npz"))
    net=PhaseTransition(); opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(1600):
        ix=torch.randint(len(tr[0]),(384,)); first,age,prev,next_,after=(x[ix] for x in tr)
        loss=nn.functional.cross_entropy(net(first,age,prev,next_),after)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        first,age,prev,next_,after=dv
        p=net(first,age,prev,next_)
        change=first!=after
        s={"train":len(tr[0]),"dev":len(first),"dev_changes":int(change.sum()),"nll":float(nn.functional.cross_entropy(p,after)),
           "accuracy":float((p.argmax(-1)==after).float().mean()),
           "changed_phase_argmax":float((p.argmax(-1)[change]==after[change]).float().mean())}
    torch.save(net.state_dict(),RUN/"phase-transition.pt")
    (RUN/"phase-transition.json").write_text(json.dumps(s,indent=2)+"\n")
    print(s,flush=True)


if __name__=="__main__":
    main()
