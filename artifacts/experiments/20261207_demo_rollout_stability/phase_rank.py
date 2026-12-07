"""Test a phase supplement on exact next-frame labels before allowing display edits."""
import importlib
import json

import numpy as np
import torch
from torch import nn

from saccade import data as D

from .motion_rank import DEMO, RUN

HIDDEN=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.hidden_evidence")
PLAY=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.play")
TRACK=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.player_track")


def stats(p,y):
    return {str(k):[int(((p==k)&(y==k)).sum()),int((y==k).sum())] for k in range(3)}


class PhysicalPhase(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("mean",torch.zeros(2*width))
        self.register_buffer("std",torch.ones(2*width))
        self.body=nn.Sequential(nn.Linear(2*width,48),nn.GELU(),nn.Linear(48,3))

    @staticmethod
    def pool(h):
        return torch.cat((h.mean(-2),h.amax(-2)),dim=-1)

    def forward(self,h):
        return self.body(((self.pool(h)-self.mean)/self.std).clamp(-8,8))


class PhaseRead:
    def __init__(self,path=RUN/"phase.pt"):
        state=torch.load(path,weights_only=True,map_location="cpu")
        self.net=PhysicalPhase(state["net"]["mean"].numel()//2)
        self.net.load_state_dict(state["net"])
        self.net.eval().requires_grad_(False)
        self.cut=float(state["cut"])

    @torch.inference_mode()
    def classify(self,raw,h):
        conf,phase=self.net(h.float()).softmax(-1).max(-1)
        return torch.where((conf>=self.cut)&(raw<3),phase,raw)

    def __call__(self,read,h):
        if h is None:
            return read
        phase=int(self.classify(torch.as_tensor(read["phase"]),h))
        return {**read,"phase":phase}


def main():
    torch.set_num_threads(2)
    chk=torch.load(DEMO.STOP,weights_only=False,map_location="cpu",mmap=True)
    eps=D.load_split(chk["cfg"])
    old,extra,cal,dev=[torch.load(DEMO.OUT/f"{n}.pt",weights_only=True) for n in
                       ("hidden-train","hidden-capacity-train","hidden-cal","hidden-dev")]
    root=lambda split,excluded,n:[v for rows in HIDDEN.roots(eps[split],excluded,n).values() for v in rows]
    first=[v for rows in HIDDEN.roots(eps["train"],set(),48).values() for v in rows[:32]]
    second=root("train",set(old[3])|set(cal[3]),64)
    calibration=root("train",set(old[3]),16)
    held=root("dev",set(),18)

    def labels(source,cases,split):
        assert source[3]==[eps[split][i].key for i,t in cases]
        return torch.tensor([int(D.episode_fields(eps[split][i])["game_state"][t]) for i,t in cases])

    y=torch.cat((labels(old,first,"train"),labels(extra,second,"train")))
    cy,dy=labels(cal,calibration,"train"),labels(dev,held,"dev")
    h=torch.cat((old[0],extra[0]))
    torch.manual_seed(6723)
    net=PhysicalPhase(h.shape[-1]); opt=torch.optim.AdamW(net.parameters(),lr=.002)
    pooled=net.pool(h)
    net.mean.copy_(pooled.mean(0)); net.std.copy_(pooled.std(0).clamp_min(1e-4))
    for _ in range(300):
        idx=torch.randint(len(h),(32,))
        loss=nn.functional.cross_entropy(net(h[idx]),y[idx]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    reader=PLAY.load_reader(DEMO.FULL_READER)
    with torch.no_grad():
        pc,pd=[reader.heads(TRACK.mapped(reader,d[1]))[-1][:,:6].argmax(-1) for d in (cal,dev)]
        qc,candc=net(cal[0]).softmax(-1).max(-1); qd,candd=net(dev[0]).softmax(-1).max(-1)
        chosen=.95
        scores={}
        for cut in (.65,.75,.85,.90,.95):
            p=torch.where((qc>=cut)&(pc<3),candc,pc)
            scores[cut]=int((p==cy).sum())
        accepted=[c for c in scores if ((torch.where((qc>=c)&(pc<3),candc,pc)==cy)&(cy==0)).sum()>=((pc==cy)&(cy==0)).sum()]
        if accepted:
            chosen=max(accepted,key=lambda c:(scores[c],c))
        selected=torch.where((qd>=chosen)&(pd<3),candd,pd)
    report=dict(cut=chosen,calibration=scores,raw=stats(pd,dy),direct=stats(candd,dy),guarded=stats(selected,dy))
    torch.save({"net":net.state_dict(),"cut":chosen},RUN/"phase.pt")
    (RUN/"phase.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
