"""Local evidence from the sampled crop, consulted only for a disputed player location."""
import numpy as np
import torch

from .audit import RUN
from .fine_probe import Head
from .identity import TRACK


class Evidence:
    def __init__(self,xy,score):
        self.xy,self.score=xy,score

    def supports(self,point):
        close=TRACK.distance(point,self.xy)<=9
        return bool(np.any(close&(self.score>=.72)))

    def local(self,anchor,reach,foes):
        near=TRACK.distance(anchor,self.xy)<=reach
        for g in foes:
            near&=TRACK.distance(self.xy,g)>10
        return [(tuple(p),float(q)) for p,q in zip(self.xy[near],self.score[near],strict=True) if q>=.72]


class FineCue:
    def __init__(self,path=RUN/"fine-head.pt"):
        raw=torch.load(path,weights_only=True,map_location="cpu")
        self.models=[]
        for weights in raw["models"]:
            model=Head(torch.zeros(2,9,raw["width"]))
            model.load_state_dict(weights); self.models.append(model.eval().requires_grad_(False))

    @torch.inference_mode()
    def read(self,p,h,g,gh,fix):
        if h is None or g is None or gh is None or fix is None:
            return None
        row,col=fix
        cells=torch.tensor([r*9+c for r in range(row-1,row+2) for c in range(col-1,col+2)])
        x=torch.cat((p[cells].float(),h[cells].float(),g.float(),gh.float()),-1)[None]
        outputs=[net(x) for net in self.models]
        s=torch.stack([q[0][0] for q in outputs]).mean(0).sigmoid()
        d=torch.stack([q[1][0] for q in outputs]).mean(0)[:,0]
        xy=(torch.stack((cells%9,cells//9),-1)+d)*32
        # This is a local cross-identity score, not an alternate whole-screen detector.
        pac=s[:,0]; red=s[:,1]
        support=pac*torch.where(pac-red>=.20,1.,0.)
        return Evidence(xy.numpy(),support.numpy())
