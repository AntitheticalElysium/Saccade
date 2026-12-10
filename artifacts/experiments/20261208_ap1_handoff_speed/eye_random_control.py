"""Chance tail with two uniform crops and identical exposure coins and recurrent histories."""
import numpy as np
import torch
from saccade import gaze_rollout as GR
from . import evaluate as V
from .fork import E, OUT


class UniformControl(V.Paired):
    def __call__(self,data,*args):
        self.index=0
        self.collect=[]
        selected=super().__call__(data,*args)
        if self.share in (0.,3.,4.):
            with V.T.autocast(self.device,self.cfg):
                pred=self.model.outcome.features(torch.stack(self.collect[:-1],1), None)
                future=data["reward"][:,V.W+1:]
                self.horizons[self.share]={h:self.model.outcome.ahead_logp(pred[:,:33-h],future[:,h-1:],h).cpu().numpy()
                                           for h in (2,4,8)}
                self.horizons[self.share][1]=self.model.outcome.reward_logp(pred,future).cpu().numpy()
                self.zero[self.share]=self.model.outcome.reward_logp(pred,torch.zeros_like(future)).exp().cpu().numpy()
        return selected

    def step(self, args, carry, base):
        u, coin, other = args[-1].unbind(1)
        if self.share<=1.:
            draw=torch.where(coin < self.share, other, u)
        elif self.share==2.:
            draw=u.roll(1)
        else:
            pick=self.tapes[self.share][:,min(self.index,31)]
            draw=(pick.double()+.5)/49
        self.index+=1
        self.mixture.zero_()
        result=GR.Rollout.step(self, (*args[:-1], draw), carry, base)
        if self.share in (0.,3.,4.):
            self.collect.append(result[2].clone())
        return result


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg,model = E.load_world(V.DEVICE)
    # With a uniform distribution all crop scores cancel. Elide only the
    # pre-crop scorer in this process. The Mamba and visual judges stay intact.
    GR.physical_base = lambda den,p,*rest: (p[..., :1, :1],)
    GR.current_tokens = lambda den,base,*rest: base[0][:,0].expand(-1,81,1)
    GR.probabilities = lambda head,x,*rest: torch.full(x.shape[:2],1/49,device=x.device)
    eps = V.D.load_split(cfg)["dev"]
    sites = V.banks(eps)
    state = E.load(OUT/"fixed80"/"final.pt")
    head = E.ARM.LookHead(2*model.denoiser.W).cuda().eval()
    roll = UniformControl(model,head,state["mean"].cuda(),state["std"].cuda(),
                          torch.tensor(.125,device="cuda"),torch.zeros(16,1,device="cuda"),32,True)
    roll.cfg=cfg
    arms = {name:(state["candidate"],share) for name,share in
            (("uniform",0.),("random40",.4),("random80",.8),("random100",1.),("independent",2.),
             ("replay80",3.),("replay100",4.))}
    for group,col in (("ending",2),("natural",1)):
        for draw in range(2):
            out = OUT/f"random_control_{group}_{draw}.npz"
            if out.exists():
                continue
            rows=[]
            matched=OUT/f"eye_interventions_{group}_{draw}.npz"
            with np.load(matched) as source:
                saved=source["picks"]
                indices=[source["names"].tolist().index(k) for k in ("fixed80","learned")]
            for start in range(0,len(sites),16):
                roll.tapes={share:torch.as_tensor(saved[start:start+16,index],device=V.DEVICE)
                            for index,share in zip(indices,(3.,4.))}
                roll.horizons={}
                roll.zero={}
                sample=sites[start:start+16][:,[0,col]]
                row=V.score(roll,model,cfg,arms,eps,sample,892005+col*10000+start+700000*draw)
                for name,share in (("uniform",0.),("replay80",3.),("replay100",4.)):
                    row[name+"_pzero"]=roll.zero[share]
                    for h,x in roll.horizons[share].items():
                        row[f"{name}_d{h}"]=x
                    np.testing.assert_array_equal(row[name+"_d1"],row[name][:,:32])
                rows.append(row)
            matched = OUT/f"eye_interventions_{group}_{draw}.npz"
            if matched.exists():
                with np.load(matched) as reference:
                    for a,b in (("uniform","uniform"),("replay80","fixed80"),("replay100","learned")):
                        np.testing.assert_array_equal(np.concatenate([r[a] for r in rows]), reference[b])
            np.savez_compressed(out,names=list(arms),**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
            print(group,draw,len(sites),flush=True)


if __name__=="__main__":
    main()
