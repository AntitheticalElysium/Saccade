"""Re-score held keys with the actual first-frame command and denominator."""
import importlib
import json

import numpy as np
import torch

from .corpus import OUT

R=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    z=np.load(R.OUT/"rollouts.npz")
    dev=np.load(R.OUT/"tokens_dev.npz")
    eps=R.D.load_split(R._cfg())["dev"]
    off=dev["offsets"]
    pos=dev["pos"]
    xy=lambda e,t:pos[off[e]+t]
    trk=R.Tracker()
    trk.load_state_dict(torch.load(R.OUT/"readers.pt",map_location="cpu",weights_only=True)["tracker"])
    trk.eval()
    n=round(30/R.KU)
    p=torch.from_numpy(z["keys_tokens"][:,n-1].astype(np.float32))
    end=torch.cat([trk.read(x)[0] for x in p.split(128)]).numpy().reshape(-1,5,2,2)
    counts={}
    for aligned in (False,True):
        groups=[]
        for j,(e,s) in enumerate(z["starts_open"][:60]):
            m=R.motion(xy,e,s)
            if m is None:
                continue
            p0,v,cur=m
            prior=int(R.D.episode_fields(eps[e])["actions_taken"][s-1])
            v=np.clip(v,.75*R.KU,1.75*R.KU)
            commands=np.repeat(np.arange(5)[:,None],n,axis=1)
            if aligned:
                commands[:,0]=prior
            sims=np.stack([R.simulate(p0,cur,acts,v)[-1] for acts in commands])
            group=[]
            for k in range(1,5):
                if R.gap(sims[k],sims[0])<=16:
                    continue
                pred=end[j,k]
                near=R.gap(pred,sims[k])<R.gap(pred,sims[0])
                control=R.gap(end[j,0],sims[k])<R.gap(end[j,0],sims[0])
                hit=R.gap(pred,sims[k])<=8
                group.extend(np.stack((near,control,hit,np.isfinite(pred).all(1)),1))
            if group:
                groups.append(np.array(group))
        h=np.concatenate(groups)
        rng=np.random.default_rng(120848)
        resamples=rng.integers(len(groups),size=(4096,len(groups)))
        ss=np.stack([a.sum(0) for a in groups])
        nn=np.asarray([len(a) for a in groups])
        ci=np.quantile(ss[resamples].sum(1)/nn[resamples].sum(1,keepdims=True),[.025,.975],axis=0)
        counts["phase_matched" if aligned else "immediate_reference"]=dict(pairs=len(h),starts=len(groups),
                                                        means=h.mean(0).tolist(),interval=ci.T.tolist(),
                                                        hit_when_present=float(h[h[:,3],2].mean()))
    (OUT/"held_phase.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(counts,flush=True)


if __name__=="__main__":
    main()
