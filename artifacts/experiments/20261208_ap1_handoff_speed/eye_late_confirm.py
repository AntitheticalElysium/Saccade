"""Replicate pure gaze with the 5,000-update Craftax head on the original coupling."""
import numpy as np
import torch
from . import evaluate as V
from .fork import E, OUT

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg,model=E.load_world(V.DEVICE)
    eps=V.D.load_split(cfg)["dev"]
    sites=V.banks(eps)
    state=E.load(E.HERE/"run/train/eye_5000.pt")["eye"]
    head=E.ARM.LookHead(2*model.denoiser.W).cuda().eval()
    roll=V.Paired(model,head,state["mean"].cuda(),state["std"].cuda(),torch.tensor(.125,device="cuda"),
                  torch.zeros(16,1,device="cuda"),32,True)
    arms={"learned":(state["candidate"],1.)}
    for group,col in (("natural",1),("ending",2)):
        rows=[]
        with np.load(OUT/f"cross_{group}.npz") as reference:
            for start in range(0,len(sites),16):
                data=V.score(roll,model,cfg,arms,eps,sites[start:start+16][:,[0,col]],892005+col*10000+start)
                np.testing.assert_array_equal(data["reward"],reference["reward"][start:start+16])
                rows.append(data)
        np.savez_compressed(OUT/f"late_pure_{group}.npz",**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
        print(group,len(sites),flush=True)


if __name__=="__main__":
    main()
