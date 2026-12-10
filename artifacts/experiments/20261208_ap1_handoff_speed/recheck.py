"""Cross the archived final head with the new panel and reproduce its uniform control."""
import numpy as np
import torch
from . import evaluate as V
from .fork import E,OUT


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg,model=E.load_world(V.DEVICE)
    eps=V.D.load_split(cfg)["dev"]
    sites=V.banks(eps)
    old=E.load(E.HERE/"run/train/eye_5000.pt")["eye"]
    head=E.ARM.LookHead(2*model.denoiser.W).cuda().eval()
    roll=V.Paired(model,head,old["mean"].cuda(),old["std"].cuda(),
                  torch.tensor(.125,device="cuda"),torch.zeros(16,1,device="cuda"),32,True)
    arms={"uniform":(old["candidate"],0.),"final40":(old["candidate"],.4),"final80":(old["candidate"],.8)}
    for group,ix in (("natural",1),("ending",2)):
        base=dict(np.load(OUT/f"{group}.npz"))
        rows=[]
        for j in range(0,len(sites),16):
            batch=V.score(roll,model,cfg,arms,eps,sites[j:j+16][:,[0,ix]],892005+ix*10000+j)
            for key in ("episodes","reward","end"):
                np.testing.assert_array_equal(batch[key],base[key][j:j+16])
            np.testing.assert_array_equal(batch["picks"][:,0],base["picks"][j:j+16,0])
            rows.append(batch)
            if j%160==0:
                print(group,j+16,flush=True)
        merged={k:np.concatenate([x[k] for x in rows]) for k in rows[0]}
        print(group,"max uniform drift",np.max(abs(merged["uniform"]-base["uniform"])),flush=True)
        np.savez(OUT/f"cross_{group}.npz",**merged)


if __name__=="__main__":
    main()
