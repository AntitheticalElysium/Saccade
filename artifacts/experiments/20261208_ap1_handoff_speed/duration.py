"""Replicate a 40% endpoint after a shorter ramp. Compare the eye before online teaching."""
from tempfile import TemporaryDirectory
import numpy as np
import torch
from . import evaluate as V
from . import fork as F
from .paired import ratio
import json
from time import perf_counter


def main():
    torch.set_num_threads(2)
    cfg,model=F.E.load_world(V.DEVICE)
    eps=V.D.load_split(cfg)["dev"]
    sites=V.banks(eps)
    initial=F.E.load(F.BASE)["eye"]
    with TemporaryDirectory(dir=F.OUT) as path:
        eye=F.controller(model,cfg,path,V.DEVICE)
        seed=F.E.SEED*1_000_003+17*(F.E.ARM.START+149)+5
        eye.fit(initial["anchor"],700,torch.Generator().manual_seed(seed),initialize=True)
        for k in ("mean","std","scale"):
            torch.testing.assert_close(getattr(eye,k).cpu(),initial[k],rtol=0,atol=0)
        arms={"bootstrap40":(eye.candidate.state_dict(),.4),"warm40":(initial["candidate"],.4),
              "to40":(F.E.load(F.OUT/"to40/final.pt")["candidate"],.4)}
    head=F.E.ARM.LookHead(2*model.denoiser.W).cuda().eval()
    roll=V.Paired(model,head,initial["mean"].cuda(),initial["std"].cuda(),torch.tensor(.125,device="cuda"),
                  torch.zeros(16,1,device="cuda"),32,True)
    report={}
    start=perf_counter()
    for group,ix in (("natural",1),("ending",2)):
        baseline=dict(np.load(F.OUT/f"{group}.npz"))
        rows=[]
        for j in range(0,len(sites),16):
            batch=V.score(roll,model,cfg,arms,eps,sites[j:j+16][:,[0,ix]],892005+ix*10000+j)
            for k in ("episodes","reward","end"):
                np.testing.assert_array_equal(batch[k],baseline[k][j:j+16])
            rows.append(batch)
            if j%160==0:
                print(group,j+16,flush=True)
        merged={k:np.concatenate([x[k] for x in rows]) for k in rows[0]}
        np.savez(F.OUT/f"warm_{group}.npz",**merged)
        fixed=baseline.get("fixed40",baseline.get("fixed4040"))
        ref=baseline["uniform"]
        re=merged["reward"]
        end=merged["end"]
        boot=np.random.default_rng(712).integers(len(re),size=(5000,len(re)))
        result={}
        for name,s in (("bootstrap40",merged["bootstrap40"]-ref),("warm40",merged["warm40"]-ref),
                       ("to40",merged["to40"]-ref),("fixed_minus_ramp",fixed-merged["to40"]),
                       ("fixed_minus_bootstrap",fixed-merged["bootstrap40"])):
            metrics={"visual":(s[:,64:],np.ones_like(s[:,64:],bool)),
                     "nonzero":(s[:,:32],(re!=0)&~end),
                     "ordinary":(s[:,:32],(re==0)&~end),
                     "joint":(s[:,:32]+s[:,32:64],np.ones_like(end)),
                     "terminal":(s[:,32:64],end)}
            result[name]={k:ratio(v.astype(float),m,boot) for k,(v,m) in metrics.items() if m.any()}
        report[group]=result
        report["elapsed_seconds"]=perf_counter()-start
        (F.OUT/"duration.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
