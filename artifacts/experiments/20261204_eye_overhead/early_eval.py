"""Compare the faster candidate on its own acquired visual history."""
import importlib
import json

import numpy as np
import torch

V=importlib.import_module("artifacts.experiments.20261204_eye_overhead.early")
R=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.replay")
A=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.analyse")
Z=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.analyse")
S=importlib.import_module("artifacts.experiments.20261204_eye_runtime.behavior")
DEV,OUT=V.DEV,V.OUT
NAMES=("chooser","fixed_24","joint_a","early")


def new_head():
    ck=torch.load(OUT/"early_head.pt",map_location=DEV,weights_only=True)
    head=V.F.Readout(len(ck["mean"])).to(DEV).eval().requires_grad_(False)
    head.load_state_dict(ck["model"])
    return head,ck["mean"],ck["std"],ck["temp"]


@torch.no_grad()
def collect(model,cfg,teacher,heads,scorer,group):
    eps,start,anchors,length=R.panel(cfg,group)
    parts=[]

    def override(prob,model,inputs,code,prev,mem,fix):
        # Slot three gets the new policy while both eye roll-ins
        # continue to commit real sharp pixels to the native world.
        at=torch.arange(3,len(prob),4,device=DEV)
        with R.TR.autocast(DEV,cfg):
            feature=V.reduced_field(model.denoiser,tuple(x[at] for x in inputs),code[at],
                                    prev[at],tuple(x[at] for x in mem),fix[at])
        w,mu,s,temp=scorer
        estimate=w((feature.half().float()-mu)/s)
        prob[at]=V.F.policy(estimate,"joint",temp)
        return prob

    for i in range(0,len(eps),6):
        ids=np.arange(i,min(i+6,len(eps)))
        parts.append(R.run_batch(model,cfg,teacher,heads,eps,ids,start[ids],anchors[ids],
                                 length,(*NAMES[:3],"joint_a"),None,False,None,True,override))
        print(group,int(ids[-1])+1,len(eps),flush=True)
    result={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return dict(**result,names=np.array(NAMES),start=start,anchor=anchors,
                sources=np.array([R.episode_id(ep) for ep in eps]))


def report(z):
    n,length=z["reward"].shape
    mask=np.ones((n,length),bool)
    negative=z["reward"]<R.RISK
    anchor=z["anchor"][:,None]==z["start"][:,None]+np.arange(length)
    p=A.P(np.arange(n))
    flags={"all":mask,"negative":negative,"anchor":anchor}
    out={k:Z.stats(Z.difference(Z.forecasts(z,"early"),Z.forecasts(z,k)),flags,p) for k in NAMES[:-1]}
    land,nxt,valid,hit=S.follow_data(z)
    water=valid&(land==3)
    world,vis,cover=A.entities(z,("zombies","skeletons"))
    ctl=z["look"][:,:-1,0].astype(int)
    motion=abs(np.diff(world,axis=1)).sum(-1)==1
    rare=vis[:,:-1]&vis[:,1:]&motion&A.actual(cover[:,:-1],ctl)&~A.actual(cover[:,1:],ctl)
    targets=(z["policy"][:,1:,:,None,:]*cover[:,1:,None]).sum(-1)
    out["following"]={}
    for trait,score,support in (("water",hit,water),("hostile",targets,rare)):
        out["following"][trait]={k:A.summary(score[:,:,j],support,p) for j,k in enumerate(NAMES)}
        out["following"][trait]["early_v_full"]=A.summary(score[:,:,3]-score[:,:,2],support,p)
    return out


def main():
    torch.set_num_threads(2)
    model,cfg,teacher=R.B.load()
    heads=R.heads()
    student=new_head()
    result={}
    for group in ("natural","event"):
        z=collect(model,cfg,teacher,heads,student,group)
        np.savez(OUT/f"early_replay_{group}.npz",**z)
        result[group]=report(z)
        (OUT/"early_replay.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
