"""Test whether an earlier physical read can reproduce the trained eye."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
R=importlib.import_module("artifacts.experiments.20261204_eye_runtime.runtime")
T,B,F=R.T,R.T.B,R.T.F
E,M,D,C,TR,DEV=T.E,T.M,T.D,T.C,T.TR,T.DEV
OUT=Path(__file__).resolve().parent/"run"


def reduced_field(den,x,code,prev,memory,fix):
    z,ang=den.embed(x,memory,fix)
    ci=den.cond(code,prev)
    with E.glimpse_queries_skipped():
        h=den.blocks[0](z,ci,ang,None,None,den.phys)[0]
    local=R.read_tokens(den.final_norm(h)[:,0,:M.N])
    context=memory[0].mean(2).expand(-1,local.shape[1],-1)
    return torch.cat((local,context),-1)


@torch.no_grad()
def capture(split):
    torch.set_num_threads(2)
    model,cfg,_=B.load()
    eps,rows,looks=B.panel(cfg,split)
    z=dict(np.load(B.OUT/f"{split}.npz"))
    np.testing.assert_array_equal(rows,z["rows"])
    np.testing.assert_array_equal(z["sources"],[(e.shard,e.slot) for e in eps])
    width=model.denoiser.W
    out=np.empty((len(rows),49,3*width),np.float16)
    den=model.denoiser
    ctx=cfg["edm"]["shortcut"]["context_signal"]
    tau=ctx/den.k_max
    cc=M.shortcut_code(ctx,den.k_max.bit_length()-1,den.k_max)
    for a in range(0,len(eps),4):
        ids=list(range(a,min(a+4,len(eps))))
        sub=np.flatnonzero(np.isin(rows[:,0],ids))
        end=int(rows[sub,1].max()+2)
        tape=D.gather(eps,[[(e,e+1,t,*looks[e,t]) for t in range(end)] for e in ids])
        c=TR.tensors(tape,DEV)
        with TR.autocast(DEV,cfg):
            x,rin,_,_,past,_=B.observations(model,c)
            for t in sorted(set(rows[sub,1])):
                ix=sub[rows[sub,1]==t]
                at=torch.as_tensor(rows[ix,0]-a,device=DEV)
                gen=torch.Generator(device=DEV).manual_seed(int(120499+a*B.LENGTH+t))
                jitter=lambda y:torch.randn(y.shape,device=DEV,generator=gen)*(1-tau)
                # Advance through the original scorer's shared history draws.
                for q in x.parts():
                    jitter(q[at,t-8:t])
                p=x.p[at,t,None]
                v=x.v[at,t,None]
                p=p*tau+jitter(p)
                v=v*tau+jitter(v)
                g=jitter(torch.zeros_like(x.g[at,t,None]))
                out[ix]=reduced_field(den,(p,g,v),torch.full((len(at),1),cc,device=DEV),
                         c["prev_action"][at,t,None],(past[at,t,None],rin[at,t,None]),x.fix[at,t,None]).half().cpu().numpy()
    assert np.isfinite(out).all()
    np.save(OUT/f"early_{split}.npy",out)
    print(split,len(rows),"first-block inputs ready",flush=True)


def fit():
    torch.set_num_threads(2)
    s=torch.load(B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    teacher=F.Readout(len(s["mean"]))
    teacher.load_state_dict(s["head"])
    teacher.eval().requires_grad_(False)
    old={k:dict(np.load(B.OUT/f"{k}.npz")) for k in ("train","val","dev")}
    seen={k:torch.from_numpy(np.load(OUT/f"early_{k}.npy")).float() for k in old}
    q={k:F.predictions(z["features"],teacher,s["mean"],s["std"]) for k,z in old.items()}
    x=seen["train"]
    mean=x.mean((0,1))
    var=x.std((0,1)).clamp_min(.02)
    x=(x-mean)/var
    center=lambda q:q-q.mean(1,keepdim=True)
    train=center(q["train"])
    torch.manual_seed(120687)
    student=F.Readout(x.shape[-1])
    opt=torch.optim.AdamW(student.parameters(),lr=3e-4,weight_decay=.04)
    selected=None
    best=float("inf")
    xv=(seen["val"]-mean)/var
    for step in range(1,851):
        i=torch.randint(len(x),(32,))
        yp=center(student(x[i]))
        loss=(yp-train[i]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in (100,200,400,650,850):
            with torch.no_grad():
                val=float((center(student(xv))-center(q["val"])).square().mean())
            if val<best:
                best=val
                selected={n:v.detach().clone() for n,v in student.state_dict().items()}
    student.load_state_dict(selected)
    temp=s["select"]["joint"]["temp"]
    with torch.no_grad():
        new=F.policy(student((seen["dev"]-mean)/var),"joint",temp).numpy()
        orig=F.policy(q["dev"],"joint",temp).numpy()
    chose=lambda prob:np.concatenate((np.zeros((len(prob),1)),np.cumsum(prob,axis=1)),1)
    a,b=chose(orig),chose(new)
    agree=np.maximum(np.minimum(a[:,1:],b[:,1:])-np.maximum(a[:,:-1],b[:,:-1]),0).sum(1)
    z=old["dev"]
    by=F.summaries(new,z["value"],{"full_eye":orig,"chooser":z["chooser"],
                   "fixed_joint":F.fixed(s["select"]["joint"]["fixed"])},z["rows"])
    result=dict(validation_loss=best,mean_same_draw_agreement=float(agree.mean()),
                same_modal_window=float((orig.argmax(1)==new.argmax(1)).mean()),
                mean_total_variation=float(abs(orig-new).sum(1).mean()/2),scores=by)
    torch.save(dict(model=selected,mean=mean,std=var,temp=temp),OUT/"early_head.pt")
    (OUT/"early_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","val","dev","fit"))
    a=p.parse_args(ARGS)
    (fit() if a.phase=="fit" else capture(a.phase))
