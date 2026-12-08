"""Roll-in schedule comparison using fresh labels on each gaze history."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
R=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.replay")
D=importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")
PF=importlib.import_module("artifacts.experiments.20261204_eye_depth.prefill")
L=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.branch")
A=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.analyse")
Z=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.analyse")
DEV=R.DEV
OUT=Path(__file__).resolve().parent/"run"
NAMES=("uniform_train","abrupt","ramp")


def load_world(age):
    if age=="mature":
        return R.B.load()
    p=OUT.parents[1]/"20261116_p15/run/ckpt_01.pt"
    ck=torch.load(p,map_location="cpu",weights_only=False)
    cfg=ck["cfg"]
    model=R.M.M0(cfg).to(DEV).eval()
    model.load_state_dict(ck["model"])
    teacher=R.C.Head(cfg["fixation"]["chooser"]["history"]).to(DEV).eval()
    teacher.load_state_dict(ck["fixation_controller"]["head"])
    return model,cfg,teacher


class Head:
    def __init__(self,width):
        torch.manual_seed(120598)
        self.net=D.F.Readout(width).to(DEV)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=2e-4,weight_decay=.05)
        self.mean=torch.zeros(width,device=DEV)
        self.std=torch.ones(width,device=DEV)
        self.scale=torch.ones(2,device=DEV)
        self.gen=torch.Generator(device=DEV).manual_seed(120599)

    def train(self, rows, steps, initialise=False):
        x,y=tuple(torch.cat(z,0).to(DEV).float() for z in zip(*rows))
        y=y-y.mean(1,keepdim=True)
        if initialise:
            self.mean=x.mean((0,1))
            self.std=x.std((0,1)).clamp_min(.02)
            self.scale=y.square().mean((0,1)).sqrt().clamp_min(.00001)
        x=(x-self.mean)/self.std
        y=y/self.scale
        for _ in range(steps):
            at=torch.randint(len(x),(32,),device=DEV,generator=self.gen)
            p=self.net(x[at])
            loss=((p-p.mean(1,keepdim=True)-y[at])**2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.0,error_if_nonfinite=True)
            self.opt.step()
        return float(loss.detach())


class Policy:
    def __init__(self,model,heads,alphas,seed,make_labels):
        self.heads=heads
        self.alphas=alphas
        self.angles=PF.angles(model.denoiser,DEV)
        self.shared=self.angles.unsqueeze(-3).cos(),self.angles.unsqueeze(-3).sin()
        self.random=np.random.default_rng(seed)
        self.seed=seed
        self.make_labels=make_labels
        self.labels=[[] for _ in heads]

    def warm(self,*args):
        pass

    def write(self,*args):
        pass

    def pick(self,prob,model,inputs,code,prev,memory,fix,cache):
        den=model.denoiser
        p,_,v=inputs
        fixed=PF.static(den,p,v,memory[1],code,prev,8)
        self.x=PF.look(den,8,fixed,self.angles,memory,None,self.shared)
        if not any(self.alphas):
            return prob
        with torch.autocast(DEV.type,enabled=False):
            for i,(head,alpha) in enumerate(zip(self.heads,self.alphas)):
                if head is None:
                    continue
                x=self.x[i::len(self.heads)].half().float()
                score=head.net((x-head.mean)/head.std)
                prob[i::len(self.heads)]=alpha*(score.sum(-1)/.125).softmax(-1)+(1-alpha)/49
        return prob

    def feedback(self,model,cfg,data,obs,ri,rs,t,cache,carried,inputs,mem,step):
        if not self.make_labels:
            return
        n=len(t)
        a=len(self.heads)
        row=torch.arange(n,device=DEV)
        event=data["reward"][row,t+1]<-.025
        if step%8==3:
            sites=row
        else:
            sites=row[event]
            if step<2 or not len(sites):
                return
        if not hasattr(self,"repeated"):
            repeat=lambda q:q.repeat_interleave(a,0)
            self.repeated={k:repeat(data[k]) for k in ("frames","prev_action","reward","terminated","action")}
            self.obs=R.M.Percept(*(repeat(z) for z in obs.parts()),repeat(obs.fix))
            self.ri,self.rs=repeat(ri),repeat(rs)
        ids=(sites[:,None]*a+torch.arange(a,device=DEV)).flatten()
        at=t[sites].repeat_interleave(a)
        w=torch.as_tensor(np.stack([self.random.permutation(49)[:4] for _ in range(len(sites))]),device=DEV)
        pr=torch.as_tensor(self.random.integers(49,size=len(sites)),device=DEV)
        y=L.scores(model,cfg,self.obs,self.repeated,self.ri,self.rs,ids,at,w.repeat_interleave(a,0),
                   pr.repeat_interleave(a),self.seed+step,tuple(z[ids] for z in inputs),
                   tuple(z[ids] for z in mem),cache,carried)
        x=self.x[ids].gather(1,w.repeat_interleave(a,0)[...,None].expand(-1,-1,self.x.shape[-1]))
        for j in range(a):
            self.labels[j].append((x[j::a].half().cpu(),y[j::a].float().cpu()))


@torch.no_grad()
def roll(model,cfg,teacher,eps,starts,anchors,length,heads,alphas,seed,labels,names,limit=None):
    modes=tuple("chooser" if k=="chooser" else "uniform" for k in names)
    all_rows=[[] for _ in heads]
    parts=[]
    end=len(eps) if limit is None else min(limit,len(eps))
    for i in range(0,end,6):
        ids=np.arange(i,min(i+6,end))
        policy=Policy(model,heads,alphas,seed+int(ids[0]),labels)
        z=R.run_batch(model,cfg,teacher,{},eps,ids,starts[ids],anchors[ids],length,modes,None,False,
                      tiles=True,policy_state=policy,score_predictions=not labels)
        for out,rows in zip(all_rows,policy.labels):
            out.extend(rows)
        parts.append(z)
    ans={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return dict(**ans,names=np.array(names),start=starts[:end],anchor=anchors[:end],
                sources=np.array([R.episode_id(ep) for ep in eps[:end]])),all_rows


def metrics(z):
    n,length=z["reward"].shape
    anchor=z["anchor"][:,None]==z["start"][:,None]+np.arange(length)
    flags={"all":np.ones((n,length),bool),"negative":z["reward"]<R.RISK,"anchor":anchor}
    panel=A.P(np.arange(n))
    forecasts={name:{ref:Z.stats(Z.difference(Z.forecasts(z,name),Z.forecasts(z,ref)),flags,panel)
                     for ref in ("uniform","chooser","abrupt")}
               for name in z["names"].tolist()}
    world,vis,hits=A.entities(z,("zombies","skeletons"))
    ctl=z["look"][:,:-1,1].astype(int)
    eligible=vis[:,:-1]&vis[:,1:]&(abs(np.diff(world,axis=1)).sum(-1)==1)
    eligible=eligible&A.actual(hits[:,:-1],ctl)&~A.actual(hits[:,1:],ctl)
    chance=(z["policy"][:,1:,:,None,:]*hits[:,1:,None]).sum(-1)
    following={name:A.summary(chance[:,:,i]-chance[:,:,3],eligible,panel)
               for i,name in enumerate(z["names"].tolist())}
    return dict(forecasts=forecasts,following_vs_abrupt=following)


def main(age,smoke):
    torch.set_num_threads(2)
    model,cfg,teacher=load_world(age)
    pool=[e for e in R.D.load_split(cfg)["train"] if e.T>=256]
    ix=np.random.default_rng(120396).permutation(len(pool))
    eps=[pool[i] for i in ix[:64]]
    starts=np.full(len(eps),16)
    anchors=np.full(len(eps),-1)
    horizon=72 if not smoke else 12
    init=Head(2*model.denoiser.W)
    _,pack=roll(model,cfg,teacher,eps,starts,anchors,horizon,[init],[0],120611,True,("uniform",),12 if smoke else None)
    first=init.train(pack[0],700 if not smoke else 8,True)
    print(age,"bootstrap",sum(len(x) for x,_ in pack[0]),first,flush=True)
    heads=[copy.deepcopy(init) for _ in NAMES]
    if smoke:
        assert all(next(h.net.parameters()).data_ptr()!=next(init.net.parameters()).data_ptr() for h in heads)
    stats=[]
    for k in range(4 if not smoke else 1):
        tr=[pool[i] for i in ix[160+24*k:184+24*k]]
        start=np.random.default_rng(120612+k).integers(24,140,len(tr))
        alpha=(0,.8,.2*(k+1))
        z,pack=roll(model,cfg,teacher,tr,start,np.full(len(tr),-1),64 if not smoke else 12,
                    heads,alpha,120620+k,True,NAMES,6 if smoke else None)
        record={name:dict(labels=sum(len(x) for x,_ in rows),loss=head.train(rows,160 if not smoke else 8),
                          window_mass=np.bincount(z["look"][:,:,j].astype(int).flatten(),minlength=49).tolist())
                for j,(name,head,rows) in enumerate(zip(NAMES,heads,pack))}
        assert len({v["labels"] for v in record.values()})==1
        stats.append(record)
        print(age,k,alpha,{a:r["labels"] for a,r in record.items()},flush=True)
    result={"bootstrap":first,"rounds":stats}
    for group in ("natural","event"):
        ep,st,an,length=R.panel(cfg,group)
        z,_=roll(model,cfg,teacher,ep,st,an,64 if group=="natural" and not smoke else (8 if smoke else length),
                 [None,None,*heads],(0,0,.8,.8,.8),120637,False,("uniform","chooser",*NAMES),6 if smoke else None)
        result[group]=metrics(z)
        if not smoke:
            np.savez(OUT/f"{age}_{group}.npz",**z)
    (OUT/f"{age}{'_smoke' if smoke else ''}.json").write_text(json.dumps(result,indent=2)+"\n")
    if not smoke:
        torch.save({k:dict(head=h.net.state_dict(),mean=h.mean,std=h.std,scale=h.scale,optimizer=h.opt.state_dict())
                    for k,h in zip(NAMES,heads)},OUT/f"{age}_heads.pt")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("age",choices=("early","mature"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args(ARGS)
    main(a.age,a.smoke)
