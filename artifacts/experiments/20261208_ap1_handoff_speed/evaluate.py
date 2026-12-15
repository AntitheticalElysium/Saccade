"""Paired factual-history evaluation of all candidate policies. No environment labels enter gaze."""
from importlib import import_module
import json
import numpy as np
import torch
from torch.nn import functional as F
from saccade import chooser as C, data as D, model as M, gaze_rollout as GR, train as T
from .fork import E, OUT, BASE

V=import_module("artifacts.experiments.20261208_craftax_eye_only.evaluate")
V.WARM=V.ACQUIRE=32
W=32
L=65
DEVICE=torch.device("cuda")


class Paired(GR.Rollout):
    def step(self,args,carry,base):
        u,coin,other=args[-1].unbind(1)
        active=coin<self.share
        self.mixture[:,0].copy_(active)
        return super().step((*args[:-1],torch.where(active,other,u)),carry,base)


class Capture:
    def __init__(self):
        self.b=[]

    def before(self,t,carry,pred):
        self.b.append(pred.clone())
        if t==L-2:
            self.carry=M.carry_rows(carry,torch.arange(len(pred),device=pred.device))

    def after(self,*args):
        pass


def banks(eps):
    old={r["root"]["key"] for r in json.loads((E.HERE/"run/eval/paired_rows.json").read_text())}
    rng=np.random.default_rng(50243)
    rows=[]
    for i in rng.permutation(len(eps)):
        ep=eps[i]
        if ep.key in old or ep.T<96:
            continue
        f=D.episode_fields(ep)
        if not bool(f["terminated"][-1]):
            continue
        rows.append((int(i),int(rng.integers(64,ep.T-16)),ep.T))
    return np.array(rows[:len(rows)//16*16])


@torch.no_grad()
def score(roll,model,cfg,states,eps,sample,seed):
    device=DEVICE
    n=len(sample)
    rng=np.random.default_rng(seed)
    f=D.fixation_prior(rng,(n,L))
    recs=[[(int(ep),j+1,t,*xy) for t,xy in zip(range(end-L+1,end+1),f[j])] for j,(ep,end) in enumerate(sample)]
    d=T.tensors(D.gather(eps,recs),device)
    d["first"][:,0]=True
    raw=d["frames"]
    rec0=model.record.zero(n,device)
    tc=cfg["edm"]["shortcut"]["context_signal"]
    tau=tc/model.denoiser.k_max
    gen=torch.Generator(device=device).manual_seed(seed+1)
    noise=lambda x:torch.randn(x.shape,device=device,generator=gen)*(1-tau)
    draws=torch.rand((n,L-W,3),dtype=torch.float64,device=device,generator=gen)
    probe=torch.randint(49,(n,),device=device,generator=gen)
    with T.autocast(device,cfg):
        p,v=model.perception.periphery(raw)
        g=model.perception.sharp(M.crop(raw[:,:W],d["fixation"][:,:W]).flatten(0,1)).unflatten(0,(n,W))
        reads,rs=model.record.scan(model.record.input(p),d["first"],rec0)
        emb=model.belief.percept_embed(M.Percept(p[:,:W],g,v[:,:W],d["fixation"][:,:W]),rs[:,:W])
        tokens=model.belief.tokens(emb,*(d[k][:,:W] for k in ("reward","terminated","action")))
        y,carry=model.belief(tokens,model.belief.initial(n,device))
        prev=torch.zeros(n,W+1,y.shape[-1],device=device)
        prev[:,W]=y[:,-1]
    credit_noise=(tau*p+noise(p),tau*v+noise(v),noise(g.new_empty((n,L,*g.shape[2:]))))
    r=d["reward"][:,W+1:]
    end=d["terminated"][:,W+1:]
    values={}
    picks={}
    for name,(params,share) in states.items():
        roll.head.load_state_dict(params)
        roll.share=share
        a=Capture()
        choice,_=roll(d,W,carry,prev,rec0,draws,tc,seed+3,a)
        choice=choice[:,:-1]
        picks[name]=choice.cpu().numpy()
        if not share:
            torch.testing.assert_close(choice,(draws[:,:-1,0]*49).long(),rtol=0,atol=0)
        else:
            mask=draws[:,:-1,1]>=share
            assert torch.equal(choice[mask],(draws[:,:-1,0][mask]*49).long())
        with T.autocast(device,cfg):
            b=torch.stack(a.b,1)
            h=model.outcome.features(b[:,1:],None)
            lp=model.outcome.reward_logp(h,r)
            logit=model.outcome.cont_logit(h,r).float()
            cont=F.logsigmoid(torch.where(end,-logit,logit))
            xy=roll.centres[choice[:,-9:-1]]
            fine=model.perception.sharp(M.crop(raw[:,-10:-2],xy).flatten(0,1)).unflatten(0,(n,8))
            final=V.extract(model,cfg,d,p,v,reads,rs,a.carry,b[:,-2:-1],model.belief.memory(b[:,-10:-2]),fine,
                            xy,choice[:,-1:],probe,credit_noise,seed+4)[:,0]
            values[name]=torch.cat((lp,cont,final[:,:1]),1).float().cpu().numpy()
    return dict(**values,reward=r.cpu().numpy(),end=end.cpu().numpy(),
                picks=np.stack(list(picks.values()),1),episodes=sample[:,0])


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cfg,model=E.load_world(DEVICE)
    eps=D.load_split(cfg)["dev"]
    sites=banks(eps)
    print("qualified episodes",len(sites),flush=True)
    initial=E.load(BASE)["eye"]
    heads={q:E.load(OUT/q/"final.pt") for q in ("uniform","fixed40","fixed80","ramp","late40")}
    for state in heads.values():
        for k in ("mean","std","scale"):
            assert torch.equal(initial[k],state[k])
    arms={"uniform":(initial["candidate"],0.)}
    for k,a in (("uniform",.4),("fixed40",.4),("late40",.4),("ramp",.4),("fixed80",.8),("ramp",.8)):
        key = k if k.startswith(("fixed", "late")) else k+str(int(a*100))
        arms[key]=(heads[k]["candidate"],a)
    head=E.ARM.LookHead(2*model.denoiser.W).cuda().eval()
    roll=Paired(model,head,initial["mean"].cuda(),initial["std"].cuda(),
                torch.tensor(.125,device=DEVICE),torch.zeros(16,1,device=DEVICE),32,True)
    for g,ix in (("natural",1),("ending",2)):
        data=[]
        for j in range(0,len(sites),16):
            sample=sites[j:j+16][:,[0,ix]]
            data.append(score(roll,model,cfg,arms,eps,sample,892005+ix*10000+j))
            if j%80==0:
                print(g,j+16,flush=True)
                np.savez(OUT/f"{g}.npz",**{k:np.concatenate([q[k] for q in data]) for k in data[0]},names=list(arms))
        np.savez(OUT/f"{g}.npz",**{k:np.concatenate([q[k] for q in data]) for k in data[0]},names=list(arms))


if __name__=="__main__":
    main()
