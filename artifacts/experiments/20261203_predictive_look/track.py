"""Track labeled mob slots on shared consecutive sensory histories."""
import importlib
import json

import numpy as np
import torch

B = importlib.import_module("artifacts.experiments.20261203_predictive_look.bench")
F = importlib.import_module("artifacts.experiments.20261203_predictive_look.fit")
E,M,D,C,TR,DEV,OUT=B.E,B.M,B.D,B.C,B.TR,B.DEV,B.OUT
WIN = C.WIN.numpy()
TIMES = np.concatenate([np.arange(t,t+16) for t in (40,104,168,232)])
KINDS = ("zombies","cows","skeletons","arrows")


@torch.no_grad()
def prelook(model,cfg,data,obs,rin,past,at,ts,gen):
    den=model.denoiser
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    code=M.shortcut_code(tc,k.bit_length()-1,k)
    idx=ts[:,None]+torch.arange(-8,0,device=DEV)[None,:]
    take=lambda z:z[at[:,None],idx]
    def noisy(z):
        return (tc/k)*z+(1-tc/k)*torch.randn(z.shape,device=DEV,generator=gen)
    mem=(take(past),take(rin))
    prefix=B.RC.prefix_cache(den,tuple(noisy(take(z)) for z in obs.parts()),
                             torch.full(idx.shape,code,device=DEV),take(data["prev_action"]),mem,take(obs.fix))
    source=lambda z:z[at,ts,None]
    features=[]
    hook=den.final_norm.register_forward_hook(lambda _,args,x:features.append(x[:,0,:M.N]))
    try:
        den.step((noisy(source(obs.p)),noisy(torch.zeros_like(source(obs.g))),noisy(source(obs.v))),
                 torch.full((len(ts),1),code,device=DEV),source(data["prev_action"]),
                 (source(past),source(rin)),source(obs.fix),prefix)
    finally:
        hook.remove()
    return B.read_tokens(features[0])


def positions(labels):
    start=np.r_[0,np.cumsum(labels["ep_T"]+1)]
    ids=start[:-1,None]+TIMES
    pos=labels["s_pos"][ids].astype(int)
    goals=[]
    for k in KINDS:
        world=labels[f"s_{k}_p"][ids].astype(int)
        delta=world-pos[:,:,None,:]
        visible=labels[f"s_{k}_m"][ids]&(abs(delta[...,0])<=3)&(abs(delta[...,1])<=4)
        cell=(delta[...,0]+3)*9+delta[...,1]+4
        cover=(cell[...,None,None]==WIN)&visible[...,None,None]
        goals.append(dict(world=world,delta=delta,visible=visible,cover=cover.any(-1)))
    return goals,labels["s_light"][ids]<.5


def summarize(p,goals,night,chooser):
    e,t,_=p.shape
    panel=F.P(np.arange(e))
    all_ep=np.ones(e,bool)
    ratio=lambda a,b:panel.ratio(a.reshape(e,-1).sum(1),b.reshape(e,-1).sum(1),all_ep)
    cover=np.concatenate([g["cover"] for g in goals],2)
    visible=np.concatenate([g["visible"] for g in goals],2)
    hostile_idx=[0,2]
    hostile=np.concatenate([goals[i]["visible"] for i in hostile_idx],2)
    hostile_cover=np.concatenate([goals[i]["cover"] for i in hostile_idx],2)
    out={}
    for name,v,c in (("any_entity",visible,cover),("hostile",hostile,hostile_cover)):
        see=v.any(-1)
        covered=(p*c.any(2)).sum(-1)
        claim=(p[:,:,None,:]*c).sum(-1)
        for light,mask in (("all",np.ones((e,t),bool)),("day",~night),("night",night)):
            key=f"{name}_{light}"
            out[key]=dict(frames=int((mask&see).sum()),chance=ratio(covered*mask,mask&see),
                          fraction_of_instances=ratio(claim*mask[...,None],v*mask[...,None]))
    # Slot identity is evaluated conservatively for adjacent states.
    # The pair is eligible only if it is visible before and after, and
    # moves by at most one world cell. Arrows have different dynamics.
    consecutive=np.diff(TIMES)==1
    for name,indices in (("mob",(0,1,2)),("hostile",(0,2))):
        c=np.concatenate([goals[i]["cover"] for i in indices],2)
        v=np.concatenate([goals[i]["visible"] for i in indices],2)
        world=np.concatenate([goals[i]["world"] for i in indices],2)
        delta=np.concatenate([goals[i]["delta"] for i in indices],2)
        motion=abs(np.diff(world,axis=1)).sum(-1)
        shift=abs(np.diff(delta,axis=1)).sum(-1)>0
        eligible=v[:,:-1]&v[:,1:]&(motion<=1)&consecutive[None,:,None]
        first=c[:,:-1]
        future=c[:,1:]
        take0=(p[:,:-1,None]*first).sum(-1)
        take1=(p[:,1:,None]*future).sum(-1)
        leaves=(chooser[:,:-1,None]*(first&~future)).sum(-1)
        out[f"{name}_following"]={}
        for mode,ok in (("all",eligible),("moves_on_screen",eligible&shift),("moves_in_world",eligible&(motion>0))):
            out[f"{name}_following"][mode]=dict(pairs=int(ok.sum()),
                own_follow_through=ratio(take0*take1*ok,take0*ok),
                chooser_anchored_reacquisition=ratio(leaves*take1*ok,leaves*ok))
    return out


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    model,cfg,teacher=B.load()
    labels,eps,_,_,_=E.readout_panel(cfg,False)
    # Same fixed prerecorded history for every evaluated choice.
    rng=np.random.default_rng(120513)
    windows=C.CENTRES[rng.integers(49,size=(len(eps),B.LENGTH))].numpy()
    heads={}
    for seed in (120501,120502):
        s=torch.load(OUT/f"head_{seed}.pt",map_location=DEV,weights_only=True)
        head=F.Readout(len(s["mean"])).to(DEV).eval()
        head.load_state_dict(s["head"])
        heads[seed]=(head,s)
    policies={}
    for a in range(0,len(eps),4):
        ids=list(range(a,min(a+4,len(eps))))
        end=int(TIMES[-1]+2)
        raw=D.gather(eps,[[(e,e+1,t,*windows[e,t]) for t in range(end)] for e in ids])
        data=TR.tensors(raw,DEV)
        with TR.autocast(DEV,cfg):
            obs,rin,_,_,past,_=B.observations(model,data)
        c=B.chooser_prob(teacher,cfg,obs,raw)[:,TIMES-8]
        policies.setdefault("chooser",[]).append(c.cpu().numpy())
        rows=torch.cartesian_prod(torch.arange(len(ids),device=DEV),torch.as_tensor(TIMES,device=DEV))
        gen=torch.Generator(device=DEV).manual_seed(120515+a)
        value={f"{k}_{seed}":[] for seed in heads for k in F.WEIGHTS}
        for batch in rows.split(16):
            with TR.autocast(DEV,cfg):
                x=prelook(model,cfg,data,obs,rin,past,*batch.T,gen).half().float()
            for seed,(head,s) in heads.items():
                prediction=head((x-s["mean"])/s["std"])
                for k,m in s["select"].items():
                    value[f"{k}_{seed}"].append(F.policy(prediction,k,m["temp"]).cpu().numpy())
        for name,parts in value.items():
            policies.setdefault(name,[]).append(np.concatenate(parts).reshape(len(ids),len(TIMES),49))
        if a%16==0 or a+len(ids)==len(eps):
            print("track",a+len(ids),len(eps),"GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    policies={k:np.concatenate(v) for k,v in policies.items()}
    shape=policies["chooser"].shape
    policies["uniform"]=np.full(shape,1/49)
    for k,m in heads[120501][1]["select"].items():
        policies[f"fixed_{k}"]=np.broadcast_to(F.fixed(m["fixed"]),shape)
    for key in ("chooser","reward_120501","visual_120501","joint_120501"):
        policies[key+"_shuffled"]=np.broadcast_to(policies[key].mean(1,keepdims=True),shape)
    for v in policies.values():
        np.testing.assert_allclose(v.sum(-1),1,rtol=0,atol=1e-6)
    goals,night=positions(labels)
    assert shape[:2]==night.shape
    result={k:summarize(v,goals,night,policies["chooser"]) for k,v in policies.items()}
    (OUT/"tracking.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez(OUT/"tracking_policies.npz",times=TIMES,**policies)
    print("coverage", {k:v["hostile_all"]["chance"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    run()
