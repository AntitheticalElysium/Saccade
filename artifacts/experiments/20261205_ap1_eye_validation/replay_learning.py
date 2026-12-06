"""Separate recent-batch overwrite from a bad handoff on the mature world."""
import copy
import importlib
import json

import numpy as np
import torch

V=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.rollin")
R,D,A,Z,OUT=V.R,V.D,V.A,V.Z,V.OUT


def pack(obj):
    x,y=tuple(torch.cat(a,0) for a in zip(*obj))
    return x,y


def independent_panel(cfg):
    blocked=set()
    for name in ("mature_natural","mature_event"):
        with np.load(OUT/f"{name}.npz") as a:
            blocked.update(map(tuple,a["sources"]))
    with np.load(D.B.OUT/"dev.npz") as a:
        blocked.update(map(tuple,a["sources"]))
    labels=np.load(R.S.LABELS/"s0_dev_labels.npz")
    eps=[e for e in R.S.episodes(labels) if e.T>=256 and R.episode_id(e) not in blocked]
    rng=np.random.default_rng(120781)
    eps=[eps[i] for i in rng.permutation(len(eps))]
    natural=eps[:64]
    yield "natural",natural,rng.integers(16,112,size=64),np.full(64,-1),64
    event,starts,anchors=[],[],[]
    for ep in eps[64:]:
        reward=R.D.episode_fields(ep)["rewards"][:238].numpy()
        hits=np.flatnonzero(reward[48:]<R.RISK)+48
        if len(hits):
            t=int(rng.choice(hits))
            event.append(ep)
            starts.append(min(t-int(rng.integers(16,32)),216))
            anchors.append(t)
            if len(event)==64:
                break
    assert len(event)==64
    yield "event",event,np.asarray(starts),np.asarray(anchors),40


@torch.no_grad()
def check_labels(model,cfg):
    B=R.B
    eps,_,looks=B.panel(cfg,"train",True)
    t=32
    n=len(eps)
    data=R.TR.tensors(R.D.gather(eps,[[(i,i+1,j,*looks[i,j]) for j in range(t+3)]
                                       for i in range(n)]),V.DEV)
    row=torch.arange(n,device=V.DEV)
    tt=torch.full_like(row,t)
    windows=torch.as_tensor([[2,14,31,42]]*n,device=V.DEV)
    probe=torch.full_like(row,24)
    seed=120760
    with R.TR.autocast(V.DEV,cfg):
        obs,rin,rst,tokens,past,_=B.observations(model,data)
        fixed=R.scatter_carry(model,tokens,tt.cpu().numpy())
        _,teacher=B.score(model,cfg,data,obs,rin,rst,past,fixed,row,t,probe,seed,False)
        _,same=B.score(model,cfg,data,obs,rin,rst,past,fixed,row,t,probe,seed,False,windows=windows[0])
        den=model.denoiser
        tc=cfg["edm"]["shortcut"]["context_signal"]
        code=R.M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max)
        tau=tc/den.k_max
        g=torch.Generator(device=V.DEV).manual_seed(seed)
        def noise(x,scale=tau):
            return x*scale+(1-scale)*torch.randn(x.shape,device=V.DEV,generator=g)
        h=lambda z:z[:,t-8:t]
        hist=B.RC.prefix_cache(den,tuple(noise(h(z)) for z in obs.parts()),
                               torch.full((n,8),code,device=V.DEV),h(data["prev_action"]),
                               (h(past),h(rin)),h(obs.fix))
        p,v=(noise(x[:,t:t+1]) for x in (obs.p,obs.v))
        start_g=noise(torch.zeros_like(obs.g[:,t:t+1]))
        pf,vf=(noise(x[:,t+1:t+2]) for x in (obs.p,obs.v))
        gf=torch.randn(obs.g[:,t+1:t+2].shape,device=V.DEV,generator=g)
        y=V.L.scores(model,cfg,obs,data,rin,rst,row,tt,windows,probe,seed,
                     (p,start_g,v),(past[:,t:t+1],rin[:,t:t+1]),hist,fixed,future=(pf,gf,vf))
        truth=teacher.gather(1,windows[...,None].expand(-1,-1,2))
        error=(y-truth).abs()
        equal_shape=(y-same).abs()
    value=dict(requests=n,alternatives=4,maximum=error.amax((0,1)).tolist(),
               mean=error.mean((0,1)).tolist(),matched_max=equal_shape.amax((0,1)).tolist(),
               reference=y.tolist(),matched=same.tolist(),legacy=truth.tolist())
    (OUT/"credit_parity.json").write_text(json.dumps(value,indent=2)+"\n")
    print("credit parity against legacy dense scorer",value,flush=True)
    assert float(equal_shape.max())<.008


def main():
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    pool=[e for e in R.D.load_split(cfg)["train"] if e.T>=256]
    ix=np.random.default_rng(120396).permutation(len(pool))
    names=("fresh","replay")
    head=V.Head(2*model.denoiser.W)
    eps=[pool[i] for i in ix[:64]]
    _,row=V.roll(model,cfg,teacher,eps,np.full(len(eps),16),np.full(len(eps),-1),72,
                 [head],[0],120611,True,("uniform",))
    head.train(row[0],700,True)
    old=head
    heads=[copy.deepcopy(head) for _ in names]
    expert=V.Head(2*model.denoiser.W)
    ck=torch.load(D.B.OUT/"head_120501.pt",map_location=V.DEV,weights_only=True)
    expert.net.load_state_dict(ck["head"])
    expert.mean,expert.std=ck["mean"],ck["std"]
    bank=pack(row[0])
    records=[]
    for r in range(4):
        eps=[pool[i] for i in ix[160+24*r:184+24*r]]
        start=np.random.default_rng(120612+r).integers(24,140,len(eps))
        alpha=.2*(r+1)
        _,labels=V.roll(model,cfg,teacher,eps,start,np.full(len(eps),-1),64,heads,
                        [alpha]*len(heads),120620+r,True,names)
        n=len(pack(labels[0])[0])
        a=pack(labels[1])
        assert len(a[0])==n
        # Choose the replay cohort before optimisation. Equal numbers of
        # fresh and recent archived sites are drawn with the same training seed.
        take=np.random.default_rng(120733+r).choice(len(bank[0]),n,replace=False)
        mix=tuple(torch.cat((x[take],y),0) for x,y in zip(bank,a))
        records.append(dict(sites=n,fresh=heads[0].train(labels[0],160),
                            replay=heads[1].train([mix],160)))
        bank=tuple(torch.cat((x,y),0)[-1024:] for x,y in zip(bank,a))
        print(r,records[-1],flush=True)
    output={"rounds":records}
    for tag in ("natural","event"):
        eps,st,an,length=R.panel(cfg,tag)
        z,_=V.roll(model,cfg,teacher,eps,st,an,64 if tag=="natural" else length,[None,None,*heads,old,expert],
                   (0,0)+(.8,)*(len(heads)+2),120637,False,("uniform","chooser",*names,"bootstrap","original"))
        flags={"all":np.ones_like(z["reward"],bool),"anchor":an[:,None]==st[:,None]+np.arange(z["reward"].shape[1])}
        output[tag]={a:{b:Z.stats(Z.difference(Z.forecasts(z,a),Z.forecasts(z,b)),flags,A.P(np.arange(len(eps))))
                        for b in ("uniform","fresh","original")}
                     for a in (*names,"bootstrap","original")}
        (OUT/"replay_learning.json").write_text(json.dumps(output,indent=2)+"\n")
        np.savez(OUT/f"replay_learning_{tag}.npz",**z)
        print(tag,flush=True)


if __name__=="__main__":
    main()
