"""Test a broad bootstrap and an outcome-balanced replay reservoir."""
import copy
import importlib
import json

import numpy as np
import torch

V=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.rollin")
P=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.replay_learning")
R,D,A,Z,OUT=V.R,V.D,V.A,V.Z,V.OUT


def bootstrap(width):
    rng=np.random.default_rng(120782)
    tape=np.load(D.B.OUT/"train.npz")
    ids=rng.choice(len(tape["rows"]),603,replace=False)
    windows=np.stack([rng.permutation(49)[:4] for _ in ids])
    features=np.load(D.OUT/"d8_empty_train.npy",mmap_mode="r")
    x=torch.from_numpy(features[ids[:,None],windows,:width].copy())
    y=torch.from_numpy(tape["value"][ids[:,None],windows])
    return (x,y),int(tape["rows"][ids,3].sum())


def main():
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    head=V.Head(2*model.denoiser.W)
    warm,negative=bootstrap(2*model.denoiser.W)
    initial=head.train([warm],700,True)
    print("bootstrap",len(warm[0]),negative,initial,flush=True)
    pure,mix=[copy.deepcopy(head) for _ in range(2)]
    names=("fresh","replay")
    baseline=V.Head(2*model.denoiser.W)
    ck=torch.load(D.B.OUT/"head_120501.pt",map_location=V.DEV,weights_only=True)
    baseline.net.load_state_dict(ck["head"])
    baseline.mean,baseline.std=ck["mean"],ck["std"]
    pool=[e for e in R.D.load_split(cfg)["train"] if e.T>=256]
    ix=np.random.default_rng(120396).permutation(len(pool))
    rounds=[]
    for r in range(4):
        eps=[pool[i] for i in ix[160+24*r:184+24*r]]
        st=np.random.default_rng(120612+r).integers(24,140,len(eps))
        alpha=.2*(r+1)
        _,labels=V.roll(model,cfg,teacher,eps,st,np.full(len(eps),-1),64,[pure,mix],
                        [alpha,alpha],120620+r,True,names)
        fresh=P.pack(labels[0])
        new=P.pack(labels[1])
        n=len(new[0])
        assert len(fresh[0])==n
        take=np.random.default_rng(120791+r).choice(len(warm[0]),n,replace=False)
        blend=tuple(torch.cat((a,b[take]),0) for a,b in zip(new,warm))
        rounds.append(dict(sites=n,fresh=pure.train([fresh],52),replay=mix.train([blend],52)))
        print(r,rounds[-1],flush=True)
    result=dict(bootstrap_sites=len(warm[0]),bootstrap_negative=negative,rounds=rounds)
    for tag,eps,st,an,length in P.independent_panel(cfg):
        z,_=V.roll(model,cfg,teacher,eps,st,an,length,[None,None,pure,mix,head,baseline],(0,0,.8,.8,.8,.8),
                   120797,False,("uniform","chooser",*names,"bootstrap","original"))
        flags={"all":np.ones_like(z["reward"],dtype=bool),"anchor":an[:,None]==st[:,None]+np.arange(length)}
        result[tag]={a:{b:Z.stats(Z.difference(Z.forecasts(z,a),Z.forecasts(z,b)),flags,A.P(np.arange(len(eps))))
                        for b in ("uniform","chooser","fresh","original","bootstrap")}
                     for a in (*names,"bootstrap","original")}
        (OUT/"balanced.json").write_text(json.dumps(result,indent=2)+"\n")
        np.savez(OUT/f"balanced_{tag}.npz",**z)
        print(tag,flush=True)
    torch.save(dict(head=mix.net.state_dict(),optimizer=mix.opt.state_dict(),mean=mix.mean,std=mix.std,
                    scale=mix.scale,rng=mix.gen.get_state()),OUT/"balanced_candidate.pt")


if __name__=="__main__":
    main()
