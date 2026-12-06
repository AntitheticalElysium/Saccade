"""Independent rare-outcome guard on acquired histories of the retained-label head."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

V=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.rollin")
P=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.replay_learning")
R,D,DEV=V.R,V.D,V.DEV
OUT=Path(__file__).resolve().parent/"run"


def panel(cfg):
    excluded=set()
    for name in ("early_natural","early_event","mature_natural","mature_event","balanced_natural","balanced_event"):
        with np.load(V.OUT/f"{name}.npz") as z:
            excluded.update(map(tuple,z["sources"]))
    with np.load(D.B.OUT/"dev.npz") as z:
        excluded.update(map(tuple,z["sources"]))
    labels=np.load(R.S.LABELS/"s0_dev_labels.npz")
    eps=[e for e in R.S.episodes(labels) if R.episode_id(e) not in excluded and e.T>=72]
    gen=np.random.default_rng(120871)
    chosen,st,anchor=[],[],[]
    for i in gen.permutation(len(eps)):
        ep=eps[i]
        reward=R.D.episode_fields(ep)["rewards"].numpy()
        eligible=np.flatnonzero(reward[52:len(reward)-8]<R.RISK)+52
        if len(eligible):
            t=int(gen.choice(eligible))
            chosen.append(ep)
            st.append(t-24)
            anchor.append(t)
        if len(chosen)==192:
            break
    assert len(chosen)>=96
    return chosen,np.array(st),np.array(anchor)


def main():
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    head,ref=[V.Head(2*model.denoiser.W) for _ in range(2)]
    ck=torch.load(V.OUT/"balanced_candidate.pt",map_location=DEV,weights_only=True)
    old=torch.load(D.B.OUT/"head_120501.pt",map_location=DEV,weights_only=True)
    for h,s,key in ((head,ck,"head"),(ref,old,"head")):
        h.net.load_state_dict(s[key])
        h.mean,h.std=s["mean"],s["std"]
    ep,start,anchor=panel(cfg)
    names=("uniform","chooser","original","candidate")
    result=np.empty((len(ep),4),dtype=np.float32)
    batches=[]
    current=[]
    for i in np.argsort(anchor):
        if current and (len(current)==6 or anchor[i]+8>min(ep[j].T for j in current)):
            batches.append(np.asarray(current))
            current=[]
        current.append(int(i))
    if current:
        batches.append(np.asarray(current))
    done=0
    for ix in batches:
        assert int(anchor[ix].max())+8<=min(ep[i].T for i in ix)
        ctrl=V.Policy(model,[None,None,ref,head],(0,0,.8,.8),120874+int(ix[0]),False)
        z=R.run_batch(model,cfg,teacher,{},ep,ix,start[ix],anchor[ix],32,
                      ("uniform","chooser","uniform","uniform"),None,False,
                      tiles=True,policy_state=ctrl,score_predictions=False)
        j=anchor[ix]-start[ix]
        assert (z["reward"][np.arange(len(ix)),j]<R.RISK).all()
        result[ix]=-z["reward_nll"][np.arange(len(ix)),j]
        if done//48!=(done+len(ix))//48 or done+len(ix)==len(ep):
            print(done+len(ix),len(ep),flush=True)
        done+=len(ix)
    y=result
    out={}
    for j,name in enumerate(names[:-1]):
        z=y[:,-1]-y[:,j]
        rnd=np.random.default_rng(120877).integers(len(z),size=(4096,len(z)))
        out[name]=dict(n=len(z),mean=float(z.mean()),interval=np.quantile(z[rnd].mean(1),[.025,.975]).tolist())
    (OUT/"rare_guard.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savez(OUT/"rare_guard_rows.npz",scores=y,names=names,start=start,anchor=anchor,
             sources=np.array([R.episode_id(e) for e in ep]))
    print(out,flush=True)


if __name__=="__main__":
    main()
