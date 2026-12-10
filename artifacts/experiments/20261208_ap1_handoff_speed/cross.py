"""Score the previous 5,000-update candidate and separate reward-event weighting."""
from pathlib import Path
import json
import numpy as np
from .paired import ratio, OUT


def compare(group):
    z=dict(np.load(OUT/f"{group}.npz"))
    old=dict(np.load(OUT/f"cross_{group}.npz"))
    for name in ("episodes","reward","end","uniform"):
        np.testing.assert_array_equal(z[name],old[name])
    n=len(z["episodes"])
    rng=np.random.default_rng(99843)
    sample=rng.integers(n,size=(6000,n))
    masks={"overall":np.ones_like(z["end"]),"nonterminal_nonzero":(z["reward"]!=0)&~z["end"],
           "ordinary":(z["reward"]==0)&~z["end"],"terminal":z["end"]}
    out={}
    for name in ("fixed40","fixed80","ramp40","ramp80","final40","final80","late40"):
        delta=(old[name] if name in old else z.get(name,z.get(name+name[-2:])))-z["uniform"]
        reward=delta[:,:32].astype(float)
        cont=delta[:,32:64].astype(float)
        m=masks["nonterminal_nonzero"]
        ids=m.any(1)
        subset=np.flatnonzero(ids)
        equal=(reward*m).sum(1)/m.sum(1).clip(min=1)
        # Match the old test's one-event-per-episode reporting unit.
        trials=[]
        for _ in range(2000):
            chosen=rng.choice(subset,100,replace=False)
            pos=(rng.random((100,32))*m[chosen]).argmax(1)
            trials.append(reward[chosen,pos].mean())
        out[name]=dict(reward={k:ratio(reward,mask,sample) for k,mask in masks.items() if mask.any()},
                       joint=ratio(reward+cont,masks["overall"],sample),
                       visual=ratio(delta[:,64:].astype(float),np.ones((n,1),bool),sample),
                       equal_episode_changed=ratio(equal[:,None],ids[:,None],sample),
                       one_hundred_change_quantiles=np.quantile(trials,[.025,.5,.975]).tolist())
        if group=="ending":
            out[name]["terminal"]=ratio(cont,z["end"],sample)
        print(group,name,"mean/c.i.",[round(v,6) for v in (out[name]["joint"]["delta"],*out[name]["joint"]["ci"])],
              "changed",[round(v,6) for v in (out[name]["reward"]["nonterminal_nonzero"]["delta"],
                                        *out[name]["reward"]["nonterminal_nonzero"]["ci"])],
              "equal",round(out[name]["equal_episode_changed"]["delta"],6),
              "100-case",np.round(out[name]["one_hundred_change_quantiles"],5).tolist())
    return out


if __name__=="__main__":
    report={group:compare(group) for group in ("natural","ending")}
    (OUT/"cross.json").write_text(json.dumps(report,indent=2)+"\n")
