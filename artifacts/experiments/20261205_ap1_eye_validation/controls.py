"""Own-history controls for the final ramped head."""
import importlib
import json
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
V=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.rollin")
R,A,Z,DEV,OUT=V.R,V.A,V.Z,V.DEV,V.OUT


class FixedTape:
    def __init__(self,prob):
        self.prob=prob
        self.step=0

    def warm(self,*args):
        pass

    def pick(self,prob,*args):
        prob[::3]=self.prob[:,self.step]
        return prob

    def write(self,*args):
        self.step+=1


def shuffle(z,name):
    length=z["look"].shape[1]
    day=R.alignment(z["sources"],z["start"],length,"s_light")>=.5
    b=z["policy"][:,:,z["names"].tolist().index(name)]
    out=b.copy()
    rng=np.random.default_rng(120719)
    for i,row in enumerate(day):
        for light in (True,False):
            order=rng.permutation(np.flatnonzero(row==light))
            if len(order)>1:
                out[i,order]=b[i,np.roll(order,1)]
                np.testing.assert_allclose(out[i,order].sum(0),b[i,order].sum(0),atol=2e-5)
    return out


@torch.no_grad()
def run(age):
    chosen_arm="replay" if age=="balanced" else "ramp"
    model,cfg,teacher=V.load_world("mature" if age=="balanced" else age)
    fixed=tuple(f"fixed_{w}" for w in R.FIXED)
    if age=="balanced":
        selected=json.loads((OUT/"mature_controls.json").read_text())["chosen"]
        P=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.replay_learning")
        panels=P.independent_panel(cfg)
    else:
        eps,st,an,length=R.panel(cfg,"cal")
        z,_=V.roll(model,cfg,teacher,eps,st,an,length,[None]*len(fixed),[0]*len(fixed),120722,False,fixed)
        selected=fixed[np.nanmean(z["visual"],axis=(0,1,3)).argmax()]
        panels=((tag,*R.panel(cfg,tag)) for tag in ("natural","event"))
    res={"chosen":selected,"pool":fixed}
    for tag,eps,st,anchors,length in panels:
        base=dict(np.load(OUT/f"{age}_{tag}.npz"))
        sh=shuffle(base,chosen_arm)
        length=base["look"].shape[1]
        modes=("uniform","shuffle",selected)
        parts=[]
        j=base["names"].tolist().index(chosen_arm)
        for i in range(0,len(eps),6):
            ix=np.arange(i,min(len(eps),i+6))
            chooser=FixedTape(torch.as_tensor(base["policy"][ix,:,j],device=DEV))
            s=torch.as_tensor(sh[ix],device=DEV)
            parts.append(R.run_batch(model,cfg,teacher,{},eps,ix,st[ix],anchors[ix],length,modes,s,False,
                                      tiles=True,policy_state=chooser))
        z={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
        z.update(names=np.array((chosen_arm,"shuffle",selected)),anchor=anchors,start=st,sources=base["sources"])
        np.testing.assert_array_equal(z["query_windows"],base["query_windows"])
        np.testing.assert_array_equal(z["reward"],base["reward"])
        n=base["look"].size//len(base["names"])
        replay_diff=int((z["look"][:,:,0]!=base["look"][:,:,j]).sum())
        assert replay_diff==0
        flags={"all":np.ones_like(z["reward"],dtype=bool),"anchor":anchors[:,None]==st[:,None]+np.arange(length)}
        res[tag]={"replay_changes":replay_diff,"looks":n,
                  **{ref:Z.stats(Z.difference(Z.forecasts(z,chosen_arm),Z.forecasts(z,ref)),flags,A.P(np.arange(len(eps))))
                     for ref in ("shuffle",selected)}}
        (OUT/f"{age}_controls.json").write_text(json.dumps(res,indent=2)+"\n")
        np.savez(OUT/f"{age}_{tag}_controls.npz",**z)
        print(age,tag,selected,res[tag]["shuffle"]["visual"]["all"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for age in (("balanced",) if "--balanced" in ARGS else ("early","mature")):
        run(age)
