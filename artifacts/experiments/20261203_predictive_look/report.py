"""Check the frozen selection against fresh targets and shared tracking opportunities."""
import importlib
import json

import numpy as np
import torch

T = importlib.import_module("artifacts.experiments.20261203_predictive_look.track")
F, B, OUT = T.F,T.B,T.OUT


@torch.no_grad()
def fresh():
    with np.load(OUT/"dev.npz") as old, np.load(OUT/"dev_full.npz") as new:
        np.testing.assert_array_equal(old["sources"],new["sources"])
        np.testing.assert_array_equal(old["rows"][:,:4],new["rows"][:,:4])
        np.testing.assert_array_equal(old["rows"][:,4],new["original_target"])
        np.testing.assert_array_equal(old["features"],new["features"])
        np.testing.assert_array_equal(old["chooser"],new["chooser"])
        x,y,rows,teacher=new["features"],new["value"],new["rows"],new["chooser"]
        first_reward=old["value"][:,:,:1]
        diff=abs(first_reward-y[:,:,:1])
        checks=dict(mean_absolute_reward_difference=float(diff.mean()),
                    max_absolute_reward_difference=float(diff.max()),
                    changed_score_count=int(np.count_nonzero(diff)))
        # Keep the original reward reading and print the separate repeat.
        # The two visual readings here use the exact same target and source.
        y=np.concatenate((first_reward,y[:,:,1:],y[:,:,:1]),-1)
    out={"repeat_checks":checks}
    for seed in (120501,120502):
        s=torch.load(OUT/f"head_{seed}.pt",map_location="cpu",weights_only=True)
        m=F.Readout(len(s["mean"]))
        m.load_state_dict(s["head"])
        v=F.predictions(x,m.eval(),s["mean"],s["std"])
        bases={"uniform":np.full(49,1/49),"chooser":teacher,
               **{f"fixed_{k}":F.fixed(m["fixed"]) for k,m in s["select"].items()}}
        out[str(seed)]={k:F.summaries(F.policy(v,k,g["temp"]).numpy(),y,bases,rows)
                        for k,g in s["select"].items()}
    return out


def tracking():
    with np.load(OUT/"tracking_policies.npz") as f:
        p=dict(f)
    np.testing.assert_array_equal(p.pop("times"),T.TIMES)
    labels,*_ = B.E.readout_panel(None,False)
    goals,night=T.positions(labels)
    which=(0,2)
    cover=np.concatenate([goals[i]["cover"] for i in which],2)
    visible=np.concatenate([goals[i]["visible"] for i in which],2)
    world=np.concatenate([goals[i]["world"] for i in which],2)
    shift=abs(np.diff(np.concatenate([goals[i]["delta"] for i in which],2),axis=1)).sum(-1)>0
    move=abs(np.diff(world,axis=1)).sum(-1)
    eligible=visible[:,:-1]&visible[:,1:]&(move<=1)&(np.diff(T.TIMES)==1)[None,:,None]
    leaves=(p["chooser"][:,:-1,None]*(cover[:,:-1]&~cover[:,1:])).sum(-1)
    total=len(night)
    boot=F.P(np.arange(total))
    use=np.ones(total,bool)
    def ratio(a,b):
        return boot.ratio(a.reshape(total,-1).sum(1),b.reshape(total,-1).sum(1),use)
    out={}
    for policy in ("joint_120501","joint_120502","visual_120501"):
        out[policy]={}
        for base in ("chooser","fixed_joint","joint_120501_shuffled"):
            z=p[policy]-p[base]
            any_hostile=(z*cover.any(2)).sum(-1)
            next_look=(z[:,1:,None]*cover[:,1:]).sum(-1)
            out[policy][base]={}
            for k,ok in (("all",np.ones_like(night)),("day",~night),("night",night)):
                out[policy][base][k]=ratio(any_hostile*ok,ok&visible.any(2))
            for name,ok in (("screen",eligible&shift),("world",eligible&(move>0))):
                out[policy][base]["reacquire_"+name]=ratio(next_look*leaves*ok,leaves*ok)
                out[policy][base]["reacquire_"+name+"_opportunities"]=float((leaves*ok).sum())
    return out


if __name__=="__main__":
    torch.set_num_threads(2)
    result=tracking()
    (OUT/"tracking_paired.json").write_text(json.dumps(result,indent=2)+"\n")
    print("paired changes",result["joint_120501"],flush=True)
    if (OUT/"dev_full.npz").exists():
        out=fresh()
        (OUT/"full.json").write_text(json.dumps(out,indent=2)+"\n")
        for seed,q in out.items():
            if seed=="repeat_checks":
                print(seed,q,flush=True)
                continue
            for k in ("reward","visual","joint"):
                for cat,m in q[k].items():
                    print(seed,k,cat,"vs chooser",m["chooser"], "vs fixed",m["fixed_joint"],flush=True)
