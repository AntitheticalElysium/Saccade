"""Paired changes in the trained worlds and the eyes with which they are tested."""
import importlib
import json

import numpy as np

E=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.evaluate")
A=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.analyse")
T,R,OUT=E.T,E.R,E.OUT
WORLDS=("start",*T.ARMS)
POLICY={"learned":"joint_a","chooser":"chooser","center":"fixed_24"}


def read(name,group):
    with np.load(OUT/f"eval_{name}_{group}.npz") as f:
        return dict(f)


def training():
    logs={}
    for a in T.ARMS:
        rows=[json.loads(line) for line in (OUT/a/"train.jsonl").read_text().splitlines()]
        logs[a]={r["update"]:r for r in rows}
        assert sorted(logs[a])==list(range(1,T.UPDATES+1))
    for i in range(1,T.UPDATES+1):
        match=[logs[a][i] for a in T.ARMS]
        assert len({r["tape"] for r in match})==1
        assert all(r["frames"]==i*T.STEPS*16 for r in match)
    result={}
    for name,rows in logs.items():
        names=("s","select_s","peak_gib","entropy","g1","tsp","reward","reward_forecast") 
        report={}
        for k in names:
            v=[r["sec" if k=="s" else k] for r in rows.values()]
            report[k]=dict(first=float(v[0]),last=float(v[-1]),mean=float(np.mean(v)),max=float(max(v)))
        totals=np.stack([r["windows"] for r in rows.values()]).sum(0)
        report["window_mass"]=(totals/totals.sum()).tolist()
        result[name]=report
    return result


def views(z,eye):
    return z["names"].tolist().index(eye)


def forecasts(z,eye):
    i=views(z,eye)
    risk=z["negative_risk"][:,:,i].astype(np.float64).clip(1e-8,1-1e-8)
    negative=z["reward"]<R.RISK
    return dict(visual=z["visual"][:,:,i],map=-z["coarse"][:,:,i],
                reward=-z["reward_nll"][:,:,i],binary=np.where(negative,np.log(risk),np.log1p(-risk)),
                negative_probability=risk)


def stats(v,groups,p):
    result={}
    for name,s in v.items():
        s=s.astype(np.float64)
        masks={k:z if s.ndim==2 else z[...,None] for k,z in groups.items()}
        result[name]={k:A.summary(s,m,p) for k,m in masks.items()}
        if name=="visual":
            result[name].update({f"draw_{i+1}": A.summary(s[...,i],groups["all"],p)
                                 for i in range(2)})
    return result


def difference(a,b):
    return {k:v-b[k] for k,v in a.items()}


def tracking(all_,start,groups,p):
    # Anchor opportunities to the *start checkpoint's* actual chooser
    # capture, so a changed perception never changes the denominator.
    length=start["look"].shape[1]
    old=start["look"][:,:,views(start,"chooser")].astype(int)
    world,v,h=A.entities(start,("zombies","skeletons"))
    motion=abs(np.diff(world,axis=1)).sum(-1)
    moving=v[:,:-1]&v[:,1:]&(motion==1)
    leave=A.actual(h[:,:-1],old[:,:-1])&~A.actual(h[:,1:],old[:,:-1])&moving
    out={}
    for world,z in all_.items():
        by={}
        for eye in E.NAMES:
            k=views(z,eye)
            policy=z["policy"][:,:,k]
            hit=(policy*h.any(2)).sum(-1)
            next_=(policy[:,1:,None]*h[:,1:]).sum(-1)
            by[eye]=dict(hostile=A.summary(hit,v.any(2),p),
                         hostile_late=A.summary(hit,v.any(2)&groups["late"],p),
                         reacquire=A.summary(next_,leave,p),
                         reacquire_sampled=A.summary(A.actual(h[:,1:],z["look"][:,1:,k].astype(int)),leave,p),
                         largest_marginal=float(policy.mean((0,1)).max()))
        out[world]=by
    a=all_["learned"]["policy"][:,:,views(all_["learned"],"joint_a")]
    b=all_["center"]["policy"][:,:,views(all_["center"],"fixed_24")]
    bonus=((a-b)[:,1:,None]*h[:,1:]).sum(-1)
    return dict(values=out,common_opportunities=int(leave.sum()),moving_pairs=int(moving.sum()),
                learned_minus_center_reacquire=A.summary(bonus,leave,p))


def evaluate(group):
    all_={w:read(w,group) for w in WORLDS}
    start=all_["start"]
    n,length=start["look"].shape[:2]
    p=A.P(np.arange(n))
    startfix=start["look"][:,:,views(start,"fixed_24")]
    for z in all_.values():
        for key in ("sources","start","anchor","query_windows","reward","names"):
            np.testing.assert_array_equal(start[key],z[key])
        np.testing.assert_array_equal(startfix,z["look"][:,:,views(z,"fixed_24")])
    negative=start["reward"]<R.RISK
    anchor=start["anchor"][:,None]==start["start"][:,None]+np.arange(length)
    if group=="event":
        assert negative[anchor].all()
    night=R.alignment(start["sources"],start["start"],length,"s_light")<.5
    groups=dict(all=np.ones((n,length),bool),late=np.broadcast_to(np.arange(length)>=length//2,(n,length)),
                negative=negative,other=~negative,anchor=anchor,night=night,day=~night)
    q={name:{eye:forecasts(z,eye) for eye in E.NAMES} for name,z in all_.items()}
    s=q["start"]
    learner=q["learned"]["joint_a"]
    w0=q["center"]["fixed_24"]
    old=q["chooser"]["chooser"]
    initial=difference(s["joint_a"],s["fixed_24"])
    diagonal=difference(learner,w0)
    learned_gap=difference(learner,q["learned"]["fixed_24"])
    center_gap=difference(q["center"]["joint_a"],w0)
    comparison=dict(
        start_joint_vs_center=initial,
        diagonal_joint_vs_center=diagonal,
        change_from_initial_gap=difference(diagonal,initial),
        diagonal_joint_vs_chooser=difference(learner,old),
        start_joint_vs_chooser=difference(s["joint_a"],s["chooser"]),
        within_learned_world_joint_vs_center=learned_gap,
        within_center_world_joint_vs_center=center_gap,
        learned_exposure_interaction=difference(learned_gap,center_gap),
        learned_world_vs_center_world_center_eye=difference(q["learned"]["fixed_24"],w0),
        learned_world_vs_chooser_world_same_chooser=difference(q["learned"]["chooser"],old),
        learned_world_vs_center_world_joint_eye=difference(learner,q["center"]["joint_a"]),
    )
    return dict(support={k:int(z.sum()) for k,z in groups.items()},
                tracking=tracking(all_,start,groups,p),
                scores={w:{k:stats(z,groups,p) for k,z in v.items()} for w,v in q.items()},
                paired={k:stats(z,groups,p) for k,z in comparison.items()})


if __name__=="__main__":
    outcome=dict(train=training(),natural=evaluate("natural"),event=evaluate("event"))
    outcome["monitors"]={path.stem:json.loads(path.read_text())["g1"] for path in OUT.glob("monitor_*.json")}
    (OUT/"results.json").write_text(json.dumps(outcome,indent=2)+"\n")
    for group in ("natural","event"):
        for name,d in outcome[group]["paired"].items():
            print(group,name,"visual",d["visual"]["all"],"reward",d["reward"]["all"],
                  "event-anchor",d["reward"]["anchor"],flush=True)
