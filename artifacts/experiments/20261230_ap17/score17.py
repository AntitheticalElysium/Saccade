"""Score the actual spatial head, with the archived age, ray and paired-absence judges.
No metric sees the identity of a prediction while selecting its opportunities.
"""
from startup import *
import senses, selection17 as SEL, metrics17 as J, replay17 as R
from functools import lru_cache
from collections import defaultdict
from pathlib import Path

NBOOT=6000
MODE=("clean","good","poor")


def boot(n):
    return np.random.default_rng(171717).multinomial(n,np.ones(n)/n,size=NBOOT).astype(float)


def CI(value,array,n=None):
    ok=array[np.isfinite(array)]
    assert len(ok)>NBOOT*.90
    lo,hi=np.quantile(ok,[.025,.975])
    return dict(mean=float(value),lo=float(lo),hi=float(hi),n=int(n) if n is not None else None)


def stats(rows,comparisons=None):
    """Each row is a maze. Each value is a numerator and a count. Resample whole mazes, paired."""
    names=sorted(set().union(*(q.keys() for q in rows)))
    if not names: return {}
    raw=np.array([[q.get(k,(0,0)) for k in names] for q in rows])
    sums,count=raw.transpose(2,0,1)
    draws=boot(len(rows))
    weights=draws@count
    with np.errstate(divide="ignore",invalid="ignore"):
        frac=(draws@sums)/weights
        means=sums.sum(0)/count.sum(0)
    out={}
    for j,k in enumerate(names):
        if (weights[:,j]==0).mean()<.1:
            out[k]=CI(means[j],frac[:,j],count[:,j].sum())
            out[k]["worlds"]=int((count[:,j]!=0).sum())
    for tag,left,right,kind in comparisons or []:
        if not (left in out and right in out):
            continue
        i,j=names.index(left),names.index(right)
        if kind=="minus":
            out[tag]=CI(means[i]-means[j],frac[:,i]-frac[:,j])
        elif kind=="over":
            out[tag]=CI(means[i]/means[j],frac[:,i]/frac[:,j])
        else:
            raise ValueError(kind)
    return out


@lru_cache(maxsize=1)
def contact_masks():
    p=SEL.panel()
    target=np.zeros((96,CAP),bool)
    other=target.copy()
    raw=SEL.PANEL.parent.parent/"raw"
    for i,(g,j) in enumerate(p["mazes"]):
        with np.load(raw/f"raw-{g:05d}.npz") as z:
            action=z[f"{j}_action"]
            touch=z[f"{j}_touched"].astype(int)
        for x in np.flatnonzero((p["count_maze"]==i)&(p["count_touched"]>=0)):
            t=int(p["count_t"][x])
            thing=int(p["count_touched"][x])
            if t>=CAP-1 or action[t]!=p["count_action"][x] or (t and (touch[t-1]>>thing)&1):
                continue
            goal=int(p["count_prompt"][x])
            (target if goal==thing else other)[i,t+1]=True
    assert (target.sum(),other.sum())==(841,377)
    return target,other


def event_scores(a,i,ep):
    goal,other=(v[i] for v in contact_masks())
    actual=D.episode_fields(ep)["rewards"].numpy()
    assert np.all(actual[goal[1:]]>0) and np.all(actual[other[1:]]==0)
    return dict(true_contact=a["reward_prob"][goal],false_contact=a["reward_prob"][other],
                reward_nll=-a["reward_logp"][1:],other_than_reward=a["reward_prob"][1:][actual==0])


def calibration(ep):
    g=D.episode_fields(ep)["geometry"].numpy()
    view=g[:,:12].reshape(-1,3,4).astype(float)
    yaw=np.arctan2(view[:,2,1],view[:,2,0])
    gt=np.concatenate([g[:,336:338],yaw[:,None]],-1)
    return gt,g[:,12:336].reshape(-1,81,4)[:,:,3].astype(float)


def path(ep,mode):
    d,y,_=senses.tapes(ep,1,0,mode)
    return senses.reference(d).astype(float),d.astype(float)


def moved(prev,d):
    angle=np.arctan2(prev[...,3],prev[...,2])
    b=angle+d[...,2]
    return np.concatenate([prev[...,:2]+J.turn(angle,d[...,:2]),np.cos(b)[...,None],np.sin(b)[...,None]],-1)


def screen(local,pred,dest):
    f,l=J.observer(local,pred).T
    h=local[:,2]
    P=SEL.HIST
    z=P.C*f-P.S*h
    u=(32-P.F*l/z.clip(.05))/7
    v=(32-P.F*(P.S*f+P.C*h)/z.clip(.05))/7
    return (z>.05)&(np.floor(u)==dest%9)&(np.floor(v)==dest//9)


def project(ep,which,a,baseline,gt,depth,instrument,step):
    rows={}
    src,cell,q,dest=SEL.maps(ep).T
    r=J.relative(gt[src],gt[q])
    local=SEL.HIST.RAYS[cell]*depth[src,cell,None]
    models=dict(accurate=r,instrument=J.relative(instrument[src],instrument[q]))
    if not baseline:
        models=dict(prior=a["rays"][:,0],post=a["rays"][:,1],advance=moved(a["previous"],step[q]))
    for k,rel in models.items():
        rows[k+".hit"]=screen(local,rel,dest)
        rows[k+".m"]=J.errors(rel,r)["m"]
        rows[k+".deg"]=J.errors(rel,r)["deg"]
    return rows


def pair(p,gt,inst,base,out):
    """Distances between two old reported rays. No name or geometry enters the estimating head."""
    tau=p["q"]
    s=p["s"]
    assert np.all(s<=p["cut"][:,None]-1)
    rel=J.relative(inst[s],inst[tau,None])
    d=J.distance(p["local"],rel)
    world=p["points"]
    true=p["centres"]
    if base:
        return {"instrument":np.abs(d-world),"instrument_centres":np.abs(d-true),
                "accurate_centres":np.abs(world-true)}
    answer=out["pair"][:,:,:,1]
    # n × 3 moments × 2 references × 8 parameters.
    dx=J.distance(p["local"][:,None],answer)
    e=np.abs(dx-world[:,None])
    ec=np.abs(dx-true[:,None])
    return dict(gone=e[:,0],first_hidden=e[:,1],late=e[:,2],revision=e[:,0]-e[:,2],
                revision_hidden=e[:,1]-e[:,2],centres_gain=ec[:,0]-ec[:,2],
                moved=np.abs(dx[:,2]-dx[:,0]),signed=dx[:,2]-world,
                correct_sightings=(e[:,0]-e[:,2])[p["both"]])


def baseline(ep,mode):
    inst,step=path(ep,mode)
    gt,d=calibration(ep)
    t=SEL.DATES
    src=np.stack([np.maximum(t-lag,0) if lag!="first" else np.zeros_like(t) for lag in SEL.TAGS],-1)
    goal=J.relative(gt[src],gt[t,None])
    return (gt,d,inst,step),goal,J.relative(inst[src],inst[t,None])


def samples(ep,idx,case,data=None):
    mode=case if case in MODE else "poor"
    fixed,goal,comp=baseline(ep,mode)
    gt,d,inst,step=fixed
    baseline_only=data is None
    row={}
    def add(key,values):
        z=np.asarray(values,dtype=float)
        assert np.isfinite(z).all(),key
        row[key]=(z.sum(),z.size)
    def many(prefix,items):
        for tag,values in items.items():
            add(prefix+tag,values)
    if baseline_only:
        aged=dict(instrument=comp)
    else:
        aged=dict(prior=data["ages"][:,:,0],post=data["ages"][:,:,1])
    for name,x in aged.items():
        table=J.errors(x,goal)
        for j,lag in enumerate(SEL.TAGS):
            ok=SEL.DATES>=lag if lag!="first" else np.ones_like(SEL.DATES,bool)
            for label,v in table.items():
                add(f"age.{lag}.{name}.{label}",v[ok,j])
    many("ray.",project(ep,case,data,baseline_only,*fixed))
    p=SEL.slices(ep)
    results=pair(p,gt,inst,baseline_only,data)
    many("pair.",results)
    if not baseline_only:
        many("outcome.",event_scores(data,idx,ep))
        item=SEL.contact(ep)
        if item:
            for col in ("gone","late","revision"):
                add("contact."+col,results[col][item["case"]])
        if "share" in data:
            for j,x in enumerate(data["share"]):
                for k,v in enumerate(x[8:].mean((0,1))):
                    add(f"ask.{j+1}.share.{k}",v)
            for j,x in enumerate(data["weights"]):
                for h in range(4):
                    for k,n in enumerate(("mass","patch","effective","peak")):
                        add(f"ask.{j+1}.{h+1}.{n}",x[8:,h,k])
    return row


def panel(update,cases):
    eps=SEL.selected(D.load_split(cfg17()))
    output={}
    paired=[]
    tabs=[{} for _ in eps]
    for case in cases:
        rows=[]
        for i,e in enumerate(eps):
            data=None if case.startswith("step_") else R.fetch(update,case,e)
            row=samples(e,i,case.removeprefix("step_"),data)
            rows.append(row)
            for k in ("age.1.post.m","age.4.post.m","age.16.post.m","age.64.post.m",
                      "age.256.post.m","age.256.post.deg","age.first.post.m","ray.post.hit","ray.post.m",
                      "ray.prior.hit","pair.late","pair.gone","pair.revision","pair.revision_hidden",
                      "contact.late","contact.gone","contact.revision","outcome.reward_nll"):
                if k in row:
                    tabs[i][case+"."+k]=row[k]
        output[case]=stats(rows)
        print(update,case,*(v+":"+str(round(output[case][v]["mean"],5)) for v in
              ("age.256.post.m","age.256.instrument.m","ray.post.hit","pair.late","pair.revision") if v in output[case]),flush=True)
    for mode in MODE:
        if mode in output and "step_"+mode in output:
            for i,e in enumerate(eps):
                q=samples(e,i,mode)
                for k in ("age.256.instrument.m","age.256.instrument.deg","ray.instrument.hit","pair.instrument"):
                    tabs[i]["step_"+mode+"."+k]=q[k]
            for k,v in (("age.256.post.m","age.256.instrument.m"),("age.256.post.deg","age.256.instrument.deg"),
                        ("ray.post.hit","ray.instrument.hit"),("pair.late","pair.instrument")):
                paired.append((mode+".minus_sensor."+k,mode+"."+k,"step_"+mode+"."+v,"minus"))
            paired.append((mode+".perception_hit",mode+".ray.post.hit",mode+".ray.prior.hit","minus"))
    for other in [c for c in cases if c not in MODE and not c.startswith("step_")]:
        for k in ("age.1.post.m","age.4.post.m","age.16.post.m","age.64.post.m","age.256.post.m","age.256.post.deg","age.first.post.m","ray.post.hit","ray.post.m","pair.late","pair.revision","pair.revision_hidden","outcome.reward_nll"):
            paired.append((other+".minus_live."+k,other+"."+k,"poor."+k,"minus"))
    for k in ("contact.late","contact.gone","contact.revision"):
        paired.append(("active.minus_control."+k,"active."+k,"control."+k,"minus"))
    output["paired"]=stats(tabs,paired)
    return output


def verify():
    cases=["step_"+m for m in MODE]
    output=panel(0,cases)
    assert output["step_clean"]["ray.instrument.hit"]["mean"]>.995
    assert output["step_poor"]["ray.instrument.hit"]["mean"]<.5
    assert output["step_poor"]["age.256.instrument.m"]["mean"]>output["step_good"]["age.256.instrument.m"]["mean"]
    eps=SEL.selected(D.load_split(cfg17()))
    goal,other=contact_masks()
    f=[event_scores({"reward_prob":np.r_[0,D.episode_fields(e)["rewards"].numpy()],
                    "reward_logp":np.zeros(CAP)},i,e) for i,e in enumerate(eps)]
    assert sum(len(r["true_contact"]) for r in f)==841
    print("First touches",goal.sum(),other.sum())
    save("instrument",output)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        verify()
    else:
        update=int(sys.argv[1])
        cases=sys.argv[2].split(",") if len(sys.argv)>2 else list(R.CASES)
        output=panel(update,["step_"+m for m in MODE if m in cases]+cases)
        save(f"spatial_{update}",output)

