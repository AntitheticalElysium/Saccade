"""Episode-paired outcome, attention, marginal-policy, and immediate/history contrasts."""
import json
from importlib import import_module
import numpy as np
from . import evaluate as V
from .paired import OUT
from saccade import data as D

FACTS=import_module("artifacts.experiments.20261208_craftax_eye_only.measure_mobs").Facts


def estimate(x,mask,rng):
    # x is draw × episode × step; draws never count as additional episodes.
    num=(x*mask[None]).sum(axis=(0,2),dtype=np.float64)
    den=mask.sum(1)*len(x)
    boots=num[rng].sum(1)/den[rng].sum(1)
    return dict(mean=float(num.sum()/den.sum()),ci=np.quantile(boots,[.025,.975]).tolist(),sites=int(mask.sum()))


def scalar(x):
    return float(np.asarray(x).mean())


def report(group,col,sites,eps,facts):
    files=sorted(OUT.glob(f"eye_interventions_{group}_*.npz"))
    if not files:
        return {}
    z={}
    for f in files:
        with np.load(f) as q:
            for k in q:
                z.setdefault(k,[]).append(q[k])
    z={k:np.stack(v) for k,v in z.items()}
    names=z["names"][0].tolist()
    r=z["reward"][0]
    end=z["end"][0]
    valid=(r!=0)&~end
    all_steps=np.ones_like(valid)
    rg=np.random.default_rng(77355).integers(len(r),size=(3000,len(r)))
    block_ids=np.random.default_rng(24813).integers(len(r)//16,size=(3000,len(r)//16))
    linked=(16*block_ids[:,:,None]+np.arange(16)).reshape(3000,len(r))
    idx=np.stack([facts.indices(eps[ep],t+np.arange(-32,0)) for ep,t in sites[:,[0,col]]])
    delta_hp=facts.body[idx+1,0]-facts.body[idx,0]
    with np.load("artifacts/eda/s0/s0_dev_labels.npz") as lab:
        ach=lab["s_ach"]
        ach=ach[idx+1].sum(-1)-ach[idx].sum(-1)
    np.testing.assert_allclose(r,ach+delta_hp*.1,atol=2e-6,rtol=0)
    near,hits=facts.coverage(idx.flatten(),("zombies","skeletons","arrows"),2)
    near=near.reshape(r.shape)
    hits=hits.reshape(*r.shape,49)
    cells={"nonzero":valid,"zero":~end&(r==0),"damage":valid&(delta_hp<0)&(ach==0),
           "recover":valid&(delta_hp>0)&(ach==0),"achievement":valid&(ach>0),"near":valid&near,
           "night":valid&(facts.light[idx]<.5)}
    arms={}
    for name in ("fixed40","fixed80","learned","yoked"):
        u=z["uniform"]
        v=z[name]
        diff=v-u
        reward=diff[:,:,:32]
        met=z["metrics_"+name]-z["metrics_uniform"]
        a={"visual":estimate(diff[:,:,64:],all_steps[:,:1],rg),
           "joint":estimate(reward+diff[:,:,32:64],all_steps,rg),
           "brier":estimate(met[:,:,:,2],all_steps,rg),"entropy":estimate(met[:,:,:,1],all_steps,rg),
           "reward":{k:estimate(reward,mask,rg) for k,mask in cells.items() if mask.any()},
           "gain":estimate(reward>1,valid,rg),"loss":estimate(reward< -1,valid,rg)}
        if end.any():
            a["terminal"]=estimate(diff[:,:,32:64],end,rg)
        if name in ("fixed80","learned"):
            current=z["cross_uniformH"+("80" if name=="fixed80" else "100")][:,:,:,0]
            history=z["cross_"+name][:,:,:,0]
            cur=.5*(v[:,:,:32]-history+current-u[:,:,:32])
            his=reward-cur
            a["tail"]={}
            for direction in (-1,1):
                ix=valid[None] & (direction*reward>1)
                a["tail"][str(direction)]={"cases":int(ix.sum()),"episodes":int(ix.any((0,2)).sum()),
                     "current":scalar(cur[ix]),"history":scalar(his[ix]),"mean_delta":scalar(reward[ix]),
                     "current_dominant":scalar(abs(cur[ix])>abs(his[ix])),"source_probability_medians":
                     [float(np.median(np.exp(arr[:,:,:32][ix]))) for arr in (u,v)],
                     "cause_counts":{k:int((ix&cells[k][None]).sum()) for k in ("damage","recover","achievement","near")}}
        choices=z["picks"][:,:,names.index(name)]
        uniform=z["picks"][:,:,0]
        coverage=np.take_along_axis(np.broadcast_to(hits[None],(*choices.shape,49)),choices[...,None],axis=-1)[...,0]
        a["gaze"]={"distinct":scalar(np.apply_along_axis(lambda row:len(np.unique(row)),-1,choices)),
                   "bottom_two":scalar(choices>=35),"adjacent_identical":scalar(choices[:,:,1:]==choices[:,:,:-1]),
                   "different_from_uniform":scalar(choices!=uniform),"near_hostile_coverage":scalar(coverage[:,near])}
        arms[name]=a
    def pair(a,b):
        diff=z[a]-z[b]
        samples=linked if "yoked" in (a,b) else rg
        return dict(visual=estimate(diff[:,:,64:],all_steps[:,:1],samples),nonzero=estimate(diff[:,:,:32],valid,samples),
                    joint=estimate(diff[:,:,:32]+diff[:,:,32:64],all_steps,samples))
    for a,b in (("learned","fixed80"),("learned","yoked"),("fixed80","fixed40")):
        arms[a+"-"+b]=pair(a,b)
    controls=sorted(OUT.glob(f"random_control_{group}_*.npz"))
    if len(controls)==len(files):
        inds=[]
        nulls={}
        for ix,path in enumerate(controls):
            with np.load(path) as zz:
                np.testing.assert_array_equal(zz["uniform"],z["uniform"][ix])
                inds.append(zz["independent"])
                for name in ("random40","random80","random100"):
                    nulls.setdefault(name,[]).append(zz[name])
        independent=np.stack(inds)
        arms["random_control"]={}
        for ref_name,other in (("published",z["uniform"]),("independent",independent)):
            entries={}
            for name,vals in list(nulls.items())+[(k,z[k]) for k in ("uniform","fixed40","fixed80","learned","yoked")]:
                diff=(np.asarray(vals)-other)[:,:,:32]
                entries[name]={"loss":[int(((x < -1)&valid).sum()) for x in diff],
                               "gain":[int(((x > 1)&valid).sum()) for x in diff],
                               "rms":float(np.sqrt(np.mean(diff[:,valid]**2)))}
            arms["random_control"][ref_name]=entries
        for policy,other in (("fixed40","random40"),("fixed80","random80"),("learned","random100")):
            vals=np.stack(nulls[other])
            d=(z[policy]-z["uniform"])[:,:,:32]; ref=(vals-z["uniform"])[:,:,:32]
            arms["random_control"][policy+"_excess"]={
                k:estimate(x.astype(float)-y,valid,rg)
                for k,x,y in (("loss",d < -1,ref < -1),("gain",d>1,ref>1),("either",abs(d)>1,abs(ref)>1))}
        a=(z["learned"]-independent)[:,:,:32]
        b=(z["fixed40"]-independent)[:,:,:32]
        arms["random_control"]["pure_minus_40_independent"]={
            "loss":estimate((a < -1).astype(float)-(b < -1),valid,linked),
            "gain":estimate((a > 1).astype(float)-(b > 1),valid,linked)}
    return dict(draws=len(files),episodes=len(r),results=arms)


def main():
    eps=D.load_split({"data":{"corpus":"artifacts/craftax_support_v2","monitor_fraction":.05}})["dev"]
    sites=V.banks(eps)
    facts=FACTS()
    out={group:report(group,col,sites,eps,facts) for group,col in (("ending",2),("natural",1))}
    (OUT/"eye_mechanism.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for group,data in out.items():
        if not data:
            continue
        for k,s in data["results"].items():
            if "gain" in s:
                print(group,k,*[round(m["mean"],5) for m in (s["visual"],s["joint"],s["reward"]["nonzero"],s["brier"],s["entropy"])],s["loss"]["mean"],s["gain"]["mean"],flush=True)


if __name__=="__main__":
    main()
