"""Episode-paired scores and adversarial controls for the frozen replay."""
import importlib
import json

import numpy as np

R=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.replay")
OUT,RISK=R.OUT,R.RISK
P=R.F.P
WINDOWS=R.C.WIN.numpy()


def read(name):
    with np.load(OUT/f"{name}.npz") as z:
        return dict(z)


def read_shared():
    main=read("natural")
    light=R.alignment(main["sources"],main["start"],main["policy"].shape[1],"s_light")
    j=main["names"].tolist().index("joint_a")
    for control in ("shuffle","lagged"):
        if not (OUT/f"{control}.npz").exists():
            continue
        z=read(control)
        for k in ("sources","start","anchor","query_windows","reward"):
            np.testing.assert_array_equal(main[k],z[k])
        for i,bright in enumerate(light>=.5):
            for bit in (False,True):
                ix=bright==bit
                np.testing.assert_allclose(main["policy"][i,ix,j].sum(0),
                                           z["policy"][i,ix,0].sum(0),rtol=0,atol=3e-5)
                if control=="lagged":
                    np.testing.assert_array_equal(np.sort(main["look"][i,ix,j]),np.sort(z["look"][i,ix,0]))
        for k in ("policy","look","reward_nll","negative_risk","visual","coarse"):
            main[k]=np.concatenate((main[k],z[k]),axis=2)
        main["names"]=np.r_[main["names"],z["names"]]
    return main


def episode_summaries(x,mask):
    m=mask&np.isfinite(x)
    total=np.where(m,x,0).astype(np.float64).reshape(len(m),-1).sum(1)
    count=m.reshape(len(m),-1).sum(1)
    return total,count


def summary(x,mask,panel):
    num,den=episode_summaries(x,mask)
    choose=np.ones(len(num),bool)
    if not den.sum():
        return None
    ci=panel.ratio(num,den,choose)
    valid=den.sum()>den
    loo=(num.sum()-num[valid])/(den.sum()-den[valid])
    return dict(n=int(den.sum()),episodes=int((den>0).sum()),mean_interval=ci,
                leave_one_out=[float(loo.min()),float(loo.max())] if len(loo) else None)


def entities(z, kinds, extra=0):
    length=z["policy"].shape[1]+extra
    at=lambda key:R.alignment(z["sources"],z["start"],length,key).astype(int)
    shift=at("s_pos")
    p=np.concatenate([at(f"s_{k}_p") for k in kinds],2)
    m=np.concatenate([at(f"s_{k}_m") for k in kinds],2).astype(bool)
    delta=p-shift[:,:,None]
    visible=m&(abs(delta[...,0])<=3)&(abs(delta[...,1])<=4)
    cell=(delta[...,0]+3)*9+delta[...,1]+4
    hits=(cell[...,None,None]==WINDOWS).any(-1)&visible[...,None]
    return p,visible,hits


def scores(z,cal,group):
    names=z["names"].tolist()
    length=z["policy"].shape[1]
    p=P(np.arange(len(z["sources"])))
    at=lambda k,length=length:R.alignment(z["sources"],z["start"],length,k)
    day=at("s_light")>=.5
    pos=at("s_pos",length+1)
    moved=(np.diff(pos,axis=1)!=0).any(-1)
    clock=z["start"][:,None]+np.arange(length)
    negative=z["reward"]<RISK
    anchor=clock==z["anchor"][:,None]
    if group=="event":
        assert anchor.sum()==len(z["sources"])
        assert negative[anchor].all()
    all_=np.ones(day.shape,bool)
    masks={"all":all_,"late":all_&(np.arange(length)>=length//2),"day":day,"night":~day,
           "move":moved,"still":~moved,"negative":negative,"other":~negative,"anchor":anchor}

    # Whether the independently drawn scoring window at t+1 covers a
    # hostile. This stratification is measured once for all policies.
    _,_,hc=entities(z,("zombies","skeletons"),extra=1)
    w=z["query_windows"]
    probe=np.take_along_axis(hc[:,1:].any(2),np.maximum(w,0),-1)&(w>=0)
    baselines=["chooser",f"fixed_{cal['visual']}",f"fixed_{cal['outcome']}","fixed_24","uniform"]
    baselines.extend(k for k in ("shuffle","lagged") if k in names)
    risk=z["negative_risk"].astype(np.float64).clip(1e-8,1-1e-8)
    binary=np.where(negative[:,:,None],np.log(risk),np.log1p(-risk))
    predictors={"visual":z["visual"],"reward":-z["reward_nll"],
                "negative_brier":-(risk-negative[:,:,None])**2,
                "binary_reward":binary,"negative_probability":risk,
                "map":-z["coarse"]}
    result={"cohort":{k:int(v.sum()) for k,v in masks.items()},
            "by_policy":{},"paired":{}}
    for i,name in enumerate(names):
        result["by_policy"][name]={}
        for metric,values in predictors.items():
            r=values[:,:,i]
            d=mask_score(r,p,masks,probe,metric)
            result["by_policy"][name][metric]=d
        pi=z["policy"][:,:,i]
        result["by_policy"][name]["gaze"]={
            "argmax_modes":int(len(np.unique(pi.argmax(-1)))),
            "max_marginal":float(pi.mean((0,1)).max()),
            "max_marginal_late":float(pi[:,length//2:].mean((0,1)).max()),
            "entropy":float(-(pi*np.log(pi)).sum(-1).mean())}
    for candidate in ("joint_a","joint_b"):
        i=names.index(candidate)
        comparisons={}
        for prior in dict.fromkeys(baselines):
            n=names.index(prior)
            comparisons[prior]={m:mask_score(z[:,:,i]-z[:,:,n],p,masks,probe,m)
                                for m,z in predictors.items()}
        result["paired"][candidate]=comparisons
    return result


def mask_score(r,p,masks,probe,metric):
    if metric!="visual":
        return {k:summary(r,v,p) for k,v in masks.items()}
    return {**{k:summary(r,v[...,None],p) for k,v in masks.items()},
            "draw_1":summary(r[...,0],masks["all"],p),
            "draw_2":summary(r[...,1],masks["all"],p),
            "target_hostile":summary(r,probe,p),
            "target_no_hostile":summary(r,~probe,p)}


def actual(cover,window):
    return np.take_along_axis(cover,window[...,None,None],axis=-1)[...,0]


def tracking(z):
    (e,length,arms,_)=z["policy"].shape
    p=P(np.arange(e))
    on=np.ones(e,bool)
    late=np.arange(length)>=length//2
    band=R.alignment(z["sources"],z["start"],length,"s_light")>=.5
    pool={}
    def ratio(a,b):
        return p.ratio(a.reshape(e,-1).sum(1),b.reshape(e,-1).sum(1),on)

    _,any_vis,any_cover=entities(z,("zombies","cows","skeletons","arrows"))
    w,v,h=entities(z,("zombies","skeletons"))
    motion=abs(np.diff(w,axis=1)).sum(-1)
    common=v[:,:-1]&v[:,1:]&(motion<=1)
    movers=common&(motion>0)
    names=z["names"].tolist()
    old=z["look"][:,:,names.index("chooser")].astype(int)
    advance=actual(h[:,:-1],old[:,:-1])&~actual(h[:,1:],old[:,:-1])&movers
    for j,name in enumerate(names):
        policy=z["policy"][:,:,j]
        fix=z["look"][:,:,j].astype(int)
        distro=(policy[:,:,None]*h).sum(-1)
        selected=actual(h,fix)
        own_prev=selected[:,:-1]&movers
        hostile=(policy*h.any(2)).sum(-1)
        any_= (policy*any_cover.any(2)).sum(-1)
        reacquire=ratio(distro[:,1:]*advance,advance)
        own_score=ratio(distro[:,1:]*own_prev,own_prev)
        age=np.full(v.shape,-1,int)
        age[:,0]=np.where(selected[:,0],0,-1)
        for t in range(1,length):
            prev=np.where((age[:,t-1]>=0)&common[:,t-1],age[:,t-1]+1,-1)
            age[:,t]=np.where(selected[:,t],0,prev)
        pool[name]=dict(any_entity=ratio(any_,any_vis.any(2)),
            hostile=ratio(hostile,v.any(2)),actual_hostile=ratio(selected.any(2),v.any(2)),
            hostile_late=ratio(hostile*late,v.any(2)&late),
            hostile_day=ratio(hostile*band,v.any(2)&band),hostile_night=ratio(hostile*~band,v.any(2)&~band),
            reacquire=reacquire,reacquire_actual=ratio(selected[:,1:]&advance,advance),
            moving_follow=own_score,recent=ratio(((age>=0)&(age<4))[:,4:],v[:,4:]),
            _distro=distro,_hostile=hostile)
    pairs={}
    for q in ("joint_a","joint_b"):
        pairs[q]={}
        for b in ("chooser","fixed_24","shuffle","lagged"):
            if b not in pool:
                continue
            a,c=pool[q],pool[b]
            pairs[q][b]={"hostile":ratio(a["_hostile"]-c["_hostile"],v.any(2)),
                         "reacquire":ratio((a["_distro"]-c["_distro"])[:,1:]*advance,advance)}
    for ent in pool.values():
        del ent["_distro"],ent["_hostile"]
    return dict(per_policy=pool,paired=pairs,support=dict(moving_hostile_pairs=int(movers.sum()),
                common_reacquisition_opportunities=int(advance.sum()),hostile_frames=int(v.any(2).sum())))


def spatial_check(main,tiles):
    for k in ("sources","start","anchor","reward","policy","look"):
        np.testing.assert_array_equal(main[k],tiles[k])
    assert set(np.unique(tiles["query_windows"])) == {-1,0,3,6,21,24,27,42,45,48}
    names=main["names"].tolist()
    assert names==tiles["names"].tolist()
    p=P(np.arange(len(tiles["sources"])))
    target=main["query_windows"]
    both=(WINDOWS[np.maximum(target,0)][...,None]==WINDOWS[24]).any(axis=(-1,-2))&(target>=0)
    result={"max_reward_replay_difference":float(abs(main["reward_nll"]-tiles["reward_nll"]).max()),
            "mean_reward_replay_difference":float(abs(main["reward_nll"]-tiles["reward_nll"]).mean())}
    for k in ("joint_a","joint_b"):
        result[k]={}
        for b in ("chooser","fixed_24","fixed_6"):
            ci=names.index(k)
            bi=names.index(b)
            u=main["visual"][:,:,ci]-main["visual"][:,:,bi]
            v=tiles["visual"][:,:,ci]-tiles["visual"][:,:,bi]
            result[k][b]=dict(overlap_center=summary(u,both,p),
                              disjoint_center=summary(u,~both&(target>=0),p),
                              equal_cell_sampling=summary(v,tiles["query_windows"]>=0,p),
                              tiles_draw1=summary(v[:,:,0],tiles["query_windows"][:,:,0]>=0,p),
                              tiles_draw2=summary(v[:,:,1],tiles["query_windows"][:,:,1]>=0,p))
    return result


def main():
    cal=json.loads((OUT/"cal_selected.json").read_text())
    d={"static_selection":cal}
    for group in ("natural","event"):
        if not (OUT/f"{group}.npz").exists():
            continue
        z=read_shared() if group=="natural" and (OUT/"shuffle.npz").exists() else read(group)
        d[group]={"scores":scores(z,cal,group),"tracking":tracking(z)}
    if (OUT/"tiles.npz").exists():
        d["spatial_checks"]=spatial_check(read("natural"),read("tiles"))
    (OUT/"audit.json").write_text(json.dumps(d,indent=2)+"\n")
    for group in ("natural","event"):
        if group not in d:
            continue
        r=d[group]["scores"]
        print(group,r["cohort"],flush=True)
        for k,comparisons in r["paired"].items():
            for b,z in comparisons.items():
                def show(m):
                    return {s:y["mean_interval"] for s,y in z[m].items()
                            if s in ("all","anchor","draw_1","draw_2","late","negative") and y is not None}
                print(k,b,"vision",show("visual"),"reward",show("reward"),flush=True)
        print("tracking",d[group]["tracking"]["support"],d[group]["tracking"]["paired"],flush=True)
    if "spatial_checks" in d:
        for name in ("joint_a","joint_b"):
            for base,v in d["spatial_checks"][name].items():
                print("spatial",name,base,{k:a["mean_interval"] for k,a in v.items()},flush=True)


if __name__=="__main__":
    main()
