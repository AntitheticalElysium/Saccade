"""Ground-truth non-entity checks on the existing paired gaze tapes."""
import importlib
import json
from pathlib import Path

import numpy as np

A=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.analyse")
T=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.analyse")
OUT=Path(__file__).resolve().parent/"run"
WINDOW=A.WINDOWS
KINDS=("zombies","skeletons","cows","arrows")
MAT={
    "grass":(2,), "water":(3,), "stone":(4,), "trees":(5,),
    "ore":(8,9,10), "built":(11,12), "lava":(14,), "plants":(15,16),
}
CELL_WINDOW=(WINDOW[:,:,None]==np.arange(81)).any(1)
GR,GC=np.indices((7,9))


def read_field(z,key,extra=0):
    return A.R.alignment(z["sources"],z["start"],z["policy"].shape[1]+extra,key)


def actions(z):
    labels=np.load(A.R.S.LABELS/"s0_dev_labels.npz")
    rows=list(zip(labels["ep_shard"],labels["ep_slot"]))
    offsets=np.r_[0,np.cumsum(labels["ep_T"])]
    ids=np.array([offsets[rows.index(tuple(pair))]+t for pair,t in zip(z["sources"],z["start"])])
    return labels["t_action"][ids[:,None]+np.arange(z["policy"].shape[1])]


def orient(terrain,pos):
    """Align t and t+1, in both directions, by physical world cell."""
    dr,dc=np.moveaxis(np.diff(pos,axis=1),-1,0)
    def map_to(dr,dc):
        r=GR+dr[...,None,None]
        c=GC+dc[...,None,None]
        ok=(0<=r)&(r<7)&(0<=c)&(c<9)
        return (r.clip(0,6)*9+c.clip(0,8)).reshape(*dr.shape,63),ok.reshape(*dr.shape,63)
    earlier,overlap=map_to(dr,dc)
    later,stays=map_to(-dr,-dc)
    old_at_new=np.take_along_axis(terrain[:,:-1],earlier,-1)
    new_at_old=np.take_along_axis(terrain[:,1:],later,-1)
    return old_at_new,overlap,new_at_old,stays,later


def frame_mask(z):
    _,visible,_=A.entities(z,KINDS)
    return ~visible.any(-1)


def groups(z):
    land=read_field(z,"s_view").reshape(*z["policy"].shape[:2],63)
    pos=read_field(z,"s_pos").astype(int)
    body=read_field(z,"s_body").clip(0,9)
    old,overlap,_,_,_=orient(land,pos)
    changed=np.zeros_like(land,bool)
    changed[:,1:]=overlap&(old!=land[:,1:])
    changed[...,31]=False
    entering=np.zeros_like(changed)
    entering[:,1:]=~overlap
    moved=np.zeros_like(body[...,0],bool)
    moved[:,1:]=(np.diff(pos,axis=1)!=0).any(-1)
    free=frame_mask(z)
    day=read_field(z,"s_light")>=.5
    pad=lambda z:np.concatenate((z,np.zeros((*z.shape[:-1],18),bool)),axis=-1)
    out={"terrain_changed":(pad(changed),free),"entering_edges":(pad(entering),free&moved)}
    for k,codes in MAT.items():
        mask=np.isin(land,codes)
        mask[...,31]=False
        out[k]=(pad(mask),free)
    thirsty=body[...,2]<=3
    out["water_when_thirsty"]=(out["water"][0],free&thirsty)
    out["water_when_not_thirsty"]=(out["water"][0],free&~thirsty)
    hud=np.broadcast_to(np.arange(81)>=63,(*free.shape,81))
    status=(np.arange(81)>=63)&(np.arange(81)<=66)
    out["hud"]=(hud,free)
    out["status"]=(np.broadcast_to(status,hud.shape),free)
    for i,key in enumerate(("health","food","drink","energy")):
        marker=np.broadcast_to(np.arange(81)==63+i,hud.shape)
        change=np.zeros_like(free)
        change[:,1:]=np.diff(body[...,i],axis=1)!=0
        out[f"{key}_changed"]=(marker,free&change)
        out[f"{key}_stable"]=(marker,free&~change)
    direction=read_field(z,"s_dir")
    delta=np.array((0,-1,1,-9,9))[direction.clip(0,4)]
    front=31+delta
    marker=(np.arange(81)==front[...,None])
    acted=actions(z)==5
    original=read_field(z,"s_body",extra=1)
    drink=np.diff(original[...,2],axis=1)>0
    at_water=np.take_along_axis(land,front[...,None],-1)[...,0]==3
    out["front_cell_on_interact"]=(marker,free&acted&(delta!=0))
    out["front_cell_without_interact"]=(marker,free&~acted&(delta!=0))
    out["front_water_on_drink"]=(marker,free&acted&drink&at_water)
    return out,free,day


def coverage(z):
    fields,free,day=groups(z)
    p=A.P(np.arange(len(free)))
    names=z["names"].tolist()
    out={}
    for key,(target,available) in fields.items():
        mask=available&target.any(-1)
        hits=(target[...,WINDOW]).any(-1)
        chance=(z["policy"]*hits[:,:,None]).sum(-1)
        modes={"all":mask,"day":mask&day,"night":mask&~day}
        out[key]={}
        for sub,cohort in modes.items():
            by={e:A.summary(chance[:,:,i],cohort,p) for i,e in enumerate(names)}
            selected=chance[:,:,names.index("joint_a")]
            by["paired"]={e:A.summary(selected-chance[:,:,names.index(e)],cohort,p)
                          for e in ("chooser","fixed_24","lagged","shuffle") if e in names}
            out[key][sub]=by
    return out


def follow_data(z):
    land=read_field(z,"s_view").reshape(*z["policy"].shape[:2],63)
    pos=read_field(z,"s_pos").astype(int)
    _,_,next_terrain,stays,next_cell=orient(land,pos)
    free=frame_mask(z)
    moved=(np.diff(pos,axis=1)!=0).any(-1)
    r=z["names"].tolist().index("chooser")
    fix=z["look"][:,:-1,r].astype(int)
    old=CELL_WINDOW[fix,:63]
    still_covered=np.take_along_axis(old,next_cell,-1)
    common=stays&old&~still_covered&(land[:,:-1]==next_terrain)
    common &= (free[:,1:]&free[:,:-1]&moved)[...,None]
    common[...,31]=False
    common &= next_cell!=31
    d=z["policy"][:,1:]@CELL_WINDOW[:,:63]
    assert d.shape[-1]==63
    got=np.take_along_axis(d,next_cell[:,:,None,:],-1)
    return land[:,:-1],next_cell,common,got


def follow(z):
    land,_,common,got=follow_data(z)
    p=A.P(np.arange(len(land)))
    result={}
    groups={"all_terrain":tuple(range(2,17)),
            "ordinary_ground":(2,7,13),"landmarks":(3,5,8,9,10,11,12,14,15,16),
            **{k:MAT[k] for k in ("water","trees","ore","built")}}
    for k,values in groups.items():
        mask=common&np.isin(land,values)
        names=z["names"].tolist()
        record={e:A.summary(got[:,:,i],mask,p) for i,e in enumerate(names)}
        selected=got[:,:,names.index("joint_a")]
        record["paired"]={e:A.summary(selected-got[:,:,names.index(e)],mask,p)
                          for e in ("chooser","fixed_24","lagged","shuffle") if e in names}
        result[k]=record
    return result


def water_geometry(z):
    """Condition on identical old/new screen cells and lighting band."""
    land,next_cell,common,got=follow_data(z)
    idx=np.flatnonzero(common)
    epi=idx//(common.shape[1]*63)
    old=idx%63
    new=next_cell.ravel()[idx]
    night=read_field(z,"s_light")[:,1:]<.5
    dark=np.broadcast_to(night[...,None],common.shape).ravel()[idx]
    _,strata=np.unique((old*63+new)*2+dark,return_inverse=True)
    water=land.ravel()[idx]==3
    other=np.isin(land.ravel()[idx],(2,7,13))
    s=int(strata.max()+1)
    use=(np.bincount(strata[water],minlength=s)>0)&(np.bincount(strata[other],minlength=s)>0)
    use_rows=use[strata]
    keep=water|other
    p=A.P(np.arange(common.shape[0]))
    names=z["names"].tolist()
    result={"water":int((use_rows&water).sum()),"ordinary":int((use_rows&other).sum()),
            "strata":int(use.sum()),"water_episodes":int(len(np.unique(epi[use_rows&water])))}
    for base in ("chooser","lagged","shuffle"):
        i,j=names.index("joint_a"),names.index(base)
        v=(got[:,:,i]-got[:,:,j]).ravel()[idx]
        def ep_groups(cond,values):
            m=cond&use_rows&keep
            code=epi[m]*s+strata[m]
            return np.bincount(code,weights=values[m],minlength=common.shape[0]*s).reshape(common.shape[0],s)
        inputs=[ep_groups(m,x) for m in (water,other) for x in (v,np.ones(len(v)))]
        def measure(a,b,c,d):
            ok=(b>0)&(d>0)&use
            pred=np.divide(a,b,out=np.zeros_like(a),where=b>0)-np.divide(c,d,out=np.zeros_like(c),where=d>0)
            return (pred*b*ok).sum(-1)/(b*ok).sum(-1).clip(min=1)
        point=float(measure(*(x.sum(0) for x in inputs)))
        boot=measure(*(x[p.draws].sum(1) for x in inputs))
        result[base]=[point,*np.quantile(boot,[.025,.975]).tolist()]
    return result


def predictions(z,worlds=None):
    free=frame_mask(z)
    end_free=read_field(z,"s_sleep").astype(bool)
    _,vv,_=A.entities(z,KINDS,extra=1)
    before_after=free&~vv[:,1:].any(-1)
    p=A.P(np.arange(len(free)))
    masks={"no_entities_now":free,"no_entities_at_either_step":before_after,
           "awake_and_no_entities":free&~end_free}
    learner=T.forecasts(z,"joint_a")
    out={}
    for e in ("chooser","fixed_24"):
        baseline=T.forecasts(z if worlds is None else worlds[e],e)
        d=T.difference(learner,baseline)
        out[e]=T.stats(d,{"all":np.ones_like(free),**masks},p)
    return out


def main():
    z=A.read_shared()
    w=T.read("learned","natural")
    fixed=T.read("center","natural")
    previous=T.read("chooser","natural")
    assert np.array_equal(w["sources"],fixed["sources"])
    assert np.array_equal(w["query_windows"],fixed["query_windows"])
    out=dict(frozen_coverage=coverage(z),frozen_follow=follow(z),frozen_predictions=predictions(z),
             geometry=water_geometry(z),tuned_coverage=coverage(w),tuned_follow=follow(w),
             tuned_predictions=predictions(w,{"fixed_24":fixed,"chooser":previous}),
             tuned_same_world_predictions=predictions(w))
    OUT.mkdir(exist_ok=True)
    (OUT/"behavior.json").write_text(json.dumps(out,indent=2)+"\n")
    for k in ("frozen_coverage","frozen_follow"):
        for target,values in out[k].items():
            v=values["all"] if k=="frozen_coverage" else values
            s=v["joint_a"]
            if s is None:
                continue
            print(k,target,s["n"],{m:q["mean_interval"][0] for m,q in v.items() if m!="paired" and q},flush=True)
    for name in ("frozen_predictions","tuned_predictions"):
        for baseline,x in out[name].items():
            print(name,baseline,{k:v["no_entities_at_either_step"] for k,v in x.items() if k in ("visual","reward")},flush=True)


if __name__=="__main__":
    main()
