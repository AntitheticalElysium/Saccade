"""Score fixed targets and decompose the location contrast."""
import importlib
import json
from pathlib import Path

import numpy as np

A=importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse")
OUT=Path(__file__).resolve().parent/"run"
WIN=np.array([(np.arange(r-1,r+2)[:,None]*9+np.arange(c-1,c+2)).ravel()
              for r in range(1,8) for c in range(1,8)])


def score(ep,value,mask):
    # value[site, location (chosen, 2 disjoint), optic (fine, blur, zero)]
    panel=A.Panel(ep)
    s=value[:,0]
    r=value[:,1:].mean(1)
    gain=r-s
    interaction=(s[:,1]-s[:,0])-(r[:,1]-r[:,0])
    np.testing.assert_allclose(gain[:,0],gain[:,1]+interaction,atol=2e-6,rtol=0)
    out={q:panel.paired(s[:,i],r[:,i],mask) for i,q in enumerate(
         ("sharp_locations","blurred_locations","zero_locations"))}
    out["difference_of_sharpness_gains"] = panel.mean(interaction,mask)
    out["sharpness_chosen"] = panel.paired(s[:,0],s[:,1],mask)
    out["sharpness_random"] = panel.paired(r[:,0],r[:,1],mask)
    out["random1_vs_random2"] = panel.paired(value[:,1,0],value[:,2,0],mask)
    if mask.any():
        out["median_sharp_location_gain"]=float(np.median(gain[mask,0]))
        out["fraction_sharp_gain_positive"]=float((gain[mask,0]>0).mean())
    return out


def summarise(z):
    d=z["negative"]
    out={}
    for name,mask in (("chooser",z["k"]==0),("chooser_negative",(z["k"]==0)&d),
                       ("oracle_regular",z["k"]==1),("oracle_regular_negative",(z["k"]==1)&d),
                       ("oracle_enriched",z["k"]==2),("oracle_enriched_negative",(z["k"]==2)&d),
                       ("oracle_enriched_other",(z["k"]==2)&~d)):
        if not mask.any():continue
        v=z["mse"]
        stage=z["local"]
        has=stage.any(1)
        local=(v*stage[:,None,None,None]).sum(-1)/np.maximum(stage.sum(1)[:,None,None,None],1)
        p=A.Panel(z["ep"])
        out[name]=dict(n=int(mask.sum()),episodes=int(len(np.unique(z["ep"][mask]))),
           negative=int(d[mask].sum()),actual_windows=z["windows"][mask,0].tolist(),
           reward=score(z["ep"],z["nll"][:,:,:,0],mask),
           reward_3=score(z["ep"],z["nll"][:,:,:,1],mask),
           map=score(z["ep"],v[:,0,:,:,:63].mean(-1),mask),
           map_read_route_only=score(z["ep"],v[:,1,:,:,:63].mean(-1),mask),
           risk_change=p.mean(z["risk"][:,0,0]-z["risk"][:,1:,0].mean(1),mask))
        if (mask&has).any():
            out[name]["local"]=score(z["ep"],local[:,0],mask&has)
            out[name]["local_read_route_only"]=score(z["ep"],local[:,1],mask&has)
    return out


def check(z):
    windows=z["windows"]
    cells=WIN[windows]
    assert (cells[:,0][:,None,:,None]!=cells[:,1:][:,:,None,:]).all()
    assert (windows[:,1]!=windows[:,2]).all()
    assert len(set(zip(z["ep"],z["t"],z["k"])))==len(windows)
    assert all(np.isfinite(z[k]).all() for k in ("mse","nll","risk"))


def map_only(z):
    """Post-hoc geometry sensitivity, reusing only sampled map comparators."""
    loss=z["nll"][:,:,:,0]
    gain=loss[:,1:]-loss[:,0,None]
    allowed=(WIN[z["windows"][:,1:]]<63).all(-1)
    count=allowed.sum(1)
    p=A.Panel(z["ep"])
    out={}
    for name,k in (("enriched",np.ones(len(loss),bool)),("negative",z["negative"])):
        mask=k&(count>0)
        avg=lambda a:(a*allowed).sum(1)/np.maximum(count,1)
        out[name]=dict(n=int(mask.sum()),comparators=int(allowed[mask].sum()),
                       sharp=p.mean(avg(gain[:,:,0]),mask),
                       difference_of_sharpness_gains=p.mean(avg(gain[:,:,0]-gain[:,:,1]),mask),
                       each_original_control=[p.mean(gain[:,i,0],k) for i in range(2)])
    return out


def policy_controls(grid,paired):
    for key in ("ep","t","windows","negative"):
        np.testing.assert_array_equal(grid[key],paired[key])
    y=grid["reward_grid"]
    ep,chosen,negative=grid["ep"],grid["windows"][:,0],grid["negative"]
    rows=np.arange(len(y))
    delta=y[rows[:,None],grid["windows"]]-paired["nll"][:,:,0,0]
    p=A.Panel(ep)
    fold=np.random.default_rng(120425).permutation(np.unique(ep))
    fixed=np.empty(len(y),np.float32)
    marginal=np.empty_like(fixed)
    selected=[]
    for ids in np.array_split(fold,5):
        test=np.isin(ep,ids)
        strongest=int(y[~test].mean(0).argmin())
        frequencies=np.bincount(chosen[~test],minlength=len(WIN))/(~test).sum()
        fixed[test]=y[test,strongest]
        marginal[test]=y[test]@frequencies
        selected.append(strongest)
    s=y[rows,chosen]
    result=dict(fixed_windows=selected,paired_nll_max_abs=float(abs(delta).max()),
                paired_nll_mean_abs=float(abs(delta).mean()))
    disjoint=y[rows[:,None],grid["windows"][:,1:]].mean(1)
    for name,mask in (("enriched",np.ones(len(y),bool)),("negative",negative),("other",~negative)):
        result[name]=dict(n=int(mask.sum()),uniform=p.paired(s,y.mean(1),mask),
                          fixed=p.paired(s,fixed,mask),shuffled=p.paired(s,marginal,mask),
                          disjoint=p.paired(s,disjoint,mask))
    return result


if __name__=="__main__":
    groups={}
    for name in ("regular","enriched"):
        with np.load(OUT/f"{name}.npz") as f:
            d=dict(f)
        check(d)
        groups.update(summarise(d))
        if name=="enriched":
            (OUT/"map_only.json").write_text(json.dumps(map_only(d),indent=2)+"\n")
            path=OUT/"enriched_reward_grid.npz"
            if not path.exists():
                path=OUT/"enriched_reward_grid_cpu.npz"
            if path.exists():
                with np.load(path) as f:
                    controls=policy_controls(f,d)
                controls["grid_file"]=path.name
                (OUT/"policy_controls.json").write_text(json.dumps(controls,indent=2)+"\n")
    (OUT/"results.json").write_text(json.dumps(groups,indent=2)+"\n")
    for name,z in groups.items():
        print(name,"n",z["n"],"neg",z["negative"])
        for k,r in z.items():
            if isinstance(r,dict):
                fmt=lambda x: np.round(x,7).tolist() if x is not None else None
                print(k,"sh",fmt(r["sharp_locations"]["b_minus_f"]),
                      "bl",fmt(r["blurred_locations"]["b_minus_f"]),
                      "int",fmt(r["difference_of_sharpness_gains"]))
