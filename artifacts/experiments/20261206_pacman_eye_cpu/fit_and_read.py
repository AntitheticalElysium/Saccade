"""Fit the same general shared head and audit Pac-Man on disjoint CPU tapes."""

import argparse
import importlib
import json
import shutil

import cv2
import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as E

from .measure import CONSERVATIVE, LONG, REF, RUN, load_head, probs


J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
CFG = {"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}}


def load(name):
    return torch.load(RUN / (name + ".pt"), map_location="cpu", weights_only=True)


def center(x):
    return x - x.mean(1, keepdim=True)


def calibration_matrix(row):
    table = torch.zeros_like(row["rw"][..., 0]).scatter(1, row["windows"], center(row["visual"]))
    # Sampling without replacement requires this correction for centering on the sampled windows.
    return table * ((table.shape[1] - 1) / (row["windows"].shape[1] - 1))


def expected(prob, y):
    return ((prob-1/prob.shape[1]) * y).sum(1)


def fit(train, cal, output):
    x = train["x"].float()
    pmean = x.mean((0,1))
    pstd = x.std((0,1)).clamp_min(.02)
    xr = (x-pmean)/pstd
    y = torch.stack((center(train["rw"][...,0]).square().mean().sqrt(),center(train["visual"]).square().mean().sqrt())).clamp_min(1e-6)
    w = train["windows"]
    xg = xr.gather(1,w[...,None].expand(-1,-1,xr.shape[-1]))
    torch.manual_seed(120638)
    rng = torch.Generator().manual_seed(120639)
    net = E.Head(x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.05)
    targets = (center(train["rw"][...,0])/y[0],center(train["visual"])/y[1])
    for _ in range(700):
        ids = torch.randint(len(x),(32,),generator=rng)
        r = net(xr[ids])[...,0]
        g = net(xg[ids])[...,1]
        loss = ((center(r)-targets[0][ids]).square().mean()+(center(g)-targets[1][ids]).square().mean())/2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
    q = (net.eval(),pmean,pstd,.125)
    torch.save(dict(head=net.state_dict(),mean=pmean,std=pstd,scale=y,
                    world_sha256=train["world_sha256"],select={"joint":{"temp":.125}}),output)
    with torch.no_grad():
        record={"train_n":len(x),"cal_n":len(cal["x"]),"scale":y.tolist(),"cal":{}}
        for name,row in (("train",train),("cal",cal)):
            p=probs(q,row["x"])
            record["cal"][name]=dict(reward=float(expected(p,row["rw"][...,0]).mean()),
                                    visual=float(expected(p,calibration_matrix(row)).mean()))
        best = int(calibration_matrix(cal).mean(0).argmax())
        print("fixed center selected from calibration",best,record,flush=True)
    return q,best,record


def labels(rows):
    cv2.setNumThreads(1)
    all_eps={e.key:e for e in D.load_split(CFG)["dev"]}
    object_grid={k:[] for k in ("player","ghost","nearby_ghost","score_hud")}
    phase=[]
    for key,t,_ in rows:
        ep=all_eps[key]
        f=D.frames_of(ep,t,t)[0]
        p=J.pacman(f)
        g=[]
        for name in J.GHOSTS:
            colors=J.near(f[24:272,J.PAD:J.PAD+224],J.COLOURS[name],J.TOL[name])
            g.extend(J.blobs(colors,J.MIN_AREA[name],J.PAD,24))
        state=D.episode_fields(ep)
        phase.append(int(state["game_state"][t]))
        objs={"player":[] if p is None else [p],"ghost":g,
              "nearby_ghost":[] if p is None else [x for x in g if np.hypot(x[0]-p[0],x[1]-p[1])<56],
              "score_hud":[(60,12,0)]}
        for name, points in objs.items():
            hit=np.zeros(49,bool)
            for a,b,_ in points:
                hit |= (C.WIN.numpy()==int(b//32)*9+int(a//32)).any(1)
            object_grid[name].append((hit,len(points)>0))
    return {k:(np.stack([a for a,_ in v]),np.array([q for _,q in v])) for k,v in object_grid.items()}, np.array(phase)


def ci(x,seed=120640):
    x=np.asarray(x,dtype=float)
    if not len(x):
        return None
    rng=np.random.default_rng(seed)
    rows=rng.integers(len(x),size=(10000,len(x)))
    return [float(x.mean()),*np.quantile(x[rows].mean(1),[.025,.975]).tolist()]


@torch.no_grad()
def report(dev,local,fixed,fit_report,other_fits=()):
    n=len(dev["x"])
    if len(dev["windows"][0])!=49:
        raise ValueError("Use all 49 visual alternatives on DEV")
    tape=dev["position"]
    assert len({item[0] for item in tape})==n
    look={"uniform":torch.full((n,49),1/49)}
    look["fixed_center"]=torch.full((n,49),.2/49)
    look["fixed_center"][:,24]+=.8
    look["best_fixed_cal"]=torch.full((n,49),.2/49)
    look["best_fixed_cal"][:,fixed]+=.8
    for name,path in (("craftax_original",REF),("craftax_current_candidate",CONSERVATIVE),("craftax_49_4",LONG)):
        look[name]=probs(load_head(path),dev["x"])
    look["pacman_refit_same_recipe"]=probs(local,dev["x"])
    for label, head in other_fits:
        look[label] = probs(head,dev["x"])
    reward=dev["rw"][...,0]
    alive=dev["rw"][...,1]
    visual=torch.zeros_like(reward).scatter(1,dev["windows"],dev["visual"])
    matrix=torch.stack((reward,visual,alive),-1)
    targets={"all":np.ones(n,bool),"ordinary":np.array([k=="ordinary" for _,_,k in tape]),
             "uncommon_reward":np.array([k=="uncommon_reward" for _,_,k in tape]),
             "terminal":np.array([k=="terminal" for _,_,k in tape])}
    refs=look["uniform"]
    occ, phase=labels(tape)
    result={"n":n,"dev_groups":{k:int(v.sum()) for k,v in targets.items()},"fit":fit_report,"fixed_window_cal":int(fixed),"arms":{}}
    for name,p in look.items():
        value=((p-refs)[...,None]*matrix).sum(1).numpy()
        same=((p-p.mean(0))[...,None]*matrix).sum(1).numpy()
        hist=p.mean(0)
        order=hist.argsort(descending=True)[:6]
        specs={k:{"n":int(valid.sum()),"coverage":float((p.numpy()*mask).sum(1)[valid].mean()),
                  "within_scene_gain_vs_frequency_matched":float(((p-p.mean(0)).numpy()*mask).sum(1)[valid].mean())}
               for k,(mask,valid) in occ.items() if valid.any()}
        result["arms"][name]={"scores_minus_uniform":{k:{q:ci(value[mask,i]) for i,q in enumerate(("reward","visual","continuation"))}
                                                         for k,mask in targets.items()},
                             "same_frequencies":{q:ci(same[:,i]) for i,q in enumerate(("reward","visual","continuation"))},
                             "fixations":specs,"most_probable": [[int(C.CENTRES[j][0]),int(C.CENTRES[j][1]),float(hist[j])] for j in order],
                             "modal_windows":int(p.argmax(1).unique().numel()),"mean_entropy":float(-(p*p.log()).sum(1).mean())}
    out=RUN/"common_history.json"
    out.write_text(json.dumps(result,indent=2)+"\n")
    np.savez(RUN/"fixation_distributions.npz", **{k:v.numpy().reshape(n,7,7) for k,v in look.items()},
             sites=np.asarray(tape), phase=phase)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-only",action="store_true")
    a=ap.parse_args()
    torch.set_num_threads(2)
    train,cal=(load(q) for q in ("train","cal"))
    assert train["world_sha256"]==cal["world_sha256"]
    assert {x[0] for x in train["position"]}.isdisjoint(x[0] for x in cal["position"])
    sources = {"small": train}
    if (RUN/"train_extra.pt").is_file():
        extra=load("train_extra")
        assert extra["world_sha256"]==train["world_sha256"]
        assert {x[0] for x in train["position"]+cal["position"]}.isdisjoint(x[0] for x in extra["position"])
        sources["broad"]={k:torch.cat((train[k],extra[k])) for k in ("x","rw","visual","windows","target_reward")}
        sources["broad"].update(world_sha256=train["world_sha256"],position=train["position"]+extra["position"])
    all_fits={label:fit(v,cal,RUN/f"fit_{label}.pt") for label,v in sources.items()}
    comparison_scale={"reward":float(center(cal["rw"][...,0]).square().mean().sqrt().clamp_min(1e-6)),
                      "visual":float(center(cal["visual"]).square().mean().sqrt().clamp_min(1e-6))}
    def utility(row):
        return sum(row[2]["cal"]["cal"][k]/v for k,v in comparison_scale.items())
    best=max(all_fits,key=lambda label:utility(all_fits[label]))
    q,fixed,_=all_fits[best]
    shutil.copyfile(RUN/f"fit_{best}.pt",RUN/"local_refit.pt")
    metrics=dict(chosen=best,cal_utility={k:utility(v) for k,v in all_fits.items()},fits={k:v[2] for k,v in all_fits.items()})
    (RUN/"head_selection.json").write_text(json.dumps(metrics,indent=2)+"\n")
    if not a.fit_only:
        dev=load("dev")
        assert train["world_sha256"]==dev["world_sha256"]
        assert {x[0] for v in sources.values() for x in v["position"]}.isdisjoint(x[0] for x in dev["position"])
        others=[(f"pacman_{k}_diagnostic",v[0]) for k,v in all_fits.items() if k!=best]
        result=report(dev,q,fixed,metrics,others)
        print(json.dumps({"groups":result["dev_groups"],"all":{k:v["scores_minus_uniform"]["all"] for k,v in result["arms"].items()}},indent=2),flush=True)


if __name__=="__main__":
    main()
