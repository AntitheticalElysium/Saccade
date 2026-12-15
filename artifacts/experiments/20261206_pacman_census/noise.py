"""Measure literal record retention under the fitted world's train and dream signal laws."""
import argparse
from collections import defaultdict
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M
from artifacts.pacman_display.world import load_world

HERE=Path(__file__).resolve().parent
V3=HERE.parent/"20261206_ap1_pacman_v3/run"
V2=HERE.parent/"20261204_ap1_pacman_v2/run"
DIAG=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
MODES={"clean":("clean",0.),"dream_7_of_8":("serve",1.),"flow_train":("flow",1.),
       "full_train":("mix",1.),"half_train":("mix",.5),"quarter_train":("mix",.25),
       "eighth_train":("mix",.125),"cap_1_of_16":("serve",.5)}
THRESHOLD=1.8


def delta(x,y):
    d=x-y
    d[...,0]=(d[...,0]+112)%224-112
    return d


def laws(cfg,seed,length):
    sc=cfg["edm"]["shortcut"]
    k=sc["k_max"]
    g=torch.Generator().manual_seed(seed)
    shape=(1,length)
    flow,_=M.shortcut_levels(shape,k,torch.tensor([False]),"cpu",g)
    bootstrap,_=M.shortcut_levels(shape,k,torch.tensor([True]),"cpu",g)
    # Keep the per-stream bootstrap role for whole chunks, as in the trainer.
    start=int(torch.randint(0,256,(),generator=g))
    grid=(torch.arange(length)+start)//256
    roles=torch.rand(int(grid.max())+1,generator=g)<sc["self_fraction"]
    mix=torch.where(roles[grid][None],bootstrap,flow)
    return {"flow":flow[0].float()/k,"mix":mix[0].float()/k,
            "serve":torch.full((length,),sc["context_signal"]/k)}


def read_states(model, x, ends, cfg, seed):
    """Exact complex-basis linear scan through the complete past at the selected indices."""
    n=len(x)
    m=len(model.record.a)
    i=torch.arange(n)
    lag=ends[:,None]-i
    coeff=(model.record.a[None,None,:]**lag.clamp_min(0)[...,None])*model.record.b
    coeff=coeff*(lag>=0)[...,None]
    w=torch.cat((coeff.real,coeff.imag),-1)
    w=w.permute(1,0,2).flatten(1)
    def conv(y):
        return (w.T@y.flatten(1)).reshape(len(ends),2*m,*x.shape[1:]).permute(0,2,3,1).contiguous()
    clean=conv(x)
    noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(seed+8000))
    signal=laws(cfg,seed,n)
    changes={k:conv((1-u[:,None,None])*(noise-x)) for k,u in signal.items()}
    if "gain_only" in MODES:
        loss=1-signal["mix"][:,None,None]
        changes["gain"]=conv(-loss*x)
        changes["additive"]=conv(loss*noise)
    return clean,changes


def verify(model,cfg,p):
    x=p[:24].float()
    ends=torch.tensor([3,9,23])
    r,_=read_states(model,x,ends,cfg,1004)
    first=torch.zeros((1,len(x)),dtype=torch.bool)
    _,native=model.record.scan(x[None],first,model.record.zero(1))
    candidate=torch.cat((r[...,:len(model.record.a)].flatten(-2),r[...,len(model.record.a):].flatten(-2)),-1)
    err=(candidate-native[0,ends]).abs().max().item()
    assert err<2e-5,err
    return err


def rows(cfg,path,split,per_ep):
    archive=np.load(path/f"tokens_{split}.npz")
    p,x,offsets=(archive[k] for k in ("P","pos","offsets"))
    complete=D.load_split(cfg)[split]
    eps=complete[:len(offsets)-1]
    np.testing.assert_array_equal(D.frame_offsets(eps),offsets)
    rng=np.random.default_rng(22690+int(split=="dev"))
    for j,e in enumerate(eps):
        i,k=offsets[j:j+2]
        pos=x[i:k]
        phase=D.episode_fields(e)["game_state"].numpy()
        dp=delta(pos[1:],pos[:-1])
        d=np.linalg.norm(dp,axis=-1)
        pool=np.flatnonzero((phase[1:]==0)&(phase[:-1]==0)&(d>=THRESHOLD)&(d<9))+1
        pool=pool[pool>=48]
        if len(pool):
            ends=torch.from_numpy(np.sort(rng.choice(pool,min(len(pool),per_ep),replace=False)))
            yield e.key,torch.from_numpy(p[i:k]).float(),ends,pos[ends],pos[ends-1]


def as_inputs(clean,changes,mode):
    name,dose=MODES[mode]
    return clean if dose==0 else clean+changes[name]*dose


def interval(x,groups):
    ux,idx=np.unique(groups,return_inverse=True)
    gen=np.random.default_rng(22691)
    draw=gen.integers(len(ux),size=(5000,len(ux)))
    mass=np.bincount(idx,weights=x)
    count=np.bincount(idx)
    pairs=mass[draw].sum(1)/count[draw].sum(1)
    return [float(np.mean(x)),*np.quantile(pairs,[.025,.975]).tolist()]


def stats(current,before,truth,last,groups):
    err=np.linalg.norm(delta(current,truth),axis=-1)
    motion=delta(current,before)
    movement=delta(truth,last)
    angle=(motion*movement).sum(-1)/np.maximum(np.linalg.norm(motion,axis=-1)*np.linalg.norm(movement,axis=-1),1e-9)
    qualified=np.isfinite(angle)&(np.linalg.norm(motion,axis=-1)>1.)&(angle>=np.cos(np.pi/4))
    return {"localized_2px":interval(err<=2,groups),"localized_4px":interval(err<=4,groups),
            "heading_45deg":interval(qualified,groups),"detected":float(np.isfinite(err).mean()),
            "median_error_detected_px":float(np.median(err[np.isfinite(err)]))},qualified


def calibrate_reader(state,x,y,seed):
    """A matched downstream re-fit. Starts with the checkpoint's factual reader."""
    from torch.nn import functional as F

    net=DIAG.Tracker()
    net.load_state_dict(state)
    gen=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
    labels,offsets,visible=DIAG.target(y)
    ar=torch.arange(64)
    for _ in range(450):
        q=torch.randint(len(x),(64,),generator=gen)
        logits,pred=net(x[q])
        loss=F.cross_entropy(logits,labels[q])+10*((pred[ar,labels[q].clamp(max=80)]-offsets[q]).square().sum(-1)*visible[q]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world",default="v3",choices=("v2","v3"))
    ap.add_argument("--calibrate-readers",action="store_true")
    ap.add_argument("--decompose",action="store_true")
    a=ap.parse_args()
    if a.decompose:
        for mode in tuple(MODES):
            if mode not in ("clean","full_train"):
                del MODES[mode]
        MODES.update(gain_only=("gain",1.),additive_only=("additive",1.))
    torch.set_num_threads(3)
    run=V3 if a.world=="v3" else V2
    model,cfg=load_world(run/"world/ckpt_10.pt",torch.device("cpu"))
    assert not model.record.fovea
    reader=DIAG.Tracker().eval()
    reader.load_state_dict(torch.load(run/"diagnose/readers.pt",map_location="cpu",weights_only=True)["tracker"])
    w=len(model.record.a)*2+1
    xx={mode:torch.zeros(w,w,dtype=torch.float64) for mode in MODES}
    xy={mode:torch.zeros(w,2,dtype=torch.float64) for mode in MODES}
    start=perf_counter()
    with_data=lambda x:torch.cat((x.reshape(-1,w-1),torch.ones(x.numel()//(w-1),1)),1)
    true=[]
    for j,(_,p,ends,_,_) in enumerate(rows(cfg,run/"diagnose","train",8)):
        if not true: parity=verify(model,cfg,p)
        true.append(len(ends))
        c,z=read_states(model,p,ends,cfg,22692+j)
        targets=torch.stack((p[ends],p[ends-1]),-1).reshape(-1,2).double()
        for key in MODES:
            feats=with_data(as_inputs(c,z,key)).double()
            xx[key]+=feats.T@feats
            xy[key]+=feats.T@targets
        if j%24==0: print("fit",a.world,j,round(perf_counter()-start),flush=True)
    fit={}
    for k in MODES:
        penalty=xx[k].diagonal().mean()*1e-6
        fit[k]=torch.linalg.solve(xx[k]+penalty*torch.eye(w,dtype=torch.float64),xy[k]).float()
    calibrated={}
    if a.calibrate_readers:
        tapes=defaultdict(list)
        labels=[]
        for j,(_,p,ends,co,pr) in enumerate(rows(cfg,run/"diagnose","train",8)):
            c,z=read_states(model,p,ends,cfg,22692+j)
            labels.append(np.stack((co,pr),1).reshape(-1,2))
            for mode in MODES:
                rec=(with_data(as_inputs(c,z,mode))@fit[mode]).reshape(*p[ends].shape,2)
                tapes[mode].append(rec.movedim(-1,1).flatten(0,1))
        with torch.inference_mode(False),torch.enable_grad():
            y=torch.from_numpy(np.concatenate(labels)).float()
            for mode,seq in tapes.items():
                calibrated[mode]=calibrate_reader(reader.state_dict(),torch.cat(seq).clone(),y,22694)
                print("matched downstream reader",mode,round(perf_counter()-start),flush=True)
    preds=defaultdict(list)
    same_probe=defaultdict(list)
    direct=defaultdict(list)
    groups=[]; actual=[]; past=[]
    token_squared=defaultdict(list)
    for j,(key,p,ends,co,pr) in enumerate(rows(cfg,run/"diagnose","dev",8)):
        c,z=read_states(model,p,ends,cfg,22693+j+2000)
        shape=p[ends].shape
        for mode in MODES:
            inp=with_data(as_inputs(c,z,mode))
            rec=(inp@fit[mode]).reshape(*shape,2)
            fixed=(inp@fit["clean"]).reshape(*shape,2)
            a0=reader.read(rec[...,0])[0].numpy()
            a1=reader.read(rec[...,1])[0].numpy()
            preds[mode].append(np.stack((a0,a1),1))
            if mode in calibrated:
                direct[mode].append(np.stack([calibrated[mode].read(rec[...,i])[0].numpy() for i in (0,1)],1))
            same_probe[mode].append(np.stack([reader.read(fixed[...,i])[0].numpy() for i in (0,1)],1))
            token_squared[mode].extend((rec[...,0]-p[ends]).square().mean((1,2)).tolist())
        if j%32==0: print("test",a.world,j,round(perf_counter()-start),flush=True)
        preds["uncompressed"].append(np.stack([reader.read(p[ends-i])[0].numpy() for i in (0,1)],1))
        groups.extend([key]*len(ends));actual.extend(co);past.extend(pr)
    actual,past=np.asarray(actual),np.asarray(past)
    report={"train_episodes":len(true),"train_anchors":sum(true),"dev_episodes":len(set(groups)),"dev_anchors":len(groups),
            "state_parity_max_abs":parity,"refit":{},"same_clean_probe":{},"elapsed":perf_counter()-start,
            "delta_heading_refit_vs_clean":{}}
    saved={}
    for key,a0 in preds.items():
        a0=np.concatenate(a0)
        report["refit"][key],saved[key]=stats(a0[:,0],a0[:,1],actual,past,groups)
        if key in token_squared: report["refit"][key]["token_mse"]=float(np.mean(token_squared[key]))
    for key,val in same_probe.items():
        v=np.concatenate(val)
        report["same_clean_probe"][key]=stats(v[:,0],v[:,1],actual,past,groups)[0]
        report["delta_heading_refit_vs_clean"][key]=interval(saved[key].astype(float)-saved["clean"],groups)
    report["downstream_refit"]={key:stats(v[:,0],v[:,1],actual,past,groups)[0]
                                for key,vals in direct.items() for v in [np.concatenate(vals)]}
    ext="_decomposed" if a.decompose else "_calibrated" if a.calibrate_readers else ""
    (HERE/f"record_noise_{a.world}{ext}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:(v["localized_2px"],v["heading_45deg"]) for k,v in
                      (report["downstream_refit"] or report["refit"]).items()},indent=2),flush=True)


if __name__=="__main__":
    main()
