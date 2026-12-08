"""Overlap selection of one training microbatch with gradients of the other."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
B=importlib.import_module("artifacts.experiments.20261204_eye_runtime.bench")
T,R=B.T,B.R
E,M,D,TR,C,DEV=T.E,T.M,T.D,T.TR,T.C,T.DEV
OUT=Path(__file__).resolve().parent/"run"


def original_noise(model,cfg,p,v,update):
    """Draw in the same order and shape as the original full-width look."""
    den=model.denoiser
    sigma=1-cfg["edm"]["shortcut"]["context_signal"]/den.k_max
    n,L=p.shape[:2]
    g=(n,1,M.G,den.inp[1].in_features)
    gen=torch.Generator(device=DEV).manual_seed(T.SEED+update*17)
    shapes=(p[:,:1].shape,v[:,:1].shape,g)
    samples=[[] for _ in shapes]
    for _ in range(L):
        for shape,target in zip(shapes,samples):
            target.append(torch.randn(shape,device=DEV,generator=gen)*sigma)
    return tuple(torch.cat(s,1) for s in samples)


def select(model,cfg,chunk,a,p,v,noise,rows,st,u,head,update,graph,variant):
    slices=(D.select(chunk,rows),D.select(a,rows),
            (p[rows],v[rows]),tuple(z[rows] for z in noise))
    carry,cache,record=st
    return B.rollout(model,cfg,slices[0],M.carry_rows(carry,rows),cache[rows],record[rows],
                     u[rows],head,update,variant,graph=graph,training_inputs=slices[1:])


def continuity_smoke(model,cfg,head,variant):
    # Test the numeric effect of halving only the selector batch.
    state,streams,_=B.fixed_input(model,cfg)
    k=cfg["data"]
    chunk=streams.next(T.STEPS)
    a=TR.tensors(chunk,DEV)
    update=T.BASE_UPDATE+129
    u=torch.rand((k["streams"],T.STEPS),device=DEV,dtype=torch.float64,
                generator=torch.Generator(device=DEV).manual_seed(T.SEED+update))
    with torch.no_grad(),TR.autocast(DEV,cfg):
        p,v=E.periphery(model.perception,a["frames"])
    noise=original_noise(model,cfg,p,v,update)
    st=(state["carry"],state["cache"],state["record"])
    full=select(model,cfg,chunk,a,p,v,noise,np.arange(k["streams"]),st,u,head,update,
                B.graph_for(variant,model,cfg,head),variant)
    parts=[select(model,cfg,chunk,a,p,v,noise,r,st,u,head,update,B.graph_for(variant,model,cfg,head),variant)
           for r in np.array_split(np.arange(k["streams"]),2)]
    half=tuple(torch.cat(t) for t in zip(*parts))
    error=dict(changed=int((full[0]!=half[0]).sum()),max_probability=float((full[1]-half[1]).abs().max()),
               count=full[0].numel())
    (OUT/"half_batch.json").write_text(json.dumps(error,indent=2)+"\n")
    print("same-noise full versus half",error,flush=True)


def run(mode,variant):
    torch.set_num_threads(2)
    model,cfg,teacher=T.B.load()
    head=T.scorer()
    teacher.requires_grad_(False)
    if mode=="check":
        continuity_smoke(model,cfg,head,variant)
        return
    model.denoiser.look.requires_grad_(False)
    model.denoiser.checkpoint=cfg["p1"]["activation_checkpointing"]
    model.train()
    k=cfg["data"]
    n,pre,micro=(k[c] for c in ("streams","context_prefix","accumulate_at_64"))
    assert (n,pre,micro)==(16,8,2)
    stream=D.Streams(D.load_split(cfg)["train"],n,pre,T.SEED)
    carry=model.belief.initial(n,DEV)
    belief=torch.zeros((n,pre+1,cfg["belief"]["width"]),device=DEV)
    record=model.record.zero(n,DEV)
    opt=torch.optim.AdamW(model.param_groups(),lr=1e-5,betas=tuple(cfg["optimizer"]["betas"]),
                          eps=cfg["optimizer"]["eps"])
    for g in opt.param_groups:
        g["lr"]=1e-5*g["lr_scale"]
    halves=np.array_split(np.arange(n),2)
    graphs=[B.graph_for(variant,model,cfg,head) for _ in halves]
    use_side=mode=="overlap"
    side=torch.cuda.Stream() if use_side else None
    out=OUT/f"{mode}_{variant}.jsonl"
    out.write_text("")
    centers=C.CENTRES.to(DEV)
    for u_step in range(1,8):
        tick=time.perf_counter()
        chunk=stream.next(T.STEPS)
        sig=T.tape_signature(chunk,pre)
        a=TR.tensors(chunk,DEV)
        update=T.BASE_UPDATE+u_step
        with torch.no_grad(),TR.autocast(DEV,cfg):
            p,v=E.periphery(model.perception,a["frames"])
        aux,_=T.prepare_gaze_teacher(teacher,cfg,p,v,chunk)
        noise=original_noise(model,cfg,p,v,update)
        u=torch.rand((n,T.STEPS),generator=torch.Generator(device=DEV).manual_seed(T.SEED+update),
                     device=DEV,dtype=torch.float64)
        inputs=(carry,belief,record)

        def look(i):
            return select(model,cfg,chunk,a,p,v,noise,halves[i],inputs,u,head,update,graphs[i],variant)

        first=look(0)
        fix0=centers[first[0]].cpu().numpy()
        first_elapsed=time.perf_counter()-tick
        if use_side:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                second=look(1)
        else:
            second=look(1)
            fix1=centers[second[0]].cpu().numpy()
        second_submitted=time.perf_counter()-tick
        torch.manual_seed(T.SEED+update*101)
        boot=TR.bootstrap_rows(cfg,T.SEED,update)
        fw=np.random.default_rng([cfg["heads"]["forecast"]["seed"],T.SEED,update]).integers(49,size=(n,T.STEPS))
        opt.zero_grad(set_to_none=True)
        stats=[]
        for k,rows in enumerate(halves):
            if k==1 and use_side:
                torch.cuda.current_stream().wait_stream(side)
                fix1=centers[second[0]].cpu().numpy()
            chunk["fixation"][rows,pre:]=fix0 if k==0 else fix1
            terms,c_new,b_new,r_new=TR.p1_losses(model,D.select(chunk,rows),M.carry_rows(carry,rows),
                    belief[rows],None,cfg,boot[rows],update,fw[rows],record[rows],TR.gaze_rows(aux,rows,T.STEPS))
            ((model.harmoniser(TR.groups(terms))+terms["noise"])/micro).backward()
            M.carry_put(carry,rows,c_new)
            belief[rows],record[rows]=b_new,r_new
            stats.append({key:float(value.detach()) for key,value in terms.items()})
        for j,hist in enumerate(stream.hist):
            stream.hist[j]=[(*r[:3],*map(int,chunk["fixation"][j,-len(hist)+k])) for k,r in enumerate(hist)]
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["optimizer"]["grad_clip"],
                                                  error_if_nonfinite=True))
        opt.step()
        torch.cuda.synchronize()
        look_id=torch.cat((first[0],second[0])).cpu().numpy()
        row=dict(update=u_step,tape=sig,sec=time.perf_counter()-tick,first_ready_s=first_elapsed,
                 both_submitted_s=second_submitted,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 norm=norm,window_counts=np.bincount(look_id.ravel(),minlength=49).tolist(),
                 **{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        print(json.dumps(row),flush=True)
        with out.open("a") as f:
            f.write(json.dumps(row)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("check","serial","overlap"))
    p.add_argument("--variant",default="graph",choices=("graph","resident","foreach","masked_graph","pruned_graph"))
    a=p.parse_args(ARGS)
    OUT.mkdir(exist_ok=True)
    run(a.mode,a.variant)
