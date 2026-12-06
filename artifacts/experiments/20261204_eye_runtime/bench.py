"""Matched timing and parity on actual world-training chunks."""
import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
R=importlib.import_module("artifacts.experiments.20261204_eye_runtime.runtime")
T,E,M,D,C,TR,DEV=R.T,R.E,R.M,R.T.D,R.C,R.TR,R.T.DEV
OUT=Path(__file__).resolve().parent/"run"
MODES=("native","split","fast","masked")


class Profiler:
    def __init__(self, enabled):
        self.enabled=enabled
        self.events={}

    @contextmanager
    def span(self,key):
        if not self.enabled:
            yield
            return
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        yield
        end.record()
        self.events.setdefault(key,[]).append((start,end))

    def result(self):
        return {k:sum(a.elapsed_time(b) for a,b in seq)/1000 for k,seq in self.events.items()}


@torch.no_grad()
def rollout(model,cfg,chunk,carry,belief,record,u,head,update,variant,instrument=False,graph=None,
            training_inputs=None):
    den=model.denoiser
    assert den.place is None and model.record is not None and not model.record.fovea
    pre=cfg["data"]["context_prefix"]
    ctx=cfg["edm"]["shortcut"]["context_signal"]
    ratio=ctx/den.k_max
    gpu=torch.Generator(device=DEV).manual_seed(T.SEED+update*17)
    noise=lambda x:torch.randn(x.shape,device=DEV,generator=gpu)*(1-ratio)
    sl=lambda x,t:x[:,t:t+1]
    counts=np.zeros(len(chunk["valid"]),int)
    cache=den.new_cache()
    span=Profiler(instrument)
    graphed=0
    selected,probs,priors=[],[],[]
    given_noise=training_inputs[2] if training_inputs is not None and len(training_inputs)==3 else None

    def graft(z,t,group):
        return noise(z) if given_noise is None else given_noise[group][:,t:t+1]
    if training_inputs is None:
        torch.cuda.synchronize()
    tick=time.perf_counter()
    with span.span("transfer"):
        a=TR.tensors(chunk,DEV) if training_inputs is None else training_inputs[0]
    n,L=a["valid"].shape
    if graph and graph.masked:
        count_plan=np.zeros((L,n),np.int64)
        age=np.zeros(n,np.int64)
        for t in range(L):
            age[chunk["first"][:,t]|~chunk["valid"][:,t]]=0
            count_plan[t]=age
            age=np.where(chunk["valid"][:,t],np.minimum(age+1,den.window),0)
        count_plan=torch.as_tensor(count_plan,device=DEV)
    code=torch.full((n,1),M.shortcut_code(ctx,den.k_max.bit_length()-1,den.k_max),device=DEV)
    centers=C.CENTRES.to(DEV)
    with TR.autocast(DEV,cfg):
        with span.span("periphery_record"):
            p,v=E.periphery(model.perception,a["frames"]) if training_inputs is None else training_inputs[1]
            rin,rst=model.record.scan(model.record.input(p),a["first"],record)
        with span.span("prefix_crop"):
            g=E.fovea(model.perception,M.crop(a["frames"][:,:pre].flatten(0,1),
                       a["fixation"][:,:pre].flatten(0,1))).unflatten(0,(n,pre))
        bp=belief[:,pre]
        for t in range(L):
            active=a["valid"][:,t]
            first=a["first"][:,t]
            counts[chunk["first"][:,t]|~chunk["valid"][:,t]]=0
            priors.append(belief[:,t] if t<pre else bp)
            prior=priors[-1]*(~first)[:,None]
            memory=model.belief.memory(prior[:,None]),sl(rin,t)
            prev=sl(a["prev_action"],t)
            dummy=sl(a["fixation"],t)
            with span.span("source_noise"):
                pc=sl(p,t)*ratio+graft(sl(p,t),t,0)
                vc=sl(v,t)*ratio+graft(sl(v,t),t,1)
            if t<pre:
                with span.span("prefix_commit"):
                    f=sl(g,t)
                    new,_=E.grouped_step(den,(pc,f*ratio+graft(f,t,2),vc),code,prev,memory,dummy,cache,counts)
                    cache=den.commit(cache,new)
            else:
                if graph and (graph.masked or ((counts==den.window).all() and chunk["valid"][:,t].all())):
                    with span.span("eye_graph"):
                        gn=graft(g[:,:1],t,2)
                        args=graph.inputs(a["frames"][:,t],(pc,gn,vc),code,prev,prior,sl(rin,t),sl(rst,t),
                                          sl(p,t),sl(v,t),dummy,u[:,t-pre],carry,cache,
                                          *(sl(a[k],t) for k in ("reward","terminated","action")),
                                          reset=first,active=active&~first,
                                          counts=count_plan[t] if graph.masked else None)
                        w,pi,bp,carry,cache=graph.step(args,carry,cache)
                    graphed+=1
                    selected.append(w)
                    probs.append(pi)
                    counts=np.where(chunk["valid"][:,t],np.minimum(counts+1,den.window),0)
                    continue
                route=("pruned" if graph.prune_mlp else "layout") if graph else variant
                with span.span("physical_look"):
                    gn=graft(g[:,:1],t,2)
                    features,kept=R.observe(den,(pc,gn,vc),code,prev,memory,dummy,cache,counts,route)
                with span.span("readout_sample"):
                    w,pi=R.pick(head,features,active&~first,u[:,t-pre])
                    fix=centers[w,None]
                with span.span("crop_encode"):
                    f=E.fovea(model.perception,M.crop(a["frames"][:,t],fix[:,0]))[:,None]
                with span.span("encode_belief"):
                    obs=M.Percept(sl(p,t),f,sl(v,t),fix)
                    em=model.belief.percept_embed(obs,sl(rst,t))
                    tok=model.belief.tokens(em,*(sl(a[k],t) for k in ("reward","terminated","action")))
                    y,carry=R.belief_step(model,tok,carry,first,route not in ("native","split"))
                    bp=y[:,1]
                with span.span("glimpse_commit"):
                    cache=R.commit(den,(pc,gn+ratio*f,vc),code,prev,memory,fix,cache,counts,route,kept)
                selected.append(w)
                probs.append(pi)
            counts=np.where(chunk["valid"][:,t],np.minimum(counts+1,den.window),0)
        chosen=torch.stack(selected,1)
        probs=torch.stack(probs,1)
    if training_inputs is not None:
        return chosen,probs
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-tick
    # Same native forecast from fixed pure noise after all variants.
    with TR.autocast(DEV,cfg):
        rng=torch.Generator(device=DEV).manual_seed(120652)
        noise0=lambda x:torch.randn(x.shape,device=DEV,generator=rng)
        x=(noise0(p[:,-1:]),torch.zeros_like(g[:,:1]),noise0(v[:,-1:]))
        _,e,_=M.shortcut_ladder(cfg)
        co=torch.full_like(code,M.shortcut_code(0,e,den.k_max))
        slot=(model.belief.memory(bp[:,None]),rst[:,-1:])
        result=[]
        for rows,idx,sub in R.branches(cache,counts):
            y=den.step(tuple(z[idx] for z in x),co[idx],a["action"][idx,-1:],
                       tuple(z[idx] for z in slot),a["fixation"][idx,-1:],sub)[0][0]
            result.append((rows,y))
        forecast=R.merge(result,n)
    if graph:
        cache=dict(t=cache["t"],kv=[tuple(z.clone() for z in pair) for pair in cache["kv"]])
        carry=tuple(type(c)(*(z.clone() for z in vars(c).values())) for c in carry)
    return dict(chosen=chosen,prob=probs,cache=cache,carry=carry,belief=torch.stack(priors[-pre:]+[bp],1),
                record=rst[:,L-pre-1],forecast=forecast,elapsed=elapsed,parts=span.result(),counts=counts,graph_steps=graphed)


def maxdiff(a,b):
    return float((a.float()-b.float()).abs().max())


def parity(ref,test):
    ka=[v for layer in ref["cache"]["kv"] for v in layer]
    kb=[v for layer in test["cache"]["kv"] for v in layer]
    a=[x for c in ref["carry"] for x in vars(c).values()]
    b=[x for c in test["carry"] for x in vars(c).values()]
    return dict(changed_choices=int((ref["chosen"]!=test["chosen"]).sum()),
                total=ref["chosen"].numel(), policy=maxdiff(ref["prob"],test["prob"]),
                kv=max(maxdiff(a,b) for a,b in zip(ka,kb)),
                recurrent=max(maxdiff(u,v) for u,v in zip(a,b)),
                predicted_belief=maxdiff(ref["belief"],test["belief"]),
                record=maxdiff(ref["record"],test["record"]),
                next_map=maxdiff(ref["forecast"],test["forecast"]))


def fixed_input(model,cfg):
    state=torch.load(T.OUT/"learned/resume.pt",map_location="cpu",weights_only=False,mmap=True)
    assert state["update"]==128
    model.load_state_dict(state["model"])
    state["carry"]=tuple(type(c)(*(v.to(DEV) for v in vars(c).values())) for c in state["carry"])
    for k in ("cache","record"):
        state[k]=state[k].to(DEV)
    eps=D.load_split(cfg)["train"]
    n,pre=cfg["data"]["streams"],cfg["data"]["context_prefix"]
    streams=D.Streams(eps,n,pre,T.SEED)
    streams.load_state(state["stream"])
    short=[e for e in eps if 32<=e.T<75][:96]
    busy=D.Streams(short,n,pre,120655)
    return state,streams,busy


@torch.no_grad()
def live_parameter_check(graph,model,cfg,head,work,variant="graph"):
    _,chunk,st,u,at,original=work
    weight=model.denoiser.inp[0].weight
    copy_=weight[0].clone()
    try:
        weight[0].add_(torch.linspace(-.03,.03,len(copy_),device=weight.device))
        a=rollout(model,cfg,chunk,*st,u,head,at,"native")
        b=rollout(model,cfg,chunk,*st,u,head,at,variant,graph=graph)
        compare=parity(a,b)
        moved=maxdiff(original["prob"],a["prob"])
        assert moved>0 and b["graph_steps"]>0
        assert all(compare[k]==0 for k in ("policy","kv","recurrent","next_map","changed_choices"))
        return dict(native_policy_changed=moved,parity=compare)
    finally:
        weight[0].copy_(copy_)


def graph_for(variant,model,cfg,head):
    if variant=="graph":
        return R.GraphedEye(model,cfg,head)
    if variant=="pruned_graph":
        return R.GraphedEye(model,cfg,head,prune_mlp=True)
    if variant in ("resident","foreach","masked_graph"):
        return R.GraphedEye(model,cfg,head,resident=True,group_copies=variant!="resident",
                            masked=variant=="masked_graph")
    return None


def run(smoke,modes,key):
    torch.set_num_threads(2)
    model,cfg,teacher=T.B.load()
    model.denoiser.look.requires_grad_(False)
    model.denoiser.checkpoint=cfg["p1"]["activation_checkpointing"]
    state,streams,busy=fixed_input(model,cfg)
    head=T.scorer()
    n,pre=cfg["data"]["streams"],cfg["data"]["context_prefix"]
    update=T.BASE_UPDATE+129
    previous=(state["carry"],state["cache"],state["record"])
    work=[]
    for i in range(1 if smoke else 3):
        chunk=streams.next(T.STEPS)
        u=torch.rand((n,T.STEPS),generator=torch.Generator(device=DEV).manual_seed(T.SEED+update+i),
                     device=DEV,dtype=torch.float64)
        bas=rollout(model,cfg,chunk,*previous,u,head,update+i,"native",True)
        if i==0:
            arguments=(model,cfg,chunk,TR.tensors(chunk,DEV),None,*previous,u,head,update+i,False)
            with torch.no_grad(),TR.autocast(DEV,cfg):
                obs=E.periphery(model.perception,arguments[3]["frames"])
            native=T.live_looks(*arguments[:4],obs,*arguments[5:])
            torch.testing.assert_close(native[0],bas["chosen"],atol=0,rtol=0)
            torch.testing.assert_close(native[1],bas["prob"],atol=0,rtol=0)
        work.append(("warm",chunk,previous,u,update+i,bas))
        fix=C.CENTRES.to(DEV)[bas["chosen"]].cpu().numpy()
        for j,hist in enumerate(streams.hist):
            streams.hist[j]=[(*r[:3],*fix[j,-len(hist)+t]) for t,r in enumerate(hist)]
        previous=(bas["carry"],bas["belief"],bas["record"])
    chunk=busy.next(T.STEPS)
    prev=(model.belief.initial(n,DEV),torch.zeros_like(state["cache"]),model.record.zero(n,DEV))
    u=work[0][3]
    base=rollout(model,cfg,chunk,*prev,u,head,update,"native",True)
    work.append(("reset_heavy",chunk,prev,u,update,base))
    log=[]
    for variant in modes:
        graph=graph_for(variant,model,cfg,head)
        for i,(kind,chunk,st,u,at,baseline) in enumerate(work):
            result=rollout(model,cfg,chunk,*st,u,head,at,variant,True,graph)
            timings=[rollout(model,cfg,chunk,*st,u,head,at,variant,graph=graph)["elapsed"]
                     for _ in range(1 if smoke else 3)]
            item=dict(variant=variant,kind=kind,chunk=i,resets=int(chunk["first"][:,pre:].sum()),
                      wall_s=timings,profile=result["parts"],parity=parity(baseline,result),
                      graph_steps=result["graph_steps"],capture_s=graph.capture_s if graph else 0.)
            print(json.dumps(item),flush=True)
            log.append(item)
            (OUT/(key+".json")).write_text(json.dumps(log,indent=2)+"\n")
        if graph and not smoke and all(v==0 for k,v in item["parity"].items() if k!="total"):
            checked=live_parameter_check(graph,model,cfg,head,work[0],variant)
            name="graph_live_weights.json" if variant=="graph" else f"{variant}_live_weights.json"
            (OUT/name).write_text(json.dumps(checked,indent=2)+"\n")
            print("live weights",json.dumps(checked),flush=True)
        del graph


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--smoke",action="store_true")
    a.add_argument("--modes",default=",".join(MODES))
    a.add_argument("--output")
    args=a.parse_args(ARGS)
    OUT.mkdir(exist_ok=True)
    run(args.smoke,args.modes.split(","),args.output or ("smoke" if args.smoke else "profile"))
