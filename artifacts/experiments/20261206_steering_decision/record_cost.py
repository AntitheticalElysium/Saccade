"""Check exact uncapped identity, pass count and the marginal CPU cost of the bounded v3 write."""
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import importlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.world import load_world

HERE=Path(__file__).resolve().parent
CKPT=HERE.parent/"20261206_ap1_pacman_v3/run/world/ckpt_10.pt"
V3=importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.noisy_record")
CAP=importlib.import_module("artifacts.experiments.20261206_pacman_census.capped_record")
BOUND=1/16


def write_and_carry(model,carried,prefix,levels,noisy,clean,cap):
    if cap==1:
        return noisy
    signal=levels[0][0][:,prefix:].float()/model.denoiser.k_max
    fresh=CAP.bounded_write(clean[:,prefix:],noisy[:,prefix:],signal,cap)
    return torch.cat((carried["bounded_prefix"],fresh),1)


def local_loss(cap):
    def run(den,x0,prev_action,memory,fix,episode,valid,sc,bootstrap,start,levels=None,noise=None,place=None):
        assert levels is None and noise is None and place is None
        model,carried,prefix,first=(V3.CHUNK[k] for k in ("model","carried","prefix","first"))
        levels,zt=V3.draw(x0,carried,prefix,sc["k_max"],bootstrap)
        with torch.no_grad():
            write=write_and_carry(model,carried,prefix,levels,zt[0],x0[0],cap)
            reads,after=model.record.scan(model.record.input(write,zt[1],fix),first,carried["noisy"])
        L=first.shape[1]
        V3.CHUNK["next"]={"noisy":after[:,L-prefix-1],
                          **{n:z[:,L-prefix:] for n,z in zip(V3.PARTS,zt)},
                          **{n:v[:,L-prefix:] for n,v in zip(V3.LEVELS,(*levels[0],*levels[1]))}}
        if cap!=1:
            V3.CHUNK["next"]["bounded_prefix"]=write[:,-prefix:].clone()
        return V3.one_pass_loss(den,x0,prev_action,(memory[0],reads),fix,episode,valid,sc,bootstrap,start,levels,zt)
    return run


@torch.inference_mode()
def bench_write(model,cfg):
    result={}
    for lanes in (4,16):
        for span in (64,256):
            P=cfg["data"]["context_prefix"]
            g=torch.Generator().manual_seed(22744)
            raw=torch.randn((lanes,span+P,81,model.record.channels),generator=g)
            n=torch.randn(raw.shape,generator=g)
            boot=torch.arange(lanes)%4==0
            levels=[M.shortcut_levels(raw.shape[:2],8,boot,"cpu",g)]*2
            s=levels[0][0].float()/8
            noisy=s[...,None,None]*raw+(1-s[...,None,None])*n
            carried={"bounded_prefix":raw[:,:P].contiguous()}
            times=[]
            for i in range(42):
                start=perf_counter()
                bounded=write_and_carry(model,carried,P,levels,noisy,raw,BOUND)
                times.append((perf_counter()-start)*1e3)
            assert torch.equal(bounded[:,:P],carried["bounded_prefix"])
            result[f"{lanes}x{span}"]={"extra_ms_cpu":median(times[6:]),"prefix_bytes":lanes*P*81*model.record.channels*4}
    return result


def main():
    torch.set_num_threads(3)
    model,cfg=load_world(CKPT,torch.device("cpu"))
    model.train().requires_grad_(True)
    enc=model.perception
    P=cfg["data"]["context_prefix"]
    ep=D.load_split(cfg)["train"][:2]
    prefix=48
    looks=D.fixation_prior(np.random.default_rng(22731),(2,P+16))
    data=D.gather(ep,[[(i,i+1,prefix+j,*q) for j,q in enumerate(looks[i])] for i in range(2)])
    carry=model.belief.initial(2,"cpu")
    cache=torch.zeros(2,P+1,cfg["belief"]["width"])
    state=V3.initial(model,2,P,"cpu")
    state["bounded_prefix"]=state["periphery"][:,:P].clone()
    for mixer in model.belief.mixers:
        native=mixer.forward
        def cpu(x,carry,seq_idx=None,backend=None,ref=native):
            assert seq_idx is None or torch.equal(seq_idx,seq_idx[:,:1].expand_as(seq_idx))
            return ref(x,carry,backend=backend)
        mixer.forward=cpu

    def run(fn,keep_grads=False):
        counts=Counter()
        def wrap(name,fn):
            @wraps(fn)
            def measured(*a,**kw):
                counts[name]+=1
                return fn(*a,**kw)
            return measured
        instruments=((V3,"forward","student_pass"),(V3,"query","teacher_pass"),(model.record,"scan","record_scan"),
                     (enc,"periphery","coarse_encode"),(enc,"sharp","fine_encode"))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(22742)
        with ExitStack() as stack:
            stack.enter_context(patch.object(M,"shortcut_loss",fn))
            for obj,key,name in instruments:
                stack.enter_context(patch.object(obj,key,wrap(name,getattr(obj,key))))
            start=perf_counter()
            terms,*_,new_state=V3.p1_losses(model,data,carry,cache,None,cfg,bootstrap=np.array([False,True]),
                 update=cfg["edm"]["shortcut"]["bootstrap_start"],record=state)
            fwd=perf_counter()
            sum(T.groups(terms).values()).backward()
            end=perf_counter()
        grads={k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None} if keep_grads else {}
        out={k:float(v.detach()) for k,v in terms.items()}
        return counts,out,grads,[1000*(fwd-start),1000*(end-fwd)],new_state

    c0,t0,g0,_,s0=run(V3.shortcut_loss,True)
    c1,t1,g1,_,s1=run(local_loss(1),True)
    assert c0==c1 and t0==t1 and g0.keys()==g1.keys()
    max_grad=max(float((g1[k]-g0[k]).abs().max()) for k in g0)
    for k in g0:
        torch.testing.assert_close(g1[k],g0[k],rtol=1e-5,atol=2e-8,msg=k)
    assert s0.keys()==s1.keys() and all(torch.equal(s1[k],s0[k]) for k in s0)
    del g0,g1,s0,s1
    c2,t2,_,_,s2=run(local_loss(BOUND))
    assert c2==c0
    assert all(np.isfinite(v) for v in t2.values())
    durations={"v3":[],"bounded":[]}
    for i in range(5):
        for name in (("v3","bounded") if i%2==0 else ("bounded","v3")):
            fn=V3.shortcut_loss if name=="v3" else local_loss(BOUND)
            counts,_,_,m,_=run(fn)
            assert counts==c0
            durations[name].append(m)
        print("matched CPU iteration",i+1,flush=True)
    report={"cap":BOUND,"full_loss_fixture":"two lanes, sixteen fresh frames plus eight carried",
            "v3_counts":dict(c0),"bounded_counts":dict(c2),"cap1_losses_and_carry_bitwise":True,
            "cap1_gradient_max_abs":max_grad,
            "fwd_bwd_ms":{k:np.median(v,axis=0).tolist() for k,v in durations.items()},
            "raw_fwd_bwd_ms":durations,"writer_microbench":bench_write(model,cfg)}
    (HERE/"record_cost.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
