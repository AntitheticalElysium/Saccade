"""Profile a small factual v3 forward/backward at the normal loss entry point."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import importlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .optim import CKPT, E, HERE, M, T, D, local_window, load_world
from .window_attention import dense_time

V3=importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.noisy_record")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=CKPT)
    parser.add_argument("--steps",type=int,default=12)
    parser.add_argument("--name",default="training")
    parser.add_argument("--view-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    model,cfg=load_world(args.checkpoint,torch.device("cpu"))
    model.train().requires_grad_(True)
    den=model.denoiser
    prefix=cfg["data"]["context_prefix"]
    episodes=D.load_split(cfg)["train"][:2]
    start=64
    rng=np.random.default_rng(1862)
    looks=D.fixation_prior(rng,(2,prefix+args.steps))
    data=D.gather(episodes,[[(j,j+1,start+t,*look) for t,look in enumerate(lane)] for j,lane in enumerate(looks)])
    initial=model.belief.initial(2,"cpu")
    cache=torch.zeros(2,prefix+1,cfg["belief"]["width"])
    records=V3.initial(model,2,prefix,"cpu")
    # The local CPU Mamba reference does not support mid-stream resets.
    for mixer in model.belief.mixers:
        reference=mixer.forward
        def one_episode(x,carry,seq_idx=None,backend=None,ref=reference):
            assert seq_idx is None or torch.equal(seq_idx,seq_idx[:,:1].expand_as(seq_idx))
            return ref(x,carry,backend=backend)
        mixer.forward=one_episode
    original_crop=M.crop
    crop_cache={}
    def cached_perception(frames,fix):
        p,v=model.perception.periphery(frames)
        flat=frames.reshape(-1,*frames.shape[-3:])
        crops=original_crop(flat,fix.reshape(-1,2)).reshape(*fix.shape[:-1], flat.shape[-2]//3,flat.shape[-2]//3,3)
        crop_cache[frames.data_ptr()]=crops
        g=model.perception.sharp(crops.flatten(0,1))
        return M.Percept(p,g.reshape(*fix.shape[:-1],M.G,-1),v,fix)
    def cached_crop(frames,fix):
        key=frames.data_ptr()
        if key in crop_cache and frames.shape[:2]==crop_cache[key].shape[:2]:
            return crop_cache.pop(key)
        return original_crop(frames,fix)

    old_loss=V3.one_pass_loss
    def project_once(den,x0,prev_action,memory,fix,episode,valid,sc,bootstrap,start,levels,zt):
        record=memory[1]
        projection=den.record_read(record)
        teacher_proj=projection.detach()[bootstrap] if start and bootstrap.any() else None
        calls=0
        def cached_projection(x):
            nonlocal calls
            calls+=1
            if x is record:
                return projection
            assert teacher_proj is not None and x.shape[:-1]==teacher_proj.shape[:-1]
            return teacher_proj
        with patch.object(den.record_read,"forward",cached_projection):
            result=old_loss(den,x0,prev_action,memory,fix,episode,valid,sc,bootstrap,start,levels,zt)
        assert calls==(3 if teacher_proj is not None else 1)
        return result

    def one(mode, instrument=False):
        times=defaultdict(float)
        def measured(label, fn):
            @wraps(fn)
            def wrapper(*a,**kw):
                start=perf_counter()
                try:
                    return fn(*a,**kw)
                finally:
                    times[label]+=perf_counter()-start
            return wrapper
        with ExitStack() as stack:
            stack.enter_context(patch.object(M,"shortcut_loss",V3.shortcut_loss))
            if mode in ("reuse","view","projected"):
                stack.enter_context(patch.object(den,"_window",lambda *a:local_window(den,*a)))
                stack.enter_context(patch.object(M,"crop",cached_crop))
                stack.enter_context(patch.object(model.perception,"forward",cached_perception))
            if mode in ("view","projected"):
                stack.enter_context(patch.object(M.Block,"dense_time",dense_time))
            if mode=="projected":
                stack.enter_context(patch.object(V3,"one_pass_loss",project_once))
            if instrument:
                for mod,key,label in ((model.perception,"periphery","periphery"),(model.perception,"sharp","sharp"),
                                      (model.belief,"forward","mamba"),(model.belief,"percept_embed","belief_projection"),
                                      (model.record,"scan","record"),(V3,"forward","student"),(V3,"query","teacher"),
                                      (M,"pixel_nll","pixel_likelihood"),(M,"crop","crop"),(model.pixels,"forward","pixel_head")):
                    stack.enter_context(patch.object(mod,key,measured(label,getattr(mod,key))))
            torch.manual_seed(1863)
            model.zero_grad(set_to_none=True)
            start=perf_counter()
            ret=V3.p1_losses(model,data,initial,cache,None,cfg,bootstrap=np.array([False,True]),
                             update=cfg["edm"]["shortcut"]["bootstrap_start"],record=records)
            terms=ret[0]
            end=perf_counter()
            objective=sum(terms[k] for k in ("g1","tsp","rec","reward","cont","noise","reward_forecast","cont_forecast"))
            objective.backward()
            stop=perf_counter()
        crop_cache.clear()
        result={k:float(v.detach()) for k,v in terms.items()}
        grads={k:v.grad.detach().clone() for k,v in model.named_parameters() if v.grad is not None} if instrument else {}
        return result,grads,{"forward_ms":1000*(end-start),"backward_ms":1000*(stop-end),
                             **{k:1000*v for k,v in times.items()}}
    ref,grads,parts=one("base",True)
    result,new_grads,new_parts=one("view" if args.view_only else "projected",True)
    assert ref==result
    assert grads.keys()==new_grads.keys()
    max_grad=0.
    for k,z in grads.items():
        y=new_grads[k]
        max_grad=max(max_grad,float((z-y).abs().max()))
        torch.testing.assert_close(z,y,rtol=1e-6,atol=1e-7)
    modes=("base","view") if args.view_only else ("base","reuse","view","projected")
    runs={k:[] for k in modes}
    for i in range(6):
        for k in tuple(runs)[i%len(runs):]+tuple(runs)[:i%len(runs)]:
            runs[k].append(one(k)[2])
    report={"steps":args.steps,"lanes":2,"terms":ref,"gradient_max":max_grad,
            "profile_base":parts,"profile_candidate":new_parts,"timings":runs}
    (HERE/f"{args.name}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="timings"},indent=2),flush=True)


if __name__=="__main__":
    main()
