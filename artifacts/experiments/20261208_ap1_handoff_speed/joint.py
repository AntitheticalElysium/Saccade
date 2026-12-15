"""Bounded co-adaptation test on the learned four-store checkpoint with fresh joint eye."""
from importlib import import_module
import json

import numpy as np
import torch
import yaml
from saccade import model as M, data as D, train as T, predictive_eye as PE
from .fork import E, OUT, controller
from .bench import install

DEVICE=torch.device("cuda")
SCHEDULES={"native40":[.4]*4,"uniform_world":[0.]*4,"fixed40_world":[.4]*4,
           "fixed80_world":[.8]*4,"ramp_world":[.2,.4,.6,.8],"ramp_to40":[.2,.2,.4,.4]}
PACKET=4


def init():
    source=import_module("artifacts.experiments.20261203_place_canonical.parity")
    cfg=yaml.safe_load((E.HERE.parent/"20261205_ap1_canonical_preflight/shadow_candidate.yaml").read_text())
    cfg["fixation"]["predictive_eye"].update(head="look",label_after_frames=0)
    state=source.mapped(E.load(source.WEIGHTS)["model"])
    model=M.M0(cfg)
    T.set_location(model,cfg)
    for k,v in model.denoiser.place.location.state_dict().items():
        key="denoiser.place.location."+k
        if key in state:
            assert torch.equal(state[key],v)
        state[key]=v
    for key in ("harmoniser.log_sigma","harmoniser.mu"):
        state[key]=state[key][:4]
    state={k:v for k,v in state.items() if not k.startswith("gaze_forecast.")}
    model.load_state_dict(state,strict=True)
    model.denoiser.checkpoint=True
    return cfg,model.cuda()


def sequence(model,cfg,episodes,seed,steps):
    n=16
    streams=D.Streams(episodes,n,8,seed,sensor=cfg["memory"]["sensor"])
    carry=model.belief.initial(n,DEVICE)
    cache=torch.zeros(n,9,256,device=DEVICE)
    record=model.record.zero(n,DEVICE)
    place=model.denoiser.place.empty(n,8,DEVICE)
    for _ in range(steps):
        yield streams,streams.next(64),carry,cache,record,place


def run_step(model,cfg,pack,eye,step,optimizer=None,training_teacher=False):
    streams,chunk,carry,cache,record,place=pack
    if eye:
        eye.prepare(chunk,streams,carry,cache,record,step*1024,step)
    boot=T.bootstrap_rows(cfg,19,step) if training_teacher else np.zeros(16,bool)
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    values=[]
    for rows in np.array_split(np.arange(16),2):
        args=D.select(chunk,rows),M.carry_rows(carry,rows),cache[rows],None,cfg,boot[rows],5000+step
        result=T.p1_losses(model,*args,record=record[rows],place={k:v[rows] for k,v in place.items()},
                           gaze_credit=eye.capture(rows) if eye else None)
        terms,new,b,r,p=result
        if optimizer:
            ((model.harmoniser(T.groups(terms))+terms["noise"])/2).backward()
        M.carry_put(carry,rows,new)
        cache[rows],record[rows]=b,r
        M.place_put(place,rows,p)
        values.append({k:float(terms[k].detach()) for k in ("g1","reward_forecast_1","cont_forecast","tsp","rec")})
        del terms,result,new,b,r,p
    if eye:
        with torch.enable_grad():
            eye.learn(1024)
    if optimizer:
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    return {key:sum(item[key] for item in values)/len(values) for key in values[0]}


@torch.no_grad()
def warm(model,cfg,eps):
    model.eval()
    directory=OUT/"warm"
    directory.mkdir(exist_ok=True)
    eye=controller(model,cfg,directory,DEVICE)
    for step,pack in enumerate(sequence(model,cfg,eps,835,152)):
        run_step(model,cfg,pack,eye,step)
        if (step+1)%20==0:
            print("warm",step+1,eye.labelled,flush=True)
    assert eye.labelled==608 and eye.initialized
    T.atomic_checkpoint(dict(eye.state(),trace_rows=0,log_bytes=0),OUT/"warm.pt")


def arm(name,model,cfg,split):
    torch.manual_seed(6573)
    directory=OUT/name
    directory.mkdir(exist_ok=True)
    eye=controller(model,cfg,directory,DEVICE)
    eye.load_state(E.load(OUT/"warm.pt"))
    opt=torch.optim.AdamW(model.param_groups(),lr=1e-5)
    for group in opt.param_groups:
        group["lr"]=1e-5*group["lr_scale"]
    n=PACKET*4
    train=[]
    model.train()
    for step,pack in enumerate(sequence(model,cfg,split["train"][2400:],9153,n)):
        if step%PACKET==0:
            share=SCHEDULES[name][step//PACKET]
            eye.published.load_state_dict(eye.candidate.state_dict())
            eye.rung=PE.RAMP.index(share)
            eye.served_version=eye.version
            eye.mixture.fill_(share)
        row=run_step(model,cfg,pack,eye,step,opt,True)
        train.append(row)
        if step==0:
            torch.save([p.grad.cpu() if p.grad is not None else None for p in model.parameters()],directory/"grad.pt")
        if step%4==3:
            print(name,step+1,eye.labelled,row,flush=True)
    assert eye.labelled==608+16*n//4
    model.eval()
    torch.manual_seed(129405)
    val=[]
    with torch.no_grad():
        for step,pack in enumerate(sequence(model,cfg,split["monitor"],631,8)):
            val.append(run_step(model,cfg,pack,None,step))
    result=dict(name=name,train=train,heldout=val,labels=eye.labelled,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (directory/"quality.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name,"heldout",{k:np.mean([x[k] for x in val]).item() for k in val[0]},flush=True)


def main():
    torch.set_num_threads(2)
    cfg,world=init()
    split=D.load_split(cfg)
    if not (OUT/"warm.pt").exists():
        warm(world,cfg,split["train"][:2400])
    original={k:v.detach().cpu().clone() for k,v in world.state_dict().items()}
    for name in SCHEDULES:
        if name=="uniform_world":
            install(["point","attn","eye","rot","emod"])
        if (OUT/name/"quality.json").exists():
            continue
        torch.cuda.empty_cache()
        world.load_state_dict(original)
        arm(name,world,cfg,split)


if __name__=="__main__":
    main()
