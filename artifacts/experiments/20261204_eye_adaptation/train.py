"""Matched world adaptation under three fixed gaze policies."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
B=importlib.import_module("artifacts.experiments.20261203_predictive_look.bench")
F=importlib.import_module("artifacts.experiments.20261203_predictive_look.fit")
E,M,D,C,TR,DEV=B.E,B.M,B.D,B.C,B.TR,B.DEV
OUT=Path(__file__).resolve().parent/"run"
ARMS=("learned","chooser","center")
UPDATES=128
STEPS=64
SEED=120605
BASE_UPDATE=15625+3000


def scorer():
    ck=torch.load(B.OUT/"head_120501.pt",map_location=DEV,weights_only=True)
    module=F.Readout(len(ck["mean"])).to(DEV).eval().requires_grad_(False)
    module.load_state_dict(ck["head"])
    return module,ck["mean"],ck["std"],ck["select"]["joint"]["temp"]


def detach_picker(x,valid):
    return torch.where(valid[:,None],x,torch.full_like(x,1/49))


@torch.no_grad()
def prepare_gaze_teacher(teacher,cfg,p,v,chunk):
    pre=cfg["data"]["context_prefix"]
    xx,target=C.inputs(p,v,chunk,pre,cfg["fixation"]["chooser"]["history"])
    win=C.WIN.to(DEV)
    valid=torch.as_tensor(chunk["valid"][:,pre:],device=DEV).flatten()&(xx[2]>=0)
    ids=torch.nonzero(valid).flatten()
    take=teacher(tuple(x[ids] for x in xx))
    noop=teacher((xx[0][ids],xx[1][ids],torch.zeros_like(xx[2][ids])))
    prob=C.policy((take-noop).square().sum(-1)[:,win].sum(-1),
                  (target[ids]-take).square().sum(-1)[:,win].sum(-1),cfg["fixation"]["chooser"])
    full=torch.full((len(target),49),1/49,device=DEV,dtype=prob.dtype)
    full[ids]=prob
    return SimpleNamespace(pending=(xx,target,ids),teacher=prob),full


def mean_feature(den,inputs,code,prev,mem,fix,cache,counts):
    """Read the current physical tokens in each episode-legal cache group."""
    store=[]
    hook=den.final_norm.register_forward_hook(lambda _,a,z:store.append(z[:,0,:M.N]))
    try:
        E.grouped_step(den,inputs,code,prev,mem,fix,cache,counts)
    finally:
        hook.remove()
    order=np.concatenate([np.flatnonzero(counts==n) for n in np.unique(counts)])
    feature=torch.cat(store,0)[torch.as_tensor(np.argsort(order),device=DEV)]
    return B.read_tokens(feature)


@torch.no_grad()
def live_looks(model,cfg,chunk,data,obs,carry,belief,record,u,head,update,smoke):
    den=model.denoiser
    n,L=obs[0].shape[:2]
    p,v=obs
    pre=cfg["data"]["context_prefix"]
    steps=den.k_max
    ctx=cfg["edm"]["shortcut"]["context_signal"]
    ratio=ctx/steps
    code=torch.full((n,1),M.shortcut_code(ctx,steps.bit_length()-1,steps),device=DEV)
    pref=chunk["fixation"][:,:pre].copy()
    context=torch.Generator(device=DEV).manual_seed(SEED+update*17)
    noise=lambda z:torch.randn(z.shape,device=DEV,generator=context)*(1-ratio)
    sl=lambda x,t:x[:,t:t+1]
    spec=C.CENTRES.to(DEV)
    m,mu,std,temp=head
    counts=np.zeros(n,dtype=int)
    dcache=den.new_cache()
    distributions=[]
    selected=[]
    with TR.autocast(DEV,cfg):
        rin,rst=model.record.scan(model.record.input(p),data["first"],record)
        g=E.fovea(model.perception,M.crop(data["frames"][:,:pre].flatten(0,1),
                   data["fixation"][:,:pre].flatten(0,1))).unflatten(0,(n,pre))
        bp=belief[:,pre]
        for t in range(L):
            active=torch.as_tensor(chunk["valid"][:,t],device=DEV)
            first=data["first"][:,t]
            counts[chunk["first"][:,t]|~chunk["valid"][:,t]]=0
            prior=belief[:,t] if t<pre else bp
            prior=prior*(~first)[:,None]
            mem=model.belief.memory(prior[:,None]),sl(rin,t)
            act=sl(data["prev_action"],t)
            fix=sl(data["fixation"],t)
            q0=sl(p,t)*ratio+noise(sl(p,t))
            v0=sl(v,t)*ratio+noise(sl(v,t))
            if t < pre:
                sharp=sl(g,t)
                g0=sharp*ratio+noise(sharp)
            else:
                shape=g[:,:1]
                g0=noise(shape)
                fields=mean_feature(den,(q0,g0,v0),code,act,mem,fix,dcache,counts)
                if smoke and t in (pre,pre+STEPS-1):
                    alternate=mean_feature(den,(q0,g0+6,v0),code,act,mem,fix,dcache,counts)
                    torch.testing.assert_close(fields,alternate,atol=0,rtol=0)
                with torch.autocast(DEV.type,enabled=False):
                    prob=F.policy(m((fields.half().float()-mu)/std),"joint",temp)
                    prob=detach_picker(prob,active&~first)
                    modal=torch.searchsorted(prob.double().cumsum(-1),u[:,t-pre,None]).squeeze(-1).clamp_max(48)
                fix=spec[modal,None]
                sharp=E.fovea(model.perception,M.crop(data["frames"][:,t],fix[:,0]))[:,None]
                g0=g0+sharp*ratio
                picked=M.Percept(sl(p,t),sharp,sl(v,t),fix)
                embed=model.belief.percept_embed(picked,sl(rst,t))
                token=model.belief.tokens(embed,*(sl(data[k],t) for k in ("reward","terminated","action")))
                y,carry=E.belief_step(model,token,carry,first)
                bp=y[:,1]
                selected.append(modal)
                distributions.append(prob)
            new,_=E.grouped_step(den,(q0,g0,v0),code,act,mem,fix,dcache,counts)
            dcache=den.commit(dcache,new)
            counts=np.where(chunk["valid"][:,t],np.minimum(counts+1,den.window),0)
    assert np.array_equal(chunk["fixation"][:,:pre],pref)
    return torch.stack(selected,1),torch.stack(distributions,1)


def atomic_torch(path,state):
    scratch=path.with_suffix(".pt.tmp")
    torch.save(state,scratch)
    scratch.replace(path)


def tape_signature(chunk,pre):
    h=hashlib.sha256()
    for key in ("episode","ts","action","reward","first"):
        h.update(chunk[key][:,pre:].tobytes())
    return h.hexdigest()


def run(arm,smoke):
    torch.set_num_threads(2)
    model,cfg,teacher=B.load()
    head=scorer() if arm=="learned" else None
    teacher.requires_grad_(False)
    model.denoiser.look.requires_grad_(False)
    model.denoiser.checkpoint=cfg["p1"]["activation_checkpointing"]
    n,pre,micro=(cfg["data"][k] for k in ("streams","context_prefix","accumulate_at_64"))
    assert (n,pre,micro)==(16,8,2)
    episodes=D.load_split(cfg)["train"]
    if smoke:
        episodes=[e for e in episodes if 32<=e.T<96][:64]
        assert len(episodes)>=n
    stream=D.Streams(episodes,n,pre,SEED)
    o=cfg["optimizer"]
    opt=torch.optim.AdamW(model.param_groups(),lr=1e-5,betas=tuple(o["betas"]),eps=o["eps"])
    for g in opt.param_groups:
        g["lr"]=1e-5*g["lr_scale"]
    carry=model.belief.initial(n,DEV)
    cache=torch.zeros((n,pre+1,cfg["belief"]["width"]),device=DEV)
    record=model.record.zero(n,DEV)
    where=OUT/f"smoke_{arm}" if smoke else OUT/arm
    where.mkdir(parents=True,exist_ok=True)
    st=where/"resume.pt"
    done=0
    if st.exists() and not smoke:
        saved=torch.load(st,map_location=DEV,weights_only=False)
        assert saved["arm"]==arm and saved["seed"]==SEED
        model.load_state_dict(saved["model"]);opt.load_state_dict(saved["opt"])
        stream.load_state(saved["stream"])
        carry,cache,record,done=(saved[k] for k in ("carry","cache","record","update"))
        del saved
    else:
        (where/"train.jsonl").write_text("")
    model.train()
    splits=np.array_split(np.arange(n),micro)
    selector=torch.Generator(device=DEV)
    spec=C.CENTRES.to(DEV)
    frames=done*n*STEPS
    goal=2 if smoke else UPDATES
    for update in range(done+1,goal+1):
        tick=time.perf_counter()
        chunk=stream.next(STEPS)
        data=TR.tensors(chunk,DEV)
        detector=BASE_UPDATE+update
        signature=tape_signature(chunk,pre)
        with torch.no_grad(),TR.autocast(DEV,cfg):
            p,v=E.periphery(model.perception,data["frames"])
        aux,chooser=prepare_gaze_teacher(teacher,cfg,p,v,chunk)
        selector.manual_seed(SEED+detector)
        u=torch.rand((n,STEPS),generator=selector,device=DEV,dtype=torch.float64)
        if arm=="learned":
            choice,pi=live_looks(model,cfg,chunk,data,(p,v),carry,cache,record,u,head,detector,smoke)
        else:
            pi=chooser.reshape(n,STEPS,49)
            if arm=="center":
                fixed=torch.full_like(pi,.2/49)
                fixed[...,24]+=.8
                pi=torch.where(data["first"][:,pre:,None],torch.full_like(pi,1/49),fixed)
            choice=torch.searchsorted(pi.double().cumsum(-1),u[...,None]).squeeze(-1).clamp_max(48)
        fix=spec[choice].cpu().numpy()
        chunk["fixation"][:,pre:]=fix
        for i,hist in enumerate(stream.hist):
            stream.hist[i]=[(*r[:3],*map(int,fix[i,-len(hist)+j])) for j,r in enumerate(hist)]
        pick=float(time.perf_counter()-tick)
        torch.manual_seed(SEED+detector*101)
        boot=TR.bootstrap_rows(cfg,SEED,detector)
        fw=np.random.default_rng([cfg["heads"]["forecast"]["seed"],SEED,detector]).integers(49,size=(n,STEPS))
        opt.zero_grad(set_to_none=True)
        losses=[]
        for ixs in splits:
            local=D.select(chunk,ixs)
            terms,c_new,b_new,r_new=TR.p1_losses(model,local,M.carry_rows(carry,ixs),cache[ixs],
                    None,cfg,boot[ixs],detector,fw[ixs],record[ixs],TR.gaze_rows(aux,ixs,STEPS))
            obj=model.harmoniser(TR.groups(terms))+terms["noise"]
            (obj/micro).backward()
            M.carry_put(carry,ixs,c_new)
            cache[ixs],record[ixs]=b_new,r_new
            losses.append({k:float(v.detach()) for k,v in terms.items()})
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),o["grad_clip"],error_if_nonfinite=True))
        opt.step()
        torch.cuda.synchronize()
        frames+=int(chunk["valid"][:,pre:].sum())
        log=dict(arm=arm,update=update,frames=frames,tape=signature,norm=norm,
                 select_s=pick,sec=time.perf_counter()-tick,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 windows=np.bincount(choice.cpu().numpy().ravel(),minlength=49).tolist(),
                 entropy=float(-(pi*pi.log()).sum(-1).mean()),
                 resets=int(chunk["first"][:,pre:].sum()),
                 **{k:float(np.mean([z[k] for z in losses])) for k in losses[0]})
        with (where/"train.jsonl").open("a") as f:
            f.write(json.dumps(log)+"\n")
        if update==1 or update%8==0 or smoke:
            print(json.dumps(log),flush=True)
        if not smoke and (update%32==0 or update==goal):
            atomic_torch(st,dict(model=model.state_dict(),stream=stream.state(),opt=opt.state_dict(),
                                  carry=carry,cache=cache,record=record,update=update,arm=arm,seed=SEED))
        if (not smoke and update in (64,UPDATES)) or (smoke and update==goal):
            atomic_torch(where/f"model_{update}.pt",dict(model=model.state_dict(),update=update,arm=arm,
                          frames=frames,seed=SEED,source=str(B.PATH),route=True))
    assert frames==goal*n*STEPS


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("arm",choices=ARMS)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args(ARGS)
    run(a.arm,a.smoke)
