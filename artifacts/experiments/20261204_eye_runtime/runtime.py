"""Causal replay adapters for the predictive eye."""
from contextlib import contextmanager
from dataclasses import fields
import importlib

import numpy as np
import torch
from torch.nn import functional as F

T=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.train")
E,M,TR,C=T.E,T.M,T.TR,T.C
_WINDOWS={}
_SCORE_WEIGHTS={}


def read_tokens(tokens):
    device=tokens.device
    if device not in _WINDOWS:
        _WINDOWS[device]=C.WIN.to(device)
    cells=_WINDOWS[device]
    return torch.cat((tokens[...,cells[:,4],:],tokens[...,cells,:].mean(-2)),-1)


def branches(cache,counts):
    n=len(counts)
    for length in np.unique(counts):
        rows=np.flatnonzero(counts==length)
        if len(rows)==n and cache["kv"][0][0] is not None and cache["kv"][0][0].shape[1]==length:
            yield rows,slice(None),cache
            continue
        r=torch.as_tensor(rows,device=T.DEV)
        kv=[(k[r,-length:],v[r,-length:]) if length else (None,None) for k,v in cache["kv"]]
        yield rows,r,dict(t=cache["t"],kv=kv)


def merge(groups,n):
    """Merge group outputs in the original stream order."""
    if len(groups)==1:
        return groups[0][1]
    rows=np.concatenate([r for r,_ in groups])
    index=torch.as_tensor(np.argsort(rows),device=T.DEV)
    first=groups[0][1]
    if isinstance(first,torch.Tensor):
        return torch.cat([v for _,v in groups])[index]
    return [tuple(torch.cat([v[i][j] for _,v in groups])[index] for j in (0,1))
            for i in range(len(first))]


@contextmanager
def lane_attention(den,cache,counts,skip_fine,skip_physical=False):
    """Add the episode mask to native streaming SDPA in fixed-width mode."""
    original=F.scaled_dot_product_attention
    first=cache["kv"][0][0]
    if counts is None or first is None:
        width=0
    else:
        width=first.shape[1]
        n=first.shape[-2]
        heads=first.shape[2]
        ages=torch.arange(width,0,-1,device=first.device)
        past=ages[None,:]<=counts[:,None]
        agree=torch.cat((past,torch.ones_like(past[:,:1])),1)
        allow=agree.repeat_interleave(n,1).repeat_interleave(heads,0)[:,None,None,:]

    def run(q,k,v,*args,attn_mask=None,**kw):
        if (skip_fine and q.shape[-2]==M.G) or (skip_physical and q.shape[-2]!=M.G):
            return torch.zeros_like(q)
        if width and k.shape[-2]==(width+1)*n and q.shape[1]==1:
            attn_mask=allow if attn_mask is None else attn_mask&allow
        return original(q,k,v,*args,attn_mask=attn_mask,**kw)

    F.scaled_dot_product_attention=run
    try:
        yield
    finally:
        F.scaled_dot_product_attention=original


def physical(den,x,code,prev,memory,fix,cache,fast=False,counts=None,retain_layout=False):
    """Return pre-look features and native per-layer physical K/V."""
    if not fast:
        kept=[]
        features=[]
        handle=den.final_norm.register_forward_hook(lambda _,a,y:features.append(y[:,0,:M.N]))
        try:
            den.step(x,code,prev,memory,fix,cache,kept)
        finally:
            handle.remove()
        return read_tokens(features[0]),kept

    tok,ang=den.embed(x,memory,fix)
    c=den.cond(code,prev)
    position=cache["t"]
    at=torch.ones((tok.shape[0],1,1),device=tok.device)*position
    ang_t=at*den.f_time
    kept=[]
    layouts=[]
    i=0
    with lane_attention(den,cache,counts,True):
        for blk in den.blocks:
            if retain_layout:
                layouts.append(tok)
            if blk.temporal:
                tok,kv=blk(tok,c,ang_t,None,cache["kv"][i],den.phys)
                i+=1
            else:
                tok,kv=blk(tok,c,ang,None,None,den.phys)
            kept.append(kv)
    held=layouts if retain_layout else kept
    return read_tokens(den.final_norm(tok)[:,0,:M.N]),held


def commit_layout(den,g,code,prev,fix,cache,layout,counts=None,prune_mlp=False,depth=None):
    """Retain native linear/query shapes while reusing the physical residuals."""
    cells=M.window(fix)
    eye=den.inp[1](g)+den.pos[cells]+den.kind[1]
    allc=torch.arange(M.N,device=g.device).expand(*fix.shape[:-1],M.N)
    index=torch.cat((allc,cells),-1)
    ang=torch.cat(((index%M.GRID)[...,None]*den.f_space,
                   (index//M.GRID)[...,None]*den.f_space),-1)
    ang=torch.cat((ang,ang.new_zeros(*ang.shape[:-2],den.K+1,ang.shape[-1])),-2)
    at=torch.ones((eye.shape[0],1,1),device=eye.device)*cache["t"]
    ang_t=at*den.f_time
    c=den.conds(code,prev)
    committed=[]
    blocks=den.blocks if depth is None else den.blocks[:depth]
    with lane_attention(den,cache,counts,False,True):
        for j,(blk,saved) in enumerate(zip(blocks,layout)):
            tok=torch.cat((saved[:,:,:M.N],eye,saved[:,:,M.N+M.G:]),2)
            if prune_mlp and j!=len(blocks)-1:
                params=[blk.mod(F.silu(condition)).unsqueeze(2).chunk(6,-1) for condition in c]
                raw=blk.n1(tok)
                def h(z,condition):
                    sh,sc=params[condition][:2]
                    return z*(1+sc)+sh
                y=torch.cat((h(raw[:,:,:M.N],0),h(raw[:,:,M.N:M.N+M.G],1),h(raw[:,:,M.N+M.G:],0)),2)
                if blk.temporal:
                    a,k=blk.dense_time(y,ang_t,None,cache["kv"][len(committed)],den.phys)
                    committed.append(k)
                    a=a[:,:,M.N:M.N+M.G]
                else:
                    q,k,v=blk.attn.project(y,ang)
                    a=blk.attn.attend(q[...,M.N:M.N+M.G,:],k,v)
                _,_,gate,shift,scale,gate2=params[1]
                eye=eye+gate*a
                eye=eye+gate2*blk.mlp(blk.n2(eye)*(1+scale)+shift)
                continue
            if blk.temporal and j==len(blocks)-1:
                # Match the native token shape in the last Q/K/V projection.
                def h(z,condition):
                    sh,sc=blk.mod(F.silu(condition)).unsqueeze(2).chunk(6,-1)[:2]
                    return z*(1+sc)+sh
                raw=blk.n1(tok)
                y=torch.cat((h(raw[:,:,:M.N],c[0]),h(raw[:,:,M.N:M.N+M.G],c[1]),
                            h(raw[:,:,M.N+M.G:],c[0])),2)
                _,k,v=blk.attn.project(y,ang_t[:,:,None].expand(-1,-1,tok.shape[2],-1))
                committed.append((k,v))
            elif blk.temporal:
                tok,k=blk(tok,c,ang_t,None,cache["kv"][len(committed)],den.phys)
                committed.append(k)
            else:
                tok=blk(tok,c,ang,None,None,den.phys)[0]
            eye=tok[:,:,M.N:M.N+M.G]
    return committed


def commit_crop(den,g,code,prev,fix,cache,kept,fast=False,counts=None):
    """Run only the acquired fine tokens, using the physical pass as context."""
    cells=M.window(fix)
    tok=den.inp[1](g)+den.pos[cells]+den.kind[1]
    ang=torch.cat(((cells%M.GRID)[...,None]*den.f_space,
                   (cells//M.GRID)[...,None]*den.f_space),-1)
    c=den.cond(code,prev)
    at=torch.ones((tok.shape[0],1,1),device=tok.device)*cache["t"]
    ang_t=at*den.f_time
    kv=[]
    with lane_attention(den,cache,counts,False):
        for j,(blk,phys) in enumerate(zip(den.blocks,kept)):
            if not blk.temporal:
                tok=blk(tok,c,ang,pkv=phys)[0]
            elif fast and j==len(den.blocks)-1:
                # No present-frame output consumes the final block's
                # residual. Its pre-attention K/V is the committed state.
                shift,scale=blk.mod(F.silu(c)).unsqueeze(2).chunk(6,-1)[:2]
                h=blk.n1(tok)*(1+scale)+shift
                _,key,value=blk.attn.project(h,ang_t[:,:,None].expand(-1,-1,M.G,-1))
                kv.append(tuple(torch.cat((a[...,:M.N,:],b,a[...,M.N+M.G:,:]),-2)
                                for a,b in zip(phys,(key,value))))
            else:
                tok,new=blk(tok,c,ang_t,None,cache["kv"][len(kv)],pkv=phys)
                kv.append(new)
    return kv


def observe(den,x,code,prev,mem,fix,cache,counts,variant):
    if variant=="native":
        return T.mean_feature(den,x,code,prev,mem,fix,cache,counts),None
    fast=variant!="split"
    if variant in ("masked","masked_layout"):
        gpu_counts=torch.as_tensor(counts,device=fix.device)
        result,kept=physical(den,x,code,prev,mem,fix,cache,True,gpu_counts,variant=="masked_layout")
        return result,(cache,kept,gpu_counts)
    out,held=[],[]
    for rows,idx,sub in branches(cache,counts):
        f,p=physical(den,tuple(z[idx] for z in x),code[idx],prev[idx],tuple(z[idx] for z in mem),fix[idx],sub,
                     fast,retain_layout=variant in ("layout","pruned"))
        out.append((rows,f))
        held.append((rows,idx,sub,p))
    return merge(out,len(counts)),held


def commit(den,x,code,prev,mem,fix,cache,counts,variant,kept):
    if variant in ("native","safe"):
        new,_=E.grouped_step(den,x,code,prev,mem,fix,cache,counts)
    elif variant=="masked":
        sub,p,gpu_counts=kept
        new=commit_crop(den,x[1],code,prev,fix,sub,p,True,gpu_counts)
    elif variant=="masked_layout":
        sub,p,gpu_counts=kept
        new=commit_layout(den,x[1],code,prev,fix,sub,p,gpu_counts)
    elif variant in ("layout","pruned"):
        new=merge([(r,commit_layout(den,x[1][i],code[i],prev[i],fix[i],c,p,prune_mlp=variant=="pruned"))
                   for r,i,c,p in kept],len(counts))
    else:
        groups=[(rows,commit_crop(den,x[1][i],code[i],prev[i],fix[i],c,p,variant!="split"))
                for rows,i,c,p in kept]
        new=merge(groups,len(counts))
    return den.commit(cache,new)


def belief_step(model,tok,carry,first,fast):
    if not fast:
        return E.belief_step(model,tok,carry,first)
    carry=tuple(type(c)(*(torch.where(first.view(-1,*([1]*(getattr(c,f.name).ndim-1))),
                 torch.zeros_like(getattr(c,f.name)),getattr(c,f.name)) for f in fields(c))) for c in carry)
    with E.fixed_mamba():
        return model.belief(tok,carry)


def pick(head,features,active,uniform,mixture=None):
    m,mu,std,temp=head
    with torch.autocast(features.device.type,enabled=False):
        pred=m((features.half().float()-mu)/std)
        device=pred.device
        if device not in _SCORE_WEIGHTS:
            _SCORE_WEIGHTS[device]=torch.tensor(T.F.WEIGHTS["joint"],device=device,dtype=pred.dtype)
        learned=1-T.F.FLOOR if mixture is None else mixture
        floor=T.F.FLOOR if mixture is None else 1-mixture
        p=learned*((pred@_SCORE_WEIGHTS[device])/temp).softmax(-1)+floor/pred.shape[-2]
        p=T.detach_picker(p,active)
        # Same inverse CDF as searchsorted, with a device-resident sample.
        w=torch.searchsorted(p.double().cumsum(-1),uniform[:,None].contiguous()).squeeze(-1).clamp(max=48)
    return w,p


class GraphedEye:
    """Fixed-width, no-reset source step with an eager boundary fallback."""
    def __init__(self,model,cfg,head,resident=False,masked=False,group_copies=False,prune_mlp=False):
        assert model.denoiser.place is None
        self.model,self.cfg,self.head=model,cfg,head
        self.resident=resident
        self.masked=masked
        self.group_copies=group_copies
        self.prune_mlp=prune_mlp
        self.pos=torch.empty((),device=next(model.parameters()).device) if resident else None
        self.graph=None
        self.capture_s=0.

    def inputs(self,frame,x,code,prev,prior,rin,rst,p,v,fix,u,carry,cache,reward,terminated,action,
               reset=None,active=None,counts=None):
        flat_carry=tuple(getattr(c,f.name) for c in carry for f in fields(c))
        flat_cache=tuple(z for layer in cache["kv"] for z in layer)
        t=self.pos.fill_(cache["t"]) if self.resident else torch.tensor(cache["t"],device=frame.device,dtype=torch.float32)
        flags=(reset,active,counts) if self.masked else ()
        return (frame,*x,code,prev,prior,rin,rst,p,v,fix,u,reward,terminated,action,t,*flags,*flat_carry,*flat_cache)

    def step(self,args,carry,cache):
        import time
        if self.graph is None:
            start=time.perf_counter()
            self.buffers=tuple(x.clone() for x in args)
            den=self.model.denoiser
            model=self.model
            tau=self.cfg["edm"]["shortcut"]["context_signal"]/den.k_max
            device=args[0].device
            self.centres=C.CENTRES.to(device)
            if device not in _WINDOWS:
                _WINDOWS[device]=C.WIN.to(device)
            classes=[type(c) for c in carry]
            sizes=[len(fields(c)) for c in carry]
            n=len(cache["kv"])

            def step():
                f,pc,gc,vc,code,pa,bp,rin,rst,p,v,fix0,u,r,d,a,pos,*tail=self.buffers
                if self.masked:
                    reset,active,counts=tail[:3]
                    tail=tail[3:]
                else:
                    reset=torch.zeros_like(u,dtype=torch.bool)
                    active=torch.ones_like(u,dtype=torch.bool)
                    counts=None
                prior=[]
                for cls,size in zip(classes,sizes):
                    prior.append(cls(*tail[:size]))
                    tail=tail[size:]
                old=dict(t=pos,kv=[tuple(tail[i*2:i*2+2]) for i in range(n)])
                with torch.autocast(T.DEV.type,torch.bfloat16,cache_enabled=False,
                                    enabled=self.cfg["p1"]["precision"]=="bf16_autocast"):
                    mem=model.belief.memory(bp[:,None]),rin
                    token,layout=physical(den,(pc,gc,vc),code,pa,mem,fix0,old,True,counts,retain_layout=True)
                    w,prob=pick(self.head,token,active,u)
                    fxy=self.centres[w,None]
                    g=E.fovea(model.perception,M.crop(f,fxy[:,0]))[:,None]
                    new=commit_layout(den,tau*g+gc,code,pa,fxy,old,layout,counts,self.prune_mlp)
                    obs=M.Percept(p,g,v,fxy)
                    em=model.belief.percept_embed(obs,rst)
                    y,c=belief_step(model,model.belief.tokens(em,r,d,a),tuple(prior),reset,True)
                    ring=[tuple(torch.cat((k[:,1:],q),1) for k,q in zip(old_,new_)) for old_,new_ in zip(old["kv"],new)]
                    return w,prob,y[:,1],c,ring

            sp=importlib.import_module("artifacts.experiments.20261123_step_costs.streaming_perf")
            self.graph,self.outputs=sp.capture(step)
            self.capture_s=time.perf_counter()-start
        if self.group_copies:
            torch._foreach_copy_(self.buffers,args)
        else:
            for target,source in zip(self.buffers,args):
                target.copy_(source)
        self.graph.replay()
        w,pi,b,c,k=self.outputs
        return w.clone(),pi.clone(),b.clone(),c,dict(t=cache["t"]+1,kv=k)
