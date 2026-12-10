"""Microbenchmark a fused implementation of the existing token-exact frame score."""
import json
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from . import cache_free as C
from . import routing_probe as P


@triton.jit
def frame_logsumexp(Q,K,VALID,OUT, NQ:tl.constexpr, NF, NT:tl.constexpr, H:tl.constexpr,
                    D:tl.constexpr, BQ:tl.constexpr, BK:tl.constexpr, BD:tl.constexpr, QT:tl.constexpr):
    offset=tl.program_id(0)
    frame=offset//QT
    qtile=offset%QT
    h=tl.program_id(1)
    row=tl.program_id(2)
    qi=qtile*BQ+tl.arange(0,BQ)
    ki=tl.arange(0,BK)
    d=tl.arange(0,BD)
    qq=tl.load(Q+(((row*NQ+qi[:,None])*H+h)*D+d[None]),(qi[:,None]<NQ)&(d[None]<D),other=0)
    kk=tl.load(K+((((row*NF+frame)*NT+ki[None])*H+h)*D+d[:,None]),(ki[None]<NT)&(d[:,None]<D),other=0)
    logits=tl.dot(qq,kk)
    valid=tl.load(VALID+(row*NF+frame)*NT+ki,ki<NT,other=False)
    logits=tl.where(ki[None]<NT,tl.where(valid[None],logits,-1.0e4),-float('inf'))
    high=tl.max(logits,1)
    value=high+tl.log(tl.sum(tl.exp(logits-high[:,None]),1))
    tl.store(OUT+(((row*H+h)*NQ+qi)*NF+frame),value,qi<NQ)


@triton.jit
def block_picks(MASS,NULL,PRESENT,GROUPS,OUT,NQ:tl.constexpr,NF,NG:tl.constexpr,GW:tl.constexpr,
                BQ:tl.constexpr,BF:tl.constexpr):
    row=tl.program_id(0)
    group=tl.program_id(1)
    qi=tl.arange(0,BQ)
    fi=tl.arange(0,BF)
    q=tl.load(GROUPS+group*GW+qi,qi<GW,other=-1)
    qp=tl.maximum(q,0)
    a=tl.load(MASS+(row*NQ+qp)*NF,q>=0,other=0)
    b=tl.load(MASS+(row*NQ+qp)*NF+1,q>=0,other=0)
    null=tl.load(NULL+row*NQ+qp,q>=0,other=0)
    high=tl.maximum(tl.maximum(a,b),null)
    local=high+tl.log(tl.exp(a-high)+tl.exp(b-high)+tl.exp(null-high))
    values=tl.load(MASS+(row*NQ+qp[:,None])*NF+fi[None],(q[:,None]>=0)&(fi[None]<NF),other=-1e4)
    eligible=tl.load(PRESENT+row*NF+fi,fi<NF,other=False)&(fi>=2)
    score=tl.sum(tl.where(q[:,None]>=0,1/(1+tl.exp(local[:,None]-values)),0),0)
    score=tl.where(eligible,score,-float('inf'))
    first=tl.argmax(score,0)
    exists=tl.max(eligible.to(tl.int32),0)>0
    first_val=tl.load(MASS+(row*NQ+qp)*NF+first,(q>=0)&exists,other=-float('inf'))
    hi=tl.maximum(local,first_val)
    local=hi+tl.log(tl.exp(local-hi)+tl.exp(first_val-hi))
    eligible=eligible&(fi!=first)
    score=tl.sum(tl.where(q[:,None]>=0,1/(1+tl.exp(local[:,None]-values)),0),0)
    second=tl.argmax(tl.where(eligible,score,-float('inf')),0)
    exists2=tl.max(eligible.to(tl.int32),0)>0
    tl.store(OUT+(row*NG+group)*2,tl.where(exists,first,-1))
    tl.store(OUT+(row*NG+group)*2+1,tl.where(exists2,second,-1))


def fused(q,k,valid):
    r,nq,heads,d=q.shape
    _,frames,n,_h,_d=k.shape
    o=torch.empty((r,heads,nq,frames),device=q.device,dtype=torch.float32)
    qtile=triton.cdiv(nq,16)
    frame_logsumexp[(frames*qtile,heads,r)](q,k,valid,o,nq,frames,n,heads,d,16,
                                            triton.next_power_of_2(n),triton.next_power_of_2(d),qtile,num_warps=4)
    return o.mean(1).masked_fill(~valid.any(-1)[:,None],-torch.inf)


def torch_bf16(q,k,v):
    return P.frame_affinity(q,k,v)


def choose_fused(mass,null,valid,table):
    r,g=mass.shape[0],table.shape[0]
    q,f=mass.shape[1:]
    out=torch.empty(r,g,2,device=mass.device,dtype=torch.int32)
    block_picks[(r,g)](mass,null,valid,table,out,q,f,g,table.shape[1],triton.next_power_of_2(table.shape[1]),
                       triton.next_power_of_2(f),num_warps=4)
    return out


def time(fn):
    dt=[]
    for i in range(19):
        torch.cuda.synchronize()
        t=perf_counter(); fn(); torch.cuda.synchronize()
        if i>=5:dt.append(1000*(perf_counter()-t))
    return float(np.median(dt))


def run():
    torch.set_float32_matmul_precision('highest')
    f=torch.load(C.OUT/'frame_scorer_fixture.pt',map_location=C.DEV,weights_only=True)
    q=f['q'].to(torch.bfloat16).contiguous()
    nk=f['null_key'].float()
    null=torch.einsum('rqhe,he->rq',q[...,:nk.shape[-1]].float(),nk)/q.shape[-2]
    groups=([torch.nonzero(g).flatten() for g in f['member']] if 'member' in f
            else [torch.arange(a,min(a+7,q.shape[1]),device=q.device) for a in range(0,q.shape[1],7)])
    table=torch.full((len(groups),max(map(len,groups))),-1,device=q.device,dtype=torch.int32)
    for i,g in enumerate(groups): table[i,:len(g)]=g
    if 'regions' in f:
        P.G.REGION=f['regions']
    elif 'member' in f and len(groups)==12:
        g=f['member'].float().argmax(0)[:C.N]
        P.G.REGION=torch.cat([g,g.new_tensor([10])])
    rows={}
    for n in (64,192,f['k'].shape[1],1024):
        span=f['k'].shape[1]
        ix=torch.arange(n,device=q.device)%span
        k=f['k'].index_select(1,ix).to(torch.bfloat16).contiguous()
        v=f['valid'].index_select(1,ix).contiguous()
        qf,kf=q.float(),k.float()
        base=P.frame_affinity(qf,kf,v)
        o=fused(q,k,v);u=torch_bf16(q,k,v)
        ok=torch.isfinite(base)
        present=v.any(-1)
        cand=present.clone();cand[:,:2]=False
        a,b=(P.conditional_choice(z,null,cand,groups) for z in (base,o))
        ids=choose_fused(o,null,present,table)
        reconstructed=torch.zeros_like(b).scatter_(-1,ids.clamp_min(0).long(),True)
        # Invalid selections use frame zero as their scratch index, never a historical pick.
        reconstructed[:,:,:2]=False
        matched=int((a==b).all(-1).sum())
        rows[n]={'frames':n,'requests':len(q),'queries':q.shape[1],'heads':q.shape[2],'repeated_bank':n>span,
                 'groups_picks_match':matched,'groups_total':int(a.shape[0]*a.shape[1]),
                 'max_err_fused':float((base[ok]-o[ok]).abs().max()),
                 'max_err_torch_bf16':float((base[ok]-u[ok]).abs().max()),
                 'torch_fp32_ms':time(lambda:P.frame_affinity(qf,kf,v)),
                 'torch_bf16_ms':time(lambda:torch_bf16(q,k,v)),
                 'fused_ms':time(lambda:fused(q,k,v)),
                 'groups_end_to_end_match':int((a==reconstructed).all(-1).sum()),
                 'torch_exact_route_ms':time(lambda:P.conditional_choice(P.frame_affinity(qf,kf,v),null,cand,groups)),
                 'fused_exact_route_ms':time(lambda:choose_fused(fused(q,k,v),null,present,table))}
        if P.G.REGION is not None:
            rows[n]['torch_compact_shortlist_route_ms']=time(lambda:P.shortlisted_choice(qf,kf,v,cand,groups,8,null))
        print(rows[n],flush=True)
        (C.OUT/'fused_frame_scorer.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    run()
