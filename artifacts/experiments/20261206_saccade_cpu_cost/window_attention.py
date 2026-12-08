"""Check overlapping views for the temporal K/V window, including gradient parity."""
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .optim import CKPT, HERE, load_world
from saccade import model as M


NATIVE_DENSE_TIME=M.Block.dense_time


def packing(x, lag, mode):
    p=F.pad(x.transpose(1,2),(0,0,0,0,lag,0))
    if mode=="view":
        return p.unfold(2,lag+1,1).movedim(-1,3).flatten(3,4)
    length=x.shape[1]
    return torch.stack([p[:,:,j:j+length] for j in range(lag+1)],3).flatten(3,4)


def dense_time(block,h,ang,win=None,cache=None,phys=None,cur=None,ctx=None):
    if win is None or ctx is not None:
        return NATIVE_DENSE_TIME(block,h,ang,win,cache,phys,cur,ctx)
    assert cur is None and cache is None
    q,k,v=block.attn.project(h,ang[:,:,None].expand(-1,-1,h.shape[2],-1))
    new=k,v
    idx,ok=win
    lag=idx.shape[-1]-1
    n=k.shape[-2]
    kw,vw=(packing(z,lag,"view") for z in (k,v))
    allowed=ok[:,None,:,None].repeat_interleave(n,-1)
    qh=q.transpose(1,2)
    def attend(query,mask):
        b,heads,length=kw.shape[:3]
        m=mask.expand(b,heads,length,1,kw.shape[-2]).reshape(b*heads,length,1,-1)
        o=F.scaled_dot_product_attention(query.reshape(b*heads,length,*query.shape[-2:]),
                                         kw.reshape(b*heads,length,*kw.shape[-2:]),
                                         vw.reshape(b*heads,length,*vw.shape[-2:]),attn_mask=m)
        return block.attn.out(o.unflatten(0,(b,heads)).permute(0,2,3,1,4).flatten(-2))
    physical=torch.zeros(n,dtype=torch.bool,device=h.device).index_fill(0,phys,True).repeat(lag+1)
    if block.past:
        physical[:-n]=True
    ap=attend(qh.index_select(-2,phys),allowed & physical)
    ag=attend(qh[...,M.N:M.N+M.G,:],allowed)
    return torch.cat((ap[:,:,:M.N],ag,ap[:,:,M.N:]),2),new


def main():
    torch.set_num_threads(3)
    torch.manual_seed(22529)
    den=load_world(CKPT,torch.device("cpu"))[0].denoiser
    block=next(b for b in den.blocks if b.temporal)
    lag=den.window
    heads,width=block.attn.H,block.attn.hd
    out={}
    for length in (64,256):
        lanes,n=2,len(den.phys)+9
        q,k,v=[torch.randn(lanes,length,heads,n,width,requires_grad=True) for _ in range(3)]
        first=torch.ones(lanes,length,dtype=torch.bool)
        first[:,length//2]=False
        episode=first.long().logical_not().long().cumsum(1)
        valid=torch.ones_like(first)
        _,mask=den._window(length,episode,valid,"cpu")[0]
        allowed=mask[:,None,:,None].repeat_interleave(n,-1).expand(lanes,heads,length,1,-1).reshape(lanes*heads,length,1,-1)
        flat=lambda z:z.reshape(lanes*heads,length,*z.shape[-2:])
        def measure(mode):
            for x in (q,k,v): x.grad=None
            start=perf_counter()
            a,b=(packing(x,lag,mode) for x in (k,v))
            gap=perf_counter()
            y=F.scaled_dot_product_attention(flat(q.transpose(1,2)),flat(a),flat(b),attn_mask=allowed)
            done=perf_counter()
            y.square().mean().backward()
            stop=perf_counter()
            return y.detach(),tuple(x.grad.clone() for x in (q,k,v)),[1000*(t-start) for t in (gap,done,stop)],a.untyped_storage().nbytes()
        durations={k:[] for k in ("stack","view")}
        a,ar,_,ns=measure("stack")
        b,br,_,nv=measure("view")
        assert torch.equal(a,b)
        for x,y in zip(ar,br): torch.testing.assert_close(x,y,atol=2e-8,rtol=1e-5)
        for i in range(6):
            for m in (("stack","view") if i%2 else ("view","stack")):
                _,_,t,_=measure(m)
                durations[m].append(t)
        out[str(length)]={"timing_ms_packing_forward_total":{k:np.median(v,0).tolist() for k,v in durations.items()},
                          "packing_storage_bytes":{"stack":ns,"view":nv},
                          "grad_max_abs":max(float((x-y).abs().max()) for x,y in zip(ar,br))}
        print(length,out[str(length)],flush=True)
    (HERE/"window_attention.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
