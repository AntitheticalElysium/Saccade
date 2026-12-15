"""Check exact grouped reads against a dense masked union at an observed routing shape."""
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import cache_free as C
from . import granularity as G


def layout():
    raw=np.load(C.OUT/'gran_block_conditional_shortlist8_diag.npz')
    use=np.flatnonzero(raw['poolable'] & (raw['time']>=4))
    use=np.random.default_rng(281103).choice(use,size=64,replace=False)
    tt=raw['time'][use]
    old=raw['L0_pick_ids'][use].reshape(len(use),12,2).astype(int)
    slots=np.concatenate([np.broadcast_to(tt[:,None,None]-np.arange(1,3),(len(use),12,2)),old],-1)
    unions=[np.unique(s[s>=0]) for s in slots]
    n=len(unions); width=max(map(len,unions))
    index=np.zeros(slots.shape,dtype=np.int64)
    for i,u in enumerate(unions):
        index[i]=np.searchsorted(u,slots[i]).clip(0,len(u)-1)
    valid=slots>=0
    device=C.DEV
    index=torch.as_tensor(index,device=device); valid=torch.as_tensor(valid,device=device)
    group_allow=(F.one_hot(index,width).bool() & valid[...,None]).any(2)
    member=G.groups('block',C.PL.load())
    owner=member.long().argmax(0)
    return index,valid,group_allow[:,owner],member,width,float(np.mean(list(map(len,unions))))


def run():
    gi,valid,allow,member,width,mean=layout()
    R,Gn,_=gi.shape; hn=4; nk=C.N+1; d=104; value=16
    dev=C.DEV
    rng=torch.Generator(device=dev).manual_seed(281108)
    def make(*shape): return torch.randn(shape,device=dev,generator=rng)*.15
    xx=(make(R,hn,len(member[0]),d),make(R,hn,width*nk+1,d),make(R,hn,width*nk+1,value))
    m=torch.cat([allow.repeat_interleave(nk,-1),allow.new_ones(R,allow.shape[1],1)],-1)[:,None]
    bins={}
    for i,g in enumerate(member):
        inds=torch.nonzero(g).flatten()
        bins.setdefault(len(inds),[]).append((i,inds))
    packed_masks=[]
    for size,groups in bins.items():
        ids=[g for g,_ in groups]
        flatq=torch.cat([q for _,q in groups])
        keys=(gi[:,ids,:,None]*nk+torch.arange(nk,device=dev)).flatten(-2)
        keys=F.pad(keys,(0,1),value=width*nk)
        km=F.pad(valid[:,ids].repeat_interleave(nk,-1),(0,1),value=True)
        packed_masks.append((size,len(groups),flatq,keys,km))
    order=torch.cat([m[2] for m in packed_masks]).argsort()
    rr=torch.arange(R,device=dev)[:,None,None]

    def dense(q,k,v):
        return F.scaled_dot_product_attention(q,k,v,attn_mask=m,scale=1.)

    def packed(q,k,v):
        out=[]
        for size,ng,qi,keys,km in packed_masks:
            qt=q.index_select(2,qi).view(R,hn,ng,size,d).transpose(1,2).flatten(0,1).contiguous()
            kt=k.transpose(1,2)[rr,keys].transpose(2,3).flatten(0,1).contiguous()
            vt=v.transpose(1,2)[rr,keys].transpose(2,3).flatten(0,1).contiguous()
            y=F.scaled_dot_product_attention(qt,kt,vt,attn_mask=km.flatten(0,1)[:,None,None],scale=1.)
            out.append(y.unflatten(0,(R,ng)).transpose(1,2).flatten(2,3))
        return torch.cat(out,2).index_select(2,order)

    with C.W.SDPA_KERNELS():
        err=float((dense(*xx)-packed(*xx)).abs().max())
    assert err<2e-5,err
    results={'requests':R,'groups':Gn,'padded_union_frames':width,'mean_union_frames':mean,'fp32_max_error':err,'times_ms':{}}
    for grad in (False,True):
        args=[a.to(torch.bfloat16).requires_grad_(grad) for a in xx]
        for name,fn in (('dense',dense),('packed_gather',packed)):
            reps=[]
            with C.W.SDPA_KERNELS():
                for trial in range(18):
                    torch.cuda.synchronize(); t0=perf_counter()
                    y=fn(*args)
                    if grad:
                        torch.autograd.grad(y.float().square().mean(),args)
                    torch.cuda.synchronize()
                    if trial>=4: reps.append(1000*(perf_counter()-t0))
            results['times_ms'][f'{name}_{"forward_backward" if grad else "forward"}']=float(np.median(reps))
    (C.OUT/'packed_read_probe.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    run()
