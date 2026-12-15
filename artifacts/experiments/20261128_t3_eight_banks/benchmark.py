"""Compare all eight independent T3 bank updates, with pre-encoded context."""
import importlib
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

H = importlib.import_module("artifacts.experiments.20261128_hash_selective.experiment")
DEVICE = H.DEV
LAYERS=8


def test(streams, steps, width=256, dv=256, dtype=torch.float32, compare=True):
    torch.manual_seed(8513)
    kw=64
    walk=torch.randn(streams,steps+9,kw//2,device=DEVICE,dtype=dtype).mul(.15).cumsum(dim=1)
    poses=torch.cat((walk.cos(),walk.sin()),-1)
    write_input,read_input=poses[:,:steps],poses[:,8:8+steps]
    clean=torch.randn(LAYERS,streams,steps,256,device=DEVICE,dtype=dtype)
    # Separate projections and readout state for every layer.
    proj_key=(torch.randn(LAYERS,width,kw,device=DEVICE,dtype=dtype)/kw**.5).requires_grad_()
    proj_value=(torch.randn(LAYERS,dv,256,device=DEVICE,dtype=dtype)/16).requires_grad_()
    importance=(torch.randn(LAYERS,dv,device=DEVICE,dtype=dtype)/dv**.5).requires_grad_()
    params=(proj_key,proj_value,importance)
    p0=torch.eye(width,device=DEVICE,dtype=dtype).expand(LAYERS*streams,-1,-1).contiguous()*1000
    w0=torch.zeros(LAYERS*streams,dv,width,device=DEVICE,dtype=dtype)
    def data():
        k=F.gelu(torch.einsum('bte,lde->lbtd',write_input,proj_key)).flatten(0,1).transpose(0,1)[:,:,None]
        q=F.gelu(torch.einsum('bte,lde->lbtd',read_input,proj_key)).flatten(0,1)[:,:,None]
        fresh=torch.einsum('lbte,lde->lbtd',clean,proj_value)
        w=F.softplus(torch.einsum('lbtd,ld->lbt',fresh,importance)).flatten(0,1).transpose(0,1)[...,None]+.01
        v=fresh.flatten(0,1).transpose(0,1)[:,:,None]
        return k,q,v,w

    def step(which, checked=False):
        for param in params: param.grad=None
        k,q,v,w=data()
        if which.startswith('prefix'):
            if which == 'prefix':
                pred,u,res,info=H.chunk_prefix_reads(p0,w0,k,v,w,q)
            elif which == 'prefix64':
                pred,u,res,info=H.chunk_prefix_reads(p0.double(),w0.double(),
                                                      k.double(),v.double(),w.double(),q.double())
            else:
                # Compute the small innovation and triangular solves in FP64.
                # Keep the large base-covariance and output products in FP32.
                lanes=len(p0)
                keys=k.transpose(0,1).reshape(lanes,steps,width)
                vals=v.transpose(0,1).reshape(lanes,steps,dv)
                weights=w.transpose(0,1).reshape(lanes,steps)
                ph=p0@keys.transpose(1,2)
                u64,lo,info=H.factors(keys.double(),ph.double(),weights.double())
                res64=torch.linalg.solve_triangular(lo,(vals-keys@w0.transpose(1,2)).double(),upper=False)
                u,res=u64.float(),res64.float()
                queries=q.squeeze(2)
                t=torch.arange(steps,device=DEVICE)
                a=(queries@u).masked_fill(~(t[:,None] > t[None,:]),0)
                pred=(queries@w0.transpose(1,2)+a@res)[:,:,None]
            if checked: assert not bool(info.any())
        else:
            p,m=p0,w0
            outputs=[]
            for t in range(steps):
                new_key=k[t]
                pred_write=m@new_key.transpose(1,2)
                outputs.append(q[:,t]@m.transpose(1,2))
                ph=p@new_key.transpose(1,2)
                inverse=(1/w[t,:,None]+new_key@ph).reciprocal()
                gain=ph*inverse
                m=m+(v[t].transpose(1,2)-pred_write)@gain.transpose(1,2)
                p=H.symmetric(p-gain@ph.transpose(1,2))
            pred=torch.stack(outputs,1)
        pred.square().mean().backward()
        if which.startswith('prefix'):
            # Commit the same terminal state at the truncation boundary.
            with torch.no_grad():
                p=H.consolidate(p0.to(u.dtype),u.detach()).float()
                m=(w0.to(u.dtype)+res.detach().transpose(1,2)@u.detach().transpose(1,2)).float()
        if checked:
            assert all(bool(x.grad.isfinite().all()) for x in params)
            return pred.detach(),p.detach(),m.detach(),*(x.grad.detach().clone() for x in params)

    check={}
    ref=step('prefix64',True)
    for which in ('sequential','prefix','prefix_mixed'):
        out=step(which,True)
        check[which]={n:float((x-y).norm()/x.norm().clamp_min(1e-15))
                      for n,x,y in zip(('read','covariance','readout','key_grad','value_grad','weight_grad'),ref,out)}
        del out
    del ref
    results=[]
    for which in ('sequential','prefix','prefix_mixed','prefix64'):
        for _ in range(2): step(which)
        out=[]
        for _ in range(5):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            clock=time.perf_counter()
            step(which)
            torch.cuda.synchronize()
            out.append(((time.perf_counter()-clock),torch.cuda.max_memory_allocated()/2**30))
        sec,peak=map(statistics.median,zip(*out))
        results.append(dict(method=which,ms_per_stream_frame=1000*sec/(streams*steps),
                            hours=sec*25.6e6/(streams*steps*3600),test_peak_gib=peak))
        torch.cuda.empty_cache()
    result=dict(streams=streams,steps=steps,banks=LAYERS,width=width,value_width=dv,dtype=str(dtype),
                check=check,runs=results)
    print(result,flush=True)
    return result


rows=[test(8,64),test(2,256)]
Path(__file__).with_name('precision_replay.json').write_text(json.dumps(rows,indent=2)+'\n')
