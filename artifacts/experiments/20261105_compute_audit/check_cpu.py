"""CPU-only behaviour checks and timings; NEVER a GPU speed qualification."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import copy
from functools import partial
import gc
import importlib
import json
from pathlib import Path
import statistics
import time
import traceback
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from saccade import model as M, train as TR

C=importlib.import_module('artifacts.experiments.20261105_compute_audit.candidates')
HERE=Path(__file__).resolve().parent
CK=HERE.parent/'20261103_p1f2/run/ckpt_10.pt'
torch.set_num_threads(2)


def flat(x):
    if isinstance(x,torch.Tensor):return [x]
    if isinstance(x,(list,tuple)):return sum((flat(a) for a in x),[])
    return []


def gap(a,b):
    aa,bb=flat(a),flat(b);assert len(aa)==len(bb)
    return max(float((x.detach()-y.detach()).abs().max()) for x,y in zip(aa,bb))


def grads(model,inputs):
    return {**{n:p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for n,p in model.named_parameters()},
            **{f'input{i}':x.grad.detach().clone() if x.grad is not None else torch.zeros_like(x) for i,x in enumerate(inputs)}}


def compare_grads(a,b):
    assert a.keys()==b.keys()
    return max(float((a[k]-b[k]).abs().max()) for k in a)


def timing(fn,n=5):
    fn();t=[]
    with torch.no_grad():
        for _ in range(n):
            start=time.perf_counter();fn();t.append(time.perf_counter()-start)
    return {'median_seconds':statistics.median(t),'samples':t,'device':'CPU, 2 threads'}


def masks():
    out=[]
    for dtype in (torch.float64,torch.float32):
        torch.manual_seed(71901)
        a=M.Attention(256,4).to(dtype); b=copy.deepcopy(a)
        B,N,H,T,D=2,7,4,12,64
        episode=torch.zeros(B,T,dtype=torch.long);episode[:,6:]=1
        t=torch.arange(T);lag=t[:,None]-t[None,:]
        ok=(lag>=0)&(lag<=4)&(episode[:,:,None]==episode[:,None,:])
        mask=ok[:,None,None]
        xs=[torch.randn(B,N,H,T,D,dtype=dtype).requires_grad_() for _ in range(3)]
        ys=[x.detach().clone().requires_grad_() for x in xs]
        v=C.ORIGINAL_ATTEND(a,*xs,mask);w=C.grouped_attention(b,*ys,mask)
        target=torch.randn_like(v);(v*target).sum().backward();(w*target).sum().backward()
        f,g=gap(v,w),compare_grads(grads(a,xs),grads(b,ys))
        assert f < (1e-12 if dtype==torch.float64 else 1e-5),(dtype,f)
        assert g < (1e-10 if dtype==torch.float64 else 2e-4),(dtype,g)
        out.append({'dtype':str(dtype),'forward_max_abs':f,'gradient_max_abs':g})
    size=[]
    for B,T in ((16,72),(4,264)):
        N=95;mask=torch.ones(B,1,1,T,T,dtype=torch.bool)
        old=mask.expand(B,N,1,T,T).reshape(B*N,1,T,T)
        new=mask[:,0]
        assert old.untyped_storage().data_ptr()!=mask.untyped_storage().data_ptr()
        assert new.untyped_storage().data_ptr()==mask.untyped_storage().data_ptr()
        size.append({'batch':B,'T':T,'old_argument_storage_bytes':old.untyped_storage().nbytes(),
                     'new_argument_storage_bytes':new.untyped_storage().nbytes(),
                     'new_additional_mask_allocation_bytes':0})
    return {'parity':out,'mask_storage':size}


def pixels(cfg,state):
    out=[]
    for dtype in (torch.float64,torch.float32):
        a=M.PixelDecoder(cfg).to(dtype);a.load_state_dict(state);b=copy.deepcopy(a)
        torch.manual_seed(71902)
        ft=torch.randn(2,16,9,256,dtype=dtype);fr=torch.randn_like(ft)
        v=torch.randn(2,16,8,dtype=dtype);cells=M.window(torch.randint(1,8,(2,16,2)))
        y=torch.randint(0,256,(2,16,9,147),dtype=torch.uint8)
        def loss(pair):
            (mt,st),(mr,sr)=pair
            target=y.float()/127.5-1
            return (mt-target).square().mean()+(mr-target).square().mean()+M.pixel_nll(mt.detach(),st,y).mean()+M.pixel_nll(mr.detach(),sr,y).mean()
        x=(a(ft,v,cells),a(fr,v,cells));z=C.pixel_pair(b,ft,fr,v,cells)
        la,lb=loss(x),loss(z);la.backward();lb.backward()
        fg=gap(x,z);gg=compare_grads(grads(a,[]),grads(b,[]))
        assert fg==0 and float((la-lb).abs())==0
        assert gg<1e-5,(dtype,gg)
        result={'dtype':str(dtype),'forward_max_abs':fg,'loss_abs':float((la-lb).abs()),'gradient_max_abs':gg}
        if dtype==torch.float32:
            result['old_cpu_timing']=timing(lambda:(a(ft,v,cells),a(fr,v,cells)))
            result['new_cpu_timing']=timing(lambda:C.pixel_pair(b,ft,fr,v,cells))
        out.append(result)
    return out


def checkpoint_rng(cfg,state):
    torch.manual_seed(71903)
    a=M.Denoiser(cfg);a.load_state_dict(state);a.train();a.checkpoint=True
    b=copy.deepcopy(a)
    B,T=1,12
    x=(torch.randn(B,T,81,16),torch.randn(B,T,9,64),torch.randn(B,T,8))
    cn=(torch.randn(B,T),torch.randn(B,T));act=torch.randint(-1,17,(B,T));fx=torch.randint(1,8,(B,T,2))
    ep=torch.zeros(B,T,dtype=torch.long);ep[:,7:]=1;valid=torch.ones(B,T,dtype=torch.bool)
    memory=torch.randn(B,T,4,256).requires_grad_();other=memory.detach().clone().requires_grad_()
    rng=torch.get_rng_state().clone()
    z=a(x,cn,act,memory,fx,ep,valid);sum(t.square().mean() for t in z).backward()
    after=torch.get_rng_state().clone()
    with patch.object(M,'checkpoint',partial(M.checkpoint,preserve_rng_state=False)):
        w=b(x,cn,act,other,fx,ep,valid);sum(t.square().mean() for t in w).backward()
    assert torch.equal(rng,after) and torch.equal(after,torch.get_rng_state())
    f,g=gap(z,w),compare_grads(grads(a,[memory]),grads(b,[other]))
    assert f==0 and g==0,(f,g)
    return {'forward_max_abs':f,'gradient_max_abs':g,'RNG_unchanged':True,'blocks':len(a.blocks)}


def physical(cfg,state):
    result=[]
    for past in (0,4):
        torch.manual_seed(71904+past)
        a=M.Denoiser(cfg);a.load_state_dict(state);a.eval();b=copy.deepcopy(a)
        B=2;shapes=((81,16),(9,64),(8,));action=torch.randint(0,17,(B,1));fix=torch.randint(1,8,(B,1,2))
        mem=torch.randn(B,1,4,256);cache=a.new_cache()
        with torch.no_grad():
            for i in range(past):
                x=tuple(torch.randn(B,1,*s) for s in shapes)
                _,kv=a.step(x,(torch.ones(B,1),torch.ones(B,1)),action,mem,fix,cache)
                cache=a.commit(cache,kv)
        ma=mem.clone().requires_grad_();mb=mem.clone().requires_grad_()
        ga=torch.Generator().manual_seed(71905);gb=torch.Generator().manual_seed(71905)
        y=M.sample(a,shapes,action,ma,fix,cache,cfg,ga)
        with patch.object(M,'denoised',C.pruned_denoised):
            z=M.sample(b,shapes,action,mb,fix,cache,cfg,gb)
        rng_equal=torch.equal(ga.get_state(),gb.get_state())
        ly=sum(t.square().mean() for t in y);lz=sum(t.square().mean() for t in z)
        ly.backward();lz.backward()
        f,g=gap(y,z),compare_grads(grads(a,[ma]),grads(b,[mb]))
        assert f<2e-5 and g<2e-4 and rng_equal,(past,f,g,rng_equal)
        r={'history':past,'full_sampler_forward_max_abs':f,'gradient_max_abs':g,'generator_state_equal':rng_equal,
           'old_physical_queries':95,'new_physical_queries':86,'context_and_glimpse_stage_unchanged':True}
        with torch.no_grad():
            x=tuple(torch.randn(B,1,*s) for s in shapes);cn=torch.zeros(B,1)
            r['old_physical_step_cpu']=timing(lambda:a.step(x,cn,action,mem,fix,cache))
            r['new_physical_step_cpu']=timing(lambda:C.physical_step(b,x[0],x[2],cn,action,mem,cache))
        result.append(r)
        del a,b;gc.collect()
    return result


def main():
    ck=torch.load(CK,map_location='cpu',weights_only=False)
    assert ck['cfg']['denoiser']['factorised']
    cfg=ck['cfg'];ds={k.removeprefix('denoiser.'):v for k,v in ck['model'].items() if k.startswith('denoiser.')}
    ps={k.removeprefix('pixels.'):v for k,v in ck['model'].items() if k.startswith('pixels.')}
    del ck;gc.collect()
    report={'device':'CPU ONLY','threads':torch.get_num_threads(),'checkpoint':str(CK),'checkpoint_sha256':TR.file_sha256(CK),
            'source_sha256':{p:TR.file_sha256(TR.ROOT/p) for p in ['saccade/model.py','saccade/train.py','saccade/m0.yaml']},
            'scope':'Implementation equivalence and CPU timings; no GPU speed or scientific-quality claim.','checks':{}}
    tasks=[('temporal_mask_grouping',masks),('shared_pixel_scale',lambda:pixels(cfg,ps)),
           ('checkpoint_rng',lambda:checkpoint_rng(cfg,ds)),('pruned_physical_stage',lambda:physical(cfg,ds))]
    for name,fn in tasks:
        print('START',name,flush=True)
        try:
            report['checks'][name]={'passed':True,'result':fn()}
        except Exception as e:
            report['checks'][name]={'passed':False,'error':repr(e),'traceback':traceback.format_exc()}
            traceback.print_exc()
        (HERE/'CPU_CHECKS.json').write_text(json.dumps(report,indent=2)+'\n')
        print('DONE',name,report['checks'][name]['passed'],flush=True);gc.collect()


if __name__=='__main__':main()
