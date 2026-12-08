"""Profile real carried bank systems and test equivalent triangular solves."""

import json
import sys

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
from .run import HERE, Integrated, T3, train


class Trace(Integrated):
    examples = []
    calls = 0
    per_update = 16

    def solve(self,i,keys,vals,wts,wrote,euid,uid,valid,st,q,rv,j,read_factors=None):
        start = 2 * self.per_update
        if self.calls in (start,start+3,start+7,start+self.per_update+7):
            move = lambda z: z.detach().cpu()
            self.examples.append((self,i,tuple(move(z) for z in (keys,vals,wts,wrote,euid,uid,valid)),
                                  {k:move(z) for k,z in st.items()},move(q),move(rv),j,
                                  move(self.banks[i].W2_0)))
        self.calls += 1
        return super().solve(i,keys,vals,wts,wrote,euid,uid,valid,st,q,rv,j,read_factors)


def packed(lower, kr, vr):
    width = kr.shape[-1]
    solved = torch.linalg.solve_triangular(lower,torch.cat((kr,vr),-1),upper=False)
    return solved[..., :width],solved[...,width:]


def value_float(lower, kr, vr):
    u = torch.linalg.solve_triangular(lower,kr,upper=False)
    r = torch.linalg.solve_triangular(lower.float(),vr.float(),upper=False)
    return u,r


def replay(example, modes):
    bank,i,args,st,q,rv,j,w0 = example
    st = {k:z.to(T3.DEV) for k,z in st.items()}
    z = tuple(t.to(T3.DEV).requires_grad_(n<3) for n,t in enumerate(args))
    q,rv = q.to(T3.DEV).requires_grad_(),rv.to(T3.DEV)
    head = bank.banks[i].W2_0
    with torch.no_grad():
        head.copy_(w0)
    inputs = (*z[:3],q,head)
    weight = torch.randn(z[1].shape[0],q.shape[1],z[1].shape[-1],device=T3.DEV,
                         generator=torch.Generator(device=T3.DEV).manual_seed(42))

    def execute():
        y,state = bank.solve(i,*z,st,q,rv,j)
        g = torch.autograd.grad((y*weight).sum(),inputs)
        return y.detach(),state,g

    original = bank.whiten
    reference = execute()
    result = {}
    for name in modes:
        bank.whiten = {'reference':original,'packed_fp64':packed,'value_fp32':value_float}[name]
        read,carry,grad = execute()
        delta = lambda a,b: float((a-b).norm()/b.norm().clamp_min(1e-12))
        parity = {'read_relative':delta(read,reference[0]),
                  'carry_cov_relative':delta(carry['P'],reference[1]['P']),
                  'carry_value_relative':delta(carry['Wd'],reference[1]['Wd']),
                  'grad_relative':{k:delta(a,b) for k,a,b in zip(('key','value','weight','q','prior'),grad,reference[2])},
                  'finite':bool(read.isfinite().all()) and all(bool(g.isfinite().all()) for g in grad)}
        timers = []
        times = []
        for _ in range(20):
            a,b,c = [torch.cuda.Event(enable_timing=True) for k in range(3)]
            a.record()
            y,_ = bank.solve(i,*z,st,q,rv,j)
            b.record()
            torch.autograd.grad((y*weight).sum(),inputs)
            c.record()
            timers.append((a,b,c))
        torch.cuda.synchronize()
        for a,b,c in timers[3:]:
            times.append((a.elapsed_time(b),b.elapsed_time(c)))
        result[name] = dict(parity,fw_ms=float(np.median(times,axis=0)[0]),bw_ms=float(np.median(times,axis=0)[1]))
    bank.whiten = original
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
        execute()
        torch.cuda.synchronize()
    op = sorted(profile.key_averages(),key=lambda x:x.self_device_time_total,reverse=True)
    top = [{'name':k.key,'device_us':k.self_device_time_total,'cpu_us':k.self_cpu_time_total,'count':k.count} for k in op[:15]]
    writes = [int(mask.sum()) for mask in args[3]]
    unique = [len(np.unique(key[mask].numpy(),axis=0)) for key,mask in zip(args[0],args[3])]
    return dict(bank=i,shape=list(z[0].shape),reset=bool((st['uid'][:,None]!=z[5]).any()),results=result,
                admitted_by_lane=writes,unique_keys_by_lane=unique,profile=top)


if __name__ == '__main__':
    n = int(ARGS[0])
    Trace.per_update = 16 if n==64 else 64
    train(n,4,'integrated_trace',bank_class=Trace)
    assert len(Trace.examples)==4
    reports = [replay(ex,('reference','packed_fp64','value_fp32')) for ex in Trace.examples]
    (HERE/f'bank_{n}.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports),flush=True)
