"""Compare exact live bank states, actual code allocations, reads and synchronized timings."""
from importlib import import_module
import json,time
import numpy as np
import torch
from .fast_live import FastCodedStream
from .live import CodedStream
from .evaluate import model_for
from .train_arm import OUT

fixtures=import_module('artifacts.experiments.20261211_linear_capacity.stream').fixtures


@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg,world,_=model_for('mub_min',0);mem=world.denoiser.place;dev=torch.device('cuda')
    out={}
    for n,N in [(1,1024),(4,768)]:
        pos,w=fixtures(mem,n,N,'stress');tape=[[(k[:,t:t+1],v[:,t:t+1],wt[:,t:t+1]) for k,v,wt in w] for t in range(N)]
        fix=torch.full((n,1,2),4,device=dev);u=torch.arange(n,device=dev)[:,None];times=torch.arange(N,device=dev)[None].expand(n,-1)
        def step(bank,t):
            tm=times[:,t:t+1];xy=pos[:,t:t+1]
            bank.read(xy,tm,u,fix)
            bank.pending.append((tape[t],u,bank.tag));bank.seen=torch.cat([bank.seen,torch.cat([u[...,None],tm[...,None],xy],-1)],1)
        ref=CodedStream(mem,n,dev);fast=FastCodedStream(mem,n,dev);square=norm=0.;max_abs=0.
        for t in range(N):
            with torch.autocast('cuda',torch.bfloat16,enabled=t%2==0):step(ref,t);step(fast,t)
            if t%7==0 or t==N-1:
                x=torch.stack(ref.values);d=(torch.stack(fast.values)-x).float()
                square+=d.double().square().sum().item();norm+=x.double().square().sum().item();max_abs=max(max_abs,d.abs().max().item())
        same=torch.equal(ref.assigned,fast.assigned);state_error=float((ref.coefficients.float()-fast.coefficients.float()).norm()/ref.coefficients.float().norm())
        result=dict(same_allocations=same,norm_read_error=(square/norm)**.5,max_abs=max_abs,state_relative_error=state_error,counts=ref.count.tolist())
        times_out={}
        for label,cls in [('fast',FastCodedStream),('reference',CodedStream),('reference',CodedStream),('fast',FastCodedStream)]:
            bank=cls(mem,n,dev)
            torch.cuda.synchronize();begin=time.perf_counter()
            for t in range(N):step(bank,t)
            torch.cuda.synchronize();times_out.setdefault(label,[]).append(1000*(time.perf_counter()-begin)/N)
        result['milliseconds']=times_out;out[n]=result
        (OUT/'fast_live.json').write_text(json.dumps(out,indent=2)+'\n')
        print(n,result,flush=True)
if __name__=='__main__':main()
