"""Time bank operations on the same taped world features, including native learned routing."""
import json,time
from importlib import import_module
import numpy as np
import torch
from saccade import model as M
from .live import CodedStream
from .bank import install
from .train_arm import OUT
from .evaluate import model_for

pkg='artifacts.experiments.20261211_linear_capacity.'
fixtures=import_module(pkg+'stream').fixtures
Direct=import_module(pkg+'direct').DirectStream


@torch.no_grad()
def main():
    torch.set_num_threads(2);device=torch.device('cuda');result={}
    for B,N,panel in [(1,1024,'stress'),(4,768,'stress')]:
        cfg,w,_=model_for('ridge',0);mem=w.denoiser.place
        pos,writes=fixtures(mem,B,N,panel)
        uid=torch.arange(1,B+1,device=device)[:,None];fix=torch.full((B,1,2),4,device=device)
        times=torch.arange(N,device=device)[None].expand(B,-1)
        fit={'ridge':mem}
        for name in ('orthogonal','mub_min'):
            cf,world,_=model_for(name,0);fit[name]=world.denoiser.place
        for name in ('ridge','mub_min','orthogonal','orthogonal','mub_min','ridge'):
            mem=fit[name];cls={'ridge':M.PlaceStream,'orthogonal':Direct,'mub_min':CodedStream}[name]
            live=cls(mem,B,device)
            torch.cuda.synchronize();tic=time.perf_counter();blocks=[]
            for t in range(N):
                i=slice(t,t+1);xy=pos[:,i];ts=times[:,i]
                live.read(xy,ts,uid,fix)
                record=([(k[:,i],v[:,i],wt[:,i]) for k,v,wt in writes],uid)
                if name!='ridge':record=(*record,live.tag)
                live.pending.append(record)
                live.seen=torch.cat((live.seen,torch.cat((uid[...,None],ts[...,None],xy),-1)),1)
                if (t+1)%64==0:
                    torch.cuda.synchronize();now=time.perf_counter();blocks.append((now-tic)*1000/64);tic=now
            key=f'{panel}_{B}_{N}_{name}'
            result.setdefault(key,[]).append(dict(whole_ms=float(np.mean(blocks)),last256_ms=float(np.mean(blocks[-4:])),block_ms=blocks))
            del live
            (OUT/'live_cost.json').write_text(json.dumps(result,indent=2)+'\n')
            print(key,result[key][-1]['whole_ms'],flush=True)
if __name__=='__main__': main()
