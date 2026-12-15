"""Matched rank-one RLS timing with preencoded values, differentiable key and weight."""
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F


def sweep(layers,width,value_width,lanes=16,frames=64):
    device='cuda'
    batch=lanes*layers
    keys=torch.randn(frames,batch,64,device=device)
    values=torch.randn(frames,batch,value_width,device=device)
    W1=torch.nn.Linear(64,width,bias=False,device=device)
    importance=torch.nn.Linear(value_width,1,device=device)
    # Preserve the regularized initialization and rank-one Eq. 4.
    P0=torch.eye(width,device=device).expand(batch,-1,-1).contiguous()*1000
    M0=torch.zeros(batch,value_width,width,device=device)

    def once():
        P,M=P0,M0
        z=F.gelu(W1(keys))
        w=F.softplus(importance(values))+1e-3
        loss=z.new_zeros(())
        for f in range(frames):
            k=z[f,:,None,:]
            h=k.transpose(1,2)
            y=M@h
            loss=loss+y.square().mean()
            ph=P@h
            inv=(w[f,:,None].reciprocal()+k@ph).reciprocal()
            gain=ph*inv
            M=M+(values[f][:,:,None]-y)@gain.transpose(1,2)
            P=P-gain@ph.transpose(1,2)
            P=0.5*(P+P.transpose(1,2))
        loss.backward()
        W1.zero_grad(set_to_none=True)
        importance.zero_grad(set_to_none=True)

    for _ in range(2):
        once()
    data=[]
    for _ in range(5):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        begin,end=torch.cuda.Event(True),torch.cuda.Event(True)
        begin.record()
        once()
        end.record()
        end.synchronize()
        data.append((1e3*(time.perf_counter()-start)/(lanes*frames),begin.elapsed_time(end)/(lanes*frames),
                     torch.cuda.max_memory_allocated()/2**30))
    cpu,gpu,peak=map(statistics.median,zip(*data))
    return dict(layers=layers,width=width,value_width=value_width,lanes=lanes,frames=frames,
                ms_per_frame_stream=cpu,gpu_ms_per_frame_stream=gpu,
                h_for_25_6m_frames=cpu*25.6e6/3.6e6,total_test_peak_gib=peak)


torch.manual_seed(35119)
rows=[]
for cfg in ((8,256,256),(1,256,256),(1,256,1024),(1,512,256),(1,512,1024)):
    try:
        row=sweep(*cfg)
    except torch.OutOfMemoryError:
        row=dict(layers=cfg[0],width=cfg[1],value_width=cfg[2],oom=True)
    rows.append(row)
    print(row,flush=True)
    torch.cuda.empty_cache()
(Path(__file__).parent/'bench_rank1_sym.json').write_text(json.dumps(rows,indent=2)+'\n')
