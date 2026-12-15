"""Can a captured sequential update afford memory-conditioned write weights?"""
import importlib
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

M = importlib.import_module("artifacts.experiments.20261128_hash_selective.experiment")
DEV = M.DEV


def benchmark(lanes, steps, rank=2):
    torch.manual_seed(331425)
    width, value = M.DIM, 98
    memory = M.HM.Memory(lanes,width,value,torch.float32,"spatial",symmetric=True)
    offset=torch.randint(0,420,(lanes,2),device=DEV)
    row=torch.randint(0,64,(lanes,steps*rank+63),device=DEV)
    col=torch.randint(0,64,row.shape,device=DEV)
    features=memory.hippo(M.HM.grid(row,col,offset))
    queries=features[:,:63]
    keys=features[:,63:].reshape(lanes,steps,rank,width).transpose(0,1).contiguous()
    values=torch.randn(steps,lanes,rank,value,device=DEV)
    gate=torch.nn.Linear(2*value,1,device=DEV)
    support=32
    assert int(keys.count_nonzero(-1).max())<=support

    def write_and_read():
        p,w,u=memory.P,memory.W,memory.P[...,:0]
        loss=torch.zeros((),device=DEV)
        for key,target in zip(keys,values):
            loss=loss+(queries@w.transpose(1,2)).square().mean()
            remembered=key@w.transpose(1,2)
            # The weight can only be computed after reading the current state.
            weight=F.softplus(gate(torch.cat((target,remembered),-1))).squeeze(-1)+.01
            u,w,_=M.deferred(p,u,w,key,target,weight,M.pack(key,support))
        loss.backward()
        with torch.no_grad():
            new_p=M.consolidate(p,u.detach())
        return loss,w.detach(),new_p

    def one():
        gate.zero_grad(set_to_none=True)
        return write_and_read()

    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference=tuple(x.detach().clone() for x in one())
        grad=[p.grad.clone() for p in gate.parameters()]
        a,ap=M.device_time(one,warm=1,repeats=3)
        gate.zero_grad(set_to_none=True)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            result=write_and_read()
        graph.replay()
        torch.cuda.synchronize()
        for x,y in zip(reference,result):
            assert torch.allclose(x.detach(),y.detach(),rtol=1e-5,atol=1e-6)
        for x,p in zip(grad,gate.parameters()):
            assert torch.allclose(x,p.grad,rtol=1e-5,atol=1e-6)
        b,bp=M.device_time(graph.replay,warm=2,repeats=5)
    def h(x):
        return x*M.FRAMES/(lanes*steps*3600)
    return dict(lanes=lanes,steps=steps,rank=rank,eager_hours=h(a),graph_hours=h(b),
                eager_peak_gib=ap,graph_peak_gib=bp,read_and_grad_check=True)


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    results=[]
    for lanes,steps in ((8,64),(2,256)):
        try:
            r=benchmark(lanes,steps)
        except RuntimeError as err:
            r=dict(lanes=lanes,steps=steps,error=str(err))
        results.append(r)
        print(r,flush=True)
        torch.cuda.empty_cache()
    Path(__file__).with_name("graph_probe.json").write_text(json.dumps(results,indent=2)+"\n")
