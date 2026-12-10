"""Charge the causal hard selection pass in addition to differentiable replay."""
import argparse
import importlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

B = importlib.import_module("artifacts.experiments.20261128_hash_stateful.benchmark")
M, DEV = B.M, B.DEV


def select_from_memory(base, readout, queries, candidates, gate, finish):
    """Each view makes its selection from the current read of all 63 cells."""
    pending=base[..., :0]
    ids, reads, weights = [], [], []
    for q,values in zip(queries.transpose(0,1),candidates):
        recalled=q@readout.transpose(1,2)
        logits=gate(torch.cat((values,recalled),-1)).squeeze(-1)
        scores,which=logits.topk(2,dim=-1)
        h=q.gather(1,which[...,None].expand(-1,-1,q.shape[-1]))
        y=values.gather(1,which[...,None].expand(-1,-1,values.shape[-1]))
        strength=F.softplus(scores)+.01
        pending,readout,_=M.deferred(base,pending,readout,h,y,strength,M.pack(h,32))
        ids.append(which)
        if finish:
            reads.append(recalled)
            weights.append(strength)
    chosen=torch.stack(ids)
    if not finish:
        return chosen
    state=M.consolidate(base,pending.detach())
    return torch.stack(reads,1), torch.stack(weights),state,readout.detach(),chosen


def replay(base, readout, queries, candidates, gate):
    with torch.no_grad():
        choices=select_from_memory(base,readout,queries,candidates,gate,False)
    h=queries.transpose(0,1).gather(2,choices[...,None].expand(-1,-1,-1,queries.shape[-1]))
    y=candidates.gather(2,choices[...,None].expand(-1,-1,-1,candidates.shape[-1]))
    return (*B.compact(base,readout,h,y,queries,gate,"mixed",16),choices)


def benchmark(lanes,steps):
    init,p=B.fixture(lanes,steps,2,M.DIM,98,torch.float32,True)
    base,readout,keys,values,queries,gate=init
    del keys,values,init,p
    if B.PROJECT is not None:
        assert int(queries.count_nonzero(-1).max()) <= 32
    torch.manual_seed(13060)
    candidates=torch.randn(steps,lanes,63,98,device=DEV).requires_grad_()
    args=(base,readout,queries,candidates,gate)
    params=(*gate.parameters(),candidates)

    def run(replayed):
        for p in params:
            p.grad=None
        result=replay(*args) if replayed else select_from_memory(*args,True)
        loss=result[0].square().mean()
        loss.backward()
        return tuple(x.detach() for x in result)

    original=run(False)
    original_grad=[p.grad.clone() for p in params]
    fast=run(True)
    alt_grad=[p.grad.clone() for p in params]
    assert torch.equal(original[-1],fast[-1])
    names=("read","weights","covariance","readout","gate_grad","gate_bias_grad","payload_grad")
    errors={n:float((a-b).norm()/a.norm().clamp_min(1e-15))
            for n,a,b in zip(names,(*original[:-1],*original_grad),(*fast[:-1],*alt_grad))}
    # A different starting memory is allowed to change the selections.
    with torch.no_grad():
        w2=readout+torch.randn_like(readout)*.25
        diff=select_from_memory(base,w2,queries,candidates,gate,False)
        overlap=(diff[...,None]==original[-1][...,None,:]).any(-1).float().mean()
        assert overlap<1.
    del original,fast,original_grad,alt_grad,diff
    assert max(errors.values())<.015,errors

    timing={}
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in (False,True):
            ref=run(mode)
            ref_grad=tuple(p.grad.clone() for p in params)
            # Warm on the same stream to release stale autograd stream metadata.
            run(mode)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                captured=run(mode)
            graph.replay()
            stream.synchronize()
            assert torch.equal(ref[-1],captured[-1])
            for a,b in zip(ref_grad,params):
                torch.testing.assert_close(a,b.grad,rtol=1e-5,atol=1e-6)
            dt,_=M.device_time(graph.replay,warm=1,repeats=3)
            timing["replay" if mode else "reference"]=dt*M.FRAMES/(lanes*steps*3600)
            del graph,ref,ref_grad,captured
            for p in params:
                p.grad=None
    return dict(lanes=lanes,steps=steps,relative_errors=errors,selection_overlap_when_memory_changed=float(overlap),
                graph_hours=timing)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fused-pair",action="store_true")
    parser.add_argument("--sparse-projection",action="store_true")
    opts=parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if opts.fused_pair:
        B.enable_fused_pair()
    if opts.sparse_projection:
        B.enable_sparse_projection()
    rows=[]
    for lanes,steps in ((8,64),(2,256)):
        row=benchmark(lanes,steps)
        rows.append(row)
        print(row,flush=True)
        torch.cuda.empty_cache()
    tag = "_fused" if opts.fused_pair else ""
    if opts.sparse_projection:
        tag += "_sparse"
    Path(__file__).with_name(f"hard_probe{tag}.json").write_text(json.dumps(rows,indent=2)+"\n")
